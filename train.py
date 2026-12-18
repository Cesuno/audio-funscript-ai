import os
import sys
import glob
import time
import argparse
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from dataset import create_dataloaders
from model import AudioFunscriptTCN
from loss import KinematicFunscriptLoss

def get_cpu_temp():
    """Read Ryzen k10temp / ASUS motherboard CPU temperature in °C."""
    for f in glob.glob('/sys/class/hwmon/hwmon*/temp1_input'):
        hw_dir = os.path.dirname(f)
        name_file = os.path.join(hw_dir, 'name')
        if os.path.exists(name_file):
            try:
                with open(name_file) as nf:
                    name = nf.read().strip()
                if 'k10temp' in name or 'asus' in name:
                    with open(f) as tf:
                        return float(tf.read().strip()) / 1000.0
            except:
                pass
    return 0.0

def train(args):
    # Enforce safe thread limit to prevent thermal trip
    safe_threads = min(4, args.threads)
    torch.set_num_threads(safe_threads)
    
    initial_temp = get_cpu_temp()
    print(f"Safety Config: PyTorch threads = {safe_threads} | Initial CPU Temp = {initial_temp:.1f}°C | Max Safe Temp = {args.max_temp}°C", flush=True)
    
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Dataloaders (stride 500 = 10s stride, 33% overlap for efficient balanced coverage)
    train_loader, val_loader = create_dataloaders(
        cache_dir=args.cache_dir,
        window_frames=args.window_frames,
        stride_frames=args.stride_frames,
        batch_size=args.batch_size,
        val_split=args.val_split,
        num_workers=0
    )
    
    print(f"Train batches per epoch: {len(train_loader)}, Val batches: {len(val_loader)}", flush=True)
    
    model = AudioFunscriptTCN(
        in_channels=81,
        hidden_channels=args.hidden_dim,
        num_layers_per_stack=args.layers_per_stack,
        num_stacks=args.stacks,
        dropout=args.dropout
    )
    
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model Initialized: {num_params:,} parameters", flush=True)
    
    criterion = KinematicFunscriptLoss(
        w_pos=args.w_pos,
        w_vel=args.w_vel,
        w_cons=args.w_cons,
        w_hit=args.w_hit,
        w_jerk=args.w_jerk,
        max_accel=0.25
    )
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    
    best_val_loss = float("inf")
    
    print("\nStarting Thermally-Protected Training...", flush=True)
    print("=" * 80, flush=True)
    
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        train_loss = 0.0
        train_pos_loss = 0.0
        train_vel_loss = 0.0
        train_hit_loss = 0.0
        
        for batch_idx, batch in enumerate(train_loader, 1):
            # Thermal check every 20 batches
            if batch_idx % 20 == 0:
                current_temp = get_cpu_temp()
                if current_temp > args.max_temp:
                    print(f"  [THERMAL THROTTLE] CPU Temp {current_temp:.1f}°C > {args.max_temp}°C. Pausing 3s to cool down...", flush=True)
                    time.sleep(3.0)
                    
            features = batch["features"]
            target = {
                "position": batch["position"],
                "velocity": batch["velocity"],
                "hit": batch["hit"]
            }
            
            optimizer.zero_grad()
            pred = model(features)
            loss_dict = criterion(pred, target)
            loss = loss_dict["loss"]
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
            train_pos_loss += loss_dict["loss_pos"].item()
            train_vel_loss += loss_dict["loss_vel"].item()
            train_hit_loss += loss_dict["loss_hit"].item()
            
            # Tiny 5ms sleep between batches for steady heat dissipation
            time.sleep(0.005)
            
            if batch_idx % 50 == 0 or batch_idx == len(train_loader):
                cur_temp = get_cpu_temp()
                print(f"  [Epoch {epoch:02d} | Batch {batch_idx:03d}/{len(train_loader)}] Loss: {loss.item():.4f} | Temp: {cur_temp:.1f}°C", flush=True)
                
        scheduler.step()
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_pos_loss = 0.0
        val_vel_loss = 0.0
        val_hit_loss = 0.0
        
        with torch.no_grad():
            for batch in val_loader:
                features = batch["features"]
                target = {
                    "position": batch["position"],
                    "velocity": batch["velocity"],
                    "hit": batch["hit"]
                }
                pred = model(features)
                loss_dict = criterion(pred, target)
                val_loss += loss_dict["loss"].item()
                val_pos_loss += loss_dict["loss_pos"].item()
                val_vel_loss += loss_dict["loss_vel"].item()
                val_hit_loss += loss_dict["loss_hit"].item()
                time.sleep(0.002)
                
        n_train = len(train_loader)
        n_val = max(1, len(val_loader))
        
        avg_train_loss = train_loss / n_train
        avg_val_loss = val_loss / n_val
        epoch_time = time.time() - t0
        cur_temp = get_cpu_temp()
        
        is_best = avg_val_loss < best_val_loss
        best_marker = " [★ BEST]" if is_best else ""
        
        print(f"Epoch [{epoch:02d}/{args.epochs:02d}] ({epoch_time:.1f}s, {cur_temp:.1f}°C) | "
              f"Train Loss: {avg_train_loss:.4f} (pos: {train_pos_loss/n_train:.4f}, vel: {train_vel_loss/n_train:.4f}) | "
              f"Val Loss: {avg_val_loss:.4f} (pos: {val_pos_loss/n_val:.4f}, hit: {val_hit_loss/n_val:.4f}){best_marker}",
              flush=True)
              
        checkpoint = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "val_loss": avg_val_loss,
            "args": vars(args)
        }
        torch.save(checkpoint, os.path.join(args.save_dir, "latest_model.pt"))
        if is_best:
            best_val_loss = avg_val_loss
            torch.save(checkpoint, os.path.join(args.save_dir, "best_model.pt"))
            
    print("=" * 80, flush=True)
    print(f"Training Complete! Best Validation Loss: {best_val_loss:.4f}", flush=True)
    print(f"Model saved to: {os.path.join(args.save_dir, 'best_model.pt')}", flush=True)

def main():
    parser = argparse.ArgumentParser(description="Thermally-Safe Train Audio-Funscript TCN model.")
    parser.add_argument("--cache_dir", type=str, default="data/cache")
    parser.add_argument("--save_dir", type=str, default="models")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max_temp", type=float, default=72.0)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--layers_per_stack", type=int, default=6)
    parser.add_argument("--stacks", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--window_frames", type=int, default=750)
    parser.add_argument("--stride_frames", type=int, default=500)
    parser.add_argument("--val_split", type=float, default=0.15)
    
    # Loss weights
    parser.add_argument("--w_pos", type=float, default=1.0)
    parser.add_argument("--w_vel", type=float, default=0.8)
    parser.add_argument("--w_cons", type=float, default=0.5)
    parser.add_argument("--w_hit", type=float, default=0.5)
    parser.add_argument("--w_jerk", type=float, default=0.1)
    
    args = parser.parse_args()
    train(args)

if __name__ == '__main__':
    main()
