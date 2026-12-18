import os
import glob
import time
import argparse
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from audio_features import NUM_FEATURE_CHANNELS
from dataset import create_dataloaders
from model import AudioFunscriptTCN
from loss import KinematicFunscriptLoss


def get_cpu_temp():
    """Read Ryzen k10temp / ASUS motherboard CPU temperature in °C."""
    for f in glob.glob("/sys/class/hwmon/hwmon*/temp1_input"):
        hw_dir = os.path.dirname(f)
        name_file = os.path.join(hw_dir, "name")
        if os.path.exists(name_file):
            try:
                with open(name_file) as nf:
                    name = nf.read().strip()
                if "k10temp" in name or "asus" in name:
                    with open(f) as tf:
                        return float(tf.read().strip()) / 1000.0
            except Exception:
                pass
    return 0.0


def train(args):
    safe_threads = min(4, args.threads)
    torch.set_num_threads(safe_threads)

    initial_temp = get_cpu_temp()
    print(
        f"Safety Config: PyTorch threads = {safe_threads} | Initial CPU Temp = {initial_temp:.1f}°C | "
        f"Max Safe Temp = {args.max_temp}°C",
        flush=True,
    )

    os.makedirs(args.save_dir, exist_ok=True)

    train_loader, val_loader = create_dataloaders(
        cache_dir=args.cache_dir,
        window_frames=args.window_frames,
        stride_frames=args.stride_frames,
        batch_size=args.batch_size,
        val_split=args.val_split,
        min_sync_score=args.min_sync,
        num_workers=0,
    )

    print(f"Train batches/epoch: {len(train_loader)} | Val batches: {len(val_loader)}", flush=True)

    model = AudioFunscriptTCN(
        in_channels=NUM_FEATURE_CHANNELS,
        hidden_channels=args.hidden_dim,
        num_layers_per_stack=args.layers_per_stack,
        num_stacks=args.stacks,
        dropout=args.dropout,
    )

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model Initialized: {num_params:,} parameters (in_channels={NUM_FEATURE_CHANNELS})", flush=True)

    criterion = KinematicFunscriptLoss(
        w_hit=args.w_hit,
        w_kick=args.w_kick,
        w_depth=args.w_depth,
        w_speed=args.w_speed,
        w_cons=args.w_cons,
    )

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    best_val_loss = float("inf")

    print("\nStarting Thermally-Protected Phase-Invariant Training...", flush=True)
    print("=" * 80, flush=True)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        sums = {"loss": 0.0, "hit": 0.0, "kick": 0.0, "depth": 0.0}

        for batch_idx, batch in enumerate(train_loader, 1):
            if batch_idx % 15 == 0:
                current_temp = get_cpu_temp()
                if current_temp > args.max_temp:
                    print(
                        f"  [THERMAL THROTTLE] CPU Temp {current_temp:.1f}°C > {args.max_temp}°C. Pausing 3s...",
                        flush=True,
                    )
                    time.sleep(3.0)

            features = batch["features"]
            weights = batch["weight"]
            target = {
                "hit": batch["hit"],
                "kick_hit": batch["kick_hit"],
                "depth": batch["depth"],
                "speed": batch["speed"],
            }

            optimizer.zero_grad()
            pred = model(features)
            loss_dict = criterion(pred, target, sample_weights=weights)
            loss = loss_dict["loss"]

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            sums["loss"] += loss.item()
            sums["hit"] += loss_dict["loss_hit"].item()
            sums["kick"] += loss_dict["loss_kick"].item()
            sums["depth"] += loss_dict["loss_depth"].item()

            time.sleep(0.005)

            if batch_idx % 50 == 0 or batch_idx == len(train_loader):
                cur_temp = get_cpu_temp()
                print(
                    f"  [Epoch {epoch:02d} | Batch {batch_idx:03d}/{len(train_loader)}] "
                    f"Loss: {loss.item():.4f} (kick: {loss_dict['loss_kick'].item():.4f}) | Temp: {cur_temp:.1f}°C",
                    flush=True,
                )

        scheduler.step()

        model.eval()
        val_sums = {"loss": 0.0, "hit": 0.0, "kick": 0.0, "depth": 0.0}
        with torch.no_grad():
            for batch in val_loader:
                features = batch["features"]
                weights = batch["weight"]
                target = {
                    "hit": batch["hit"],
                    "kick_hit": batch["kick_hit"],
                    "depth": batch["depth"],
                    "speed": batch["speed"],
                }
                pred = model(features)
                loss_dict = criterion(pred, target, sample_weights=weights)
                val_sums["loss"] += loss_dict["loss"].item()
                val_sums["hit"] += loss_dict["loss_hit"].item()
                val_sums["kick"] += loss_dict["loss_kick"].item()
                val_sums["depth"] += loss_dict["loss_depth"].item()
                time.sleep(0.002)

        n_tr = max(1, len(train_loader))
        n_va = max(1, len(val_loader))
        avg_train = sums["loss"] / n_tr
        avg_val = val_sums["loss"] / n_va
        epoch_time = time.time() - t0
        cur_temp = get_cpu_temp()

        is_best = avg_val < best_val_loss
        best_marker = " [BEST]" if is_best else ""

        print(
            f"Epoch [{epoch:02d}/{args.epochs:02d}] ({epoch_time:.1f}s, {cur_temp:.1f}°C) | "
            f"Train: {avg_train:.4f} (hit: {sums['hit']/n_tr:.4f}, kick: {sums['kick']/n_tr:.4f}, depth: {sums['depth']/n_tr:.4f}) | "
            f"Val: {avg_val:.4f} (hit: {val_sums['hit']/n_va:.4f}, kick: {val_sums['kick']/n_va:.4f}, depth: {val_sums['depth']/n_va:.4f}){best_marker}",
            flush=True,
        )

        checkpoint = {
            "epoch": epoch,
            "feature_version": 2,
            "in_channels": NUM_FEATURE_CHANNELS,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "val_loss": avg_val,
            "args": vars(args),
        }
        torch.save(checkpoint, os.path.join(args.save_dir, "latest_model.pt"))
        if is_best:
            best_val_loss = avg_val
            torch.save(checkpoint, os.path.join(args.save_dir, "best_model.pt"))

    print("=" * 80, flush=True)
    print(f"Training Complete! Best Validation Loss: {best_val_loss:.4f}", flush=True)
    print(f"Model saved to: {os.path.join(args.save_dir, 'best_model.pt')}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Thermally-Safe Train Audio-Funscript Phase-Invariant TCN.")
    parser.add_argument("--cache_dir", type=str, default="data/cache_v2")
    parser.add_argument("--save_dir", type=str, default="models")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max_temp", type=float, default=72.0)
    parser.add_argument("--hidden_dim", type=int, default=96)
    parser.add_argument("--layers_per_stack", type=int, default=6)
    parser.add_argument("--stacks", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--window_frames", type=int, default=750)
    parser.add_argument("--stride_frames", type=int, default=500)
    parser.add_argument("--val_split", type=float, default=0.15)
    parser.add_argument("--min_sync", type=float, default=0.45)

    parser.add_argument("--w_hit", type=float, default=1.0)
    parser.add_argument("--w_kick", type=float, default=1.2)
    parser.add_argument("--w_depth", type=float, default=3.0)
    parser.add_argument("--w_speed", type=float, default=2.0)
    parser.add_argument("--w_cons", type=float, default=0.5)

    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
