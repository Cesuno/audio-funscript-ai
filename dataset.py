import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

class AudioFunscriptDataset(Dataset):
    def __init__(self, npz_files, window_frames=750, stride_frames=250, is_train=True):
        self.window_frames = window_frames
        self.stride_frames = stride_frames
        self.is_train = is_train
        
        self.samples = []
        self.track_data = {}
        
        # Preload tracks into memory (entire dataset is ~800MB in RAM)
        for fp in npz_files:
            try:
                with np.load(fp) as d:
                    features = d['features'] # [81, T]
                    pos = d['position']      # [T]
                    vel = d['velocity']      # [T]
                    hit = d['hit']           # [T]
                    
                total_frames = pos.shape[0]
                if total_frames < window_frames:
                    continue
                    
                self.track_data[fp] = {
                    'features': features,
                    'position': pos,
                    'velocity': vel,
                    'hit': hit
                }
                
                for start in range(0, total_frames - window_frames + 1, stride_frames):
                    self.samples.append((fp, start))
            except Exception as e:
                print(f"Warning loading {fp}: {e}")
                
        print(f"Preloaded {len(self.track_data)} tracks in RAM | Indexed {len(self.samples)} windows ({window_frames/50.0:.1f}s each, train={is_train})", flush=True)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        fp, start = self.samples[idx]
        data = self.track_data[fp]
        
        features = np.copy(data['features'][:, start : start + self.window_frames])
        pos = np.copy(data['position'][start : start + self.window_frames])
        vel = np.copy(data['velocity'][start : start + self.window_frames])
        hit = np.copy(data['hit'][start : start + self.window_frames])
        
        # Data Augmentation (train only)
        if self.is_train:
            # 1. Motion Inversion (symmetric physical stroke)
            if np.random.rand() > 0.5:
                pos = 1.0 - pos
                vel = -vel
                
            # 2. SpecAugment / Frequency masking
            if np.random.rand() > 0.3:
                num_bands = np.random.randint(1, 8)
                f0 = np.random.randint(0, max(1, 80 - num_bands))
                features[f0 : f0 + num_bands, :] = 0.0
                
            # 3. Audio gain jitter
            gain = np.random.uniform(0.85, 1.15)
            features[:80, :] *= gain
            
            # 4. Small noise
            if np.random.rand() > 0.5:
                noise = np.random.normal(0, 0.02, features.shape).astype(np.float32)
                features = np.clip(features + noise, -1.0, 1.0)
                
        return {
            "features": torch.from_numpy(features).float(),
            "position": torch.from_numpy(pos).float(),
            "velocity": torch.from_numpy(vel).float(),
            "hit": torch.from_numpy(hit).float()
        }

def create_dataloaders(cache_dir, window_frames=750, stride_frames=250, batch_size=32, val_split=0.15, num_workers=0):
    all_files = sorted(glob.glob(os.path.join(cache_dir, "*.npz")))
    if not all_files:
        raise ValueError(f"No .npz files found in {cache_dir}")
        
    np.random.seed(42)
    indices = np.random.permutation(len(all_files))
    val_count = max(1, int(len(all_files) * val_split))
    
    val_files = [all_files[i] for i in indices[:val_count]]
    train_files = [all_files[i] for i in indices[val_count:]]
    
    # num_workers=0 is optimal when tensors are already preloaded in main memory
    train_ds = AudioFunscriptDataset(train_files, window_frames=window_frames, stride_frames=stride_frames, is_train=True)
    val_ds = AudioFunscriptDataset(val_files, window_frames=window_frames, stride_frames=stride_frames, is_train=False)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    return train_loader, val_loader
