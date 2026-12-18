import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class AudioFunscriptDataset(Dataset):
    def __init__(self, npz_files, window_frames=750, stride_frames=250,
                 is_train=True, min_sync_score=0.45):
        self.window_frames = window_frames
        self.stride_frames = stride_frames
        self.is_train = is_train

        self.samples = []
        self.track_data = {}
        skipped_sync = 0

        for fp in npz_files:
            try:
                with np.load(fp) as d:
                    sync_score = float(d["sync_score"]) if "sync_score" in d else 0.6
                    if sync_score < min_sync_score:
                        skipped_sync += 1
                        continue

                    features = d["features"].astype(np.float32)  # [87, T]
                    hit = d["hit"].astype(np.float32)            # [T]
                    kick_hit = d["kick_hit"].astype(np.float32)  # [T]
                    depth = d["depth"].astype(np.float32)        # [T]
                    speed = d["speed"].astype(np.float32)        # [T]

                total_frames = hit.shape[0]
                if total_frames < window_frames:
                    continue

                # Higher PLV sync score -> stronger gradient influence
                sync_weight = float(np.clip((sync_score - 0.30) / 0.55, 0.35, 1.4))

                self.track_data[fp] = {
                    "features": features,
                    "hit": hit,
                    "kick_hit": kick_hit,
                    "depth": depth,
                    "speed": speed,
                    "sync_weight": sync_weight,
                }

                for start in range(0, total_frames - window_frames + 1, stride_frames):
                    self.samples.append((fp, start))
            except Exception as e:
                print(f"Warning loading {fp}: {e}")

        print(
            f"Preloaded {len(self.track_data)} tracks (filtered {skipped_sync} low-sync < {min_sync_score:.2f}) | "
            f"Indexed {len(self.samples)} windows ({window_frames / 50.0:.1f}s each, train={is_train})",
            flush=True
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        fp, start = self.samples[idx]
        data = self.track_data[fp]
        total_len = data["hit"].shape[0]
        if self.is_train and total_len > self.window_frames:
            jitter = np.random.randint(-self.stride_frames // 2, self.stride_frames // 2 + 1)
            start = int(np.clip(start + jitter, 0, total_len - self.window_frames))
        end = start + self.window_frames

        features = np.copy(data["features"][:, start:end])
        hit = np.copy(data["hit"][start:end])
        kick_hit = np.copy(data["kick_hit"][start:end])
        depth = np.copy(data["depth"][start:end])
        speed = np.copy(data["speed"][start:end])

        if self.is_train:
            # 1. SpecAugment frequency masking on Mel channels only (preserve onset/kick channels)
            if np.random.rand() > 0.5:
                num_bands = np.random.randint(1, 7)
                f0 = np.random.randint(0, max(1, 80 - num_bands))
                features[f0 : f0 + num_bands, :] = -1.0

            # 2. Additive dB shift on Mel bands (linear in log-Mel space)
            if np.random.rand() > 0.3:
                db_shift = np.random.uniform(-0.15, 0.15)
                features[:80, :] = np.clip(features[:80, :] + db_shift, -1.0, 1.0)

            # 3. Subtle Gaussian sensor noise
            if np.random.rand() > 0.5:
                noise = np.random.normal(0.0, 0.015, features.shape).astype(np.float32)
                features[:80, :] = np.clip(features[:80, :] + noise[:80, :], -1.0, 1.0)
                features[80:, :] = np.clip(features[80:, :] + noise[80:, :], 0.0, 1.0)

        return {
            "features": torch.from_numpy(features).float(),
            "hit": torch.from_numpy(hit).float(),
            "kick_hit": torch.from_numpy(kick_hit).float(),
            "depth": torch.from_numpy(depth).float(),
            "speed": torch.from_numpy(speed).float(),
            "weight": torch.tensor(data["sync_weight"], dtype=torch.float32),
        }


def create_dataloaders(cache_dir, window_frames=750, stride_frames=250,
                       batch_size=32, val_split=0.15, min_sync_score=0.45,
                       num_workers=0):
    all_files = sorted(glob.glob(os.path.join(cache_dir, "*.npz")))
    if not all_files:
        raise ValueError(f"No .npz files found in {cache_dir}")

    rng = np.random.RandomState(42)
    indices = rng.permutation(len(all_files))
    val_count = max(1, int(len(all_files) * val_split))

    val_files = [all_files[i] for i in indices[:val_count]]
    train_files = [all_files[i] for i in indices[val_count:]]

    train_ds = AudioFunscriptDataset(
        train_files, window_frames=window_frames, stride_frames=stride_frames,
        is_train=True, min_sync_score=min_sync_score
    )
    val_ds = AudioFunscriptDataset(
        val_files, window_frames=window_frames, stride_frames=stride_frames,
        is_train=False, min_sync_score=min_sync_score
    )

    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError(
            f"Insufficient windows after min_sync_score={min_sync_score} filtering "
            f"(train={len(train_ds)}, val={len(val_ds)})."
        )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers
    )

    return train_loader, val_loader
