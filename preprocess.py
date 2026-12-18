import os
import sys
import json
import glob
import hashlib
import argparse
import subprocess
import numpy as np
import librosa
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from scipy.interpolate import interp1d

SAMPLE_RATE = 22050
FRAME_RATE = 50.0 # 50 Hz funscript sampling rate
HOP_LENGTH = int(SAMPLE_RATE / FRAME_RATE) # 441 samples per frame
N_MELS = 80
N_FFT = 2048

def extract_audio(vid_path):
    cmd = [
        'ffmpeg', '-i', vid_path,
        '-vn', '-ac', '1', '-ar', str(SAMPLE_RATE),
        '-f', 'f32le', '-'
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    raw_audio, stderr = proc.communicate()
    if proc.returncode != 0 or len(raw_audio) == 0:
        return None
    return np.frombuffer(raw_audio, dtype=np.float32)

def funscript_to_dense(fs_path, total_frames):
    with open(fs_path, 'r', encoding='utf-8', errors='ignore') as f:
        data = json.load(f)
    actions = data.get('actions', [])
    if not actions:
        return None, None, None
        
    times_ms = np.array([a['at'] for a in actions], dtype=np.float32)
    positions = np.array([a['pos'] for a in actions], dtype=np.float32) / 100.0 # [0, 1]
    
    # Target time axis in ms
    target_times_ms = np.arange(total_frames) * (1000.0 / FRAME_RATE)
    
    interp = interp1d(times_ms, positions, kind='linear', fill_value=(positions[0], positions[-1]), bounds_error=False)
    dense_pos = np.clip(interp(target_times_ms), 0.0, 1.0).astype(np.float32)
    
    # Velocity (first difference)
    dense_vel = np.zeros_like(dense_pos)
    dense_vel[:-1] = np.diff(dense_pos) * 5.0
    dense_vel[-1] = dense_vel[-2] if len(dense_vel) > 1 else 0.0
    dense_vel = np.clip(dense_vel, -1.0, 1.0).astype(np.float32)
    
    # Inflection points
    diffs = np.diff(dense_pos)
    signs = np.sign(diffs)
    non_zero = signs != 0
    nz_indices = np.where(non_zero)[0]
    hits = np.zeros(total_frames, dtype=np.float32)
    if len(nz_indices) > 1:
        dir_changes = np.where(signs[nz_indices[:-1]] != signs[nz_indices[1:]])[0]
        infl_indices = nz_indices[dir_changes] + 1
        for idx in infl_indices:
            if 0 <= idx < total_frames:
                for offset in [-2, -1, 0, 1, 2]:
                    pos_idx = idx + offset
                    if 0 <= pos_idx < total_frames:
                        val = np.exp(-0.5 * (offset / 1.0)**2)
                        hits[pos_idx] = max(hits[pos_idx], float(val))
                        
    return dense_pos, dense_vel, hits

def process_track(track_info, output_dir):
    fs_path = track_info['fs_path']
    vid_path = track_info['vid_path']
    track_name = track_info['name']
    
    clean_stem = Path(track_name).stem
    # Check if already cached
    pattern = os.path.join(output_dir, f"*_{glob.escape(clean_stem)}.npz")
    existing = glob.glob(pattern)
    if existing:
        return {"status": "cached", "file": existing[0], "name": track_name}
        
    file_hash = hashlib.md5(fs_path.encode('utf-8')).hexdigest()[:8]
    out_file = os.path.join(output_dir, f"{file_hash}_{clean_stem}.npz")
    
    y = extract_audio(vid_path)
    if y is None or len(y) < SAMPLE_RATE * 5:
        return {"status": "error", "reason": "audio extraction failed", "name": track_name}
        
    # Audio features
    mel_spec = librosa.feature.melspectrogram(
        y=y, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH,
        n_mels=N_MELS, fmin=20, fmax=8000
    )
    log_mel = librosa.power_to_db(mel_spec, ref=np.max)
    log_mel = np.clip((log_mel + 40.0) / 40.0, -1.0, 1.0).astype(np.float32)
    
    onset_env = librosa.onset.onset_strength(y=y, sr=SAMPLE_RATE, hop_length=HOP_LENGTH)
    if np.max(onset_env) > 0:
        onset_env = (onset_env / np.max(onset_env)).astype(np.float32)
    onset_env = onset_env[np.newaxis, :]
    
    total_frames = min(log_mel.shape[1], onset_env.shape[1])
    log_mel = log_mel[:, :total_frames]
    onset_env = onset_env[:, :total_frames]
    
    audio_feat = np.concatenate([log_mel, onset_env], axis=0).astype(np.float32)
    
    dense_pos, dense_vel, hits = funscript_to_dense(fs_path, total_frames)
    if dense_pos is None:
        return {"status": "error", "reason": "funscript parse failed", "name": track_name}
        
    # Atomic save using temp file to avoid corrupt files on crashes
    tmp_out = out_file + ".tmp.npz"
    np.savez_compressed(
        tmp_out,
        features=audio_feat,
        position=dense_pos,
        velocity=dense_vel,
        hit=hits,
        bpm=track_info.get('bpm', 120.0),
        genre=track_info.get('genre', 'Unknown'),
        name=track_name
    )
    os.replace(tmp_out, out_file)
    
    return {"status": "ok", "file": out_file, "name": track_name, "frames": total_frames}

def main():
    parser = argparse.ArgumentParser(description="Preprocess funscript & audio tracks for training.")
    parser.add_argument("--manifest", type=str, default="data/synced_training_dataset.json")
    parser.add_argument("--output_dir", type=str, default="data/cache")
    parser.add_argument("--max_tracks", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    with open(args.manifest, 'r') as f:
        manifest = json.load(f)
        
    if args.max_tracks:
        manifest = manifest[:args.max_tracks]
        
    print(f"Preprocessing {len(manifest)} tracks using {args.workers} workers...")
    
    cached_count = 0
    new_count = 0
    errors = 0
    
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_track, item, args.output_dir): item for item in manifest}
        for f in as_completed(futures):
            res = f.result()
            if res["status"] == "cached":
                cached_count += 1
            elif res["status"] == "ok":
                new_count += 1
            else:
                errors += 1
                print(f"Failed track: {res['name']} - {res.get('reason')}")
                
            total_done = cached_count + new_count + errors
            if total_done % 10 == 0 or total_done == len(manifest):
                print(f"Progress: {total_done}/{len(manifest)} (cached: {cached_count}, newly processed: {new_count})")
                
    print(f"\nDone! Cached: {cached_count}, Newly Processed: {new_count}, Errors: {errors}")
    print(f"Total valid in cache: {cached_count + new_count}")

if __name__ == '__main__':
    main()
