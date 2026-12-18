import os
import json
import glob
import hashlib
import argparse
import subprocess
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from scipy.interpolate import interp1d
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from audio_features import (
    SAMPLE_RATE,
    FRAME_RATE,
    extract_features_from_audio,
    build_features_from_mel_and_onset,
)

DEFAULT_MANIFEST = "data/synced_training_dataset.json"


def extract_audio(vid_path):
    cmd = [
        "ffmpeg", "-nostdin", "-i", vid_path,
        "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
        "-f", "f32le", "-"
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    raw_audio, _ = proc.communicate()
    if proc.returncode != 0 or len(raw_audio) == 0:
        return None
    return np.frombuffer(raw_audio, dtype=np.float32)


def compute_phase_invariant_targets(dense_pos, dense_vel, hits, kick_flux):
    """
    Derive phase-invariant targets (invariant to pos <-> 1 - pos):
      - depth:    local stroke travel [0, 1], 0 during flat holds/silence
      - speed:    |dense_vel| in [0, 1]
      - kick_hit: turnaround hits aligned within ±60 ms of a kick-band transient
    """
    n = len(dense_pos)
    speed = np.abs(dense_vel).astype(np.float32)

    diffs = np.diff(dense_pos, prepend=dense_pos[0])
    signs = np.sign(np.where(np.abs(diffs) > 1e-4, diffs, 0.0))
    nz_indices = np.where(signs != 0)[0]

    depth = np.zeros(n, dtype=np.float32)
    if len(nz_indices) > 1:
        dir_changes = np.where(signs[nz_indices[:-1]] != signs[nz_indices[1:]])[0]
        infl = nz_indices[dir_changes]
        # Include start and end extrema so first/last strokes get depth
        extrema = np.unique(np.concatenate([[0], infl, [n - 1]]))
        for k in range(len(extrema) - 1):
            a, b = int(extrema[k]), int(extrema[k + 1])
            if b <= a:
                continue
            stroke_amp = float(abs(dense_pos[b] - dense_pos[a]))
            seg_len = b - a
            if seg_len <= 125:  # <= 2.5s active stroke
                depth[a:b] = stroke_amp
            else:
                # Long hold/pause: assign amplitude only to active moving portion
                moving = np.abs(diffs[a:b]) > 1e-4
                depth[a:b] = np.where(moving, stroke_amp, 0.0)
        depth[-1] = depth[-2] if n > 1 else 0.0

    # Smooth depth slightly (140 ms) to avoid step discontinuities
    depth = uniform_filter1d(depth, size=7, mode="nearest").astype(np.float32)
    depth = np.clip(depth, 0.0, 1.0)

    # Gate turnaround hits by local kick-band transient activity (±3 frames = ±60 ms)
    local_kick = maximum_filter1d(kick_flux[:n], size=7, mode="constant")
    kick_gate = np.clip((local_kick - 0.15) / 0.50, 0.0, 1.0).astype(np.float32)
    kick_hit = (hits[:n] * kick_gate).astype(np.float32)

    return depth, speed, kick_hit


def estimate_sync_score(hits, onset_env, kick_flux):
    """Fallback audio-to-script sync estimate in [0, 1] when manifest PLV is absent."""
    n = min(len(hits), len(onset_env), len(kick_flux))
    if n < 50:
        return 0.5
    h = hits[:n]
    peak_idx = np.where(h > 0.85)[0]
    if len(peak_idx) < 5:
        return 0.3
    comb = np.maximum(onset_env[:n], kick_flux[:n])
    local_audio = maximum_filter1d(comb, size=5)
    aligned = float(np.mean(local_audio[peak_idx]))
    baseline = float(np.mean(local_audio)) + 1e-5
    ratio = aligned / max(baseline, 0.05)
    return float(np.clip((ratio - 0.8) / 2.2, 0.2, 0.95))


def funscript_to_dense(fs_path, total_frames):
    with open(fs_path, "r", encoding="utf-8", errors="ignore") as f:
        data = json.load(f)
    actions = data.get("actions", [])
    if not actions:
        return None, None, None

    times_ms = np.array([a["at"] for a in actions], dtype=np.float32)
    positions = np.array([a["pos"] for a in actions], dtype=np.float32) / 100.0

    target_times_ms = np.arange(total_frames) * (1000.0 / FRAME_RATE)
    interp = interp1d(
        times_ms, positions, kind="linear",
        fill_value=(positions[0], positions[-1]), bounds_error=False
    )
    dense_pos = np.clip(interp(target_times_ms), 0.0, 1.0).astype(np.float32)

    dense_vel = np.zeros_like(dense_pos)
    dense_vel[:-1] = np.diff(dense_pos) * 5.0
    dense_vel[-1] = dense_vel[-2] if len(dense_vel) > 1 else 0.0
    dense_vel = np.clip(dense_vel, -1.0, 1.0).astype(np.float32)

    diffs = np.diff(dense_pos)
    signs = np.sign(diffs)
    nz_indices = np.where(signs != 0)[0]
    hits = np.zeros(total_frames, dtype=np.float32)
    if len(nz_indices) > 1:
        dir_changes = np.where(signs[nz_indices[:-1]] != signs[nz_indices[1:]])[0]
        infl_indices = nz_indices[dir_changes] + 1
        for idx in infl_indices:
            if 0 <= idx < total_frames:
                for offset in [-2, -1, 0, 1, 2]:
                    pos_idx = idx + offset
                    if 0 <= pos_idx < total_frames:
                        val = np.exp(-0.5 * (offset / 1.0) ** 2)
                        hits[pos_idx] = max(hits[pos_idx], float(val))

    return dense_pos, dense_vel, hits


def process_track(track_info, output_dir, force=False):
    fs_path = track_info["fs_path"]
    vid_path = track_info["vid_path"]
    track_name = track_info["name"]

    clean_stem = Path(track_name).stem
    file_hash = hashlib.md5(fs_path.encode("utf-8")).hexdigest()[:8]
    out_file = os.path.join(output_dir, f"{file_hash}_{clean_stem}.npz")

    if not force:
        pattern = os.path.join(output_dir, f"*_{glob.escape(clean_stem)}.npz")
        existing = glob.glob(pattern)
        if existing:
            return {"status": "cached", "file": existing[0], "name": track_name}

    y = extract_audio(vid_path)
    if y is None or len(y) < SAMPLE_RATE * 5:
        return {"status": "error", "reason": "audio extraction failed", "name": track_name}

    audio_feat = extract_features_from_audio(y, sr=SAMPLE_RATE)
    total_frames = audio_feat.shape[1]

    dense_pos, dense_vel, hits = funscript_to_dense(fs_path, total_frames)
    if dense_pos is None:
        return {"status": "error", "reason": "funscript parse failed", "name": track_name}

    kick_flux = audio_feat[81]
    onset_norm = audio_feat[80]
    depth, speed, kick_hit = compute_phase_invariant_targets(dense_pos, dense_vel, hits, kick_flux)
    sync_score = float(track_info.get("sync_score_plv", estimate_sync_score(hits, onset_norm, kick_flux)))

    tmp_out = out_file + ".tmp.npz"
    np.savez_compressed(
        tmp_out,
        features=audio_feat,
        position=dense_pos,
        velocity=dense_vel,
        hit=hits,
        kick_hit=kick_hit,
        depth=depth,
        speed=speed,
        sync_score=np.float32(sync_score),
        bpm=track_info.get("bpm", 120.0),
        genre=track_info.get("genre", "Unknown"),
        name=track_name,
    )
    os.replace(tmp_out, out_file)

    return {"status": "ok", "file": out_file, "name": track_name, "frames": total_frames}


def upgrade_single_cache_file(src_path, dst_dir, sync_lookup, force=False):
    fname = os.path.basename(src_path)
    dst_path = os.path.join(dst_dir, fname)
    if not force and os.path.exists(dst_path):
        return {"status": "cached", "name": fname}

    try:
        with np.load(src_path) as d:
            old_feat = d["features"]
            dense_pos = d["position"].astype(np.float32)
            dense_vel = d["velocity"].astype(np.float32)
            hits = d["hit"].astype(np.float32)
            bpm = d["bpm"] if "bpm" in d else 120.0
            genre = d["genre"] if "genre" in d else "Unknown"
            name = str(d["name"]) if "name" in d else fname

        if old_feat.shape[0] == 87:
            audio_feat = old_feat.astype(np.float32)
        else:
            log_mel_norm = old_feat[:80]
            onset_env = old_feat[80]
            audio_feat = build_features_from_mel_and_onset(log_mel_norm, onset_env)

        n = min(audio_feat.shape[1], len(dense_pos))
        audio_feat = audio_feat[:, :n]
        dense_pos = dense_pos[:n]
        dense_vel = dense_vel[:n]
        hits = hits[:n]

        kick_flux = audio_feat[81]
        onset_norm = audio_feat[80]
        depth, speed, kick_hit = compute_phase_invariant_targets(dense_pos, dense_vel, hits, kick_flux)

        prefix_hash = fname.split("_", 1)[0]
        stem = Path(name).stem
        sync_score = sync_lookup.get((prefix_hash, stem), sync_lookup.get(stem))
        if sync_score is None:
            sync_score = estimate_sync_score(hits, onset_norm, kick_flux)

        tmp_out = dst_path + ".tmp.npz"
        np.savez_compressed(
            tmp_out,
            features=audio_feat,
            position=dense_pos,
            velocity=dense_vel,
            hit=hits,
            kick_hit=kick_hit,
            depth=depth,
            speed=speed,
            sync_score=np.float32(sync_score),
            bpm=bpm,
            genre=genre,
            name=name,
        )
        os.replace(tmp_out, dst_path)
        return {"status": "ok", "name": fname, "sync": sync_score}
    except Exception as e:
        return {"status": "error", "name": fname, "reason": str(e)}


def build_sync_lookup(manifest_path):
    lookup = {}
    if not manifest_path or not os.path.exists(manifest_path):
        return lookup
    with open(manifest_path, "r") as f:
        manifest = json.load(f)
    for item in manifest:
        if "sync_score_plv" not in item:
            continue
        score = float(item["sync_score_plv"])
        stem = Path(item["name"]).stem
        h = hashlib.md5(item["fs_path"].encode("utf-8")).hexdigest()[:8]
        lookup[(h, stem)] = score
        lookup.setdefault(stem, score)
    return lookup


def main():
    parser = argparse.ArgumentParser(description="Preprocess or upgrade funscript & audio tracks for training.")
    parser.add_argument("--manifest", type=str, default=DEFAULT_MANIFEST)
    parser.add_argument("--output_dir", type=str, default="data/cache_v2")
    parser.add_argument("--upgrade_from", type=str, default=None,
                        help="Upgrade existing v1 .npz cache directory into output_dir without re-decoding videos.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing cached files.")
    parser.add_argument("--max_tracks", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if args.upgrade_from:
        src_files = sorted(glob.glob(os.path.join(args.upgrade_from, "*.npz")))
        if args.max_tracks:
            src_files = src_files[:args.max_tracks]
        sync_lookup = build_sync_lookup(args.manifest)
        print(f"Upgrading {len(src_files)} cached tracks from {args.upgrade_from} -> {args.output_dir} using {args.workers} workers...")
        cached_count = new_count = errors = 0
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(upgrade_single_cache_file, fp, args.output_dir, sync_lookup, args.force): fp for fp in src_files}
            for f in as_completed(futures):
                res = f.result()
                if res["status"] == "cached":
                    cached_count += 1
                elif res["status"] == "ok":
                    new_count += 1
                else:
                    errors += 1
                    print(f"Failed upgrade: {res['name']} - {res.get('reason')}")
                done = cached_count + new_count + errors
                if done % 25 == 0 or done == len(src_files):
                    print(f"Progress: {done}/{len(src_files)} (cached: {cached_count}, upgraded: {new_count}, errors: {errors})")
        print(f"\nUpgrade Complete! Cached: {cached_count}, Upgraded: {new_count}, Errors: {errors}")
        return

    with open(args.manifest, "r") as f:
        manifest = json.load(f)
    if args.max_tracks:
        manifest = manifest[:args.max_tracks]

    print(f"Preprocessing {len(manifest)} tracks using {args.workers} workers...")
    cached_count = new_count = errors = 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_track, item, args.output_dir, args.force): item for item in manifest}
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


if __name__ == "__main__":
    main()
