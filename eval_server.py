#!/usr/bin/env python3
"""Local evaluation and benchmarking server for the beat-synchronous funscript DSP engine."""

import argparse
import base64
import hashlib
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

# Ensure single/capped BLAS threads before importing scientific libs (matches infer.py)
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import librosa
import numpy as np
from scipy.interpolate import interp1d

import audio_features
from auto_tune import DEFAULTS as AUTO_DEFAULTS
import infer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
CACHE_DIR = os.path.join(BASE_DIR, "eval_cache")

MEDIA_EXTENSIONS = {
    ".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac", ".opus",
    ".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v",
}
FUNSCRIPT_EXTENSIONS = {".funscript"}

os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

# Global thread-safe caches
_CACHE_LOCK = threading.Lock()
_AUDIO_CACHE = {}     # file_key -> {"y": np.ndarray, "sr": int, "duration": float, "wav_path": str}
_ANALYSIS_CACHE = {}  # (file_key, target_bpm, window_sec) -> analysis dict
_MODEL_CACHE = {}     # model_path -> (loaded_model_or_None, mode_label)
_SCHEDULE_CACHE = {}  # schedule_id -> {"schedule": ParamSchedule, "num_kicks": int, "engine_mode": str, "auto_tune": bool}


def get_cached_model(model_path=None, dsp_only: bool = False):
    """Load and cache the v2 TCN checkpoint if requested and compatible."""
    if dsp_only:
        return None, "Kick-Aware DSP"
    resolved = model_path or infer.DEFAULT_MODEL_PATH
    with _CACHE_LOCK:
        if resolved in _MODEL_CACHE:
            return _MODEL_CACHE[resolved]
    model = infer.load_tcn_model(resolved)
    mode_label = "Hybrid Neural TCN + Kick DSP" if model is not None else "Kick-Aware DSP"
    with _CACHE_LOCK:
        _MODEL_CACHE[resolved] = (model, mode_label)
    return model, mode_label


def safe_filename(name: str) -> str:
    """Sanitize an uploaded filename to prevent path traversal."""
    base = os.path.basename(name.strip())
    base = re.sub(r"[^\w.\- ()\[\]]+", "_", base)
    return base or f"upload_{int(time.time())}"


def resolve_workspace_file(file_ref: str, allowed_exts=None):
    """Resolve a relative workspace file reference safely inside allowed directories."""
    if not file_ref:
        raise ValueError("Missing file reference.")
    rel = file_ref.replace("\\", "/").lstrip("/")
    if ".." in rel.split("/"):
        raise ValueError("Invalid file path.")

    candidates = [
        os.path.abspath(os.path.join(BASE_DIR, rel)),
        os.path.abspath(os.path.join(UPLOADS_DIR, rel)),
        os.path.abspath(os.path.join(OUTPUT_DIR, rel)),
    ]
    allowed_roots = [os.path.abspath(UPLOADS_DIR), os.path.abspath(OUTPUT_DIR), os.path.abspath(BASE_DIR)]

    for path in candidates:
        if any(path == root or path.startswith(root + os.sep) for root in allowed_roots):
            if os.path.isfile(path):
                if allowed_exts and os.path.splitext(path)[1].lower() not in allowed_exts:
                    raise ValueError(f"Unsupported file extension for {os.path.basename(path)}")
                return path
    raise FileNotFoundError(f"File not found: {file_ref}")


def list_workspace_files():
    """Scan uploads/, output/, and workspace root for media and funscript files."""
    media_files = []
    funscript_files = []

    search_roots = [
        ("uploads", UPLOADS_DIR),
        ("output", OUTPUT_DIR),
        (".", BASE_DIR),
    ]
    seen_paths = set()

    for prefix, root_dir in search_roots:
        if not os.path.isdir(root_dir):
            continue
        entries = sorted(os.listdir(root_dir))
        for entry in entries:
            full = os.path.abspath(os.path.join(root_dir, entry))
            if not os.path.isfile(full) or full in seen_paths:
                continue
            ext = os.path.splitext(entry)[1].lower()
            rel_label = entry if prefix == "." else f"{prefix}/{entry}"
            size_bytes = os.path.getsize(full)
            item = {
                "id": rel_label,
                "name": entry,
                "folder": prefix,
                "size_bytes": size_bytes,
            }
            if ext in MEDIA_EXTENSIONS:
                seen_paths.add(full)
                media_files.append(item)
            elif ext in FUNSCRIPT_EXTENSIONS:
                seen_paths.add(full)
                funscript_files.append(item)

    return {"media": media_files, "funscripts": funscript_files}


def file_cache_key(path: str) -> str:
    """Create a deterministic cache key from path, size, and mtime."""
    st = os.stat(path)
    raw = f"{path}:{st.st_size}:{st.st_mtime_ns}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


def ensure_wav_cache(media_path: str, cache_key: str) -> str:
    """Extract and cache a seekable 16-bit PCM WAV file for browser HTML5 playback."""
    wav_path = os.path.join(CACHE_DIR, f"{cache_key}.wav")
    if os.path.isfile(wav_path) and os.path.getsize(wav_path) > 44:
        return wav_path

    tmp_path = f"{wav_path}.tmp.wav"
    cmd = [
        "ffmpeg", "-nostdin", "-y", "-i", media_path,
        "-vn", "-ac", "1", "-ar", str(infer.SAMPLE_RATE),
        "-c:a", "pcm_s16le", tmp_path,
    ]
    proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0 or not os.path.isfile(tmp_path):
        err = proc.stderr.decode("utf-8", errors="ignore")[:300]
        raise RuntimeError(f"FFmpeg WAV conversion failed: {err}")
    os.replace(tmp_path, wav_path)
    return wav_path


def load_audio_cached(file_ref: str):
    """Load mono float32 audio and seekable WAV path, caching by file version."""
    media_path = resolve_workspace_file(file_ref, MEDIA_EXTENSIONS)
    key = file_cache_key(media_path)

    with _CACHE_LOCK:
        if key in _AUDIO_CACHE:
            return _AUDIO_CACHE[key], key, media_path

    y = infer.extract_audio(media_path)
    if len(y) == 0:
        raise ValueError("Extracted audio stream is empty.")
    wav_path = ensure_wav_cache(media_path, key)
    entry = {
        "y": y,
        "sr": infer.SAMPLE_RATE,
        "duration": float(len(y) / infer.SAMPLE_RATE),
        "wav_path": wav_path,
    }
    with _CACHE_LOCK:
        _AUDIO_CACHE[key] = entry
    return entry, key, media_path


def _downsample_minmax(arr: np.ndarray, max_bins: int = 8000):
    """Downsample a 1D waveform into min/max envelope bins."""
    n = len(arr)
    if n == 0:
        return [], [], 0.02
    bins = min(max_bins, max(100, n // 64))
    hop = max(1, n // bins)
    usable = (n // hop) * hop
    reshaped = arr[:usable].reshape(-1, hop)
    mins = np.round(reshaped.min(axis=1), 4).tolist()
    maxs = np.round(reshaped.max(axis=1), 4).tolist()
    dt_sec = hop / float(infer.SAMPLE_RATE)
    return mins, maxs, dt_sec


def _downsample_1d(arr: np.ndarray, dt_in: float, max_points: int = 6000):
    """Downsample a 1D envelope array by max/mean pooling while tracking dt."""
    n = len(arr)
    if n <= max_points:
        return np.round(arr, 5).tolist(), dt_in
    stride = int(np.ceil(n / max_points))
    usable = (n // stride) * stride
    pooled = arr[:usable].reshape(-1, stride).mean(axis=1)
    return np.round(pooled, 5).tolist(), dt_in * stride


def _compute_band_flux(S_db: np.ndarray, freqs: np.ndarray, f_low: float, f_high: float, sr: int, hop_len: int):
    """Compute normalized half-wave rectified spectral flux and onset times for a frequency band."""
    mask = (freqs >= f_low) & (freqs < f_high)
    if not np.any(mask):
        n_frames = S_db.shape[1]
        return np.zeros(n_frames, dtype=np.float32), []

    sub = S_db[mask, :]
    diff = np.diff(sub, axis=1, prepend=sub[:, :1])
    flux = np.mean(np.maximum(0.0, diff), axis=0)
    p99 = float(np.percentile(flux, 99)) if len(flux) else 1.0
    if p99 > 1e-6:
        flux = np.clip(flux / p99, 0.0, 1.5)

    onset_frames = librosa.onset.onset_detect(
        onset_envelope=flux,
        sr=sr,
        hop_length=hop_len,
        backtrack=False,
        units="frames",
    )
    onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=hop_len)
    return flux.astype(np.float32), np.round(onset_times, 4).tolist()


def compute_audio_analysis(file_ref: str, target_bpm=None, window_sec: float = 60.0):
    """Compute and cache waveform, mel-spectrogram, beats, onsets, RMS, and 3-band spectral flux."""
    audio_entry, key, media_path = load_audio_cached(file_ref)
    bpm_key = round(float(target_bpm), 3) if target_bpm is not None else None
    win_key = round(float(window_sec), 2)
    cache_id = (key, bpm_key, win_key)

    with _CACHE_LOCK:
        if cache_id in _ANALYSIS_CACHE:
            return _ANALYSIS_CACHE[cache_id]

    y = audio_entry["y"]
    sr = audio_entry["sr"]
    duration = audio_entry["duration"]
    hop_len = audio_features.HOP_LENGTH  # 441 samples = exact 50 Hz (20ms/frame)

    # 1. Waveform min/max envelope
    wf_min, wf_max, wf_dt = _downsample_minmax(y, max_bins=8000)

    # 2. RMS envelope + rolling percentile calibration (exact match with infer.py)
    rms = librosa.feature.rms(y=y, hop_length=hop_len)[0].astype(np.float32)
    rms_active = rms[rms > 0.005]
    p5 = float(np.percentile(rms_active, 5)) if len(rms_active) else 0.02
    p95 = float(np.percentile(rms_active, 95)) if len(rms_active) else 0.60
    p5_arr, p95_arr = audio_features.rolling_active_bounds(
        rms, win_frames=2000, hop_frames=250, q_low=5.0, q_high=95.0, active_thresh=0.005
    )

    # 3. 100 Hz sub-bass kick tracking (matching infer.py)
    kick_tracks = audio_features.compute_raw_kick_tracks(y, sr=sr)
    if kick_tracks is not None:
        raw_kt, raw_ks = audio_features.pick_kicks_from_score(kick_tracks, min_interval_ms=115, sensitivity=1.0)
        kick_flux_50 = kick_tracks["kick_flux_50"]
    else:
        raw_kt = np.array([], dtype=np.float32)
        raw_ks = np.array([], dtype=np.float32)
        kick_flux_50 = np.zeros(len(rms), dtype=np.float32)
    kick_items = [
        {"time": round(float(t), 4), "strength": round(float(s), 3)}
        for t, s in zip(raw_kt, raw_ks)
    ]

    # 4. Beat tracking (matching infer.py 50 Hz onset grid) and confidence scoring
    beat_times, bpm = infer.track_beats_adaptive(
        y, sr, target_bpm=bpm_key, window_sec=win_key
    )
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_len)
    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env, sr=sr, hop_length=hop_len, units="frames"
    )
    onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=hop_len)

    env_p95 = float(np.percentile(onset_env, 95)) if len(onset_env) else 1.0
    env_p95 = max(env_p95, 1e-5)
    beat_items = []
    for bt in beat_times:
        f_idx = int(round(bt * audio_features.FRAME_RATE))
        lo = max(0, f_idx - 2)
        hi = min(len(onset_env), f_idx + 3)
        peak_env = float(np.max(onset_env[lo:hi])) if hi > lo else 0.0
        conf = float(np.clip(peak_env / env_p95, 0.1, 1.0))
        beat_items.append({"time": round(float(bt), 4), "confidence": round(conf, 3)})

    # 5. Mel-Spectrogram (64 mels, uint8 base64 for fast canvas rendering)
    mel_hop = hop_len
    n_frames_full = max(1, int(np.ceil(len(y) / mel_hop)))
    mel_stride = max(1, int(np.ceil(n_frames_full / 4000)))
    mel_S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=1024, hop_length=mel_hop * mel_stride, n_mels=64, fmin=20, fmax=8000
    )
    mel_db = librosa.power_to_db(mel_S, ref=np.max)
    # Map [-80 dB, 0 dB] -> [0, 255]
    mel_norm = np.clip((mel_db + 80.0) / 80.0, 0.0, 1.0)
    mel_u8 = (mel_norm * 255.0).astype(np.uint8)  # shape: (64, n_mel_frames)
    mel_b64 = base64.b64encode(mel_u8.tobytes(order="C")).decode("ascii")
    mel_dt = (mel_hop * mel_stride) / float(sr)

    # 6. Three-band spectral flux (Low 20-250 Hz, Mid 250-4000 Hz, High 4000-8000 Hz)
    stft_mag = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop_len))
    stft_db = librosa.amplitude_to_db(stft_mag, ref=np.max)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)

    flux_low, onsets_low = _compute_band_flux(stft_db, freqs, 20.0, 250.0, sr, hop_len)
    flux_mid, onsets_mid = _compute_band_flux(stft_db, freqs, 250.0, 4000.0, sr, hop_len)
    flux_high, onsets_high = _compute_band_flux(stft_db, freqs, 4000.0, 8000.0, sr, hop_len)

    dt_20ms = hop_len / float(sr)
    rms_ds, rms_ds_dt = _downsample_1d(rms, dt_20ms, max_points=6000)
    kick_flux_ds, _ = _downsample_1d(kick_flux_50, dt_20ms, max_points=6000)
    low_ds, band_dt = _downsample_1d(flux_low, dt_20ms, max_points=4000)
    mid_ds, _ = _downsample_1d(flux_mid, dt_20ms, max_points=4000)
    high_ds, _ = _downsample_1d(flux_high, dt_20ms, max_points=4000)

    result = {
        "file": file_ref,
        "filename": os.path.basename(media_path),
        "duration_sec": round(duration, 4),
        "sample_rate": sr,
        "bpm": round(float(bpm), 2),
        "waveform": {
            "dt_sec": round(wf_dt, 6),
            "min": wf_min,
            "max": wf_max,
        },
        "rms": {
            "dt_sec": round(rms_ds_dt, 6),
            "values": rms_ds,
            "p5": round(p5, 5),
            "p95": round(p95, 5),
        },
        "melspec": {
            "n_mels": int(mel_u8.shape[0]),
            "n_frames": int(mel_u8.shape[1]),
            "dt_sec": round(mel_dt, 6),
            "f_min": 20,
            "f_max": 8000,
            "data_u8_b64": mel_b64,
        },
        "beats": beat_items,
        "kicks": kick_items,
        "kick_flux": {"dt_sec": round(rms_ds_dt, 6), "values": kick_flux_ds},
        "onsets": np.round(onset_times, 4).tolist(),
        "bands": {
            "dt_sec": round(band_dt, 6),
            "low": {"range": "20-250 Hz", "flux": low_ds, "onsets": onsets_low},
            "mid": {"range": "250-4000 Hz", "flux": mid_ds, "onsets": onsets_mid},
            "high": {"range": "4000-8000 Hz", "flux": high_ds, "onsets": onsets_high},
        },
        # Internal full-resolution arrays for accurate backend evaluation
        "_internal": {
            "rms_full": rms,
            "dt_20ms": dt_20ms,
            "p5": p5,
            "p95": p95,
            "p5_arr": p5_arr,
            "p95_arr": p95_arr,
            "beat_times": np.array([b["time"] for b in beat_items], dtype=np.float64),
            "kick_times": np.array(raw_kt, dtype=np.float64),
            "onset_times": np.array(onset_times, dtype=np.float64),
            "flux_low": flux_low,
            "flux_mid": flux_mid,
            "flux_high": flux_high,
            "onsets_low": np.array(onsets_low, dtype=np.float64),
            "onsets_mid": np.array(onsets_mid, dtype=np.float64),
            "onsets_high": np.array(onsets_high, dtype=np.float64),
        },
    }

    with _CACHE_LOCK:
        _ANALYSIS_CACHE[cache_id] = result
    return result


def public_analysis_payload(analysis: dict) -> dict:
    """Return analysis payload stripped of private numpy arrays."""
    return {k: v for k, v in analysis.items() if k != "_internal"}


def _opt_float(raw: dict, key: str, lo: float, hi: float, auto_tune: bool):
    val = raw.get(key, None)
    if val in (None, "", "auto", "null"):
        return None if auto_tune else float(AUTO_DEFAULTS[key])
    return float(np.clip(float(val), lo, hi))


def _opt_int(raw: dict, key: str, lo: int, hi: int, auto_tune: bool):
    val = raw.get(key, None)
    if val in (None, "", "auto", "null"):
        return None if auto_tune else int(AUTO_DEFAULTS[key])
    return int(np.clip(int(round(float(val))), lo, hi))


def _opt_bool(raw: dict, key: str, auto_tune: bool):
    val = raw.get(key, None)
    if val in (None, "", "auto", "null"):
        return None if auto_tune else bool(AUTO_DEFAULTS[key])
    return bool(val)


def parse_generation_params(raw_params: dict) -> dict:
    """Validate and normalize generation parameters matching new infer.py + auto_tune.py."""
    raw = raw_params or {}
    style = str(raw.get("style", "music")).lower()
    if style not in ("music", "clench", "cock_hero"):
        style = "music"

    auto_tune = bool(raw.get("auto_tune", True))
    dsp_only = bool(raw.get("dsp_only", False))

    target_bpm_val = raw.get("target_bpm", None)
    if target_bpm_val in ("", None, 0, "0"):
        target_bpm = None
    else:
        target_bpm = float(np.clip(float(target_bpm_val), 30.0, 300.0))

    return {
        "style": style,
        "auto_tune": auto_tune,
        "dsp_only": dsp_only,
        "model_path": raw.get("model_path") or None,
        "tick_amplitude": float(np.clip(float(raw.get("tick_amplitude", 8.0)), 1.0, 90.0)),
        "tick_center": float(np.clip(float(raw.get("tick_center", 50.0)), 5.0, 95.0)),
        "pure_tick": bool(raw.get("pure_tick", False)),
        "accent_ratio": _opt_float(raw, "accent_ratio", 0.05, 0.99, auto_tune),
        "curve_power": _opt_float(raw, "curve_power", 0.2, 5.0, auto_tune),
        "min_stroke": _opt_float(raw, "min_stroke", 0.0, 0.9, auto_tune),
        "silence_thresh": _opt_float(raw, "silence_thresh", 0.0, 0.5, auto_tune),
        "max_speed": _opt_float(raw, "max_speed", 50.0, 2000.0, auto_tune),
        "min_interval_ms": _opt_int(raw, "min_interval_ms", 30, 1000, auto_tune),
        "allow_bounce": _opt_bool(raw, "allow_bounce", auto_tune),
        "kick_sensitivity": _opt_float(raw, "kick_sensitivity", 0.25, 2.5, auto_tune),
        "kick_boost": _opt_float(raw, "kick_boost", 0.5, 2.0, auto_tune),
        "latency_ms": float(np.clip(float(raw.get("latency_ms", 0.0) or 0.0), -200.0, 200.0)),
        "target_bpm": target_bpm,
        "window_sec": float(np.clip(float(raw.get("window_sec", 60.0)), 10.0, 300.0)),
    }


def extract_turnarounds(actions: list) -> list:
    """Identify stroke turnaround peaks and valleys where motion direction reverses."""
    if len(actions) < 3:
        return []

    # Collapse consecutive identical positions while keeping their midpoint/representative
    cleaned = [actions[0]]
    for a in actions[1:]:
        if a["pos"] != cleaned[-1]["pos"]:
            cleaned.append(a)

    turnarounds = []
    for i in range(1, len(cleaned) - 1):
        d_prev = cleaned[i]["pos"] - cleaned[i - 1]["pos"]
        d_next = cleaned[i + 1]["pos"] - cleaned[i]["pos"]
        if d_prev * d_next < 0:
            turnarounds.append({
                "time": cleaned[i]["at"] / 1000.0,
                "at": cleaned[i]["at"],
                "pos": cleaned[i]["pos"],
                "kind": "peak" if d_prev > 0 else "valley",
            })
    return turnarounds


def _compute_lag_stats(lags_ms: np.ndarray):
    """Compute summary statistics and histogram + Gaussian overlay for lag offsets in ms."""
    if len(lags_ms) == 0:
        return {
            "count": 0,
            "mean_ms": 0.0,
            "median_ms": 0.0,
            "std_ms": 0.0,
            "pct_within_25ms": 0.0,
            "pct_within_50ms": 0.0,
            "histogram": {"edges": [], "counts": [], "fit_x": [], "fit_y": []},
        }

    mean_v = float(np.mean(lags_ms))
    median_v = float(np.median(lags_ms))
    std_v = float(np.std(lags_ms))
    abs_lags = np.abs(lags_ms)
    within_25 = float(np.mean(abs_lags <= 25.0) * 100.0)
    within_50 = float(np.mean(abs_lags <= 50.0) * 100.0)

    edges = np.linspace(-150.0, 150.0, 31)  # 10ms bins
    clipped = np.clip(lags_ms, -149.9, 149.9)
    counts, _ = np.histogram(clipped, bins=edges)

    fit_x = np.linspace(-150.0, 150.0, 61)
    sigma = max(std_v, 1.0)
    bin_width = edges[1] - edges[0]
    fit_y = (
        len(lags_ms) * bin_width
        * (1.0 / (sigma * np.sqrt(2.0 * np.pi)))
        * np.exp(-0.5 * ((fit_x - mean_v) / sigma) ** 2)
    )

    return {
        "count": int(len(lags_ms)),
        "mean_ms": round(mean_v, 2),
        "median_ms": round(median_v, 2),
        "std_ms": round(std_v, 2),
        "pct_within_25ms": round(within_25, 1),
        "pct_within_50ms": round(within_50, 1),
        "histogram": {
            "edges": np.round(edges, 1).tolist(),
            "counts": counts.tolist(),
            "fit_x": np.round(fit_x, 1).tolist(),
            "fit_y": np.round(fit_y, 3).tolist(),
        },
    }


def _match_turnarounds_to_events(turn_times: np.ndarray, event_times: np.ndarray, max_window_sec: float = 0.25):
    """Match each turnaround to nearest reference event within max_window_sec."""
    if len(turn_times) == 0 or len(event_times) == 0:
        return [], np.array([], dtype=np.float64)

    idx = np.searchsorted(event_times, turn_times)
    matches = []
    lags_ms = []
    for i, t in enumerate(turn_times):
        cand_indices = []
        if idx[i] > 0:
            cand_indices.append(idx[i] - 1)
        if idx[i] < len(event_times):
            cand_indices.append(idx[i])
        best_j = min(cand_indices, key=lambda j: abs(t - event_times[j]))
        delta_sec = t - event_times[best_j]
        if abs(delta_sec) <= max_window_sec:
            lag = float(delta_sec * 1000.0)
            lags_ms.append(lag)
            matches.append({
                "time": round(float(t), 4),
                "event_time": round(float(event_times[best_j]), 4),
                "lag_ms": round(lag, 2),
            })
    return matches, np.array(lags_ms, dtype=np.float64)


def _match_events_to_turnarounds(event_times: np.ndarray, turn_times: np.ndarray, max_window_sec: float = 0.25, event_key: str = "beat_time"):
    """Match each reference audio event (beat or kick) to its nearest funscript turnaround."""
    if len(event_times) == 0 or len(turn_times) == 0:
        return [], np.array([], dtype=np.float64)

    idx = np.searchsorted(turn_times, event_times)
    vectors = []
    lags_ms = []
    for i, et in enumerate(event_times):
        cand = []
        if idx[i] > 0:
            cand.append(idx[i] - 1)
        if idx[i] < len(turn_times):
            cand.append(idx[i])
        best_j = min(cand, key=lambda j: abs(turn_times[j] - et))
        delta_sec = turn_times[best_j] - et
        if abs(delta_sec) <= max_window_sec:
            lag = float(delta_sec * 1000.0)
            lags_ms.append(lag)
            vectors.append({
                event_key: round(float(et), 4),
                "turn_time": round(float(turn_times[best_j]), 4),
                "lag_ms": round(lag, 2),
            })
    return vectors, np.array(lags_ms, dtype=np.float64)


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Pearson correlation coefficient safely."""
    if len(x) < 3 or np.std(x) < 1e-9 or np.std(y) < 1e-9:
        return 0.0
    r = float(np.corrcoef(x, y)[0, 1])
    return 0.0 if np.isnan(r) else round(r, 4)


def _greedy_1to1_alignment(gen_times: np.ndarray, ref_times: np.ndarray, tol_sec: float = 0.05):
    """Compute precision, recall, and F1-score for turnaround alignment within ±tol_sec."""
    if len(gen_times) == 0 or len(ref_times) == 0:
        return {"tp": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    pairs = []
    j_start = 0
    for i, gt in enumerate(gen_times):
        while j_start < len(ref_times) and ref_times[j_start] < gt - tol_sec:
            j_start += 1
        j = j_start
        while j < len(ref_times) and ref_times[j] <= gt + tol_sec:
            pairs.append((abs(gt - ref_times[j]), i, j))
            j += 1

    pairs.sort(key=lambda item: item[0])
    used_g = set()
    used_r = set()
    tp = 0
    for _, i, j in pairs:
        if i not in used_g and j not in used_r:
            used_g.add(i)
            used_r.add(j)
            tp += 1

    prec = tp / len(gen_times)
    rec = tp / len(ref_times)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "tp": int(tp),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def _actions_to_arrays(actions: list):
    """Sort actions and deduplicate identical timestamps for safe linear interpolation."""
    ordered = sorted(actions, key=lambda a: a["at"])
    deduped = []
    for a in ordered:
        t_ms = int(a["at"])
        pos = float(a["pos"])
        if deduped and deduped[-1][0] == t_ms:
            deduped[-1] = (t_ms, pos)
        else:
            deduped.append((t_ms, pos))
    times_sec = np.array([t / 1000.0 for t, _ in deduped], dtype=np.float64)
    positions = np.array([p for _, p in deduped], dtype=np.float64)
    return ordered, times_sec, positions


def evaluate_funscript(
    file_ref: str,
    funscript: dict,
    params: dict,
    reference_funscript=None,
    schedule_id: str = None,
):
    """Run full multi-dimensional evaluation metrics for a generated funscript."""
    norm_params = parse_generation_params(params)
    analysis = compute_audio_analysis(
        file_ref,
        target_bpm=norm_params["target_bpm"],
        window_sec=norm_params["window_sec"],
    )
    internal = analysis["_internal"]
    raw_actions = funscript.get("actions", [])
    if len(raw_actions) < 2:
        raise ValueError("Funscript must contain at least 2 actions.")

    actions, times_sec, positions = _actions_to_arrays(raw_actions)
    if len(times_sec) < 2:
        raise ValueError("Funscript must contain at least 2 distinct timestamps.")
    duration_sec = analysis["duration_sec"]

    sched_meta = None
    if schedule_id:
        with _CACHE_LOCK:
            sched_meta = _SCHEDULE_CACHE.get(schedule_id)
    schedule = sched_meta["schedule"] if sched_meta else None
    sched_ranges = schedule.summary_ranges() if schedule else {}

    def _eff_param(key: str):
        if norm_params.get(key) is not None:
            return norm_params[key]
        if key in sched_ranges and len(sched_ranges[key]) == 3:
            return sched_ranges[key][1]
        return AUTO_DEFAULTS[key]

    eff_accent = float(_eff_param("accent_ratio"))
    eff_min_stroke = float(_eff_param("min_stroke"))
    eff_curve_power = float(_eff_param("curve_power"))
    eff_silence = float(_eff_param("silence_thresh"))
    eff_max_speed = float(_eff_param("max_speed"))

    # Segment kinematics
    seg_dt = np.diff(times_sec)
    seg_dp = np.abs(np.diff(positions))
    valid_seg = seg_dt > 0.001
    speeds = np.where(valid_seg, seg_dp / np.maximum(seg_dt, 0.001), 0.0)
    active_seg = valid_seg & ((positions[:-1] != 0) | (positions[1:] != 0))
    active_speeds = speeds[active_seg]

    # 1. Sync Lag Analysis (Kick-matched, Beat-matched, Onset-matched, Nearest Pulse)
    turnarounds = extract_turnarounds(actions)
    turn_times = np.array([t["time"] for t in turnarounds], dtype=np.float64)
    beat_times = internal["beat_times"]
    kick_times = internal["kick_times"]
    onset_times = internal["onset_times"]

    kick_vectors, kick_lags = _match_events_to_turnarounds(kick_times, turn_times, max_window_sec=0.25, event_key="beat_time")
    beat_vectors, beat_lags = _match_events_to_turnarounds(beat_times, turn_times, max_window_sec=0.25, event_key="beat_time")
    onset_matches, onset_lags = _match_turnarounds_to_events(turn_times, onset_times, max_window_sec=0.25)
    pulse_sources = [arr for arr in (kick_times, beat_times, onset_times) if len(arr)]
    pulse_times = np.sort(np.concatenate(pulse_sources)) if pulse_sources else np.array([])
    pulse_matches, pulse_lags = _match_turnarounds_to_events(turn_times, pulse_times, max_window_sec=0.25)

    sync_lag = {
        "turnaround_count": len(turnarounds),
        "kick_matched": {
            **_compute_lag_stats(kick_lags),
            "vectors": kick_vectors[:2500],
            "scatter": [{"time": v["beat_time"], "lag_ms": v["lag_ms"]} for v in kick_vectors[:1500]],
        },
        "beat_matched": {
            **_compute_lag_stats(beat_lags),
            "vectors": beat_vectors[:2500],
            "scatter": [{"time": v["beat_time"], "lag_ms": v["lag_ms"]} for v in beat_vectors[:1500]],
        },
        "onset_matched": {
            **_compute_lag_stats(onset_lags),
            "scatter": [{"time": m["time"], "lag_ms": m["lag_ms"]} for m in onset_matches[:1500]],
        },
        "pulse_matched": {
            **_compute_lag_stats(pulse_lags),
            "scatter": [{"time": m["time"], "lag_ms": m["lag_ms"]} for m in pulse_matches[:1500]],
        },
    }

    # 2. Amplitude & Dynamic Response Evaluation (using rolling active bounds)
    rms_full = internal["rms_full"]
    dt_20ms = internal["dt_20ms"]
    p5 = internal["p5"]
    p95 = internal["p95"]
    p5_arr = internal["p5_arr"]
    p95_arr = internal["p95_arr"]
    rms_times = np.arange(len(rms_full)) * dt_20ms
    rms_interp = interp1d(rms_times, rms_full, bounds_error=False, fill_value=0.0)
    p5_interp = interp1d(rms_times, p5_arr, bounds_error=False, fill_value=p5)
    p95_interp = interp1d(rms_times, p95_arr, bounds_error=False, fill_value=p95)

    mid_times = (times_sec[:-1] + times_sec[1:]) * 0.5
    seg_rms = rms_interp(mid_times)
    seg_p5 = p5_interp(mid_times)
    seg_p95 = p95_interp(mid_times)
    seg_rel_energy = np.clip((seg_rms - seg_p5) / (seg_p95 - seg_p5 + 1e-4), 0.0, 1.0)

    active_indices = np.where(active_seg)[0]
    scatter_step = max(1, len(active_indices) // 1800)
    sampled_idx = active_indices[::scatter_step]
    dyn_scatter = [
        {
            "time": round(float(mid_times[idx]), 3),
            "rms": round(float(seg_rms[idx]), 5),
            "rel_energy": round(float(seg_rel_energy[idx]), 4),
            "travel": round(float(seg_dp[idx]), 2),
            "velocity": round(float(speeds[idx]), 1),
        }
        for idx in sampled_idx
    ]

    # Theoretical curve across rel_energy [0..1]
    e_grid = np.linspace(0.0, 1.0, 41)
    is_clench = norm_params["style"] in ("clench", "cock_hero")
    theoretical_curve = []
    for e_val in e_grid:
        rms_val = p5 + e_val * (p95 - p5)
        if is_clench:
            if not norm_params["pure_tick"] and e_val >= eff_accent:
                asc = (e_val - eff_accent) / (1.0 - eff_accent + 1e-4)
                depth = (norm_params["tick_amplitude"] / 100.0) + (0.90 - norm_params["tick_amplitude"] / 100.0) * asc
            else:
                depth = norm_params["tick_amplitude"] / 100.0
            exp_travel = depth * 100.0
        else:
            depth = eff_min_stroke + (1.0 - eff_min_stroke) * (e_val ** eff_curve_power)
            exp_travel = depth * 100.0
        theoretical_curve.append({
            "rel_energy": round(float(e_val), 3),
            "rms": round(float(rms_val), 5),
            "expected_travel": round(float(exp_travel), 2),
        })

    # Silence gating evaluation at 20ms grid (supports time-varying auto-tuned silence curve)
    pos_interp = interp1d(times_sec, positions, bounds_error=False, fill_value=0.0)
    eval_pos_20ms = pos_interp(rms_times)
    if schedule is not None and "silence_thresh" in schedule.curves and norm_params.get("silence_thresh") is None:
        sil_curve = schedule.curves["silence_thresh"][:len(rms_full)]
        silent_mask = rms_full < sil_curve
    else:
        silent_mask = rms_full < eff_silence
    silence_pct = float(np.mean(silent_mask) * 100.0) if len(silent_mask) else 0.0

    # Allow brief ramp-down margin of ~0.25s around active edges
    if np.any(silent_mask):
        # Erode silent mask by ~12 frames (240ms) to check true silent steady-state gating
        from scipy.ndimage import binary_erosion
        steady_silent = binary_erosion(silent_mask, structure=np.ones(15, dtype=bool))
        if np.any(steady_silent):
            gated_clean_pct = float(np.mean(eval_pos_20ms[steady_silent] <= 1.0) * 100.0)
        else:
            gated_clean_pct = float(np.mean(eval_pos_20ms[silent_mask] <= 1.0) * 100.0)
    else:
        gated_clean_pct = 100.0

    dynamics = {
        "p5": round(p5, 5),
        "p95": round(p95, 5),
        "silence_thresh": round(eff_silence, 4),
        "max_speed_eff": round(eff_max_speed, 1),
        "silence_time_pct": round(silence_pct, 1),
        "silence_gated_pct": round(gated_clean_pct, 1),
        "rms_travel_corr": _safe_pearson(seg_rms[active_seg], seg_dp[active_seg]),
        "rms_velocity_corr": _safe_pearson(seg_rms[active_seg], speeds[active_seg]),
        "scatter": dyn_scatter,
        "theoretical_curve": theoretical_curve,
    }

    # 3. Frequency Band Sensitivity Breakdown
    n_frames = len(rms_full)
    # Compute instantaneous stroke cadence (turnarounds per second in 1.0s sliding Gaussian/box window)
    cadence_frames = np.zeros(n_frames, dtype=np.float32)
    if len(turn_times):
        t_indices = np.clip((turn_times / dt_20ms).astype(int), 0, n_frames - 1)
        np.add.at(cadence_frames, t_indices, 1.0)
    kernel_len = max(5, int(round(1.0 / dt_20ms)))  # 1.0s window
    cadence_smoothed = np.convolve(cadence_frames, np.ones(kernel_len, dtype=np.float32), mode="same")

    flux_low = internal["flux_low"]
    flux_mid = internal["flux_mid"]
    flux_high = internal["flux_high"]
    min_len = min(len(cadence_smoothed), len(flux_low), len(flux_mid), len(flux_high))

    cadence_slice = cadence_smoothed[:min_len]
    low_slice = flux_low[:min_len]
    mid_slice = flux_mid[:min_len]
    high_slice = flux_high[:min_len]

    # Band onset hit rates & dominant band attribution at turnarounds
    def _band_hit_rate(band_onsets):
        if len(band_onsets) == 0 or len(turn_times) == 0:
            return 0.0
        _, matched_lags = _match_turnarounds_to_events(band_onsets, turn_times, max_window_sec=0.05)
        return round(float(len(matched_lags) / len(band_onsets) * 100.0), 1)

    dom_counts = {"low": 0, "mid": 0, "high": 0}
    high_only_triggers = 0
    onsets_low = internal["onsets_low"]
    onsets_mid = internal["onsets_mid"]
    onsets_high = internal["onsets_high"]

    for tt in turn_times:
        f_i = int(np.clip(round(tt / dt_20ms), 0, min_len - 1))
        lo = max(0, f_i - 2)
        hi = min(min_len, f_i + 3)
        vals = {
            "low": float(np.max(low_slice[lo:hi])),
            "mid": float(np.max(mid_slice[lo:hi])),
            "high": float(np.max(high_slice[lo:hi])),
        }
        dom_band = max(vals, key=vals.get)
        dom_counts[dom_band] += 1

        near_high = np.any(np.abs(onsets_high - tt) <= 0.05) if len(onsets_high) else False
        near_low = np.any(np.abs(onsets_low - tt) <= 0.06) if len(onsets_low) else False
        near_mid = np.any(np.abs(onsets_mid - tt) <= 0.06) if len(onsets_mid) else False
        near_beat = np.any(np.abs(beat_times - tt) <= 0.06) if len(beat_times) else False
        if near_high and not near_low and not near_mid and not near_beat:
            high_only_triggers += 1

    total_t = max(1, len(turn_times))
    cadence_ds, cad_dt = _downsample_1d(cadence_slice, dt_20ms, max_points=4000)

    frequency_bands = {
        "dt_sec": round(cad_dt, 6),
        "cadence": cadence_ds,
        "correlations": {
            "low": _safe_pearson(cadence_slice, low_slice),
            "mid": _safe_pearson(cadence_slice, mid_slice),
            "high": _safe_pearson(cadence_slice, high_slice),
        },
        "onset_hit_rates_pct": {
            "low": _band_hit_rate(onsets_low),
            "mid": _band_hit_rate(onsets_mid),
            "high": _band_hit_rate(onsets_high),
        },
        "dominant_share_pct": {
            k: round(v / total_t * 100.0, 1) for k, v in dom_counts.items()
        },
        "high_freq_overtrigger_pct": round(high_only_triggers / total_t * 100.0, 1),
    }

    # 4. Optional Reference Comparison
    reference_metrics = None
    if reference_funscript and isinstance(reference_funscript, dict):
        raw_ref = reference_funscript.get("actions", [])
        if len(raw_ref) >= 2:
            ref_actions, ref_t, ref_p = _actions_to_arrays(raw_ref)
            if len(ref_t) >= 2:
                ref_interp = interp1d(ref_t, ref_p, bounds_error=False, fill_value=(ref_p[0], ref_p[-1]))

                max_cmp_t = min(duration_sec, max(times_sec[-1], ref_t[-1]))
                cmp_grid = np.arange(0.0, max(0.1, max_cmp_t), 0.02)
                gen_curve = pos_interp(cmp_grid)
                ref_curve = ref_interp(cmp_grid)

                err = gen_curve - ref_curve
                mae = float(np.mean(np.abs(err)))
                rmse = float(np.sqrt(np.mean(err ** 2)))
                curve_corr = _safe_pearson(gen_curve, ref_curve)

                ref_turnarounds = extract_turnarounds(ref_actions)
                ref_turn_times = np.array([t["time"] for t in ref_turnarounds], dtype=np.float64)
                alignment = _greedy_1to1_alignment(turn_times, ref_turn_times, tol_sec=0.05)

                ref_dt = np.diff(ref_t)
                ref_dp = np.abs(np.diff(ref_p))
                ref_valid = ref_dt > 0.001
                ref_speeds = ref_dp[ref_valid] / ref_dt[ref_valid]

                speed_edges = np.linspace(0.0, max(500.0, eff_max_speed * 1.1), 21)
                gen_speed_hist, _ = np.histogram(np.clip(active_speeds, 0.0, speed_edges[-1] - 0.1), bins=speed_edges, density=True)
                ref_speed_hist, _ = np.histogram(np.clip(ref_speeds, 0.0, speed_edges[-1] - 0.1), bins=speed_edges, density=True)

                reference_metrics = {
                    "mae": round(mae, 2),
                    "rmse": round(rmse, 2),
                    "position_corr": curve_corr,
                    "ref_action_count": len(ref_actions),
                    "ref_turnaround_count": len(ref_turnarounds),
                    "alignment": alignment,
                    "gen_median_speed": round(float(np.median(active_speeds)), 1) if len(active_speeds) else 0.0,
                    "ref_median_speed": round(float(np.median(ref_speeds)), 1) if len(ref_speeds) else 0.0,
                    "speed_histogram": {
                        "edges": np.round(speed_edges, 1).tolist(),
                        "gen_density": np.round(gen_speed_hist, 6).tolist(),
                        "ref_density": np.round(ref_speed_hist, 6).tolist(),
                    },
                }

    # 5. Summary Stats
    summary = {
        "total_actions": len(actions),
        "turnaround_count": len(turnarounds),
        "duration_sec": round(duration_sec, 2),
        "bpm": analysis["bpm"],
        "num_kicks_detected": len(kick_times),
        "num_kicks_locked": sched_meta["num_kicks"] if sched_meta else len(kick_times),
        "engine_mode": sched_meta["engine_mode"] if sched_meta else "Evaluation Only",
        "auto_tune": norm_params["auto_tune"],
        "cadence_actions_per_sec": round(len(actions) / max(duration_sec, 0.1), 2),
        "cadence_strokes_per_sec": round(len(turnarounds) / 2.0 / max(duration_sec, 0.1), 2),
        "median_speed": round(float(np.median(active_speeds)), 1) if len(active_speeds) else 0.0,
        "p90_speed": round(float(np.percentile(active_speeds, 90)), 1) if len(active_speeds) else 0.0,
        "max_speed": round(float(np.max(active_speeds)), 1) if len(active_speeds) else 0.0,
        "median_kick_lag_ms": sync_lag["kick_matched"]["median_ms"],
        "kick_jitter_ms": sync_lag["kick_matched"]["std_ms"],
        "kick_in_sync_25ms_pct": sync_lag["kick_matched"]["pct_within_25ms"],
        "kick_in_sync_50ms_pct": sync_lag["kick_matched"]["pct_within_50ms"],
        "median_beat_lag_ms": sync_lag["beat_matched"]["median_ms"],
        "beat_jitter_ms": sync_lag["beat_matched"]["std_ms"],
        "beat_in_sync_50ms_pct": sync_lag["beat_matched"]["pct_within_50ms"],
        "median_onset_lag_ms": sync_lag["onset_matched"]["median_ms"],
        "onset_jitter_ms": sync_lag["onset_matched"]["std_ms"],
        "onset_in_sync_50ms_pct": sync_lag["onset_matched"]["pct_within_50ms"],
        "silence_time_pct": dynamics["silence_time_pct"],
        "silence_gated_pct": dynamics["silence_gated_pct"],
    }

    return {
        "summary": summary,
        "turnarounds": turnarounds,
        "sync_lag": sync_lag,
        "dynamics": dynamics,
        "frequency_bands": frequency_bands,
        "reference": reference_metrics,
    }


class EvalRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving the evaluation UI, REST APIs, and ranged audio."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        sys.stderr.write(f"[{self.log_date_time_string()}] {format % args}\n")

    def _send_json(self, status_code: int, payload: dict):
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, status_code: int, message: str):
        self._send_json(status_code, {"error": message})

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _serve_static(self, rel_path: str):
        clean = rel_path.lstrip("/") or "index.html"
        target = os.path.abspath(os.path.join(STATIC_DIR, clean))
        if not (target == STATIC_DIR or target.startswith(STATIC_DIR + os.sep)):
            self._send_error_json(HTTPStatus.FORBIDDEN, "Access denied")
            return
        if not os.path.isfile(target):
            self._send_error_json(HTTPStatus.NOT_FOUND, "Static asset not found")
            return

        ctype, _ = mimetypes.guess_type(target)
        ctype = ctype or "application/octet-stream"
        with open(target, "rb") as f:
            data = f.read()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"{ctype}; charset=utf-8" if ctype.startswith("text/") or ctype.endswith("javascript") else ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def _stream_audio_ranged(self, wav_path: str):
        file_size = os.path.getsize(wav_path)
        range_header = self.headers.get("Range")
        start = 0
        end = file_size - 1
        status = HTTPStatus.OK

        if range_header and range_header.startswith("bytes="):
            spec = range_header[len("bytes="):].split(",")[0].strip()
            parts = spec.split("-")
            if len(parts) == 2:
                if parts[0]:
                    start = int(parts[0])
                    end = int(parts[1]) if parts[1] else file_size - 1
                elif parts[1]:
                    suffix_len = int(parts[1])
                    start = max(0, file_size - suffix_len)
                    end = file_size - 1
                if start >= file_size or end < start:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                end = min(end, file_size - 1)
                status = HTTPStatus.PARTIAL_CONTENT

        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.end_headers()

        chunk_size = 64 * 1024
        try:
            with open(wav_path, "rb") as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = f.read(min(chunk_size, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        try:
            if path == "/" or path == "/index.html":
                self._serve_static("index.html")
            elif path.startswith("/static/"):
                self._serve_static(path[len("/static/"):])
            elif path == "/api/health":
                self._send_json(HTTPStatus.OK, {"status": "ok"})
            elif path == "/api/files":
                self._send_json(HTTPStatus.OK, list_workspace_files())
            elif path == "/api/funscript":
                file_ref = unquote(qs.get("file", [""])[0])
                fs_path = resolve_workspace_file(file_ref, FUNSCRIPT_EXTENSIONS)
                with open(fs_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self._send_json(HTTPStatus.OK, {"file": file_ref, "funscript": data})
            elif path == "/api/analysis":
                file_ref = unquote(qs.get("file", [""])[0])
                bpm_raw = qs.get("target_bpm", [None])[0]
                win_raw = qs.get("window_sec", ["60.0"])[0]
                target_bpm = float(bpm_raw) if bpm_raw not in (None, "", "null", "undefined") else None
                window_sec = float(win_raw) if win_raw else 60.0
                analysis = compute_audio_analysis(file_ref, target_bpm=target_bpm, window_sec=window_sec)
                self._send_json(HTTPStatus.OK, public_analysis_payload(analysis))
            elif path == "/media/audio":
                file_ref = unquote(qs.get("file", [""])[0])
                audio_entry, _, _ = load_audio_cached(file_ref)
                self._stream_audio_ranged(audio_entry["wav_path"])
            else:
                self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown route: {path}")
        except FileNotFoundError as exc:
            self._send_error_json(HTTPStatus.NOT_FOUND, str(exc))
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        try:
            if path == "/api/upload":
                filename = unquote(qs.get("filename", [self.headers.get("X-Filename", "")])[0])
                if not filename:
                    raise ValueError("Missing filename for upload.")
                clean_name = safe_filename(filename)
                ext = os.path.splitext(clean_name)[1].lower()
                if ext not in MEDIA_EXTENSIONS and ext not in FUNSCRIPT_EXTENSIONS:
                    raise ValueError(f"Unsupported file type: {ext}")

                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    raise ValueError("Empty upload body.")

                dest_path = os.path.join(UPLOADS_DIR, clean_name)
                tmp_path = f"{dest_path}.part"
                remaining = length
                with open(tmp_path, "wb") as f:
                    while remaining > 0:
                        chunk = self.rfile.read(min(1024 * 1024, remaining))
                        if not chunk:
                            break
                        f.write(chunk)
                        remaining -= len(chunk)
                shutil.move(tmp_path, dest_path)

                kind = "funscript" if ext in FUNSCRIPT_EXTENSIONS else "media"
                self._send_json(HTTPStatus.OK, {
                    "id": f"uploads/{clean_name}",
                    "name": clean_name,
                    "kind": kind,
                    "size_bytes": os.path.getsize(dest_path),
                })

            elif path == "/api/generate":
                body = self._read_json_body()
                file_ref = body.get("file", "")
                params = parse_generation_params(body.get("params", {}))
                audio_entry, file_key, _ = load_audio_cached(file_ref)
                model, engine_mode = get_cached_model(
                    model_path=params["model_path"],
                    dsp_only=params["dsp_only"],
                )

                t0 = time.perf_counter()
                funscript_data, bpm, num_kicks, schedule = infer.generate_funscript(
                    audio_entry["y"],
                    audio_entry["sr"],
                    model=model,
                    style=params["style"],
                    tick_amplitude=params["tick_amplitude"],
                    tick_center=params["tick_center"],
                    accent_ratio=params["accent_ratio"],
                    pure_tick=params["pure_tick"],
                    target_bpm=params["target_bpm"],
                    max_speed=params["max_speed"],
                    min_interval_ms=params["min_interval_ms"],
                    silence_thresh=params["silence_thresh"],
                    min_stroke=params["min_stroke"],
                    curve_power=params["curve_power"],
                    allow_bounce=params["allow_bounce"],
                    window_sec=params["window_sec"],
                    kick_sensitivity=params["kick_sensitivity"],
                    kick_boost=params["kick_boost"],
                    latency_ms=params["latency_ms"],
                    auto_tune=params["auto_tune"],
                )
                gen_ms = round((time.perf_counter() - t0) * 1000.0, 1)

                sched_id = hashlib.sha1(f"{file_key}:{time.time_ns()}".encode("utf-8")).hexdigest()[:12]
                with _CACHE_LOCK:
                    if len(_SCHEDULE_CACHE) > 24:
                        _SCHEDULE_CACHE.clear()
                    _SCHEDULE_CACHE[sched_id] = {
                        "schedule": schedule,
                        "num_kicks": int(num_kicks),
                        "engine_mode": engine_mode,
                        "auto_tune": params["auto_tune"],
                    }

                dt_20ms = audio_features.HOP_LENGTH / float(audio_entry["sr"])
                sil_ds, sil_dt = _downsample_1d(schedule.curves["silence_thresh"], dt_20ms, max_points=6000)
                spd_ds, _ = _downsample_1d(schedule.curves["max_speed"], dt_20ms, max_points=6000)
                ranges_json = {}
                for k, v in schedule.summary_ranges().items():
                    if len(v) == 1:
                        ranges_json[k] = [bool(v[0])]
                    else:
                        ranges_json[k] = [round(float(v[0]), 4), round(float(v[1]), 4), round(float(v[2]), 4)]

                self._send_json(HTTPStatus.OK, {
                    "file": file_ref,
                    "bpm": round(float(bpm), 2),
                    "num_kicks": int(num_kicks),
                    "engine_mode": engine_mode,
                    "auto_tune": params["auto_tune"],
                    "schedule_id": sched_id,
                    "schedule": {
                        "ranges": ranges_json,
                        "segments": len(schedule.segment_params),
                        "centers_sec": [round(float(c), 2) for c in schedule.centers_sec],
                        "dt_sec": round(sil_dt, 6),
                        "silence_curve": sil_ds,
                        "max_speed_curve": spd_ds,
                    },
                    "generation_time_ms": gen_ms,
                    "params": params,
                    "funscript": funscript_data,
                })

            elif path == "/api/evaluate":
                body = self._read_json_body()
                file_ref = body.get("file", "")
                funscript = body.get("funscript")
                if not funscript:
                    raise ValueError("Missing 'funscript' payload for evaluation.")

                ref_funscript = body.get("reference_funscript")
                ref_file = body.get("reference_file")
                if ref_funscript is None and ref_file:
                    ref_path = resolve_workspace_file(ref_file, FUNSCRIPT_EXTENSIONS)
                    with open(ref_path, "r", encoding="utf-8") as f:
                        ref_funscript = json.load(f)

                metrics = evaluate_funscript(
                    file_ref=file_ref,
                    funscript=funscript,
                    params=body.get("params", {}),
                    reference_funscript=ref_funscript,
                    schedule_id=body.get("schedule_id"),
                )
                self._send_json(HTTPStatus.OK, metrics)

            else:
                self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown route: {path}")
        except FileNotFoundError as exc:
            self._send_error_json(HTTPStatus.NOT_FOUND, str(exc))
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))


def main():
    parser = argparse.ArgumentParser(description="Beat-Synchronous Funscript DSP Evaluation Server")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host interface to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="HTTP port to listen on (default: 8080)")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), EvalRequestHandler)
    print(f"Funscript Eval Server running at http://{args.host}:{args.port}")
    print(f"Static UI dir: {STATIC_DIR}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        server.server_close()


if __name__ == "__main__":
    main()
