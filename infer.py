import os

# Cap CPU threads to prevent thermal spikes on host system
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import json
import argparse
import subprocess
import numpy as np
import librosa
import torch
from scipy.interpolate import interp1d
from scipy.signal import find_peaks

from audio_features import (
    SAMPLE_RATE,
    FRAME_RATE,
    HOP_LENGTH,
    NUM_FEATURE_CHANNELS,
    extract_features_from_audio,
    compute_raw_kick_tracks,
    pick_kicks_from_score,
    rolling_active_bounds,
)
from auto_tune import (
    DEFAULTS,
    auto_tune_segments,
    build_fixed_schedule,
)
from model import AudioFunscriptTCN

DEFAULT_MODEL_PATH = "models/best_model.pt"


def extract_audio(media_path):
    cmd = [
        "ffmpeg", "-nostdin", "-y", "-i", media_path,
        "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
        "-f", "f32le", "-"
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    raw_audio, stderr = proc.communicate()
    if proc.returncode != 0 or len(raw_audio) == 0:
        raise RuntimeError(f"FFmpeg failed to extract audio: {stderr.decode('utf-8', errors='ignore')[:200]}")
    return np.frombuffer(raw_audio, dtype=np.float32)


def load_tcn_model(model_path):
    """Load v2 phase-invariant AudioFunscriptTCN checkpoint if available and compatible."""
    if not model_path or not os.path.exists(model_path):
        return None
    try:
        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        if ckpt.get("feature_version", 1) < 2 or ckpt.get("in_channels") != NUM_FEATURE_CHANNELS:
            print(
                f"  [Notice] Checkpoint {model_path} is legacy v1 format; "
                "using kick-aware DSP fallback until v2 model is trained."
            )
            return None
        m_args = ckpt.get("args", {})
        model = AudioFunscriptTCN(
            in_channels=NUM_FEATURE_CHANNELS,
            hidden_channels=m_args.get("hidden_dim", 128),
            num_layers_per_stack=m_args.get("layers_per_stack", 7),
            num_stacks=m_args.get("stacks", 2),
            dropout=0.0,
        )
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        return model
    except Exception as e:
        print(f"  [Warning] Could not load TCN checkpoint ({e}); falling back to DSP mode.")
        return None


def run_tcn_inference(model, y, sr=SAMPLE_RATE, chunk_frames=3000, overlap_frames=500):
    """
    Run chunked overlap-averaged inference on [87, T] features at 50 Hz.
    Supports arbitrarily long audio (e.g., 60-minute compilations) with bounded RAM.
    """
    torch.set_num_threads(2)
    feats = extract_features_from_audio(y, sr=sr)  # [87, T]
    total_frames = feats.shape[1]

    hit_acc = np.zeros(total_frames, dtype=np.float32)
    kick_acc = np.zeros(total_frames, dtype=np.float32)
    depth_acc = np.zeros(total_frames, dtype=np.float32)
    speed_acc = np.zeros(total_frames, dtype=np.float32)
    weight_acc = np.zeros(total_frames, dtype=np.float32)

    step = max(1, chunk_frames - overlap_frames)
    with torch.no_grad():
        for start in range(0, total_frames, step):
            end = min(total_frames, start + chunk_frames)
            chunk = torch.from_numpy(feats[:, start:end]).unsqueeze(0)  # [1, 87, L]
            out = model(chunk)

            hit_p = torch.sigmoid(out["hit_logits"]).squeeze(0).numpy()
            kick_p = torch.sigmoid(out["kick_logits"]).squeeze(0).numpy()
            depth_p = out["depth"].squeeze(0).numpy()
            speed_p = out["speed"].squeeze(0).numpy()

            length = end - start
            w = np.ones(length, dtype=np.float32)
            # Taper overlapping edges linearly so internal predictions dominate
            if start > 0:
                ramp_in = min(overlap_frames, length)
                w[:ramp_in] *= np.linspace(0.05, 1.0, ramp_in, dtype=np.float32)
            if end < total_frames:
                ramp_out = min(overlap_frames, length)
                w[-ramp_out:] *= np.linspace(1.0, 0.05, ramp_out, dtype=np.float32)

            hit_acc[start:end] += hit_p * w
            kick_acc[start:end] += kick_p * w
            depth_acc[start:end] += depth_p * w
            speed_acc[start:end] += speed_p * w
            weight_acc[start:end] += w

            if end == total_frames:
                break

    weight_acc = np.maximum(weight_acc, 1e-6)
    return {
        "hit": hit_acc / weight_acc,
        "kick": kick_acc / weight_acc,
        "depth": depth_acc / weight_acc,
        "speed": speed_acc / weight_acc,
    }


def track_beats_adaptive(y, sr, target_bpm=None, window_sec=60.0, hop_sec=40.0):
    """
    Track musical beats on an exact 50 Hz onset grid (hop_length = HOP_LENGTH).
    For long compilations (> 3 min), tracks local tempo in sliding windows.
    """
    duration_sec = len(y) / sr
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP_LENGTH)

    if duration_sec <= 180.0:
        kwargs = {"onset_envelope": onset_env, "sr": sr, "hop_length": HOP_LENGTH, "trim": False}
        if target_bpm is not None:
            kwargs["start_bpm"] = target_bpm
        tempo, beats = librosa.beat.beat_track(**kwargs)
        bpm = float(np.atleast_1d(tempo)[0])
        beat_times = librosa.frames_to_time(beats, sr=sr, hop_length=HOP_LENGTH)
        return beat_times, bpm

    w_frames = int(window_sec * FRAME_RATE)
    h_frames = int(hop_sec * FRAME_RATE)
    all_beats = []
    bpms = []
    prev_end_t = 0.0

    for f_start in range(0, len(onset_env), h_frames):
        f_end = min(f_start + w_frames, len(onset_env))
        chunk_env = onset_env[f_start:f_end]
        if len(chunk_env) < int(FRAME_RATE * 2):
            break

        kwargs = {"onset_envelope": chunk_env, "sr": sr, "hop_length": HOP_LENGTH, "trim": False}
        if target_bpm is not None:
            kwargs["start_bpm"] = target_bpm

        tempo, beats = librosa.beat.beat_track(**kwargs)
        chunk_bpm = float(np.atleast_1d(tempo)[0])
        bpms.append(chunk_bpm)

        chunk_t_offset = librosa.frames_to_time(f_start, sr=sr, hop_length=HOP_LENGTH)
        chunk_beats = librosa.frames_to_time(beats, sr=sr, hop_length=HOP_LENGTH) + chunk_t_offset

        valid = chunk_beats[chunk_beats > prev_end_t + 0.10]
        if len(valid):
            all_beats.extend(valid.tolist())
            prev_end_t = valid[-1]

    beat_times = np.array(all_beats, dtype=np.float32)
    median_bpm = float(np.median(bpms)) if len(bpms) else 120.0
    return beat_times, median_bpm


def _curve_at(val_or_arr, t_sec, n_len, default_val):
    arr = np.asarray(val_or_arr, dtype=np.float32)
    if arr.ndim == 0:
        return float(arr)
    if len(arr) == 0:
        return float(default_val)
    idx = int(np.clip(round(t_sec * FRAME_RATE), 0, min(n_len, len(arr)) - 1))
    return float(arr[idx])


def extract_kick_peaks(kick_curve_50hz, raw_kick_times, raw_kick_strengths,
                       min_interval_ms=130, sensitivity=1.0):
    """
    Fuse neural kick predictions (if available) with 100 Hz raw-audio kick peaks,
    refining timestamps to millisecond accuracy. Accepts scalar or 50 Hz curves.
    """
    n = len(kick_curve_50hz)
    sens_arr = np.asarray(sensitivity, dtype=np.float32)
    if sens_arr.ndim == 0:
        sens_50 = np.full(n, max(float(sens_arr), 0.25), dtype=np.float32)
    else:
        sens_50 = np.maximum(np.interp(np.arange(n), np.linspace(0, n - 1, len(sens_arr)), sens_arr), 0.25).astype(np.float32)

    min_arr = np.asarray(min_interval_ms, dtype=np.float32)
    base_min_ms = float(np.min(min_arr)) if min_arr.ndim > 0 else float(min_arr)

    min_dist_50 = max(2, int((base_min_ms / 1000.0) * FRAME_RATE))
    min_height = float(np.min(np.maximum(0.18, 0.30 / sens_50)))
    min_prom = float(np.min(np.maximum(0.06, 0.12 / sens_50)))

    peaks, props = find_peaks(
        kick_curve_50hz,
        height=min_height,
        distance=min_dist_50,
        prominence=min_prom,
    )
    proms = props.get("prominences", np.ones(len(peaks), dtype=np.float32))

    fused = []
    dt_50 = 1.0 / FRAME_RATE
    for p, prom in zip(peaks, proms):
        s_loc = float(sens_50[p])
        if kick_curve_50hz[p] < max(0.18, 0.30 / s_loc) or prom < max(0.06, 0.12 / s_loc):
            continue
        offset = 0.0
        if 0 < p < n - 1:
            y0, y1, y2 = float(kick_curve_50hz[p - 1]), float(kick_curve_50hz[p]), float(kick_curve_50hz[p + 1])
            denom = y0 - 2.0 * y1 + y2
            if denom < -1e-6:
                offset = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
        t_peak = (p + offset) * dt_50
        strength = float(np.clip(kick_curve_50hz[p], 0.0, 1.0))

        # Snap to higher-precision 100 Hz raw kick timestamp if one is within ±35 ms
        if len(raw_kick_times):
            idx = int(np.argmin(np.abs(raw_kick_times - t_peak)))
            if abs(float(raw_kick_times[idx]) - t_peak) <= 0.035:
                t_peak = float(raw_kick_times[idx])
                strength = max(strength, float(raw_kick_strengths[idx]))

        fused.append((t_peak, strength))

    # Also keep strong raw-audio kicks that fell slightly below the fused threshold
    for tk, sk in zip(raw_kick_times, raw_kick_strengths):
        s_loc = _curve_at(sens_50, float(tk), n, 1.0)
        min_dt_loc = _curve_at(min_arr, float(tk), n, 130.0) / 1000.0
        if sk < 0.32 / s_loc:
            continue
        if not fused or min(abs(tk - tf) for tf, _ in fused) >= min_dt_loc * 0.85:
            fused.append((float(tk), float(sk)))

    fused.sort(key=lambda x: x[0])

    # Enforce local min_interval_ms and suppress weak sub-bass decay ripples after strong kicks
    cleaned = []
    for t_k, s_k in fused:
        if not cleaned:
            cleaned.append((t_k, s_k))
            continue
        min_dt_loc = _curve_at(min_arr, t_k, n, 130.0) / 1000.0
        dt_prev = t_k - cleaned[-1][0]
        if dt_prev < min_dt_loc:
            if s_k > cleaned[-1][1]:
                cleaned[-1] = (t_k, s_k)
        elif dt_prev < min_dt_loc * 1.65 and s_k < 0.72 * cleaned[-1][1] and s_k < 0.75:
            continue
        else:
            cleaned.append((t_k, s_k))

    return cleaned


def _merge_kick_and_grid_events(
    kick_peaks, grid_events, rms, rel_energy_50, nn_depth_curve, schedule,
    is_clench_mode, pure_tick, tick_amplitude
):
    """Merge kick-first priority events with beat-grid fills cleanly for both music & clench modes."""
    n_rms = len(rms)
    kick_events = []

    for tk, sk in kick_peaks:
        fi = min(n_rms - 1, max(0, int(round(tk * FRAME_RATE))))
        win_lo, win_hi = max(0, fi - 2), min(n_rms, fi + 5)
        sil = schedule.at("silence_thresh", tk)
        if float(np.mean(rms[win_lo:win_hi])) < sil * 0.75:
            continue

        loc_e = float(np.max(rel_energy_50[win_lo:win_hi]))
        if is_clench_mode:
            acc_ratio = schedule.at("accent_ratio", tk)
            if not pure_tick and loc_e >= acc_ratio:
                accent_scale = float((loc_e - acc_ratio) / (1.0 - acc_ratio + 1e-4))
                k_depth = (tick_amplitude / 100.0) + (0.90 - (tick_amplitude / 100.0)) * accent_scale
                k_mode = "accent"
            else:
                k_depth = tick_amplitude / 100.0
                k_mode = "tick"
        else:
            loc_nn = float(np.max(nn_depth_curve[win_lo:win_hi])) if nn_depth_curve is not None else loc_e
            base_kick = 0.50 + 0.50 * sk
            scale = 0.65 + 0.35 * max(loc_e, loc_nn, sk)
            k_boost = schedule.at("kick_boost", tk)
            m_stroke = schedule.at("min_stroke", tk)
            k_depth = float(np.clip(base_kick * scale * k_boost, max(m_stroke, 0.30), 1.0))
            k_mode = "kick"
        kick_events.append((tk, k_depth, k_mode))

    kick_t_arr = np.array([k[0] for k in kick_events], dtype=np.float64)
    merged = list(kick_events)

    for t, depth, mode in grid_events:
        if mode == "off":
            merged.append((t, depth, mode))
            continue
        if len(kick_t_arr):
            guard_dt = (schedule.at("min_interval_ms", t) / 1000.0) * 1.08
            idx = int(np.searchsorted(kick_t_arr, t))
            nearest_dist = float("inf")
            if idx > 0:
                nearest_dist = min(nearest_dist, abs(t - kick_t_arr[idx - 1]))
            if idx < len(kick_t_arr):
                nearest_dist = min(nearest_dist, abs(kick_t_arr[idx] - t))
            if nearest_dist < guard_dt:
                continue
            if not is_clench_mode and nearest_dist < 0.65:
                depth = max(schedule.at("min_stroke", t), depth * 0.72)
        merged.append((t, depth, mode))

    merged.sort(key=lambda x: x[0])
    return merged


def generate_funscript(
    y, sr,
    model=None,
    style="music",
    tick_amplitude=8.0,
    tick_center=50.0,
    accent_ratio=None,
    pure_tick=False,
    target_bpm=None,
    max_speed=None,
    min_interval_ms=None,
    silence_thresh=None,
    min_stroke=None,
    curve_power=None,
    allow_bounce=None,
    window_sec=60.0,
    kick_sensitivity=None,
    kick_boost=None,
    latency_ms=0.0,
    auto_tune=True,
):
    duration_sec = len(y) / sr
    duration_ms = int(duration_sec * 1000)
    is_clench_mode = style.lower() in ("clench", "cock_hero")

    overrides = {
        "accent_ratio": accent_ratio,
        "max_speed": max_speed,
        "min_interval_ms": min_interval_ms,
        "silence_thresh": silence_thresh,
        "min_stroke": min_stroke,
        "curve_power": curve_power,
        "allow_bounce": allow_bounce,
        "kick_sensitivity": kick_sensitivity,
        "kick_boost": kick_boost,
    }

    # 1. Adaptive beat tracking (exact 50 Hz onset grid)
    beat_times, bpm = track_beats_adaptive(
        y, sr, target_bpm=target_bpm, window_sec=window_sec
    )
    if len(beat_times) < 2:
        raise ValueError("Could not detect sufficient musical beats in this audio file.")

    # 2. Extrapolate beats to cover 100% of timeline
    beat_dt = 60.0 / bpm
    front_beats = []
    cur = float(beat_times[0]) - beat_dt
    while cur > 0.08:
        front_beats.append(cur)
        cur -= beat_dt

    back_beats = []
    cur = float(beat_times[-1]) + beat_dt
    while cur < duration_sec - 0.08:
        back_beats.append(cur)
        cur += beat_dt

    all_beats = np.sort(np.concatenate((front_beats, beat_times, back_beats)))

    # 3. Rolling percentile RMS energy calibration & 100 Hz kick tracks
    rms = librosa.feature.rms(y=y, hop_length=HOP_LENGTH)[0].astype(np.float32)
    n_rms = len(rms)
    p5_arr, p95_arr = rolling_active_bounds(
        rms, win_frames=2000, hop_frames=250, q_low=5.0, q_high=95.0, active_thresh=0.005
    )
    rel_energy_50 = np.clip((rms - p5_arr) / (p95_arr - p5_arr + 1e-4), 0.0, 1.0).astype(np.float32)

    kick_tracks = compute_raw_kick_tracks(y, sr=sr)
    kick_flux_50 = kick_tracks["kick_flux_50"] if kick_tracks is not None else np.zeros(n_rms, dtype=np.float32)

    # 4. Optional neural TCN inference
    nn_out = None
    if model is not None:
        nn_out = run_tcn_inference(model, y, sr=sr)

    # 5. Segment-by-segment auto-tuning (or fixed schedule if --no_auto)
    if auto_tune:
        schedule = auto_tune_segments(
            duration_sec, all_beats, bpm, rms, rel_energy_50,
            kick_tracks, nn_out=nn_out, style=style, overrides=overrides,
        )
    else:
        schedule = build_fixed_schedule(n_rms, duration_sec, overrides=overrides)

    # 6. Pick 100 Hz raw kicks + fuse with neural kick curve using tuned schedule
    sens_curve = schedule.curves["kick_sensitivity"]
    min_int_curve = np.maximum(75.0, schedule.curves["min_interval_ms"] - 15.0)
    raw_kick_times, raw_kick_strengths = pick_kicks_from_score(
        kick_tracks, min_interval_ms=min_int_curve, sensitivity=sens_curve
    )

    mode_str = "Hybrid Neural TCN + Kick DSP" if nn_out is not None else "Kick-Aware DSP"
    tune_str = f"Auto-Tuned ({len(schedule.segment_params)} segments)" if auto_tune else "Fixed Parameters"
    print(f"  Engine:         {mode_str} | {tune_str}")
    print(f"  Detected Tempo: {bpm:.1f} BPM | Beats: {len(beat_times)} | Raw Kicks: {len(raw_kick_times)}")
    if is_clench_mode:
        print(f"  Cock Hero Mode: Vibration Ticks ({tick_center - tick_amplitude / 2:.0f} <-> {tick_center + tick_amplitude / 2:.0f})")

    def frame_slice(t0, t1):
        i0 = max(0, min(n_rms - 1, int(round(t0 * FRAME_RATE))))
        i1 = max(i0 + 1, min(n_rms, int(round(t1 * FRAME_RATE))))
        return i0, i1

    n50 = min(n_rms, len(kick_flux_50), len(nn_out["kick"]) if nn_out is not None else n_rms)
    if nn_out is not None:
        kick_curve = np.maximum(
            0.55 * nn_out["kick"][:n50] + 0.45 * kick_flux_50[:n50],
            0.85 * kick_flux_50[:n50],
        )
        nn_hit_curve = nn_out["hit"][:n50]
        nn_depth_curve = nn_out["depth"][:n50]
    else:
        kick_curve = kick_flux_50[:n50]
        nn_hit_curve = None
        nn_depth_curve = None

    kick_peaks = extract_kick_peaks(
        kick_curve, raw_kick_times, raw_kick_strengths,
        min_interval_ms=schedule.curves["min_interval_ms"][:n50],
        sensitivity=schedule.curves["kick_sensitivity"][:n50],
    )

    # 7. Beat-Grid Event Generation with Segment-Adaptive Parameters
    grid_events = []
    for i in range(len(all_beats) - 1):
        b0 = float(all_beats[i])
        b1 = float(all_beats[i + 1])
        dt = b1 - b0
        i0, i1 = frame_slice(b0, b1)
        mean_rms = float(np.mean(rms[i0:i1]))

        sil = schedule.at("silence_thresh", b0)
        loc_max_speed = schedule.at("max_speed", b0)
        loc_min_dt = schedule.at("min_interval_ms", b0) / 1000.0
        loc_bounce = schedule.at("allow_bounce", b0)
        loc_min_stroke = schedule.at("min_stroke", b0)
        loc_curve_power = schedule.at("curve_power", b0)
        loc_accent_ratio = schedule.at("accent_ratio", b0)

        a0, a1 = frame_slice(b0 - 0.02, min(b1, b0 + 0.08))
        attack_energy = float(np.max(rel_energy_50[a0:a1]))
        mean_energy = float(np.mean(rel_energy_50[i0:i1]))
        local_energy = 0.65 * attack_energy + 0.35 * mean_energy

        if mean_rms < sil and attack_energy < 0.15:
            grid_events.append((b0, 0.0, "off"))
            continue

        if is_clench_mode:
            if not pure_tick and local_energy >= loc_accent_ratio:
                accent_scale = float((local_energy - loc_accent_ratio) / (1.0 - loc_accent_ratio + 1e-4))
                depth = (tick_amplitude / 100.0) + (0.90 - (tick_amplitude / 100.0)) * accent_scale
                event_type = "accent"
            else:
                depth = tick_amplitude / 100.0
                event_type = "tick"

            can_half = (dt / 2.0) >= loc_min_dt and (loc_max_speed * (dt / 2.0)) >= max(8.0, 60.0 * depth)
            if loc_bounce and local_energy >= 0.70 and can_half:
                grid_events.append((b0, depth, event_type))
                grid_events.append((b0 + dt * 0.50, depth, event_type))
            else:
                grid_events.append((b0, depth, event_type))
        else:
            dsp_depth = loc_min_stroke + (1.0 - loc_min_stroke) * float(local_energy ** loc_curve_power)
            if nn_depth_curve is not None:
                n0, n1 = min(i0, len(nn_depth_curve) - 1), min(i1, len(nn_depth_curve))
                nn_d = float(np.percentile(nn_depth_curve[n0:max(n0 + 1, n1)], 80))
                depth = float(np.clip(0.50 * nn_d + 0.50 * dsp_depth, loc_min_stroke, 1.0))
            else:
                depth = dsp_depth

            sub_score = local_energy
            if nn_hit_curve is not None:
                n0, n1 = min(i0, len(nn_hit_curve) - 1), min(i1, len(nn_hit_curve))
                nn_h_max = float(np.max(nn_hit_curve[n0:max(n0 + 1, n1)]))
                sub_score = 0.70 * local_energy + 0.30 * nn_h_max

            req_travel = 100.0 * depth * 0.45
            can_quarter = (dt / 4.0) >= loc_min_dt and (loc_max_speed * (dt / 4.0)) >= req_travel
            can_half = (dt / 2.0) >= loc_min_dt and (loc_max_speed * (dt / 2.0)) >= req_travel

            if loc_bounce and sub_score >= 0.75 and can_quarter:
                grid_events.append((b0, depth, "quarter"))
                grid_events.append((b0 + dt * 0.25, depth * 0.78, "quarter"))
                grid_events.append((b0 + dt * 0.50, depth * 0.85, "quarter"))
                grid_events.append((b0 + dt * 0.75, depth * 0.78, "quarter"))
            elif sub_score >= 0.30 and can_half:
                grid_events.append((b0, depth, "half"))
                grid_events.append((b0 + dt * 0.50, depth * 0.82, "half"))
            else:
                grid_events.append((b0, depth, "full"))

    # 8. Kick-First Priority Scheduling
    if kick_peaks:
        grid_events = _merge_kick_and_grid_events(
            kick_peaks, grid_events, rms, rel_energy_50, nn_depth_curve,
            schedule, is_clench_mode, pure_tick, tick_amplitude
        )

    # 9. Synthesize Physical Actions with Segment-Local Speed/Interval Guards & Rest-Hold Anchors
    actions = [{"at": 0, "pos": 0}]
    pos_up = True
    prev_t = 0.0
    prev_pos = 0
    in_rest = True
    latency_sec = latency_ms / 1000.0

    for raw_t, depth, mode in grid_events:
        t = max(0.0, min(duration_sec, raw_t + latency_sec))
        loc_max_speed = schedule.at("max_speed", t)
        loc_min_dt = schedule.at("min_interval_ms", t) / 1000.0

        if mode == "off":
            if prev_pos != 0:
                off_fall_time = max(loc_min_dt, abs(prev_pos) / loc_max_speed)
                off_t = max(t, prev_t + off_fall_time)
                off_ms = int(round(off_t * 1000.0))
                if off_ms > actions[-1]["at"]:
                    actions.append({"at": off_ms, "pos": 0})
                    prev_pos = 0
                    prev_t = off_t
            in_rest = True
            continue

        delta_t = t - prev_t

        if in_rest or (prev_pos == 0 and delta_t > (beat_dt * 0.75)):
            if delta_t >= loc_min_dt:
                lead_t = max(prev_t, t - max(loc_min_dt, min(delta_t * 0.65, beat_dt * 0.5, 0.250)))
                lead_ms = int(round(lead_t * 1000.0))
                if lead_ms > actions[-1]["at"] + 40 and (t - lead_t) >= loc_min_dt:
                    actions.append({"at": lead_ms, "pos": 0})
                    prev_t = lead_t
                    delta_t = t - prev_t
            in_rest = False

        if delta_t < loc_min_dt:
            continue

        stroke_half = 50.0 * depth
        center = tick_center if is_clench_mode else 50.0
        target_pos = int(round(center + stroke_half if pos_up else center - stroke_half))

        if delta_t > 0:
            speed = abs(target_pos - prev_pos) / delta_t
            if speed > loc_max_speed:
                allowed_dp = int(round(loc_max_speed * delta_t))
                if pos_up:
                    target_pos = min(target_pos, prev_pos + allowed_dp)
                else:
                    target_pos = max(target_pos, prev_pos - allowed_dp)

        cur_ms = int(round(t * 1000.0))
        if cur_ms > actions[-1]["at"]:
            target_pos = int(np.clip(target_pos, 0, 100))
            actions.append({"at": cur_ms, "pos": target_pos})
            prev_t = t
            prev_pos = target_pos
            pos_up = not pos_up

    # Closing anchor at exact media end
    if actions[-1]["at"] < duration_ms:
        end_max_speed = schedule.at("max_speed", duration_sec)
        end_min_dt = schedule.at("min_interval_ms", duration_sec) / 1000.0
        if prev_pos != 0:
            end_fall_time = max(end_min_dt, abs(prev_pos) / end_max_speed)
            end_t = min(duration_sec, prev_t + end_fall_time)
            end_ms = int(round(end_t * 1000.0))
            if end_ms > actions[-1]["at"]:
                actions.append({"at": end_ms, "pos": 0})
        if actions[-1]["at"] < duration_ms:
            actions.append({"at": duration_ms, "pos": 0})

    return {
        "version": "1.0",
        "inverted": False,
        "range": 90,
        "actions": actions,
    }, bpm, len(kick_peaks), schedule


def main():
    parser = argparse.ArgumentParser(
        description="Generate kick-accurate audio-synced funscript using Hybrid TCN + Segment Auto-Tuner."
    )
    parser.add_argument("--input", type=str, required=True, help="Path to input audio or video file")
    parser.add_argument("--output", type=str, default=None, help="Path to save output .funscript")
    parser.add_argument("--model_path", type=str, default=DEFAULT_MODEL_PATH, help="Path to v2 AudioFunscriptTCN checkpoint")
    parser.add_argument("--dsp_only", action="store_true", help="Skip neural TCN and use kick-aware DSP only")
    parser.add_argument("--no_auto", action="store_true", help="Disable segment-by-segment auto-tuning and use fixed defaults")
    parser.add_argument("--style", type=str, default="music", choices=["music", "clench", "cock_hero"],
                        help="Haptic style: 'music' (default) or 'clench' / 'cock_hero'")
    parser.add_argument("--tick_amplitude", type=float, default=8.0)
    parser.add_argument("--tick_center", type=float, default=50.0)
    parser.add_argument("--accent_ratio", type=float, default=None,
                        help=f"Climax accent threshold for clench mode (auto-tuned by default; --no_auto={DEFAULTS['accent_ratio']})")
    parser.add_argument("--pure_tick", action="store_true")
    parser.add_argument("--bpm", "--target_bpm", dest="target_bpm", type=float, default=None)
    parser.add_argument("--silence_thresh", type=float, default=None,
                        help=f"RMS silence cutoff (auto-tuned by default; --no_auto={DEFAULTS['silence_thresh']})")
    parser.add_argument("--min_stroke", type=float, default=None,
                        help=f"Minimum stroke depth ratio (auto-tuned by default; --no_auto={DEFAULTS['min_stroke']})")
    parser.add_argument("--curve_power", type=float, default=None,
                        help=f"Volume curve exponent (auto-tuned by default; --no_auto={DEFAULTS['curve_power']})")
    parser.add_argument("--max_speed", type=float, default=None,
                        help=f"Max stroke speed in units/sec (auto-tuned in 350-650 by default; --no_auto={DEFAULTS['max_speed']})")
    parser.add_argument("--min_interval", type=int, default=None,
                        help=f"Min interval between strokes in ms (auto-tuned in 85-160 by default; --no_auto={DEFAULTS['min_interval_ms']})")
    parser.add_argument("--no_bounce", action="store_true", help="Pin allow_bounce=False across all segments")
    parser.add_argument("--window_sec", type=float, default=60.0)
    parser.add_argument("--kick_sensitivity", type=float, default=None,
                        help=f"Kick sensitivity multiplier (auto-tuned by default; --no_auto={DEFAULTS['kick_sensitivity']})")
    parser.add_argument("--kick_boost", type=float, default=None,
                        help=f"Stroke depth multiplier on kicks (auto-tuned by default; --no_auto={DEFAULTS['kick_boost']})")
    parser.add_argument("--latency_ms", type=float, default=0.0,
                        help="Timing offset in ms (e.g. -20.0 to lead device motor inertia)")
    args = parser.parse_args()

    if args.output is None:
        args.output = os.path.splitext(args.input)[0] + ".funscript"

    print(f"Loading and analyzing audio from: {args.input}")
    y = extract_audio(args.input)
    duration = len(y) / SAMPLE_RATE
    print(f"Loaded {duration:.1f}s of audio ({duration / 60:.2f} mins)")

    model = None if args.dsp_only else load_tcn_model(args.model_path)

    fs_data, bpm, num_kicks, schedule = generate_funscript(
        y, SAMPLE_RATE,
        model=model,
        style=args.style,
        tick_amplitude=args.tick_amplitude,
        tick_center=args.tick_center,
        accent_ratio=args.accent_ratio,
        pure_tick=args.pure_tick,
        target_bpm=args.target_bpm,
        max_speed=args.max_speed,
        min_interval_ms=args.min_interval,
        silence_thresh=args.silence_thresh,
        min_stroke=args.min_stroke,
        curve_power=args.curve_power,
        allow_bounce=(False if args.no_bounce else None),
        window_sec=args.window_sec,
        kick_sensitivity=args.kick_sensitivity,
        kick_boost=args.kick_boost,
        latency_ms=args.latency_ms,
        auto_tune=(not args.no_auto),
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(fs_data, f, indent=2)

    actions = fs_data["actions"]
    times = [a["at"] for a in actions]
    positions = [a["pos"] for a in actions]
    speeds = [
        abs(positions[i] - positions[i - 1]) / max((times[i] - times[i - 1]) / 1000.0, 0.001)
        for i in range(1, len(actions))
    ] if len(actions) > 1 else [0.0]

    ranges = schedule.summary_ranges()

    def fmt_range(key, fmt=".2f", suffix=""):
        lo, med, hi = ranges[key]
        if abs(hi - lo) < 1e-4:
            return f"{med:{fmt}}{suffix}"
        return f"{lo:{fmt}}..{hi:{fmt}}{suffix} (med {med:{fmt}}{suffix})"

    print("\n" + "=" * 60)
    print("GENERATION SUCCESSFUL!")
    print(f"Output File:        {args.output}")
    print(f"Style:              {args.style}")
    print(f"Detected Tempo:     {bpm:.1f} BPM | Kick Events Locked: {num_kicks}")
    print(f"Timeline Coverage:  {times[0] / 1000.0:.2f}s to {times[-1] / 1000.0:.2f}s")
    print(f"Total Keyframes:    {len(actions)}")
    print(f"Stroke Cadence:     {len(actions) / duration:.2f} actions/sec (~{len(actions) / duration / 2:.2f} strokes/sec)")
    print(f"Median Speed:       {np.median(speeds):.1f} units/sec (Max: {max(speeds):.1f} units/sec)")
    if not args.no_auto:
        print(f"Auto-Tuned Ranges:  max_speed={fmt_range('max_speed', '.0f')}, min_interval={fmt_range('min_interval_ms', '.0f', 'ms')}")
        print(f"                    kick_sens={fmt_range('kick_sensitivity')}, kick_boost={fmt_range('kick_boost')}, curve={fmt_range('curve_power')}, sil={fmt_range('silence_thresh', '.3f')}")
    print("=" * 60)


if __name__ == "__main__":
    main()
