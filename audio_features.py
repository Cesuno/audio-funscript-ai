import numpy as np
import librosa
from scipy.signal import butter, sosfiltfilt, find_peaks
from scipy.ndimage import maximum_filter1d

SAMPLE_RATE = 22050
FRAME_RATE = 50.0
HOP_LENGTH = int(SAMPLE_RATE / FRAME_RATE)  # 441 samples = 20 ms/frame
N_MELS = 80
N_FFT = 2048
FMIN = 20
FMAX = 8000
NUM_FEATURE_CHANNELS = 87

# Mel bin ranges for 80 bins over [20 Hz, 8000 Hz]:
# bins 0..3   -> 20 - 134 Hz   (sub-bass / kick fundamental)
# bins 0..8   -> 20 - 300 Hz   (kick punch & bass body)
# bins 14..49 -> 500 - 2500 Hz (snare crack, vocals, synth leads)
# bins 50..79 -> 2500 - 8000 Hz (hi-hats, cymbals, air)
KICK_BINS = slice(0, 4)
KICK_BODY_BINS = slice(0, 9)
MID_BINS = slice(14, 50)
HIGH_BINS = slice(50, 80)


def rolling_active_bounds(signal_1d, win_frames=1000, hop_frames=200,
                          q_low=10.0, q_high=95.0, active_thresh=None):
    """
    Compute smooth rolling low/high percentiles over active frames only,
    interpolated back to full length T. Prevents loud peaks in long mixes
    from crushing quiet songs while keeping true silence at zero.
    """
    n = len(signal_1d)
    if n == 0:
        return np.zeros(0, dtype=np.float32), np.ones(0, dtype=np.float32)

    if active_thresh is None:
        global_active = signal_1d[signal_1d > 1e-6]
    else:
        global_active = signal_1d[signal_1d > active_thresh]

    g_low = float(np.percentile(global_active, q_low)) if len(global_active) else 0.0
    g_high = float(np.percentile(global_active, q_high)) if len(global_active) else 1.0
    if g_high <= g_low + 1e-5:
        g_high = g_low + 1.0

    if n <= win_frames:
        return (
            np.full(n, g_low, dtype=np.float32),
            np.full(n, g_high, dtype=np.float32),
        )

    centers = []
    lows = []
    highs = []
    half = win_frames // 2

    for c in range(0, n, hop_frames):
        lo = max(0, c - half)
        hi = min(n, c + half)
        seg = signal_1d[lo:hi]
        if active_thresh is not None:
            seg = seg[seg > active_thresh]
        else:
            seg = seg[seg > 1e-6]

        if len(seg) >= 25:
            # Blend local (75%) and global (25%) for stability across quiet bridges
            l_val = 0.75 * float(np.percentile(seg, q_low)) + 0.25 * g_low
            h_val = 0.75 * float(np.percentile(seg, q_high)) + 0.25 * g_high
        else:
            l_val, h_val = g_low, g_high

        if h_val <= l_val + 1e-5:
            h_val = l_val + 1e-5
        centers.append(c)
        lows.append(l_val)
        highs.append(h_val)

    if centers[-1] != n - 1:
        centers.append(n - 1)
        lows.append(lows[-1])
        highs.append(highs[-1])

    idx = np.arange(n, dtype=np.float32)
    p_low = np.interp(idx, centers, lows).astype(np.float32)
    p_high = np.interp(idx, centers, highs).astype(np.float32)
    return p_low, p_high


def normalize_rolling_01(signal_1d, win_frames=1000, q_low=10.0, q_high=95.0,
                         active_thresh=None):
    """Normalize a 1D non-negative envelope into [0, 1] using rolling active bounds."""
    p_low, p_high = rolling_active_bounds(
        signal_1d, win_frames=win_frames, q_low=q_low, q_high=q_high,
        active_thresh=active_thresh
    )
    norm = (signal_1d - p_low) / (p_high - p_low + 1e-5)
    return np.clip(norm, 0.0, 1.0).astype(np.float32)


def build_features_from_mel_and_onset(log_mel_norm, onset_env):
    """
    Construct the 87-channel 50 Hz feature tensor [87, T] from:
      - log_mel_norm: [80, T] in [-1, 1] (clipped (power_to_db + 40)/40)
      - onset_env:    [T] or [1, T] onset strength envelope

    Using this shared builder guarantees zero train/inference feature skew
    whether inputs come from raw audio or existing Mel caches.
    """
    if onset_env.ndim == 2:
        onset_1d = onset_env[0]
    else:
        onset_1d = onset_env

    total_frames = min(log_mel_norm.shape[1], len(onset_1d))
    mel = log_mel_norm[:, :total_frames].astype(np.float32)
    onset_1d = onset_1d[:total_frames].astype(np.float32)

    # Convert scaled log-mel [-1, 1] -> [0, 1] energy proxy for band analytics
    mel_01 = np.clip((mel + 1.0) * 0.5, 0.0, 1.0)

    # Local dynamic reference compensation across Mel bands:
    # Only shift active frames so silent intros/outros stay near -1.0
    frame_mean = mel.mean(axis=0)
    _, local_top = rolling_active_bounds(
        frame_mean, win_frames=1000, q_low=15.0, q_high=95.0, active_thresh=-0.85
    )
    global_top = float(np.percentile(frame_mean[frame_mean > -0.85], 95)) if np.any(frame_mean > -0.85) else 0.5
    # Compensate only upward for quiet sections while gating near silence
    activity = np.clip((frame_mean + 0.90) / 0.25, 0.0, 1.0).astype(np.float32)
    gain_shift = np.clip(global_top - local_top, -0.15, 0.45) * activity
    mel_local = np.clip(mel + gain_shift[np.newaxis, :], -1.0, 1.0).astype(np.float32)

    # Positive spectral flux per frequency band (half-wave rectified frame delta)
    mel_diff = np.zeros_like(mel_01)
    mel_diff[:, 1:] = np.maximum(0.0, mel_01[:, 1:] - mel_01[:, :-1])

    kick_flux_raw = mel_diff[KICK_BINS, :].mean(axis=0)
    kick_body_raw = mel_01[KICK_BODY_BINS, :].mean(axis=0)
    mid_flux_raw = mel_diff[MID_BINS, :].mean(axis=0)
    high_flux_raw = mel_diff[HIGH_BINS, :].mean(axis=0)
    broad_energy_raw = mel_01.mean(axis=0)

    onset_norm = normalize_rolling_01(onset_1d, win_frames=1000, q_low=5.0, q_high=97.0)
    kick_flux = normalize_rolling_01(kick_flux_raw, win_frames=1000, q_low=5.0, q_high=97.0)
    kick_body = normalize_rolling_01(kick_body_raw, win_frames=1000, q_low=10.0, q_high=95.0)
    mid_flux = normalize_rolling_01(mid_flux_raw, win_frames=1000, q_low=5.0, q_high=97.0)
    high_flux = normalize_rolling_01(high_flux_raw, win_frames=1000, q_low=5.0, q_high=97.0)
    broad_energy = normalize_rolling_01(broad_energy_raw, win_frames=1000, q_low=10.0, q_high=95.0)

    # Kick dominance ratio: separates sub-bass kicks from hi-hats/cymbals
    kick_dom = np.clip(
        kick_flux / (kick_flux + 0.7 * high_flux + 0.08),
        0.0, 1.0
    ).astype(np.float32)

    extra = np.stack([
        onset_norm,
        kick_flux,
        kick_body,
        mid_flux,
        high_flux,
        kick_dom,
        broad_energy,
    ], axis=0).astype(np.float32)

    return np.concatenate([mel_local, extra], axis=0).astype(np.float32)


def extract_features_from_audio(y, sr=SAMPLE_RATE):
    """Extract the 87-channel 50 Hz feature tensor [87, T] from mono audio."""
    mel_spec = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH,
        n_mels=N_MELS, fmin=FMIN, fmax=FMAX
    )
    max_val = float(np.max(mel_spec)) if mel_spec.size else 1.0
    ref_val = max(max_val, 1e-8)
    log_mel = librosa.power_to_db(mel_spec, ref=ref_val)
    log_mel_norm = np.clip((log_mel + 40.0) / 40.0, -1.0, 1.0).astype(np.float32)

    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP_LENGTH).astype(np.float32)
    return build_features_from_mel_and_onset(log_mel_norm, onset_env)


def compute_raw_kick_tracks(y, sr=SAMPLE_RATE, low_hz=30.0, high_hz=130.0):
    """
    Compute 100 Hz sub-bass kick score & envelope plus drift-free 50 Hz curves.
    Separated from peak picking so auto-tuning can sweep parameters in <1 ms.
    """
    if len(y) < int(sr * 0.2):
        return None

    nyq = 0.5 * sr
    sos = butter(4, [low_hz / nyq, min(high_hz / nyq, 0.95)], btype="bandpass", output="sos")
    y_kick = sosfiltfilt(sos, y.astype(np.float64)).astype(np.float32)

    hop_100 = max(1, int(sr / 100.0))
    win_100 = max(hop_100 * 3, 256)
    env_100 = librosa.feature.rms(y=y_kick, frame_length=win_100, hop_length=hop_100)[0].astype(np.float32)

    flux_100 = np.zeros_like(env_100)
    flux_100[1:] = np.maximum(0.0, env_100[1:] - env_100[:-1])
    if len(env_100) > 2:
        flux_100[2:] = np.maximum(flux_100[2:], 0.8 * np.maximum(0.0, env_100[2:] - env_100[:-2]))

    sos_hi = butter(2, 2500.0 / nyq, btype="highpass", output="sos")
    y_hi = sosfiltfilt(sos_hi, y.astype(np.float64)).astype(np.float32)
    env_hi_100 = librosa.feature.rms(y=y_hi, frame_length=win_100, hop_length=hop_100)[0].astype(np.float32)
    flux_hi_100 = np.zeros_like(env_hi_100)
    flux_hi_100[1:] = np.maximum(0.0, env_hi_100[1:] - env_hi_100[:-1])

    flux_norm = normalize_rolling_01(flux_100, win_frames=2000, q_low=10.0, q_high=97.0)
    env_norm = normalize_rolling_01(env_100, win_frames=2000, q_low=10.0, q_high=95.0)
    hi_norm = normalize_rolling_01(flux_hi_100, win_frames=2000, q_low=10.0, q_high=97.0)

    kick_score = np.clip(
        flux_norm * (0.65 + 0.35 * env_norm) - 0.15 * np.maximum(0.0, hi_norm - flux_norm),
        0.0, 1.0
    ).astype(np.float32)

    pad = 75
    padded = np.pad(kick_score, pad, mode="edge")
    kernel_mean = np.convolve(padded, np.ones(151, dtype=np.float32) / 151.0, mode="valid")

    dt_100 = hop_100 / float(sr)
    duration_sec = (len(env_norm) - 1) * dt_100 if len(env_norm) > 1 else 0.0
    dt_50 = HOP_LENGTH / float(sr)
    n50 = max(1, int(duration_sec / dt_50) + 1)
    if len(env_norm) > 1:
        t_100 = np.arange(len(env_norm), dtype=np.float64) * dt_100
        t_50 = np.arange(n50, dtype=np.float64) * dt_50
        env_peak = maximum_filter1d(env_norm, size=3)
        score_peak = maximum_filter1d(kick_score, size=3)
        kick_env_50 = np.interp(t_50, t_100, env_peak).astype(np.float32)
        kick_flux_50 = np.interp(t_50, t_100, score_peak).astype(np.float32)
    else:
        kick_env_50 = env_norm.astype(np.float32)
        kick_flux_50 = kick_score.astype(np.float32)

    return {
        "kick_score": kick_score,
        "env_norm": env_norm,
        "kernel_mean": kernel_mean,
        "dt_100": dt_100,
        "kick_env_50": kick_env_50,
        "kick_flux_50": kick_flux_50,
    }


def pick_kicks_from_score(tracks, min_interval_ms=115, sensitivity=1.0):
    """Pick refined kick timestamps & strengths from precomputed 100 Hz kick tracks."""
    if tracks is None:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

    kick_score = tracks["kick_score"]
    env_norm = tracks["env_norm"]
    kernel_mean = tracks["kernel_mean"]
    dt_100 = tracks["dt_100"]

    sens_arr = np.asarray(sensitivity, dtype=np.float32)
    if sens_arr.ndim == 0:
        sens_val = np.full(len(kick_score), float(sens_arr), dtype=np.float32)
    else:
        # Interpolate 50 Hz / segment curve to 100 Hz length
        t_src = np.linspace(0.0, 1.0, len(sens_arr))
        t_dst = np.linspace(0.0, 1.0, len(kick_score))
        sens_val = np.interp(t_dst, t_src, sens_arr).astype(np.float32)

    sens_val = np.maximum(sens_val, 0.25)
    local_thresh = np.maximum(0.16 / sens_val, kernel_mean + 0.14 / sens_val)

    min_int_arr = np.asarray(min_interval_ms, dtype=np.float32)
    base_min_ms = float(np.min(min_int_arr)) if min_int_arr.ndim > 0 else float(min_int_arr)
    min_dist = max(2, int((base_min_ms / 1000.0) * 100.0))

    # Minimum prominence across curve for initial peak candidates, then filter locally
    min_prom = float(np.min(0.08 / sens_val))
    peaks, props = find_peaks(kick_score, height=local_thresh, distance=min_dist, prominence=min_prom)
    proms = props.get("prominences", np.ones(len(peaks), dtype=np.float32))

    kick_times = []
    kick_strengths = []
    for p, prom in zip(peaks, proms):
        if prom < 0.08 / sens_val[p]:
            continue
        offset = 0.0
        if 0 < p < len(kick_score) - 1:
            y0, y1, y2 = float(kick_score[p - 1]), float(kick_score[p]), float(kick_score[p + 1])
            denom = y0 - 2.0 * y1 + y2
            if denom < -1e-6:
                offset = np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)
        t_peak = (p + offset) * dt_100
        strength = float(np.clip(0.6 * kick_score[p] + 0.4 * env_norm[p], 0.0, 1.0))
        kick_times.append(float(t_peak))
        kick_strengths.append(strength)

    return np.array(kick_times, dtype=np.float32), np.array(kick_strengths, dtype=np.float32)


def detect_raw_kicks(y, sr=SAMPLE_RATE, low_hz=30.0, high_hz=130.0,
                     min_interval_ms=115, sensitivity=1.0):
    """
    High-resolution (100 Hz, 10 ms) sub-bass kick transient detector on raw audio.

    Returns:
      kick_times:     1D float array (seconds) of refined kick peaks
      kick_strengths: 1D float array in [0, 1] of relative kick impact strength
      kick_env_50hz:  1D float array at 50 Hz of normalized sub-bass energy
      kick_flux_50hz: 1D float array at 50 Hz of positive kick attack flux
    """
    tracks = compute_raw_kick_tracks(y, sr=sr, low_hz=low_hz, high_hz=high_hz)
    if tracks is None:
        return np.array([]), np.array([]), np.zeros(1, dtype=np.float32), np.zeros(1, dtype=np.float32)

    kick_times, kick_strengths = pick_kicks_from_score(
        tracks, min_interval_ms=min_interval_ms, sensitivity=sensitivity
    )
    return kick_times, kick_strengths, tracks["kick_env_50"], tracks["kick_flux_50"]
