import numpy as np
from scipy.signal import find_peaks

from audio_features import FRAME_RATE, pick_kicks_from_score

# Bounded physical device envelope for auto-tuned speed & cadence
MIN_SAFE_SPEED = 350.0
MAX_SAFE_SPEED = 650.0
MIN_SAFE_INTERVAL_MS = 85
MAX_SAFE_INTERVAL_MS = 160

DEFAULTS = {
    "silence_thresh": 0.035,
    "min_stroke": 0.08,
    "curve_power": 1.8,
    "kick_sensitivity": 1.0,
    "kick_boost": 1.0,
    "max_speed": 450.0,
    "min_interval_ms": 130,
    "allow_bounce": True,
    "accent_ratio": 0.85,
}


class ParamSchedule:
    """
    Smoothly interpolated time-varying parameter schedule at 50 Hz.
    Allows each segment (verse, build, drop, break, multi-song mix) to use
    tailored parameters without abrupt jumps at segment boundaries.
    """

    def __init__(self, centers_sec, segment_params, n_frames_50, duration_sec):
        self.centers_sec = np.asarray(centers_sec, dtype=np.float64)
        self.segment_params = segment_params
        self.n_frames_50 = n_frames_50
        self.duration_sec = duration_sec
        self.t_50 = np.arange(n_frames_50, dtype=np.float64) / FRAME_RATE
        self.curves = {}

        keys = [
            "silence_thresh",
            "min_stroke",
            "curve_power",
            "kick_sensitivity",
            "kick_boost",
            "max_speed",
            "min_interval_ms",
            "accent_ratio",
            "allow_bounce",
        ]
        for k in keys:
            vals = np.array([float(p[k]) for p in segment_params], dtype=np.float64)
            if len(self.centers_sec) == 1:
                self.curves[k] = np.full(n_frames_50, vals[0], dtype=np.float32)
            else:
                self.curves[k] = np.interp(self.t_50, self.centers_sec, vals).astype(np.float32)

    def at(self, key, t_sec):
        if not self.n_frames_50:
            return float(self.segment_params[0][key])
        idx = int(np.clip(round(t_sec * FRAME_RATE), 0, self.n_frames_50 - 1))
        val = float(self.curves[key][idx])
        if key == "allow_bounce":
            return val >= 0.5
        if key == "min_interval_ms":
            return int(round(val))
        return val

    def summary_ranges(self):
        out = {}
        for k, arr in self.curves.items():
            if k == "allow_bounce":
                out[k] = (bool(np.mean(arr) >= 0.5),)
            else:
                out[k] = (float(np.min(arr)), float(np.median(arr)), float(np.max(arr)))
        return out


def build_fixed_schedule(n_frames_50, duration_sec, overrides=None):
    """Build a constant schedule using defaults + overrides (used with --no_auto)."""
    params = dict(DEFAULTS)
    if overrides:
        for k, v in overrides.items():
            if v is not None and k in params:
                params[k] = v
    return ParamSchedule([max(0.5, duration_sec * 0.5)], [params], n_frames_50, duration_sec)


def _profile_segment(t0, t1, all_beats, global_bpm, rms, rel_energy_50,
                     kick_tracks, nn_out, style):
    """Stage 1: Fast analytical audio profiling of a single [t0, t1] segment."""
    i0 = max(0, int(round(t0 * FRAME_RATE)))
    i1 = min(len(rms), max(i0 + 1, int(round(t1 * FRAME_RATE))))
    seg_rms = rms[i0:i1]
    seg_rel = rel_energy_50[i0:i1]

    # Local BPM from beats inside this segment
    seg_beats = all_beats[(all_beats >= t0) & (all_beats <= t1)]
    if len(seg_beats) >= 4:
        ibis = np.diff(seg_beats)
        valid_ibis = ibis[(ibis >= 0.25) & (ibis <= 1.5)]
        local_bpm = 60.0 / float(np.median(valid_ibis)) if len(valid_ibis) else global_bpm
    else:
        local_bpm = global_bpm
    local_bpm = float(np.clip(local_bpm, 60.0, 200.0))
    beat_dt = 60.0 / local_bpm

    # Silence threshold from segment noise floor vs active floor
    rms_nz = seg_rms[seg_rms > 0.002]
    if len(rms_nz) >= 20:
        p10 = float(np.percentile(rms_nz, 10))
        p50 = float(np.percentile(rms_nz, 50))
        p90 = float(np.percentile(rms_nz, 90))
        # Quiet breaks sit below p10; keep threshold below soft vocal/verse median
        silence_thresh = float(np.clip(min(p10 * 1.15, p50 * 0.45), 0.012, 0.055))
        dyn_ratio = (p90 + 1e-4) / (float(np.percentile(rms_nz, 25)) + 1e-4)
    else:
        silence_thresh = 0.035
        dyn_ratio = 2.0

    # Kick prominence & density in 100 Hz kick track
    k_score = kick_tracks["kick_score"]
    dt_100 = kick_tracks["dt_100"]
    k0 = max(0, int(round(t0 / dt_100)))
    k1 = min(len(k_score), max(k0 + 1, int(round(t1 / dt_100))))
    seg_k = k_score[k0:k1]

    if len(seg_k) >= 20:
        k_med = float(np.median(seg_k))
        k_p92 = float(np.percentile(seg_k, 92))
        k_prom_ratio = (k_p92 + 0.02) / (k_med + 0.04)
        # Estimate raw prominent kicks/sec
        raw_pks, _ = find_peaks(seg_k, height=max(0.22, k_med + 0.14), distance=10, prominence=0.08)
        kicks_per_sec = len(raw_pks) / max(1.0, (t1 - t0))
    else:
        k_prom_ratio = 2.5
        kicks_per_sec = local_bpm / 60.0

    # Sensitivity: boost when kicks are subtle/buried, tighten when bassline is muddy
    if k_prom_ratio < 1.8:
        kick_sensitivity = 0.85
    elif k_prom_ratio > 3.5:
        kick_sensitivity = 1.15
    else:
        kick_sensitivity = 1.0

    # Dynamic curve_power & min_stroke
    if dyn_ratio < 1.65:  # Compressed loud mix -> steeper exponent carves contrast
        curve_power = 2.15
        min_stroke = 0.07
    elif dyn_ratio > 3.2:  # Wide dynamic range -> gentler exponent keeps soft verses alive
        curve_power = 1.45
        min_stroke = 0.10
    else:
        curve_power = 1.75
        min_stroke = 0.08

    # Bounded physical interval & speed matched to local BPM and kick rate
    effective_hz = max(local_bpm / 60.0, kicks_per_sec)
    ideal_interval_ms = 0.42 * (1000.0 / max(effective_hz, 1.0))
    min_interval_ms = int(np.clip(round(ideal_interval_ms), MIN_SAFE_INTERVAL_MS, MAX_SAFE_INTERVAL_MS))

    # Fast tracks need higher max_speed to preserve travel without truncation
    tempo_norm = np.clip((local_bpm - 85.0) / 85.0, 0.0, 1.0)
    density_norm = np.clip((effective_hz - 1.5) / 3.0, 0.0, 1.0)
    max_speed = float(np.clip(
        370.0 + 250.0 * (0.55 * tempo_norm + 0.45 * density_norm),
        MIN_SAFE_SPEED, MAX_SAFE_SPEED
    ))

    # Kick boost stronger when kicks are distinct rhythmic anchors
    kick_boost = 1.08 if k_prom_ratio >= 2.2 else 0.95

    # Allow bounce when segment has energetic peaks and beat spacing permits subdivisions
    active_e = seg_rel[seg_rms >= silence_thresh]
    high_frac = float(np.mean(active_e >= 0.55)) if len(active_e) else 0.0
    allow_bounce = bool((beat_dt * 0.5 >= min_interval_ms / 1000.0) and (high_frac >= 0.10))

    accent_ratio = 0.82 if dyn_ratio >= 2.2 else 0.86

    return {
        "local_bpm": local_bpm,
        "beat_dt": beat_dt,
        "silence_thresh": silence_thresh,
        "min_stroke": min_stroke,
        "curve_power": curve_power,
        "kick_sensitivity": kick_sensitivity,
        "kick_boost": kick_boost,
        "max_speed": max_speed,
        "min_interval_ms": min_interval_ms,
        "allow_bounce": allow_bounce,
        "accent_ratio": accent_ratio,
        "k_p92": float(np.percentile(seg_k, 92)) if len(seg_k) else 0.5,
    }


def _score_segment_candidate(
    cand, t0, t1, all_beats, rms, rel_energy_50, kick_tracks,
    nn_out, ref_kicks, style
):
    """
    Stage 2: Fast in-memory simulation & multi-objective scoring of a candidate
    parameter dict on segment [t0, t1]. Takes < 0.5 ms per candidate.
    """
    is_clench = style.lower() in ("clench", "cock_hero")
    min_dt = cand["min_interval_ms"] / 1000.0
    max_speed = cand["max_speed"]
    sil = cand["silence_thresh"]
    min_stroke = cand["min_stroke"]
    curve_power = cand["curve_power"]
    kick_sens = cand["kick_sensitivity"]
    kick_boost = cand["kick_boost"]
    allow_bounce = cand["allow_bounce"]
    accent_ratio = cand["accent_ratio"]
    beat_dt = cand["beat_dt"]

    # Slice 100 Hz kick_tracks to segment for fast peak picking
    dt_100 = kick_tracks["dt_100"]
    k0 = max(0, int(round(t0 / dt_100)))
    k1 = min(len(kick_tracks["kick_score"]), max(k0 + 2, int(round(t1 / dt_100))))
    sub_tracks = {
        "kick_score": kick_tracks["kick_score"][k0:k1],
        "env_norm": kick_tracks["env_norm"][k0:k1],
        "kernel_mean": kick_tracks["kernel_mean"][k0:k1],
        "dt_100": dt_100,
    }
    raw_kt, raw_ks = pick_kicks_from_score(
        sub_tracks,
        min_interval_ms=max(75, cand["min_interval_ms"] - 15),
        sensitivity=kick_sens,
    )
    raw_kt = raw_kt + k0 * dt_100

    # Filter out silent kicks and weak bass decay ripples
    valid_kicks = []
    n_rms = len(rms)
    for tk, sk in zip(raw_kt, raw_ks):
        fi = min(n_rms - 1, max(0, int(round(tk * FRAME_RATE))))
        w0, w1 = max(0, fi - 2), min(n_rms, fi + 5)
        if float(np.mean(rms[w0:w1])) < sil * 0.75:
            continue
        if valid_kicks:
            dt_prev = tk - valid_kicks[-1][0]
            if dt_prev < min_dt:
                if sk > valid_kicks[-1][1]:
                    valid_kicks[-1] = (float(tk), float(sk))
                continue
            if dt_prev < min_dt * 1.65 and sk < 0.72 * valid_kicks[-1][1] and sk < 0.75:
                continue
        valid_kicks.append((float(tk), float(sk)))

    # Build segment beat-grid events
    seg_beats = all_beats[(all_beats >= t0) & (all_beats <= t1)]
    events = []
    for tk, sk in valid_kicks:
        fi = min(n_rms - 1, max(0, int(round(tk * FRAME_RATE))))
        w0, w1 = max(0, fi - 2), min(n_rms, fi + 5)
        loc_e = float(np.max(rel_energy_50[w0:w1]))
        if is_clench:
            if loc_e >= accent_ratio:
                asc = float((loc_e - accent_ratio) / (1.0 - accent_ratio + 1e-4))
                kd = 0.08 + 0.82 * asc
            else:
                kd = 0.08
        else:
            loc_nn = float(np.max(nn_out["depth"][w0:w1])) if nn_out is not None else loc_e
            base_k = 0.50 + 0.50 * sk
            scale = 0.65 + 0.35 * max(loc_e, loc_nn, sk)
            kd = float(np.clip(base_k * scale * kick_boost, max(min_stroke, 0.30), 1.0))
        events.append((tk, kd, "kick"))

    kick_arr = np.array([e[0] for e in events], dtype=np.float64)
    guard_dt = min_dt * 1.08

    for i in range(len(seg_beats) - 1):
        b0, b1 = float(seg_beats[i]), float(seg_beats[i + 1])
        dt = b1 - b0
        i0 = max(0, min(n_rms - 1, int(round(b0 * FRAME_RATE))))
        i1 = max(i0 + 1, min(n_rms, int(round(b1 * FRAME_RATE))))
        mean_rms = float(np.mean(rms[i0:i1]))
        a0 = max(0, min(n_rms - 1, int(round((b0 - 0.02) * FRAME_RATE))))
        a1 = max(a0 + 1, min(n_rms, int(round(min(b1, b0 + 0.08) * FRAME_RATE))))
        att_e = float(np.max(rel_energy_50[a0:a1]))
        loc_e = 0.65 * att_e + 0.35 * float(np.mean(rel_energy_50[i0:i1]))
        if mean_rms < sil and att_e < 0.15:
            continue

        if is_clench:
            d = 0.08 + 0.82 * max(0.0, (loc_e - accent_ratio) / (1.0 - accent_ratio + 1e-4)) if loc_e >= accent_ratio else 0.08
            sub_pts = [(b0, d)]
            if allow_bounce and loc_e >= 0.70 and (dt / 2.0) >= min_dt and (max_speed * dt / 2.0) >= max(8.0, 60.0 * d):
                sub_pts.append((b0 + dt * 0.5, d))
        else:
            dsp_d = min_stroke + (1.0 - min_stroke) * float(loc_e ** curve_power)
            if nn_out is not None:
                nn_d = float(np.percentile(nn_out["depth"][i0:i1], 80))
                d = float(np.clip(0.50 * nn_d + 0.50 * dsp_d, min_stroke, 1.0))
            else:
                d = dsp_d
            req = 100.0 * d * 0.45
            sub_pts = [(b0, d)]
            if allow_bounce and loc_e >= 0.75 and (dt / 4.0) >= min_dt and (max_speed * dt / 4.0) >= req:
                sub_pts = [(b0, d), (b0 + dt * 0.25, d * 0.78), (b0 + dt * 0.5, d * 0.85), (b0 + dt * 0.75, d * 0.78)]
            elif loc_e >= 0.30 and (dt / 2.0) >= min_dt and (max_speed * dt / 2.0) >= req:
                sub_pts = [(b0, d), (b0 + dt * 0.5, d * 0.82)]

        for t_ev, d_ev in sub_pts:
            if len(kick_arr):
                idx = int(np.searchsorted(kick_arr, t_ev))
                nd = float("inf")
                if idx > 0:
                    nd = min(nd, abs(t_ev - kick_arr[idx - 1]))
                if idx < len(kick_arr):
                    nd = min(nd, abs(kick_arr[idx] - t_ev))
                if nd < guard_dt:
                    continue
                if not is_clench and nd < 0.65:
                    d_ev = max(min_stroke, d_ev * 0.72)
            events.append((t_ev, d_ev, "grid"))

    events.sort(key=lambda x: x[0])

    # Simulate physical strokes & count speed truncations
    act_t = []
    act_p = []
    pos_up = True
    prev_t = t0 - beat_dt
    prev_p = 50
    clipped_count = 0
    for t_ev, d_ev, _ in events:
        dt_ev = t_ev - prev_t
        if dt_ev < min_dt:
            continue
        target_p = int(round(50.0 + 50.0 * d_ev if pos_up else 50.0 - 50.0 * d_ev))
        spd = abs(target_p - prev_p) / max(dt_ev, 1e-4)
        if spd > max_speed:
            clipped_count += 1
            adp = int(round(max_speed * dt_ev))
            target_p = min(target_p, prev_p + adp) if pos_up else max(target_p, prev_p - adp)
        target_p = int(np.clip(target_p, 0, 100))
        act_t.append(t_ev)
        act_p.append(target_p)
        prev_t = t_ev
        prev_p = target_p
        pos_up = not pos_up

    if len(act_t) < 2:
        # Empty segment is okay only if audio is genuinely silent
        active_frac = float(np.mean(rms[int(t0 * FRAME_RATE):int(min(n_rms, t1 * FRAME_RATE))] >= sil))
        return -5.0 * active_frac

    act_t_arr = np.asarray(act_t, dtype=np.float64)
    act_p_arr = np.asarray(act_p, dtype=np.float64)
    travels = np.abs(np.diff(act_p_arr))

    # Objective 1: Strong reference kick capture within ±25 ms
    if len(ref_kicks):
        k_hits = sum(1 for rk in ref_kicks if np.min(np.abs(act_t_arr - rk)) <= 0.025)
        kick_recall = k_hits / float(len(ref_kicks))
    else:
        kick_recall = 0.7

    # Objective 2: Non-truncation / playability
    trunc_ratio = clipped_count / float(len(act_t))

    # Objective 3: Dynamic contrast (strong strokes reach wide travel while quiet/fills stay nuanced)
    if is_clench:
        contrast_score = 0.6
    else:
        p90_tr = float(np.percentile(travels, 90)) / 100.0
        p20_tr = float(np.percentile(travels, 20)) / 100.0
        spread = max(0.0, p90_tr - p20_tr)
        # Ideal peak travel ~0.75-0.96, clear spread between fills and kicks
        contrast_score = 0.55 * min(1.0, p90_tr / 0.85) + 0.45 * min(1.0, spread / 0.35)

    # Objective 4: Active coverage & cadence sanity (avoid over-triggering jitter or dropping beats)
    seg_dur = max(1.0, t1 - t0)
    active_sec = max(0.5, float(np.mean(rms[int(t0 * FRAME_RATE):int(min(n_rms, t1 * FRAME_RATE))] >= sil)) * seg_dur)
    cadence = len(act_t) / active_sec
    target_cadence = np.clip(1.6 * (cand["local_bpm"] / 120.0), 1.0, 5.5)
    cadence_err = abs(cadence - target_cadence) / max(target_cadence, 1.0)

    # Gentle preference for physical comfort unless audio genuinely demands extreme speed
    speed_reg = 0.08 * ((max_speed - 450.0) / 200.0) ** 2

    return (
        2.2 * kick_recall
        + 1.0 * contrast_score
        - 1.4 * trunc_ratio
        - 0.45 * cadence_err
        - speed_reg
    )


def auto_tune_segments(
    duration_sec, all_beats, global_bpm, rms, rel_energy_50,
    kick_tracks, nn_out=None, style="music", overrides=None,
    seg_sec=24.0, hop_sec=16.0
):
    """
    Two-stage segment-by-segment auto-tuner:
      Stage 1: analytical profiling per overlapping segment
      Stage 2: lightweight in-memory scoring over ~12 candidates per segment
    Returns a smoothly interpolated ParamSchedule across the full track.
    """
    overrides = overrides or {}
    n_frames_50 = len(rms)

    if duration_sec <= seg_sec * 1.15:
        windows = [(0.0, duration_sec)]
    else:
        windows = []
        cur = 0.0
        while cur < duration_sec - 2.0:
            w_end = min(duration_sec, cur + seg_sec)
            w_start = max(0.0, w_end - seg_sec) if (w_end - cur) < seg_sec * 0.5 else cur
            windows.append((w_start, w_end))
            if w_end >= duration_sec:
                break
            cur += hop_sec

    centers = []
    chosen_params = []

    for t0, t1 in windows:
        base = _profile_segment(
            t0, t1, all_beats, global_bpm, rms, rel_energy_50,
            kick_tracks, nn_out, style
        )

        # Apply explicit CLI overrides right onto base
        for k, v in overrides.items():
            if v is not None and k in base:
                base[k] = v

        # Reference prominent kicks in this segment (high-confidence anchors for scoring)
        dt_100 = kick_tracks["dt_100"]
        k0 = max(0, int(round(t0 / dt_100)))
        k1 = min(len(kick_tracks["kick_score"]), max(k0 + 2, int(round(t1 / dt_100))))
        sub_tracks = {
            "kick_score": kick_tracks["kick_score"][k0:k1],
            "env_norm": kick_tracks["env_norm"][k0:k1],
            "kernel_mean": kick_tracks["kernel_mean"][k0:k1],
            "dt_100": dt_100,
        }
        ref_t, ref_s = pick_kicks_from_score(sub_tracks, min_interval_ms=115, sensitivity=1.0)
        ref_t = ref_t + k0 * dt_100
        # Keep prominent active kicks as ground-truth rhythmic anchors
        ref_kicks = []
        for tk, sk in zip(ref_t, ref_s):
            fi = min(n_frames_50 - 1, max(0, int(round(tk * FRAME_RATE))))
            if sk >= 0.48 and float(rms[fi]) >= base["silence_thresh"] * 0.8:
                ref_kicks.append(float(tk))

        # Generate ~12 targeted candidates around Stage 1 profile (never mutating pinned overrides)
        def make_cand(**updates):
            c = dict(base)
            for uk, uv in updates.items():
                if overrides.get(uk) is None:
                    c[uk] = uv
            c["max_speed"] = float(np.clip(c["max_speed"], MIN_SAFE_SPEED, MAX_SAFE_SPEED)) if overrides.get("max_speed") is None else float(overrides["max_speed"])
            c["min_interval_ms"] = int(np.clip(c["min_interval_ms"], MIN_SAFE_INTERVAL_MS, MAX_SAFE_INTERVAL_MS)) if overrides.get("min_interval_ms") is None else int(overrides["min_interval_ms"])
            return c

        candidates = [
            make_cand(),
            make_cand(kick_sensitivity=float(np.clip(base["kick_sensitivity"] * 0.80, 0.65, 1.6)),
                      kick_boost=float(np.clip(base["kick_boost"] * 0.92, 0.80, 1.30))),
            make_cand(kick_sensitivity=float(np.clip(base["kick_sensitivity"] * 1.25, 0.65, 1.6)),
                      kick_boost=float(np.clip(base["kick_boost"] * 1.12, 0.80, 1.30))),
            make_cand(kick_sensitivity=float(np.clip(base["kick_sensitivity"] * 1.45, 0.65, 1.65)),
                      kick_boost=1.18),
            make_cand(curve_power=float(np.clip(base["curve_power"] - 0.35, 1.15, 2.6))),
            make_cand(curve_power=float(np.clip(base["curve_power"] + 0.35, 1.15, 2.6))),
            make_cand(max_speed=base["max_speed"] + 75.0,
                      min_interval_ms=base["min_interval_ms"] - 15),
            make_cand(max_speed=base["max_speed"] - 55.0,
                      min_interval_ms=base["min_interval_ms"] + 15),
            make_cand(max_speed=base["max_speed"] + 90.0,
                      min_interval_ms=base["min_interval_ms"] - 20,
                      kick_sensitivity=float(np.clip(base["kick_sensitivity"] * 1.25, 0.65, 1.6))),
            make_cand(allow_bounce=not base["allow_bounce"]),
            make_cand(silence_thresh=float(np.clip(base["silence_thresh"] * 0.70, 0.010, 0.055))),
            make_cand(silence_thresh=float(np.clip(base["silence_thresh"] * 1.35, 0.012, 0.065))),
        ]

        # Deduplicate identical candidates (e.g. when several flags are pinned via CLI)
        best_cand = candidates[0]
        best_score = -1e9
        seen = set()
        for c in candidates:
            sig = (
                round(c["silence_thresh"], 4), round(c["curve_power"], 2),
                round(c["kick_sensitivity"], 2), round(c["kick_boost"], 2),
                round(c["max_speed"], 1), int(c["min_interval_ms"]), bool(c["allow_bounce"]),
            )
            if sig in seen:
                continue
            seen.add(sig)
            sc = _score_segment_candidate(
                c, t0, t1, all_beats, rms, rel_energy_50,
                kick_tracks, nn_out, ref_kicks, style
            )
            if sc > best_score:
                best_score = sc
                best_cand = c

        centers.append(0.5 * (t0 + t1))
        chosen_params.append(best_cand)

    return ParamSchedule(centers, chosen_params, n_frames_50, duration_sec)
