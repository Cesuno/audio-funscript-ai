import os
import sys

# Cap CPU threads to prevent thermal spikes on host system
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import json
import argparse
import subprocess
import numpy as np
import librosa
from scipy.interpolate import interp1d

SAMPLE_RATE = 22050

def extract_audio(media_path):
    cmd = [
        'ffmpeg', '-nostdin', '-y', '-i', media_path,
        '-vn', '-ac', '1', '-ar', str(SAMPLE_RATE),
        '-f', 'f32le', '-'
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    raw_audio, stderr = proc.communicate()
    if proc.returncode != 0 or len(raw_audio) == 0:
        raise RuntimeError(f"FFmpeg failed to extract audio: {stderr.decode('utf-8', errors='ignore')[:200]}")
    return np.frombuffer(raw_audio, dtype=np.float32)

def track_beats_adaptive(y, sr, target_bpm=None, window_sec=60.0, hop_sec=40.0):
    duration_sec = len(y) / sr
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    
    # If the file is short (<= 3 mins), single global beat tracking is optimal and stable
    if duration_sec <= 180.0:
        kwargs = {"onset_envelope": onset_env, "sr": sr, "trim": False}
        if target_bpm is not None:
            kwargs["start_bpm"] = target_bpm
        tempo, beats = librosa.beat.beat_track(**kwargs)
        bpm = float(np.atleast_1d(tempo)[0])
        beat_times = librosa.frames_to_time(beats, sr=sr)
        return beat_times, bpm
        
    # For long files (> 3 mins, e.g. 55-minute multi-song compilations), track in sliding windows
    w_frames = int(window_sec * 50.0)
    h_frames = int(hop_sec * 50.0)
    all_beats = []
    bpms = []
    prev_end_t = 0.0
    
    for f_start in range(0, len(onset_env), h_frames):
        f_end = min(f_start + w_frames, len(onset_env))
        chunk_env = onset_env[f_start:f_end]
        if len(chunk_env) < 50:
            break
            
        kwargs = {"onset_envelope": chunk_env, "sr": sr, "trim": False}
        if target_bpm is not None:
            kwargs["start_bpm"] = target_bpm
            
        tempo, beats = librosa.beat.beat_track(**kwargs)
        chunk_bpm = float(np.atleast_1d(tempo)[0])
        bpms.append(chunk_bpm)
        
        chunk_t_offset = librosa.frames_to_time(f_start, sr=sr)
        chunk_beats = librosa.frames_to_time(beats, sr=sr) + chunk_t_offset
        
        valid = chunk_beats[chunk_beats > prev_end_t]
        if len(valid):
            all_beats.extend(valid.tolist())
            prev_end_t = valid[-1]
            
    beat_times = np.array(all_beats)
    median_bpm = float(np.median(bpms)) if len(bpms) else 120.0
    return beat_times, median_bpm

def generate_beat_synced_funscript(
    y, sr,
    style="music",
    tick_amplitude=8.0,
    tick_center=50.0,
    accent_ratio=0.85,
    pure_tick=False,
    target_bpm=None,
    max_speed=450.0,
    min_interval_ms=130,
    silence_thresh=0.035,
    min_stroke=0.08,
    curve_power=1.8,
    allow_bounce=True,
    window_sec=60.0
):
    duration_sec = len(y) / sr
    duration_ms = int(duration_sec * 1000)
    is_clench_mode = (style.lower() in ('clench', 'cock_hero'))
    
    # 1. Timeline beat tracking (with adaptive multi-window support for long files)
    beat_times, bpm = track_beats_adaptive(
        y, sr,
        target_bpm=target_bpm,
        window_sec=window_sec
    )
    
    if len(beat_times) < 2:
        raise ValueError("Could not detect sufficient musical beats in this audio file.")
        
    print(f"  Detected Tempo: {bpm:.1f} BPM | Beats detected: {len(beat_times)}")
    if is_clench_mode:
        print(f"  Cock Hero Mode: Vibration Ticks ({tick_center - tick_amplitude/2:.0f} <-> {tick_center + tick_amplitude/2:.0f})")
    
    # 2. Extrapolate beats to guarantee 100% timeline coverage from 0.0s to duration_sec
    beat_dt = 60.0 / bpm
    front_beats = []
    cur = beat_times[0] - beat_dt
    while cur > 0.08:
        front_beats.append(cur)
        cur -= beat_dt
        
    back_beats = []
    cur = beat_times[-1] + beat_dt
    while cur < duration_sec - 0.08:
        back_beats.append(cur)
        cur += beat_dt
        
    all_beats = np.sort(np.concatenate((front_beats, beat_times, back_beats)))
    
    # 3. Dynamic RMS energy envelope with track-level percentile calibration
    hop_len = int(sr / 50.0) # 20ms frames
    rms = librosa.feature.rms(y=y, hop_length=hop_len)[0]
    rms_times = np.arange(len(rms)) * 0.02
    rms_interp = interp1d(rms_times, rms, bounds_error=False, fill_value=0.0)
    
    rms_active = rms[rms > 0.005]
    p5 = float(np.percentile(rms_active, 5)) if len(rms_active) else 0.02
    p95 = float(np.percentile(rms_active, 95)) if len(rms_active) else 0.60
    
    # 4. Beat-Grid Event Generation
    grid_events = []
    min_dt_sec = min_interval_ms / 1000.0
    
    for i in range(len(all_beats) - 1):
        b0 = all_beats[i]
        b1 = all_beats[i+1]
        dt = b1 - b0
        mid_t = (b0 + b1) / 2.0
        local_rms = float(rms_interp(mid_t))
        
        # When silent / below silence threshold: TURN COMPLETELY OFF
        if local_rms < silence_thresh:
            grid_events.append((b0, 0.0, 'off'))
            continue
            
        rel_energy = np.clip((local_rms - p5) / (p95 - p5 + 1e-4), 0.0, 1.0)
        
        if is_clench_mode:
            # Cock Hero / Clench mode:
            # Standard beats are tactile vibration ticks (depth is tick_amplitude / 100.0)
            # High-energy climaxes/drops (rel_energy >= accent_ratio) expand to clenches
            if not pure_tick and rel_energy >= accent_ratio:
                accent_scale = float((rel_energy - accent_ratio) / (1.0 - accent_ratio + 1e-4))
                depth = (tick_amplitude / 100.0) + (0.90 - (tick_amplitude / 100.0)) * accent_scale
                event_type = 'accent'
            else:
                depth = tick_amplitude / 100.0
                event_type = 'tick'
                
            # Subdivisions in clench mode on fast rhythm rolls
            if allow_bounce and rel_energy >= 0.70 and (dt / 2.0) >= min_dt_sec:
                grid_events.append((b0, depth, event_type))
                grid_events.append((b0 + dt * 0.50, depth, event_type))
            else:
                grid_events.append((b0, depth, event_type))
        else:
            # Music mode (PMV):
            depth = min_stroke + (1.0 - min_stroke) * float(rel_energy ** curve_power)
            
            # Subdivisions
            if allow_bounce and rel_energy >= 0.75 and (dt / 4.0) >= min_dt_sec:
                grid_events.append((b0, depth, 'quarter'))
                grid_events.append((b0 + dt * 0.25, depth, 'quarter'))
                grid_events.append((b0 + dt * 0.50, depth, 'quarter'))
                grid_events.append((b0 + dt * 0.75, depth, 'quarter'))
            elif rel_energy >= 0.30 and (dt / 2.0) >= min_dt_sec:
                grid_events.append((b0, depth, 'half'))
                grid_events.append((b0 + dt * 0.50, depth, 'half'))
            else:
                grid_events.append((b0, depth, 'full'))
            
    # 5. Synthesize Physical Actions with Rest-Hold Anchoring
    actions = [{"at": 0, "pos": 0}] # Starting anchor at 0ms (resting)
    pos_up = True
    prev_t = 0.0
    prev_pos = 0
    in_rest = True # Start in resting state
    
    for t, depth, mode in grid_events:
        if mode == 'off':
            # Smoothly transition to resting position (pos 0) when silent respecting max_speed
            if prev_pos != 0:
                off_fall_time = max(min_dt_sec, abs(prev_pos) / max_speed)
                off_t = max(t, prev_t + off_fall_time)
                off_ms = int(round(off_t * 1000.0))
                if off_ms > actions[-1]["at"]:
                    actions.append({"at": off_ms, "pos": 0})
                    prev_pos = 0
                    prev_t = off_t
            in_rest = True
            continue
            
        delta_t = t - prev_t
        
        # When waking from rest (at intro or after silence pause), anchor pos 0 right before the stroke!
        # Prevents long slow linear creep across silent intros or breaks
        if in_rest or (prev_pos == 0 and delta_t > (beat_dt * 0.75)):
            stroke_rise_time = min(delta_t * 0.5, beat_dt * 0.5, 0.250)
            lead_t = max(prev_t, t - stroke_rise_time)
            lead_ms = int(round(lead_t * 1000.0))
            if lead_ms > actions[-1]["at"] + 40:
                actions.append({"at": lead_ms, "pos": 0})
                prev_t = lead_t
                delta_t = t - prev_t
            in_rest = False
            
        if delta_t < min_dt_sec:
            continue
            
        stroke_half = 50.0 * depth
        center = tick_center if is_clench_mode else 50.0
        target_pos = int(round(center + stroke_half if pos_up else center - stroke_half))
        
        # Enforce maximum physical device velocity to prevent slamming
        if delta_t > 0:
            speed = abs(target_pos - prev_pos) / delta_t
            if speed > max_speed:
                allowed_dp = int(round(max_speed * delta_t))
                if pos_up:
                    target_pos = min(target_pos, prev_pos + allowed_dp)
                else:
                    target_pos = max(target_pos, prev_pos - allowed_dp)
                    
        cur_ms = int(round(t * 1000.0))
        if cur_ms > actions[-1]["at"]:
            actions.append({"at": cur_ms, "pos": int(np.clip(target_pos, 0, 100))})
            prev_t = t
            prev_pos = target_pos
            pos_up = not pos_up
        
    # Resting anchor at exact video end
    if actions[-1]["at"] < duration_ms:
        if prev_pos != 0:
            end_fall_time = max(min_dt_sec, abs(prev_pos) / max_speed)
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
        "actions": actions
    }, bpm

def main():
    parser = argparse.ArgumentParser(description="Generate audio-synced funscript with support for Music PMVs and Cock Hero / Clench vibration ticks.")
    parser.add_argument("--input", type=str, required=True, help="Path to input audio or video file")
    parser.add_argument("--output", type=str, default=None, help="Path to save output .funscript")
    parser.add_argument("--style", type=str, default="music", choices=["music", "clench", "cock_hero"],
                        help="Haptic style: 'music' (smooth progressive strokes) or 'clench' / 'cock_hero' (vibration ticks on beats)")
    parser.add_argument("--tick_amplitude", type=float, default=8.0,
                        help="Stroke travel for vibration ticks in clench mode (default 8.0 = 46 <-> 54)")
    parser.add_argument("--tick_center", type=float, default=50.0,
                        help="Center position for vibration ticks (default 50.0)")
    parser.add_argument("--accent_ratio", type=float, default=0.85,
                        help="Energy percentile threshold above which beats trigger accent clenches (default 0.85)")
    parser.add_argument("--pure_tick", action="store_true",
                        help="Keep strictly vibration ticks on all active beats without expanding to wide accent strokes")
    parser.add_argument("--bpm", "--target_bpm", dest="target_bpm", type=float, default=None,
                        help="Optional manual target BPM hint (e.g. 138.0)")
    parser.add_argument("--silence_thresh", type=float, default=0.035,
                        help="RMS energy threshold below which device turns completely OFF (default 0.035)")
    parser.add_argument("--min_stroke", type=float, default=0.08,
                        help="Stroke depth ratio for quietest audible sounds in music mode (default 0.08)")
    parser.add_argument("--curve_power", type=float, default=1.8,
                        help="Volume response exponent for music mode (default 1.8)")
    parser.add_argument("--max_speed", type=float, default=450.0,
                        help="Max stroke speed in units/sec (default 450.0)")
    parser.add_argument("--min_interval", type=int, default=130,
                        help="Min time between strokes in ms (default 130ms)")
    parser.add_argument("--no_bounce", action="store_true",
                        help="Disable rhythm bounce subdivisions")
    parser.add_argument("--window_sec", type=float, default=60.0,
                        help="Window length for adaptive beat tracking on long files (default 60.0s)")
    args = parser.parse_args()
    
    if args.output is None:
        args.output = os.path.splitext(args.input)[0] + ".funscript"
        
    print(f"Loading and analyzing audio from: {args.input}")
    y = extract_audio(args.input)
    duration = len(y) / SAMPLE_RATE
    print(f"Loaded {duration:.1f}s of audio ({duration/60:.2f} mins)")
    
    style_label = "Cock Hero / Clench Vibration Ticks" if args.style in ("clench", "cock_hero") else "Music Continuous Progression"
    print(f"Generating beat-synchronous haptic trajectory [Style: {style_label}]...")
    
    fs_data, bpm = generate_beat_synced_funscript(
        y, SAMPLE_RATE,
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
        allow_bounce=(not args.no_bounce),
        window_sec=args.window_sec
    )
    
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(fs_data, f, indent=2)
        
    actions = fs_data["actions"]
    times = [a["at"] for a in actions]
    positions = [a["pos"] for a in actions]
    speeds = [abs(positions[i] - positions[i-1]) / max((times[i] - times[i-1])/1000.0, 0.001) for i in range(1, len(actions))] if len(actions) > 1 else [0]
    
    print("\n" + "=" * 60)
    print("GENERATION SUCCESSFUL!")
    print(f"Output File:        {args.output}")
    print(f"Style:              {args.style}")
    print(f"Detected Tempo:     {bpm:.1f} BPM")
    print(f"Timeline Coverage:  {times[0]/1000.0:.2f}s to {times[-1]/1000.0:.2f}s (100% of video)")
    print(f"Total Keyframes:    {len(actions)}")
    print(f"Stroke Cadence:     {len(actions)/duration:.2f} actions/sec (~{len(actions)/duration/2:.2f} strokes/sec)")
    print(f"Median Speed:       {np.median(speeds):.1f} units/sec (Max: {max(speeds):.1f} units/sec)")
    print(f"Rest-Hold Anchors:  Flat pos 0 during silent intros/pauses (no slow creeping)")
    print("=" * 60)

if __name__ == '__main__':
    main()
