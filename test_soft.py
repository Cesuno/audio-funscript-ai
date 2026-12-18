import librosa
import numpy as np
import subprocess
import json
from scipy.interpolate import interp1d

vid_path = 'sample.mp4'
cmd = ['ffmpeg', '-i', vid_path, '-vn', '-ac', '1', '-ar', '22050', '-f', 'f32le', '-']
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
raw, _ = proc.communicate()
y = np.frombuffer(raw, dtype=np.float32)
sr = 22050
duration_sec = len(y) / sr
duration_ms = int(duration_sec * 1000)

onset_env = librosa.onset.onset_strength(y=y, sr=sr)
tempo, beats = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, trim=False)
bpm = float(tempo[0]) if hasattr(tempo, '__len__') and not isinstance(tempo, (int, float)) else float(tempo)
beat_times = librosa.frames_to_time(beats, sr=sr)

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

hop_len = int(sr / 50.0)
rms = librosa.feature.rms(y=y, hop_length=hop_len)[0]
rms_times = np.arange(len(rms)) * 0.02
rms_interp = interp1d(rms_times, rms, bounds_error=False, fill_value=0.0)

# Automatic calibration
rms_active = rms[rms > 0.005]
p5 = float(np.percentile(rms_active, 5)) if len(rms_active) else 0.02
p95 = float(np.percentile(rms_active, 95)) if len(rms_active) else 0.60

silence_thresh = 0.015 # Below this is silence -> device turns OFF
min_stroke = 0.08     # Softest stroke depth (8% travel, e.g. pos 46-54) for quiet audio
gamma = 1.8           # Power law response for progressive volume feel

events = []
for i in range(len(all_beats) - 1):
    b0 = all_beats[i]
    b1 = all_beats[i+1]
    dt = b1 - b0
    local_rms = float(rms_interp((b0 + b1)/2.0))
    
    if local_rms < silence_thresh:
        # SILENCE -> COMPLETELY OFF
        events.append((b0, 0.0, 'off'))
        continue
        
    rel_energy = np.clip((local_rms - p5) / (p95 - p5 + 1e-4), 0.0, 1.0)
    # Power-law response
    depth = min_stroke + (1.0 - min_stroke) * float(rel_energy ** gamma)
    
    # Subdivisions: only high energy parts get rapid bounce, soft parts get slow single strokes
    if rel_energy > 0.75 and (dt / 4.0) >= 0.13:
        events.append((b0, depth, 'quarter'))
        events.append((b0 + dt*0.25, depth, 'quarter'))
        events.append((b0 + dt*0.50, depth, 'quarter'))
        events.append((b0 + dt*0.75, depth, 'quarter'))
    elif rel_energy > 0.30 and (dt / 2.0) >= 0.13:
        events.append((b0, depth, 'half'))
        events.append((b0 + dt*0.50, depth, 'half'))
    else:
        # Low volume: very soft, slow 1 stroke per beat
        events.append((b0, depth, 'full'))

actions = [{"at": 0, "pos": 0}]
pos_up = True
prev_t = 0.0
prev_pos = 0

for t, depth, mode in events:
    if mode == 'off':
        if prev_pos != 0:
            actions.append({"at": int(round(t * 1000.0)), "pos": 0})
            prev_pos = 0
            prev_t = t
        continue
        
    delta_t = t - prev_t
    if delta_t < 0.130:
        continue
        
    stroke_half = 50.0 * depth
    target_pos = int(round(50.0 + stroke_half if pos_up else 50.0 - stroke_half))
    
    speed = abs(target_pos - prev_pos) / max(0.001, delta_t)
    if speed > 450.0:
        allowed_dp = int(round(450.0 * delta_t))
        target_pos = min(target_pos, prev_pos + allowed_dp) if pos_up else max(target_pos, prev_pos - allowed_dp)
        
    actions.append({"at": int(round(t * 1000.0)), "pos": int(np.clip(target_pos, 0, 100))})
    prev_t = t
    prev_pos = target_pos
    pos_up = not pos_up

actions.append({"at": duration_ms, "pos": 0})

print(f"Total actions: {len(actions)}")
print("\n=== Actions from 0s to 10s (Soft Intro -> Building Up) ===")
for a in actions:
    if a['at'] <= 10000:
        print(f"  at={a['at']:>5}ms ({a['at']/1000.0:>5.2f}s) | pos={a['pos']:>3}")

print("\n=== Actions from 142s to 147s (End -> Silent Off) ===")
for a in actions:
    if a['at'] >= 142000:
        print(f"  at={a['at']:>5}ms ({a['at']/1000.0:>5.2f}s) | pos={a['pos']:>3}")
