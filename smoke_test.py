#!/usr/bin/env python3
"""Automated end-to-end smoke test for eval_server.py and the DSP evaluation pipeline."""

import base64
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

import numpy as np
import soundfile as sf


def generate_test_audio(wav_path: str, sr: int = 22050, duration_sec: float = 12.0):
    """Synthesize a 120 BPM test track with a 2s silent intro and 2s silent outro."""
    n = int(sr * duration_sec)
    t = np.arange(n, dtype=np.float32) / sr
    y = np.zeros(n, dtype=np.float32)

    # Active window from 2.0s to 10.0s at 120 BPM (beat every 0.5s)
    beat_times = np.arange(2.0, 10.0, 0.5)
    rng = np.random.default_rng(42)

    for bt in beat_times:
        start = int(bt * sr)
        # Kick drum (low 60Hz-120Hz exponential sweep)
        kick_len = int(0.14 * sr)
        if start + kick_len < n:
            tk = np.arange(kick_len, dtype=np.float32) / sr
            freq = 120.0 * np.exp(-tk * 18.0) + 48.0
            phase = 2.0 * np.pi * np.cumsum(freq) / sr
            kick = 0.65 * np.sin(phase) * np.exp(-tk * 14.0)
            y[start:start + kick_len] += kick

        # Mid synth chord pulse on beats
        mid_len = int(0.18 * sr)
        if start + mid_len < n:
            tm = np.arange(mid_len, dtype=np.float32) / sr
            mid = 0.25 * (np.sin(2 * np.pi * 440.0 * tm) + 0.6 * np.sin(2 * np.pi * 660.0 * tm))
            mid *= np.exp(-tm * 10.0)
            y[start:start + mid_len] += mid

        # Off-beat hi-hat burst (+0.25s)
        hh_start = int((bt + 0.25) * sr)
        hh_len = int(0.05 * sr)
        if hh_start + hh_len < n:
            th = np.arange(hh_len, dtype=np.float32) / sr
            noise = rng.normal(0, 0.12, hh_len).astype(np.float32)
            # Crude high-pass via diff
            hh = np.diff(noise, prepend=0.0) * np.exp(-th * 45.0)
            y[hh_start:hh_start + hh_len] += hh

    y = np.clip(y, -0.95, 0.95)
    sf.write(wav_path, y, sr, subtype="PCM_16")


def http_req(url: str, method: str = "GET", body: bytes = None, headers: dict = None):
    req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.status, dict(resp.headers), resp.read()


def main():
    port = 18080
    base_url = f"http://127.0.0.1:{port}"
    server_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_server.py")

    proc = subprocess.Popen(
        [sys.executable, server_script, "--host", "127.0.0.1", "--port", str(port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    uploaded_files = []
    try:
        # 1. Wait for /api/health
        ready = False
        for _ in range(40):
            try:
                status, _, raw = http_req(f"{base_url}/api/health")
                if status == 200 and json.loads(raw)["status"] == "ok":
                    ready = True
                    break
            except Exception:
                time.sleep(0.25)
        assert ready, "Server failed to become healthy in time."
        print("[PASS] Server health check")

        # 2. Static UI routes
        for route in ["/", "/static/style.css", "/static/app.js"]:
            st, _, data = http_req(f"{base_url}{route}")
            assert st == 200 and len(data) > 200, f"Static route failed: {route}"
        print("[PASS] Static frontend assets served")

        # 3. Synthesize & upload test WAV + reference funscript
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = os.path.join(tmpdir, "smoke_test_120bpm.wav")
            generate_test_audio(wav_path)
            with open(wav_path, "rb") as f:
                wav_bytes = f.read()

        st, _, up_raw = http_req(
            f"{base_url}/api/upload?filename=smoke_test_120bpm.wav",
            method="POST",
            body=wav_bytes,
            headers={"Content-Type": "application/octet-stream"},
        )
        assert st == 200
        up_info = json.loads(up_raw)
        media_id = up_info["id"]
        uploaded_files.append(os.path.join("uploads", "smoke_test_120bpm.wav"))
        print(f"[PASS] Uploaded test audio: {media_id}")

        # Upload synthetic reference funscript
        ref_fs = {
            "version": "1.0",
            "actions": [{"at": 0, "pos": 0}]
            + [{"at": int(2000 + i * 500), "pos": 90 if i % 2 == 0 else 10} for i in range(16)]
            + [{"at": 12000, "pos": 0}],
        }
        st, _, ref_up_raw = http_req(
            f"{base_url}/api/upload?filename=smoke_test_ref.funscript",
            method="POST",
            body=json.dumps(ref_fs).encode("utf-8"),
            headers={"Content-Type": "application/octet-stream"},
        )
        assert st == 200
        ref_id = json.loads(ref_up_raw)["id"]
        uploaded_files.append(os.path.join("uploads", "smoke_test_ref.funscript"))

        # 4. File listing & existing workspace funscript fetch
        st, _, files_raw = http_req(f"{base_url}/api/files")
        files_data = json.loads(files_raw)
        assert any(m["id"] == media_id for m in files_data["media"])
        assert any(fn["id"] == ref_id for fn in files_data["funscripts"])
        if any(fn["id"] == "output/espresso_final.funscript" for fn in files_data["funscripts"]):
            st_fs, _, fs_raw = http_req(f"{base_url}/api/funscript?file=output/espresso_final.funscript")
            assert st_fs == 200 and len(json.loads(fs_raw)["funscript"]["actions"]) > 10
        print("[PASS] Workspace file listing & funscript fetch")

        # 4b. 404 JSON error on missing file
        try:
            http_req(f"{base_url}/api/analysis?file=nonexistent_file.wav")
            raise AssertionError("Expected 404 for nonexistent file")
        except urllib.error.HTTPError as err:
            assert err.code == 404
        print("[PASS] Error handling returns HTTP 404 JSON for missing files")

        # 5. Audio analysis endpoint
        st, _, an_raw = http_req(f"{base_url}/api/analysis?file={media_id}")
        assert st == 200
        analysis = json.loads(an_raw)
        assert 11.5 <= analysis["duration_sec"] <= 12.5
        assert analysis["bpm"] > 60.0
        assert len(analysis["beats"]) >= 4
        assert "kicks" in analysis and len(analysis["kicks"]) >= 4
        assert "kick_flux" in analysis and len(analysis["kick_flux"]["values"]) > 0
        assert len(analysis["waveform"]["min"]) == len(analysis["waveform"]["max"]) > 0
        mel_bytes = base64.b64decode(analysis["melspec"]["data_u8_b64"])
        assert len(mel_bytes) == analysis["melspec"]["n_mels"] * analysis["melspec"]["n_frames"]
        assert all(b in analysis["bands"] for b in ("low", "mid", "high"))
        print(f"[PASS] Audio analysis (BPM={analysis['bpm']}, beats={len(analysis['beats'])}, kicks={len(analysis['kicks'])})")

        # 6. Ranged audio streaming (206 Partial Content)
        st, hdrs, chunk = http_req(
            f"{base_url}/media/audio?file={media_id}",
            headers={"Range": "bytes=0-1023"},
        )
        assert st == 206 and len(chunk) == 1024
        assert hdrs.get("Accept-Ranges") == "bytes"
        print("[PASS] Ranged audio streaming (HTTP 206)")

        # 7. Generate (Music auto-tuned, Clench auto-tuned, Fixed DSP-only with latency offset)
        configs = [
            ("music-auto", {"style": "music", "auto_tune": True}),
            ("clench-auto", {"style": "clench", "auto_tune": True}),
            ("music-fixed-lat", {"style": "music", "auto_tune": False, "dsp_only": True, "latency_ms": -25.0}),
        ]
        for label, params in configs:
            gen_payload = json.dumps({"file": media_id, "params": params}).encode("utf-8")
            st, _, gen_raw = http_req(
                f"{base_url}/api/generate",
                method="POST",
                body=gen_payload,
                headers={"Content-Type": "application/json"},
            )
            assert st == 200
            gen = json.loads(gen_raw)
            acts = gen["funscript"]["actions"]
            assert len(acts) >= 6
            assert "schedule_id" in gen and "schedule" in gen and "num_kicks" in gen
            assert all(0 <= a["pos"] <= 100 for a in acts)
            assert all(acts[i]["at"] > acts[i - 1]["at"] for i in range(1, len(acts)))
            print(
                f"[PASS] Generate ({label}): {len(acts)} actions, kicks={gen['num_kicks']}, "
                f"mode={gen['engine_mode']} in {gen['generation_time_ms']}ms"
            )

            # 8. Evaluate without reference, then with reference
            eval_no_ref = json.dumps({
                "file": media_id,
                "funscript": gen["funscript"],
                "params": gen["params"],
                "schedule_id": gen["schedule_id"],
            }).encode("utf-8")
            st_nr, _, ev_nr_raw = http_req(
                f"{base_url}/api/evaluate",
                method="POST",
                body=eval_no_ref,
                headers={"Content-Type": "application/json"},
            )
            assert st_nr == 200 and json.loads(ev_nr_raw)["reference"] is None

            eval_payload = json.dumps({
                "file": media_id,
                "funscript": gen["funscript"],
                "params": gen["params"],
                "schedule_id": gen["schedule_id"],
                "reference_file": ref_id,
            }).encode("utf-8")
            st, _, ev_raw = http_req(
                f"{base_url}/api/evaluate",
                method="POST",
                body=eval_payload,
                headers={"Content-Type": "application/json"},
            )
            assert st == 200
            ev = json.loads(ev_raw)
            assert "summary" in ev and "sync_lag" in ev and "dynamics" in ev
            assert "kick_matched" in ev["sync_lag"]
            assert "frequency_bands" in ev and ev["reference"] is not None
            assert ev["dynamics"]["silence_time_pct"] > 15.0
            if label == "music-fixed-lat":
                assert ev["summary"]["median_kick_lag_ms"] < -10.0, f"Expected negative lag for -25ms offset, got {ev['summary']['median_kick_lag_ms']}"
            print(
                f"[PASS] Evaluate ({label}): kick_sync_50ms={ev['summary']['kick_in_sync_50ms_pct']}%, "
                f"kick_med_lag={ev['summary']['median_kick_lag_ms']}ms, "
                f"beat_sync_50ms={ev['summary']['beat_in_sync_50ms_pct']}%, "
                f"silence_gated={ev['dynamics']['silence_gated_pct']}%, "
                f"ref_F1={ev['reference']['alignment']['f1']}"
            )

        print("\nALL SMOKE TESTS PASSED!")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        for fpath in uploaded_files:
            full = os.path.join(os.path.dirname(os.path.abspath(__file__)), fpath)
            if os.path.isfile(full):
                os.remove(full)


if __name__ == "__main__":
    main()
