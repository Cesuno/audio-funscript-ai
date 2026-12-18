(() => {
  "use strict";

  const AUTO_DEFAULTS = {
    curve_power: 1.8,
    min_stroke: 0.08,
    silence_thresh: 0.035,
    accent_ratio: 0.85,
    kick_sensitivity: 1.0,
    kick_boost: 1.0,
    max_speed: 450.0,
    min_interval_ms: 130,
    allow_bounce: true,
  };

  const DEFAULT_PARAMS = {
    style: "music",
    auto_tune: true,
    dsp_only: false,
    tick_amplitude: 8.0,
    tick_center: 50.0,
    pure_tick: false,
    accent_ratio: null,
    curve_power: null,
    min_stroke: null,
    silence_thresh: null,
    kick_sensitivity: null,
    kick_boost: null,
    latency_ms: 0.0,
    max_speed: null,
    min_interval_ms: null,
    allow_bounce: null,
    target_bpm: null,
    window_sec: 60.0,
  };

  const state = {
    currentFile: "",
    analysis: null,
    funscript: null,
    scheduleId: null,
    schedule: null,
    referenceFile: "",
    referenceFunscript: null,
    evaluation: null,
    params: { ...DEFAULT_PARAMS },
    overrides: {},

    // Viewport state (seconds)
    duration: 0,
    viewStart: 0,
    viewEnd: 10,
    playhead: 0,
    isPlaying: false,
    playbackRate: 1.0,
    lagMode: "kick_matched",

    // Hover state
    hoverX: null,
    hoverY: null,

    // Offscreen mel spectrogram cache
    melOffscreen: null,
    melColormap: "magma",

    // Drag tracking
    drag: null,
    minimapDrag: false,
    lagScatterPoints: [],
  };

  // DOM Elements
  const $ = (id) => document.getElementById(id);
  const audioPlayer = $("audioPlayer");
  const timelineCanvas = $("timelineCanvas");
  const minimapCanvas = $("minimapCanvas");
  const timelineTooltip = $("timelineTooltip");
  const emptyState = $("emptyState");

  const statusBadge = $("statusBadge");
  const btnPlayPause = $("btnPlayPause");
  const playIcon = $("playIcon");
  const btnStop = $("btnStop");
  const currentTimeEl = $("currentTime");
  const totalDurationEl = $("totalDuration");
  const bpmBadge = $("bpmBadge");
  const engineBadge = $("engineBadge");

  const mediaSelect = $("mediaSelect");
  const refSelect = $("refSelect");
  const btnGenerate = $("btnGenerate");
  const btnExport = $("btnExport");

  function setStatus(text, kind = "idle") {
    statusBadge.textContent = text;
    statusBadge.className = `status-badge status-${kind}`;
  }

  function formatTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) sec = 0;
    const mins = Math.floor(sec / 60);
    const rem = sec - mins * 60;
    const whole = Math.floor(rem);
    const ms = Math.floor((rem - whole) * 1000);
    return `${String(mins).padStart(2, "0")}:${String(whole).padStart(2, "0")}.${String(ms).padStart(3, "0")}`;
  }

  // =========================================================================
  // Colormaps for Mel-Spectrogram
  // =========================================================================
  function buildColormapLUT(name) {
    const lut = new Uint8ClampedArray(256 * 3);
    for (let i = 0; i < 256; i++) {
      const t = i / 255;
      let r = 0, g = 0, b = 0;
      if (name === "magma") {
        if (t < 0.25) {
          const u = t / 0.25;
          r = u * 70; g = u * 16; b = u * 110;
        } else if (t < 0.55) {
          const u = (t - 0.25) / 0.30;
          r = 70 + u * 125; g = 16 + u * 44; b = 110 + u * 20;
        } else if (t < 0.85) {
          const u = (t - 0.55) / 0.30;
          r = 195 + u * 55; g = 60 + u * 125; b = 130 - u * 60;
        } else {
          const u = (t - 0.85) / 0.15;
          r = 250 + u * 5; g = 185 + u * 67; b = 70 + u * 130;
        }
      } else if (name === "viridis") {
        r = 68 + 185 * Math.pow(t, 2.2);
        g = 1 + 225 * Math.pow(t, 0.85);
        b = 84 + 90 * Math.sin(t * Math.PI);
      } else if (name === "cyan") {
        if (t < 0.5) {
          const u = t / 0.5;
          r = 4; g = u * 140; b = u * 210;
        } else {
          const u = (t - 0.5) / 0.5;
          r = 4 + u * 245; g = 140 + u * 115; b = 210 + u * 45;
        }
      } else {
        r = g = b = t * 245;
      }
      lut[i * 3] = Math.min(255, Math.max(0, r));
      lut[i * 3 + 1] = Math.min(255, Math.max(0, g));
      lut[i * 3 + 2] = Math.min(255, Math.max(0, b));
    }
    return lut;
  }

  function rebuildMelOffscreen() {
    if (!state.analysis || !state.analysis.melspec) {
      state.melOffscreen = null;
      return;
    }
    const mel = state.analysis.melspec;
    const binStr = atob(mel.data_u8_b64);
    const bytes = new Uint8Array(binStr.length);
    for (let i = 0; i < binStr.length; i++) bytes[i] = binStr.charCodeAt(i);

    const w = mel.n_frames;
    const h = mel.n_mels;
    const off = document.createElement("canvas");
    off.width = w;
    off.height = h;
    const octx = off.getContext("2d");
    const img = octx.createImageData(w, h);
    const lut = buildColormapLUT(state.melColormap);

    for (let m = 0; m < h; m++) {
      const dstY = h - 1 - m; // low freq at bottom
      const srcRow = m * w;
      const dstRow = dstY * w * 4;
      for (let f = 0; f < w; f++) {
        const v = bytes[srcRow + f];
        const li = v * 3;
        const di = dstRow + f * 4;
        img.data[di] = lut[li];
        img.data[di + 1] = lut[li + 1];
        img.data[di + 2] = lut[li + 2];
        img.data[di + 3] = v < 12 ? 0 : 215;
      }
    }
    octx.putImageData(img, 0, 0);
    state.melOffscreen = off;
  }

  // =========================================================================
  // API Helpers
  // =========================================================================
  async function apiJson(url, options = {}) {
    const res = await fetch(url, options);
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || `HTTP ${res.status}`);
    }
    return data;
  }

  async function refreshFileLists(selectMediaId = null, selectRefId = null) {
    try {
      const data = await apiJson("/api/files");
      const prevMedia = selectMediaId || mediaSelect.value;
      const prevRef = selectRefId !== null ? selectRefId : refSelect.value;

      mediaSelect.innerHTML = '<option value="">-- Select media file --</option>';
      for (const item of data.media) {
        const opt = document.createElement("option");
        opt.value = item.id;
        opt.textContent = `${item.id} (${(item.size_bytes / (1024 * 1024)).toFixed(1)} MB)`;
        mediaSelect.appendChild(opt);
      }
      if (prevMedia) mediaSelect.value = prevMedia;

      refSelect.innerHTML = '<option value="">-- None --</option>';
      for (const item of data.funscripts) {
        const opt = document.createElement("option");
        opt.value = item.id;
        opt.textContent = item.id;
        refSelect.appendChild(opt);
      }
      if (prevRef) refSelect.value = prevRef;
    } catch (err) {
      setStatus(`File list error: ${err.message}`, "err");
    }
  }

  async function uploadFile(file) {
    setStatus(`Uploading ${file.name}...`, "busy");
    try {
      const res = await fetch(`/api/upload?filename=${encodeURIComponent(file.name)}`, {
        method: "POST",
        headers: { "Content-Type": "application/octet-stream" },
        body: file,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Upload failed");

      if (data.kind === "funscript") {
        await refreshFileLists(null, data.id);
        await loadReferenceFunscript(data.id);
      } else {
        await refreshFileLists(data.id, null);
        await loadMediaFile(data.id);
      }
      setStatus("Uploaded", "ok");
    } catch (err) {
      setStatus(`Upload failed: ${err.message}`, "err");
    }
  }

  async function loadMediaFile(fileId) {
    if (!fileId) return;
    stopPlayback();
    state.currentFile = fileId;
    state.funscript = null;
    state.scheduleId = null;
    state.schedule = null;
    state.evaluation = null;
    btnExport.disabled = true;
    engineBadge.classList.add("hidden");
    setStatus("Analyzing audio & spectrogram...", "busy");

    try {
      const qs = new URLSearchParams({ file: fileId });
      if (state.params.target_bpm) qs.set("target_bpm", String(state.params.target_bpm));
      qs.set("window_sec", String(state.params.window_sec));

      const analysis = await apiJson(`/api/analysis?${qs.toString()}`);
      state.analysis = analysis;
      state.duration = analysis.duration_sec;
      state.viewStart = 0;
      state.viewEnd = Math.min(analysis.duration_sec, Math.max(15, analysis.duration_sec));
      state.playhead = 0;

      rebuildMelOffscreen();
      emptyState.classList.add("hidden");
      totalDurationEl.textContent = formatTime(state.duration);
      currentTimeEl.textContent = formatTime(0);
      bpmBadge.textContent = `BPM: ${analysis.bpm}`;

      audioPlayer.src = `/media/audio?file=${encodeURIComponent(fileId)}`;
      audioPlayer.playbackRate = state.playbackRate;
      btnPlayPause.disabled = false;
      btnStop.disabled = false;
      btnGenerate.disabled = false;

      drawAll();
      await runGenerateAndEvaluate();
    } catch (err) {
      setStatus(`Analysis error: ${err.message}`, "err");
    }
  }

  async function loadReferenceFunscript(fileId) {
    if (!fileId) {
      state.referenceFile = "";
      state.referenceFunscript = null;
      if (state.funscript) await runEvaluateOnly();
      else drawAll();
      return;
    }
    setStatus("Loading reference...", "busy");
    try {
      const data = await apiJson(`/api/funscript?file=${encodeURIComponent(fileId)}`);
      state.referenceFile = fileId;
      state.referenceFunscript = data.funscript;
      if (state.funscript && state.currentFile) {
        await runEvaluateOnly();
      } else {
        setStatus("Reference loaded", "ok");
        drawAll();
      }
    } catch (err) {
      setStatus(`Ref load error: ${err.message}`, "err");
    }
  }

  async function runGenerateAndEvaluate() {
    if (!state.currentFile) return;
    readParamsFromUI();
    setStatus("Generating funscript...", "busy");
    btnGenerate.disabled = true;

    try {
      // Refresh analysis if beat-tracking params changed
      const qs = new URLSearchParams({ file: state.currentFile, window_sec: String(state.params.window_sec) });
      if (state.params.target_bpm) qs.set("target_bpm", String(state.params.target_bpm));
      const analysis = await apiJson(`/api/analysis?${qs.toString()}`);
      if (analysis.bpm !== state.analysis?.bpm || analysis.beats?.length !== state.analysis?.beats?.length) {
        state.analysis = analysis;
        bpmBadge.textContent = `BPM: ${analysis.bpm}`;
      }

      const genRes = await apiJson("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ file: state.currentFile, params: state.params }),
      });
      state.funscript = genRes.funscript;
      state.scheduleId = genRes.schedule_id || null;
      state.schedule = genRes.schedule || null;
      bpmBadge.textContent = `BPM: ${genRes.bpm}`;
      const engShort = genRes.engine_mode.includes("TCN") ? "TCN+DSP" : "Kick DSP";
      const tuneShort = genRes.auto_tune ? `Auto (${genRes.schedule?.segments || 1}seg)` : "Fixed";
      engineBadge.textContent = `${engShort} · ${tuneShort} · ${genRes.num_kicks} kicks`;
      engineBadge.classList.remove("hidden");
      btnExport.disabled = false;

      await runEvaluateOnly(genRes.generation_time_ms);
    } catch (err) {
      setStatus(`Error: ${err.message}`, "err");
    } finally {
      btnGenerate.disabled = false;
    }
  }

  async function runEvaluateOnly(genTimeMs = null) {
    if (!state.currentFile || !state.funscript) return;
    setStatus("Computing evaluation metrics...", "busy");
    try {
      const evalRes = await apiJson("/api/evaluate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          file: state.currentFile,
          funscript: state.funscript,
          params: state.params,
          schedule_id: state.scheduleId,
          reference_funscript: state.referenceFunscript,
        }),
      });
      state.evaluation = evalRes;
      const suffix = genTimeMs !== null ? ` (${genTimeMs}ms)` : "";
      setStatus(`Ready${suffix}`, "ok");
      updateAnalyticsDOM();
      drawAll();
    } catch (err) {
      setStatus(`Eval error: ${err.message}`, "err");
    }
  }

  // =========================================================================
  // Parameter Controls Binding
  // =========================================================================
  const AUTO_SLIDERS = [
    ["paramCurvePower", "valCurvePower", "curve_power", 2],
    ["paramMinStroke", "valMinStroke", "min_stroke", 2],
    ["paramSilenceThresh", "valSilenceThresh", "silence_thresh", 3],
    ["paramAccentRatio", "valAccentRatio", "accent_ratio", 2],
    ["paramKickSensitivity", "valKickSensitivity", "kick_sensitivity", 2],
    ["paramKickBoost", "valKickBoost", "kick_boost", 2],
    ["paramMaxSpeed", "valMaxSpeed", "max_speed", 0],
    ["paramMinInterval", "valMinInterval", "min_interval_ms", 0],
  ];

  function refreshOverrideLabels() {
    const auto = $("paramAutoTune").checked;
    for (const [inpId, valId, key, dec] of AUTO_SLIDERS) {
      const pinned = Boolean(state.overrides[key]);
      const pinBtn = document.querySelector(`[data-clear-override="${key}"]`);
      if (auto && !pinned) {
        $(valId).textContent = "Auto";
        if (pinBtn) pinBtn.classList.add("hidden");
      } else {
        const v = parseFloat($(inpId).value);
        $(valId).textContent = dec === 0 ? String(Math.round(v)) : v.toFixed(dec);
        if (pinBtn) pinBtn.classList.toggle("hidden", !auto);
      }
    }
    const bounceBtn = $("btnAutoBounce");
    if (bounceBtn) bounceBtn.classList.toggle("hidden", !auto || !state.overrides.allow_bounce);
  }

  function readParamsFromUI() {
    const style = document.querySelector('input[name="style"]:checked').value;
    const autoTune = $("paramAutoTune").checked;
    const rawBpm = $("paramTargetBpm").value.trim();

    const optVal = (inpId, key, isInt = false) => {
      if (autoTune && !state.overrides[key]) return null;
      const v = parseFloat($(inpId).value);
      return isInt ? Math.round(v) : v;
    };

    state.params = {
      style,
      auto_tune: autoTune,
      dsp_only: $("paramDspOnly").checked,
      tick_amplitude: parseFloat($("paramTickAmplitude").value),
      tick_center: parseFloat($("paramTickCenter").value),
      pure_tick: $("paramPureTick").checked,
      accent_ratio: optVal("paramAccentRatio", "accent_ratio"),
      curve_power: optVal("paramCurvePower", "curve_power"),
      min_stroke: optVal("paramMinStroke", "min_stroke"),
      silence_thresh: optVal("paramSilenceThresh", "silence_thresh"),
      kick_sensitivity: optVal("paramKickSensitivity", "kick_sensitivity"),
      kick_boost: optVal("paramKickBoost", "kick_boost"),
      latency_ms: parseFloat($("paramLatencyMs").value) || 0.0,
      max_speed: optVal("paramMaxSpeed", "max_speed"),
      min_interval_ms: optVal("paramMinInterval", "min_interval_ms", true),
      allow_bounce: (autoTune && !state.overrides.allow_bounce) ? null : $("paramAllowBounce").checked,
      target_bpm: rawBpm ? parseFloat(rawBpm) : null,
      window_sec: parseFloat($("paramWindowSec").value) || 60.0,
    };
  }

  function syncUIWithParams(p) {
    document.querySelector(`input[name="style"][value="${p.style === "cock_hero" ? "clench" : p.style}"]`).checked = true;
    $("paramAutoTune").checked = p.auto_tune !== false;
    $("paramDspOnly").checked = Boolean(p.dsp_only);

    state.overrides = {};
    for (const [inpId, , key] of AUTO_SLIDERS) {
      if (p[key] !== null && p[key] !== undefined) {
        $(inpId).value = p[key];
        state.overrides[key] = true;
      } else {
        $(inpId).value = AUTO_DEFAULTS[key];
      }
    }
    if (p.allow_bounce !== null && p.allow_bounce !== undefined) {
      $("paramAllowBounce").checked = Boolean(p.allow_bounce);
      state.overrides.allow_bounce = true;
    } else {
      $("paramAllowBounce").checked = AUTO_DEFAULTS.allow_bounce;
    }

    $("paramTickAmplitude").value = p.tick_amplitude;
    $("valTickAmplitude").textContent = p.tick_amplitude.toFixed(1);
    $("paramTickCenter").value = p.tick_center;
    $("valTickCenter").textContent = p.tick_center.toFixed(1);
    $("paramPureTick").checked = p.pure_tick;
    $("paramLatencyMs").value = p.latency_ms || 0.0;
    $("valLatencyMs").textContent = String(Math.round(p.latency_ms || 0));

    $("paramTargetBpm").value = p.target_bpm ?? "";
    $("paramWindowSec").value = p.window_sec;
    refreshOverrideLabels();
    updateStyleVisibility();
  }

  function updateStyleVisibility() {
    const isClench = document.querySelector('input[name="style"]:checked').value !== "music";
    $("musicParamsGroup").classList.toggle("hidden", isClench);
    $("clenchParamsGroup").classList.toggle("hidden", !isClench);
  }

  function bindSliders() {
    for (const [inpId, , key] of AUTO_SLIDERS) {
      $(inpId).addEventListener("input", () => {
        state.overrides[key] = true;
        refreshOverrideLabels();
        if (inpId === "paramSilenceThresh") drawTimeline();
      });
    }
    const fixedSliders = [
      ["paramTickAmplitude", "valTickAmplitude", 1],
      ["paramTickCenter", "valTickCenter", 1],
      ["paramLatencyMs", "valLatencyMs", 0],
    ];
    for (const [inpId, valId, dec] of fixedSliders) {
      $(inpId).addEventListener("input", () => {
        const v = parseFloat($(inpId).value);
        $(valId).textContent = dec === 0 ? String(Math.round(v)) : v.toFixed(dec);
      });
    }
    $("paramAllowBounce").addEventListener("change", () => {
      state.overrides.allow_bounce = true;
      refreshOverrideLabels();
    });
    $("paramAutoTune").addEventListener("change", refreshOverrideLabels);

    document.querySelectorAll("[data-clear-override]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.dataset.clearOverride;
        delete state.overrides[key];
        const match = AUTO_SLIDERS.find((s) => s[2] === key);
        if (match) $(match[0]).value = AUTO_DEFAULTS[key];
        if (key === "allow_bounce") $("paramAllowBounce").checked = AUTO_DEFAULTS.allow_bounce;
        refreshOverrideLabels();
        if (key === "silence_thresh") drawTimeline();
      });
    });

    document.querySelectorAll('input[name="style"]').forEach((el) => {
      el.addEventListener("change", updateStyleVisibility);
    });
    $("btnResetParams").addEventListener("click", () => {
      state.params = { ...DEFAULT_PARAMS };
      syncUIWithParams(state.params);
      drawTimeline();
    });
  }

  // =========================================================================
  // Canvas Sizing Helper (HiDPI)
  // =========================================================================
  function fitCanvas(canvas) {
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, Math.floor(rect.width));
    const h = Math.max(1, Math.floor(rect.height));
    if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function lowerBound(arr, target, getter) {
    let lo = 0, hi = arr.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (getter(arr[mid]) < target) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  }

  // =========================================================================
  // Master Synchronized Timeline Rendering
  // =========================================================================
  function drawMinimap() {
    const { ctx, w, h } = fitCanvas(minimapCanvas);
    ctx.clearRect(0, 0, w, h);
    if (!state.analysis || state.duration <= 0) return;

    const wf = state.analysis.waveform;
    const dur = state.duration;
    const midY = h * 0.5;

    // Waveform preview
    ctx.fillStyle = "rgba(100, 116, 139, 0.45)";
    const nBins = wf.max.length;
    const step = Math.max(1, Math.floor(nBins / w));
    for (let i = 0; i < nBins; i += step) {
      const t = i * wf.dt_sec;
      const x = (t / dur) * w;
      const yTop = midY - wf.max[i] * midY * 0.9;
      const yBot = midY - wf.min[i] * midY * 0.9;
      ctx.fillRect(x, yTop, Math.max(1, (step * wf.dt_sec / dur) * w), Math.max(1, yBot - yTop));
    }

    // Funscript outline
    if (state.funscript && state.funscript.actions.length > 1) {
      const acts = state.funscript.actions;
      ctx.strokeStyle = "rgba(56, 189, 248, 0.8)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      const actStep = Math.max(1, Math.floor(acts.length / w));
      for (let i = 0; i < acts.length; i += actStep) {
        const x = ((acts[i].at / 1000) / dur) * w;
        const y = h - 3 - (acts[i].pos / 100) * (h - 6);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }

    // Viewport window rectangle
    const x0 = (state.viewStart / dur) * w;
    const x1 = (state.viewEnd / dur) * w;
    ctx.fillStyle = "rgba(56, 189, 248, 0.16)";
    ctx.fillRect(x0, 0, Math.max(4, x1 - x0), h);
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(x0 + 0.5, 0.5, Math.max(4, x1 - x0) - 1, h - 1);

    // Playhead
    const px = (state.playhead / dur) * w;
    ctx.strokeStyle = "#f43f5e";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, h);
    ctx.stroke();
  }

  function drawTimeline() {
    const { ctx, w, h } = fitCanvas(timelineCanvas);
    ctx.clearRect(0, 0, w, h);
    if (!state.analysis || state.duration <= 0) return;

    const padTop = 22;
    const padBottom = 18;
    const padLeft = 34;
    const padRight = 8;
    const plotW = Math.max(10, w - padLeft - padRight);
    const plotH = Math.max(20, h - padTop - padBottom);

    const vStart = state.viewStart;
    const vEnd = state.viewEnd;
    const vSpan = Math.max(0.1, vEnd - vStart);
    const timeToX = (t) => padLeft + ((t - vStart) / vSpan) * plotW;
    const posToY = (pos) => padTop + (1 - pos / 100) * plotH;

    // 1. Layer 1: Time Grid + Position Y Axis
    ctx.save();
    ctx.strokeStyle = "rgba(51, 65, 85, 0.45)";
    ctx.fillStyle = "#64748b";
    ctx.font = "10px JetBrains Mono, monospace";
    ctx.lineWidth = 1;

    // Horizontal pos lines (0, 25, 50, 75, 100)
    for (const p of [0, 25, 50, 75, 100]) {
      const y = Math.round(posToY(p)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(padLeft, y);
      ctx.lineTo(padLeft + plotW, y);
      ctx.stroke();
      ctx.fillText(String(p), 6, y + 3);
    }

    // Dynamic time tick spacing
    const rawStep = vSpan / 10;
    const niceSteps = [0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300];
    const tickStep = niceSteps.find((s) => s >= rawStep) || 300;
    const firstTick = Math.ceil(vStart / tickStep) * tickStep;
    for (let t = firstTick; t <= vEnd; t += tickStep) {
      const x = Math.round(timeToX(t)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(x, padTop);
      ctx.lineTo(x, padTop + plotH);
      ctx.stroke();
      const label = tickStep < 1 ? t.toFixed(1) + "s" : formatTime(t).slice(0, 5);
      ctx.fillText(label, x + 3, padTop - 6);
    }
    ctx.restore();

    // Clip to plot area for data layers
    ctx.save();
    ctx.beginPath();
    ctx.rect(padLeft, padTop, plotW, plotH);
    ctx.clip();

    // 2. Layer 2: Mel-Spectrogram Heatmap
    if ($("layerMelspec").checked && state.melOffscreen && state.analysis.melspec) {
      const mel = state.analysis.melspec;
      const sx0 = Math.max(0, vStart / mel.dt_sec);
      const sx1 = Math.min(mel.n_frames, vEnd / mel.dt_sec);
      if (sx1 > sx0) {
        const dx0 = timeToX(sx0 * mel.dt_sec);
        const dx1 = timeToX(sx1 * mel.dt_sec);
        ctx.save();
        ctx.globalAlpha = 0.65;
        ctx.imageSmoothingEnabled = true;
        ctx.drawImage(
          state.melOffscreen,
          sx0, 0, sx1 - sx0, mel.n_mels,
          dx0, padTop, dx1 - dx0, plotH
        );
        ctx.restore();
      }
    }

    // 3. Layer 3: Waveform + Dual-color RMS Envelope
    if ($("layerWaveform").checked) {
      const wf = state.analysis.waveform;
      const i0 = Math.max(0, Math.floor(vStart / wf.dt_sec));
      const i1 = Math.min(wf.max.length - 1, Math.ceil(vEnd / wf.dt_sec));
      const midY = padTop + plotH * 0.5;
      const ampH = plotH * 0.42;
      const count = i1 - i0 + 1;
      const stride = Math.max(1, Math.floor(count / (plotW * 1.5)));

      ctx.fillStyle = "rgba(148, 163, 184, 0.35)";
      for (let i = i0; i <= i1; i += stride) {
        let mn = 1, mx = -1;
        for (let k = 0; k < stride && i + k <= i1; k++) {
          if (wf.min[i + k] < mn) mn = wf.min[i + k];
          if (wf.max[i + k] > mx) mx = wf.max[i + k];
        }
        const x = timeToX(i * wf.dt_sec);
        const bw = Math.max(1, (stride * wf.dt_sec / vSpan) * plotW);
        const y1 = midY - mx * ampH;
        const y2 = midY - mn * ampH;
        ctx.fillRect(x, y1, bw, Math.max(1, y2 - y1));
      }

      // Dual-color RMS envelope along bottom/mid (supports auto-tuned silence curve)
      const rms = state.analysis.rms;
      const silCurve = (state.schedule?.silence_curve && $("paramAutoTune").checked && !state.overrides.silence_thresh)
        ? state.schedule.silence_curve
        : null;
      const silScalar = (state.evaluation?.dynamics?.silence_thresh ?? parseFloat($("paramSilenceThresh").value)) || 0.035;
      const getSilAt = (tSec) => {
        if (!silCurve || !silCurve.length) return silScalar;
        const si = Math.min(silCurve.length - 1, Math.max(0, Math.round(tSec / state.schedule.dt_sec)));
        return silCurve[si];
      };
      const maxRmsScale = Math.max(rms.p95 * 1.25, silScalar * 2.0, 0.15);
      const r0 = Math.max(0, Math.floor(vStart / rms.dt_sec));
      const r1 = Math.min(rms.values.length - 1, Math.ceil(vEnd / rms.dt_sec));
      const rStride = Math.max(1, Math.floor((r1 - r0 + 1) / (plotW * 1.5)));

      for (let i = r0; i < r1; i += rStride) {
        const tCur = i * rms.dt_sec;
        const val = rms.values[i];
        const nextVal = rms.values[Math.min(r1, i + rStride)];
        const x1 = timeToX(tCur);
        const x2 = timeToX((i + rStride) * rms.dt_sec);
        const y1 = padTop + plotH - Math.min(1, val / maxRmsScale) * (plotH * 0.45);
        const y2 = padTop + plotH - Math.min(1, nextVal / maxRmsScale) * (plotH * 0.45);
        ctx.strokeStyle = val >= getSilAt(tCur) ? "rgba(52, 211, 153, 0.85)" : "rgba(251, 113, 133, 0.75)";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();
      }

      // Silence threshold guide (time-varying if auto-tuned, else flat)
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = "rgba(251, 113, 133, 0.5)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      if (silCurve && silCurve.length) {
        for (let i = r0; i <= r1; i += Math.max(1, rStride)) {
          const tCur = i * rms.dt_sec;
          const sy = padTop + plotH - Math.min(1, getSilAt(tCur) / maxRmsScale) * (plotH * 0.45);
          if (i === r0) ctx.moveTo(timeToX(tCur), sy);
          else ctx.lineTo(timeToX(tCur), sy);
        }
      } else {
        const silY = padTop + plotH - Math.min(1, silScalar / maxRmsScale) * (plotH * 0.45);
        ctx.moveTo(padLeft, silY);
        ctx.lineTo(padLeft + plotW, silY);
      }
      ctx.stroke();
      ctx.restore();
    }

    // 4. Layer 4: Kick Events, Beat Ticks (Confidence-coded) & Onsets
    if ($("layerKicks").checked && state.analysis.kicks) {
      const kicks = state.analysis.kicks;
      let ki = lowerBound(kicks, vStart, (k) => k.time);
      for (; ki < kicks.length && kicks[ki].time <= vEnd; ki++) {
        const k = kicks[ki];
        const x = timeToX(k.time);
        const markerH = Math.max(12, k.strength * plotH * 0.25);
        ctx.strokeStyle = `rgba(249, 115, 22, ${0.4 + k.strength * 0.55})`;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(x, padTop + plotH);
        ctx.lineTo(x, padTop + plotH - markerH);
        ctx.stroke();
        ctx.fillStyle = "#fb923c";
        ctx.beginPath();
        ctx.arc(x, padTop + plotH - 3, 2.2, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    if ($("layerBeats").checked && state.analysis.beats) {
      const beats = state.analysis.beats;
      let bi = lowerBound(beats, vStart, (b) => b.time);
      for (; bi < beats.length && beats[bi].time <= vEnd; bi++) {
        const b = beats[bi];
        const x = timeToX(b.time);
        const conf = b.confidence;
        // Interpolate amber (low conf) -> emerald/cyan (high conf)
        const r = Math.round(251 - conf * 200);
        const g = Math.round(191 + conf * 30);
        const bv = Math.round(36 + conf * 180);
        ctx.strokeStyle = `rgba(${r}, ${g}, ${bv}, ${0.35 + conf * 0.45})`;
        ctx.lineWidth = conf > 0.7 ? 1.5 : 1;
        ctx.beginPath();
        ctx.moveTo(x, padTop);
        ctx.lineTo(x, padTop + plotH);
        ctx.stroke();
      }
    }

    if ($("layerOnsets").checked && state.analysis.onsets) {
      const onsets = state.analysis.onsets;
      let oi = lowerBound(onsets, vStart, (t) => t);
      ctx.fillStyle = "rgba(167, 139, 250, 0.85)";
      ctx.strokeStyle = "rgba(167, 139, 250, 0.35)";
      ctx.lineWidth = 1;
      for (; oi < onsets.length && onsets[oi] <= vEnd; oi++) {
        const x = timeToX(onsets[oi]);
        ctx.beginPath();
        ctx.moveTo(x - 3, padTop);
        ctx.lineTo(x + 3, padTop);
        ctx.lineTo(x, padTop + 6);
        ctx.closePath();
        ctx.fill();
      }
    }

    // 5. Layer 5: Sync Lag Delta Vectors (follows selected Kick or Beat lag mode)
    const vecSourceKey = state.lagMode === "kick_matched" ? "kick_matched" : "beat_matched";
    if ($("layerLagVectors").checked && state.evaluation?.sync_lag?.[vecSourceKey]?.vectors) {
      const vecs = state.evaluation.sync_lag[vecSourceKey].vectors;
      let vi = lowerBound(vecs, vStart - 0.3, (v) => v.beat_time);
      for (; vi < vecs.length && vecs[vi].beat_time <= vEnd + 0.3; vi++) {
        const v = vecs[vi];
        const x1 = timeToX(v.beat_time);
        const x2 = timeToX(v.turn_time);
        const absLag = Math.abs(v.lag_ms);
        const color = absLag <= 25 ? "#34d399" : absLag <= 50 ? "#fbbf24" : "#fb7185";
        const y = padTop + 14;
        ctx.strokeStyle = color;
        ctx.fillStyle = color;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(x1, y);
        ctx.lineTo(x2, y);
        ctx.stroke();
        // Endpoint dot at turnaround
        ctx.beginPath();
        ctx.arc(x2, y, 2.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // 6. Layer 6: Reference Funscript Overlay
    if ($("layerReference").checked && state.referenceFunscript?.actions?.length > 1) {
      drawFunscriptCurve(ctx, state.referenceFunscript.actions, vStart, vEnd, timeToX, posToY, {
        color: "#fbbf24",
        lineWidth: 1.8,
        dashed: [6, 4],
        drawNodes: vSpan < 25,
      });
    }

    // 7. Layer 7: Generated Funscript Curve
    if ($("layerGenerated").checked && state.funscript?.actions?.length > 1) {
      drawFunscriptCurve(ctx, state.funscript.actions, vStart, vEnd, timeToX, posToY, {
        color: "#38bdf8",
        lineWidth: 2.2,
        dashed: null,
        drawNodes: vSpan < 35,
      });
    }

    // 8. Layer 8: Playhead & Hover Crosshair
    if (state.playhead >= vStart && state.playhead <= vEnd) {
      const px = timeToX(state.playhead);
      ctx.strokeStyle = "#f43f5e";
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(px, padTop);
      ctx.lineTo(px, padTop + plotH);
      ctx.stroke();

      ctx.fillStyle = "#f43f5e";
      ctx.beginPath();
      ctx.moveTo(px - 5, padTop);
      ctx.lineTo(px + 5, padTop);
      ctx.lineTo(px, padTop + 7);
      ctx.closePath();
      ctx.fill();
    }

    if (state.hoverX !== null && state.hoverX >= padLeft && state.hoverX <= padLeft + plotW) {
      ctx.strokeStyle = "rgba(226, 232, 240, 0.35)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(state.hoverX, padTop);
      ctx.lineTo(state.hoverX, padTop + plotH);
      ctx.stroke();
    }

    ctx.restore();
  }

  function drawFunscriptCurve(ctx, actions, vStart, vEnd, timeToX, posToY, opts) {
    let i0 = Math.max(0, lowerBound(actions, vStart * 1000, (a) => a.at) - 1);
    let i1 = Math.min(actions.length - 1, lowerBound(actions, vEnd * 1000, (a) => a.at) + 1);
    if (i1 <= i0) return;

    ctx.save();
    ctx.strokeStyle = opts.color;
    ctx.lineWidth = opts.lineWidth;
    if (opts.dashed) ctx.setLineDash(opts.dashed);

    const step = Math.max(1, Math.floor((i1 - i0) / 3000));
    ctx.beginPath();
    for (let i = i0; i <= i1; i += step) {
      const x = timeToX(actions[i].at / 1000);
      const y = posToY(actions[i].pos);
      if (i === i0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    if (step > 1 && i1 % step !== 0) {
      ctx.lineTo(timeToX(actions[i1].at / 1000), posToY(actions[i1].pos));
    }
    ctx.stroke();

    if (opts.drawNodes && step === 1 && (i1 - i0) < 400) {
      ctx.setLineDash([]);
      ctx.fillStyle = opts.color;
      for (let i = i0; i <= i1; i++) {
        const x = timeToX(actions[i].at / 1000);
        const y = posToY(actions[i].pos);
        ctx.beginPath();
        ctx.arc(x, y, 2.7, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.restore();
  }

  // =========================================================================
  // Analytics Charts Rendering
  // =========================================================================
  function drawAnalyticsCharts() {
    if (!state.evaluation) return;
    drawLagHistogram();
    drawLagScatter();
    drawDynAmpScatter();
    drawDynVelScatter();
    drawBandFluxChart();
    drawSpeedComparison();
  }

  function drawLagHistogram() {
    const canvas = $("lagHistCanvas");
    const { ctx, w, h } = fitCanvas(canvas);
    ctx.clearRect(0, 0, w, h);

    const lagData = state.evaluation?.sync_lag?.[state.lagMode];
    if (!lagData || !lagData.histogram || !lagData.histogram.counts.length) {
      drawChartPlaceholder(ctx, w, h, "No matched lag samples");
      return;
    }

    const { edges, counts, fit_x, fit_y } = lagData.histogram;
    const pad = { l: 38, r: 12, t: 14, b: 24 };
    const pw = Math.max(10, w - pad.l - pad.r);
    const ph = Math.max(10, h - pad.t - pad.b);
    const maxCount = Math.max(1, ...counts, ...fit_y) * 1.1;

    const xOf = (ms) => pad.l + ((ms + 150) / 300) * pw;
    const yOf = (c) => pad.t + ph - (c / maxCount) * ph;

    // ±25ms and ±50ms bands
    ctx.fillStyle = "rgba(52, 211, 153, 0.08)";
    ctx.fillRect(xOf(-25), pad.t, xOf(25) - xOf(-25), ph);
    ctx.fillStyle = "rgba(251, 191, 36, 0.05)";
    ctx.fillRect(xOf(-50), pad.t, xOf(-25) - xOf(-50), ph);
    ctx.fillRect(xOf(25), pad.t, xOf(50) - xOf(25), ph);

    // Bars
    for (let i = 0; i < counts.length; i++) {
      const x1 = xOf(edges[i]);
      const x2 = xOf(edges[i + 1]);
      const mid = (edges[i] + edges[i + 1]) * 0.5;
      const barH = (counts[i] / maxCount) * ph;
      ctx.fillStyle = Math.abs(mid) <= 25 ? "rgba(52, 211, 153, 0.72)"
        : Math.abs(mid) <= 50 ? "rgba(251, 191, 36, 0.72)"
        : "rgba(251, 113, 133, 0.72)";
      ctx.fillRect(x1 + 1, pad.t + ph - barH, Math.max(1, x2 - x1 - 2), barH);
    }

    // Normal distribution fit overlay
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < fit_x.length; i++) {
      const x = xOf(fit_x[i]);
      const y = yOf(fit_y[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Axes & Labels
    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(xOf(0), pad.t);
    ctx.lineTo(xOf(0), pad.t + ph);
    ctx.moveTo(pad.l, pad.t + ph);
    ctx.lineTo(pad.l + pw, pad.t + ph);
    ctx.stroke();

    ctx.fillStyle = "#8b9bb4";
    ctx.font = "10px JetBrains Mono, monospace";
    for (const ms of [-150, -50, 0, 50, 150]) {
      ctx.fillText(`${ms}ms`, xOf(ms) - 12, pad.t + ph + 14);
    }
    ctx.fillText(String(Math.round(maxCount)), 6, pad.t + 10);
  }

  function drawLagScatter() {
    const canvas = $("lagScatterCanvas");
    const { ctx, w, h } = fitCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    state.lagScatterPoints = [];

    const lagData = state.evaluation?.sync_lag?.[state.lagMode];
    const pts = lagData?.scatter || [];
    if (!pts.length) {
      drawChartPlaceholder(ctx, w, h, "No lag scatter points");
      return;
    }

    const pad = { l: 42, r: 12, t: 14, b: 24 };
    const pw = Math.max(10, w - pad.l - pad.r);
    const ph = Math.max(10, h - pad.t - pad.b);
    const dur = Math.max(1, state.duration);
    const maxAbs = Math.max(60, ...pts.map((p) => Math.abs(p.lag_ms))) * 1.1;
    const clampedMax = Math.min(250, maxAbs);

    const xOf = (t) => pad.l + (t / dur) * pw;
    const yOf = (ms) => pad.t + ph * 0.5 - (Math.max(-clampedMax, Math.min(clampedMax, ms)) / clampedMax) * (ph * 0.48);

    // Zero line & ±25ms lines
    ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
    ctx.beginPath();
    ctx.moveTo(pad.l, yOf(0));
    ctx.lineTo(pad.l + pw, yOf(0));
    ctx.stroke();

    ctx.save();
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = "rgba(52, 211, 153, 0.3)";
    for (const b of [-25, 25]) {
      ctx.beginPath();
      ctx.moveTo(pad.l, yOf(b));
      ctx.lineTo(pad.l + pw, yOf(b));
      ctx.stroke();
    }
    ctx.restore();

    for (const p of pts) {
      const x = xOf(p.time);
      const y = yOf(p.lag_ms);
      const a = Math.abs(p.lag_ms);
      ctx.fillStyle = a <= 25 ? "rgba(52, 211, 153, 0.78)"
        : a <= 50 ? "rgba(251, 191, 36, 0.78)"
        : "rgba(251, 113, 133, 0.85)";
      ctx.beginPath();
      ctx.arc(x, y, 2.3, 0, Math.PI * 2);
      ctx.fill();
      state.lagScatterPoints.push({ x, y, time: p.time });
    }

    ctx.fillStyle = "#8b9bb4";
    ctx.font = "10px JetBrains Mono, monospace";
    ctx.fillText(`+${Math.round(clampedMax)}`, 4, pad.t + 10);
    ctx.fillText("0ms", 6, yOf(0) + 3);
    ctx.fillText(`-${Math.round(clampedMax)}`, 4, pad.t + ph);
    ctx.fillText("0s", pad.l, pad.t + ph + 14);
    ctx.fillText(formatTime(dur).slice(0, 5), pad.l + pw - 32, pad.t + ph + 14);
  }

  function drawDynAmpScatter() {
    const canvas = $("dynAmpCanvas");
    const { ctx, w, h } = fitCanvas(canvas);
    ctx.clearRect(0, 0, w, h);

    const dyn = state.evaluation?.dynamics;
    if (!dyn || !dyn.scatter?.length) {
      drawChartPlaceholder(ctx, w, h, "Generate a funscript to view dynamic response");
      return;
    }

    const pad = { l: 38, r: 12, t: 14, b: 24 };
    const pw = Math.max(10, w - pad.l - pad.r);
    const ph = Math.max(10, h - pad.t - pad.b);
    const maxRms = Math.max(dyn.p95 * 1.15, ...dyn.scatter.map((s) => s.rms), 0.1);

    const xOf = (r) => pad.l + Math.min(1, r / maxRms) * pw;
    const yOf = (tr) => pad.t + ph - (Math.min(100, Math.max(0, tr)) / 100) * ph;

    // Grid
    ctx.strokeStyle = "rgba(51, 65, 85, 0.45)";
    for (const v of [0, 25, 50, 75, 100]) {
      ctx.beginPath();
      ctx.moveTo(pad.l, yOf(v));
      ctx.lineTo(pad.l + pw, yOf(v));
      ctx.stroke();
    }

    // Scatter points
    ctx.fillStyle = "rgba(56, 189, 248, 0.45)";
    for (const s of dyn.scatter) {
      ctx.beginPath();
      ctx.arc(xOf(s.rms), yOf(s.travel), 2.2, 0, Math.PI * 2);
      ctx.fill();
    }

    // Theoretical curve overlay
    if (dyn.theoretical_curve?.length) {
      ctx.strokeStyle = "#fbbf24";
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      dyn.theoretical_curve.forEach((pt, idx) => {
        const x = xOf(pt.rms);
        const y = yOf(pt.expected_travel);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }

    ctx.fillStyle = "#8b9bb4";
    ctx.font = "10px JetBrains Mono, monospace";
    ctx.fillText("100", 6, yOf(100) + 6);
    ctx.fillText("50", 10, yOf(50) + 3);
    ctx.fillText("0", 16, yOf(0));
    ctx.fillText(`RMS (p5=${dyn.p5.toFixed(3)} .. p95=${dyn.p95.toFixed(3)})`, pad.l, pad.t + ph + 14);
  }

  function drawDynVelScatter() {
    const canvas = $("dynVelCanvas");
    const { ctx, w, h } = fitCanvas(canvas);
    ctx.clearRect(0, 0, w, h);

    const dyn = state.evaluation?.dynamics;
    if (!dyn || !dyn.scatter?.length) {
      drawChartPlaceholder(ctx, w, h, "Generate a funscript to view velocity modulation");
      return;
    }

    const pad = { l: 42, r: 12, t: 14, b: 24 };
    const pw = Math.max(10, w - pad.l - pad.r);
    const ph = Math.max(10, h - pad.t - pad.b);
    const effMaxSpeed = dyn.max_speed_eff || 450;
    const maxRms = Math.max(dyn.p95 * 1.15, ...dyn.scatter.map((s) => s.rms), 0.1);
    const maxVel = Math.max(effMaxSpeed * 1.05, ...dyn.scatter.map((s) => s.velocity), 100);

    const xOf = (r) => pad.l + Math.min(1, r / maxRms) * pw;
    const yOf = (v) => pad.t + ph - Math.min(1, v / maxVel) * ph;

    // Max speed limit line
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "rgba(251, 113, 133, 0.55)";
    ctx.beginPath();
    ctx.moveTo(pad.l, yOf(effMaxSpeed));
    ctx.lineTo(pad.l + pw, yOf(effMaxSpeed));
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = "rgba(52, 211, 153, 0.5)";
    for (const s of dyn.scatter) {
      ctx.beginPath();
      ctx.arc(xOf(s.rms), yOf(s.velocity), 2.2, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.fillStyle = "#8b9bb4";
    ctx.font = "10px JetBrains Mono, monospace";
    ctx.fillText(`${Math.round(maxVel)}`, 4, pad.t + 10);
    ctx.fillText("0", 18, pad.t + ph);
    ctx.fillText("Audio RMS", pad.l + pw - 60, pad.t + ph + 14);
  }

  function drawBandFluxChart() {
    const canvas = $("bandFluxCanvas");
    const { ctx, w, h } = fitCanvas(canvas);
    ctx.clearRect(0, 0, w, h);

    if (!state.analysis?.bands || !state.evaluation?.frequency_bands) {
      drawChartPlaceholder(ctx, w, h, "Generate a funscript to inspect frequency band sensitivity");
      return;
    }

    const followZoom = $("chkBandFollowZoom").checked;
    const vStart = followZoom ? state.viewStart : 0;
    const vEnd = followZoom ? state.viewEnd : state.duration;
    const vSpan = Math.max(0.1, vEnd - vStart);

    const pad = { l: 42, r: 12, t: 18, b: 22 };
    const pw = Math.max(10, w - pad.l - pad.r);
    const ph = Math.max(10, h - pad.t - pad.b);
    const xOf = (t) => pad.l + ((t - vStart) / vSpan) * pw;

    const bands = state.analysis.bands;
    const fb = state.evaluation.frequency_bands;

    // 3 stacked rows for Low / Mid / High + Cadence overlay
    const rowH = ph / 3;
    const specs = [
      { label: "Low 20-250Hz", arr: bands.low.flux, color: "#38bdf8", top: pad.t },
      { label: "Mid 250-4kHz", arr: bands.mid.flux, color: "#34d399", top: pad.t + rowH },
      { label: "High 4k-8kHz", arr: bands.high.flux, color: "#a78bfa", top: pad.t + rowH * 2 },
    ];

    const maxCad = Math.max(2, ...fb.cadence);
    for (const sp of specs) {
      ctx.strokeStyle = "rgba(51, 65, 85, 0.5)";
      ctx.strokeRect(pad.l, sp.top, pw, rowH - 4);

      const i0 = Math.max(0, Math.floor(vStart / bands.dt_sec));
      const i1 = Math.min(sp.arr.length - 1, Math.ceil(vEnd / bands.dt_sec));
      const stride = Math.max(1, Math.floor((i1 - i0 + 1) / (pw * 1.5)));

      ctx.strokeStyle = sp.color;
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      for (let i = i0; i <= i1; i += stride) {
        const x = xOf(i * bands.dt_sec);
        const y = sp.top + (rowH - 6) - Math.min(1, sp.arr[i]) * (rowH - 12);
        if (i === i0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      // Overlay cadence in amber on each band lane for visual comparison
      const c0 = Math.max(0, Math.floor(vStart / fb.dt_sec));
      const c1 = Math.min(fb.cadence.length - 1, Math.ceil(vEnd / fb.dt_sec));
      const cStride = Math.max(1, Math.floor((c1 - c0 + 1) / (pw * 1.5)));
      ctx.strokeStyle = "rgba(251, 191, 36, 0.78)";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      for (let i = c0; i <= c1; i += cStride) {
        const x = xOf(i * fb.dt_sec);
        const y = sp.top + (rowH - 6) - (fb.cadence[i] / maxCad) * (rowH - 14);
        if (i === c0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      ctx.fillStyle = sp.color;
      ctx.font = "10px JetBrains Mono, monospace";
      ctx.fillText(sp.label, pad.l + 6, sp.top + 12);
    }

    ctx.fillStyle = "#fbbf24";
    ctx.font = "10px JetBrains Mono, monospace";
    ctx.fillText("— Stroke Cadence Overlay", pad.l + pw - 165, pad.t + 12);
  }

  function drawSpeedComparison() {
    const canvas = $("speedCmpCanvas");
    const { ctx, w, h } = fitCanvas(canvas);
    ctx.clearRect(0, 0, w, h);

    const ref = state.evaluation?.reference;
    if (!ref || !ref.speed_histogram?.edges?.length) {
      drawChartPlaceholder(ctx, w, h, "Load a reference .funscript to compare speed profiles");
      return;
    }

    const { edges, gen_density, ref_density } = ref.speed_histogram;
    const pad = { l: 30, r: 10, t: 10, b: 20 };
    const pw = Math.max(10, w - pad.l - pad.r);
    const ph = Math.max(10, h - pad.t - pad.b);
    const maxD = Math.max(1e-6, ...gen_density, ...ref_density) * 1.1;
    const barW = pw / gen_density.length;

    for (let i = 0; i < gen_density.length; i++) {
      const x = pad.l + i * barW;
      const gh = (gen_density[i] / maxD) * ph;
      const rh = (ref_density[i] / maxD) * ph;
      ctx.fillStyle = "rgba(56, 189, 248, 0.55)";
      ctx.fillRect(x + 1, pad.t + ph - gh, barW * 0.45, gh);
      ctx.fillStyle = "rgba(251, 191, 36, 0.55)";
      ctx.fillRect(x + 1 + barW * 0.45, pad.t + ph - rh, barW * 0.45, rh);
    }

    ctx.fillStyle = "#8b9bb4";
    ctx.font = "10px JetBrains Mono, monospace";
    ctx.fillText("0", pad.l, pad.t + ph + 13);
    ctx.fillText(`${Math.round(edges[edges.length - 1])} u/s`, pad.l + pw - 52, pad.t + ph + 13);
    ctx.fillStyle = "#38bdf8";
    ctx.fillText("■ Gen", pad.l + pw - 95, pad.t + 12);
    ctx.fillStyle = "#fbbf24";
    ctx.fillText("■ Ref", pad.l + pw - 50, pad.t + 12);
  }

  function drawChartPlaceholder(ctx, w, h, text) {
    ctx.fillStyle = "#64748b";
    ctx.font = "12px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(text, w / 2, h / 2);
    ctx.textAlign = "left";
  }

  // =========================================================================
  // DOM Metrics Tables & Stat Pills
  // =========================================================================
  function updateAnalyticsDOM() {
    if (!state.evaluation) return;
    const ev = state.evaluation;
    const sum = ev.summary;

    $("tabQuickKpis").innerHTML = `
      <span>Actions: <b>${sum.total_actions}</b></span>
      <span>Kick Sync (&le;50ms): <b>${sum.kick_in_sync_50ms_pct}%</b></span>
      <span>Beat Sync (&le;50ms): <b>${sum.beat_in_sync_50ms_pct}%</b></span>
      <span>Kick Jitter: <b>${sum.kick_jitter_ms}ms</b></span>
    `;

    // Tab 1 pills
    const lag = ev.sync_lag[state.lagMode];
    $("lagStatsRow").innerHTML = `
      <span class="stat-pill">Matched<strong>${lag.count}</strong></span>
      <span class="stat-pill">Mean<strong>${lag.mean_ms} ms</strong></span>
      <span class="stat-pill">Median<strong>${lag.median_ms} ms</strong></span>
      <span class="stat-pill">Jitter (&sigma;)<strong>${lag.std_ms} ms</strong></span>
      <span class="stat-pill">&le;25ms<strong>${lag.pct_within_25ms}%</strong></span>
      <span class="stat-pill">&le;50ms<strong>${lag.pct_within_50ms}%</strong></span>
    `;

    // Tab 2 pills
    const dyn = ev.dynamics;
    $("dynStatsRow").innerHTML = `
      <span class="stat-pill">RMS-Depth r<strong>${dyn.rms_travel_corr}</strong></span>
      <span class="stat-pill">RMS-Vel r<strong>${dyn.rms_velocity_corr}</strong></span>
      <span class="stat-pill">Silence Time<strong>${dyn.silence_time_pct}%</strong></span>
      <span class="stat-pill">Clean Gate<strong>${dyn.silence_gated_pct}%</strong></span>
      <span class="stat-pill">p5&ndash;p95<strong>${dyn.p5.toFixed(3)}&ndash;${dyn.p95.toFixed(3)}</strong></span>
    `;

    // Tab 3 pills
    const fb = ev.frequency_bands;
    $("bandStatsRow").innerHTML = `
      <span class="stat-pill">Low Corr/Hit<strong>${fb.correlations.low} / ${fb.onset_hit_rates_pct.low}%</strong></span>
      <span class="stat-pill">Mid Corr/Hit<strong>${fb.correlations.mid} / ${fb.onset_hit_rates_pct.mid}%</strong></span>
      <span class="stat-pill">High Corr/Hit<strong>${fb.correlations.high} / ${fb.onset_hit_rates_pct.high}%</strong></span>
      <span class="stat-pill">Dominant (L/M/H)<strong>${fb.dominant_share_pct.low}/${fb.dominant_share_pct.mid}/${fb.dominant_share_pct.high}%</strong></span>
      <span class="stat-pill">HF Over-Trigger<strong>${fb.high_freq_overtrigger_pct}%</strong></span>
    `;

    // Tab 4 Summary Table
    const rows = [
      ["Engine Mode", `${sum.engine_mode} (${sum.auto_tune ? "Auto-Tuned" : "Fixed"})`],
      ["Detected BPM / Kicks Locked", `${sum.bpm} BPM / ${sum.num_kicks_locked} kicks`],
      ["Total Actions / Turnarounds", `${sum.total_actions} / ${sum.turnaround_count}`],
      ["Stroke Cadence", `${sum.cadence_strokes_per_sec} strokes/s (${sum.cadence_actions_per_sec} act/s)`],
      ["Median / P90 / Max Speed", `${sum.median_speed} / ${sum.p90_speed} / ${sum.max_speed} u/s`],
      ["Kick Median Lag / Jitter", `${sum.median_kick_lag_ms} ms / ${sum.kick_jitter_ms} ms`],
      ["Kick Tightness (\u00b125ms / \u00b150ms)", `${sum.kick_in_sync_25ms_pct}% / ${sum.kick_in_sync_50ms_pct}%`],
      ["Beat Median Lag / Jitter", `${sum.median_beat_lag_ms} ms / ${sum.beat_jitter_ms} ms`],
      ["Beat Tightness (\u00b150ms)", `${sum.beat_in_sync_50ms_pct}%`],
      ["Onset Median Lag / Jitter", `${sum.median_onset_lag_ms} ms / ${sum.onset_jitter_ms} ms`],
      ["Onset Tightness (\u00b150ms)", `${sum.onset_in_sync_50ms_pct}%`],
      ["Silence Duration / Gating Acc", `${sum.silence_time_pct}% / ${sum.silence_gated_pct}%`],
    ];
    $("summaryTable").querySelector("tbody").innerHTML = rows
      .map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`)
      .join("");

    // Tab 4 Auto-Tuned Schedule Table
    const ranges = state.schedule?.ranges;
    if (ranges) {
      const fmtR = (k, dec = 2, unit = "") => {
        const val = ranges[k];
        if (!val) return "&mdash;";
        if (val.length === 1) return val[0] ? "Enabled" : "Disabled";
        const [lo, med, hi] = val;
        if (Math.abs(hi - lo) < 1e-4) return `${med.toFixed(dec)}${unit}`;
        return `${lo.toFixed(dec)}..${hi.toFixed(dec)}${unit} (med ${med.toFixed(dec)}${unit})`;
      };
      const schedRows = [
        ["Segments Evaluated", `${state.schedule.segments}`],
        ["Max Speed", fmtR("max_speed", 0, " u/s")],
        ["Min Interval", fmtR("min_interval_ms", 0, " ms")],
        ["Kick Sensitivity / Boost", `${fmtR("kick_sensitivity", 2)} / ${fmtR("kick_boost", 2)}`],
        ["Curve Power / Min Stroke", `${fmtR("curve_power", 2)} / ${fmtR("min_stroke", 2)}`],
        ["Silence Threshold", fmtR("silence_thresh", 3)],
        ["Bounce Subdivisions", fmtR("allow_bounce")],
      ];
      $("scheduleTable").querySelector("tbody").innerHTML = schedRows
        .map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`)
        .join("");
    }

    // Tab 4 Reference Table
    const ref = ev.reference;
    if (!ref) {
      $("refTable").querySelector("tbody").innerHTML =
        '<tr><td colspan="2" class="muted">Load a reference .funscript to compare MAE, RMSE, and Alignment F1.</td></tr>';
    } else {
      const refRows = [
        ["Positional MAE / RMSE", `${ref.mae} / ${ref.rmse} units`],
        ["Trajectory Pearson r", `${ref.position_corr}`],
        ["Alignment F1-Score (\u00b150ms)", `${(ref.alignment.f1 * 100).toFixed(1)}%`],
        ["Precision / Recall", `${(ref.alignment.precision * 100).toFixed(1)}% / ${(ref.alignment.recall * 100).toFixed(1)}% (${ref.alignment.tp} matched)`],
        ["Median Speed (Gen vs Ref)", `${ref.gen_median_speed} vs ${ref.ref_median_speed} u/s`],
      ];
      $("refTable").querySelector("tbody").innerHTML = refRows
        .map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`)
        .join("");
    }
  }

  function drawAll() {
    drawMinimap();
    drawTimeline();
    drawAnalyticsCharts();
  }

  // =========================================================================
  // Playback & Animation Loop
  // =========================================================================
  let rafId = null;
  function tickPlayback() {
    if (!state.isPlaying) return;
    state.playhead = audioPlayer.currentTime || 0;
    currentTimeEl.textContent = formatTime(state.playhead);

    if ($("chkFollowPlayhead").checked && state.duration > 0) {
      const span = state.viewEnd - state.viewStart;
      if (state.playhead > state.viewStart + span * 0.85 || state.playhead < state.viewStart) {
        let nextStart = state.playhead - span * 0.15;
        nextStart = Math.max(0, Math.min(state.duration - span, nextStart));
        state.viewStart = nextStart;
        state.viewEnd = Math.min(state.duration, nextStart + span);
      }
    }

    drawMinimap();
    drawTimeline();
    rafId = requestAnimationFrame(tickPlayback);
  }

  function togglePlayPause() {
    if (!state.analysis) return;
    if (audioPlayer.paused) {
      audioPlayer.play().catch(() => {});
    } else {
      audioPlayer.pause();
    }
  }

  function stopPlayback() {
    audioPlayer.pause();
    audioPlayer.currentTime = 0;
    state.isPlaying = false;
    state.playhead = 0;
    playIcon.innerHTML = "&#9654;";
    currentTimeEl.textContent = formatTime(0);
    if (rafId) cancelAnimationFrame(rafId);
    drawMinimap();
    drawTimeline();
  }

  audioPlayer.addEventListener("play", () => {
    state.isPlaying = true;
    playIcon.innerHTML = "&#10074;&#10074;";
    rafId = requestAnimationFrame(tickPlayback);
  });
  audioPlayer.addEventListener("pause", () => {
    state.isPlaying = false;
    playIcon.innerHTML = "&#9654;";
    if (rafId) cancelAnimationFrame(rafId);
    state.playhead = audioPlayer.currentTime || 0;
    currentTimeEl.textContent = formatTime(state.playhead);
    drawMinimap();
    drawTimeline();
  });
  audioPlayer.addEventListener("ended", stopPlayback);

  // =========================================================================
  // Timeline Zoom, Pan, Scrub, & Hover Interactions
  // =========================================================================
  function zoomAround(centerTime, factor) {
    if (!state.duration) return;
    const oldSpan = state.viewEnd - state.viewStart;
    const newSpan = Math.max(0.4, Math.min(state.duration, oldSpan * factor));
    const ratio = (centerTime - state.viewStart) / Math.max(0.001, oldSpan);
    let ns = centerTime - ratio * newSpan;
    ns = Math.max(0, Math.min(state.duration - newSpan, ns));
    state.viewStart = ns;
    state.viewEnd = Math.min(state.duration, ns + newSpan);
    drawMinimap();
    drawTimeline();
    if ($("chkBandFollowZoom").checked) drawBandFluxChart();
  }

  timelineCanvas.addEventListener("wheel", (e) => {
    if (!state.duration) return;
    e.preventDefault();
    const rect = timelineCanvas.getBoundingClientRect();
    const padLeft = 34, padRight = 8;
    const plotW = Math.max(10, rect.width - padLeft - padRight);
    const frac = Math.min(1, Math.max(0, (e.clientX - rect.left - padLeft) / plotW));
    const tCenter = state.viewStart + frac * (state.viewEnd - state.viewStart);
    const factor = e.deltaY < 0 ? 0.8 : 1.25;
    zoomAround(tCenter, factor);
  }, { passive: false });

  timelineCanvas.addEventListener("mousedown", (e) => {
    if (!state.duration) return;
    state.drag = {
      startX: e.clientX,
      startViewStart: state.viewStart,
      startViewEnd: state.viewEnd,
      moved: false,
    };
  });

  window.addEventListener("mousemove", (e) => {
    if (!state.drag) return;
    const dx = e.clientX - state.drag.startX;
    if (Math.abs(dx) > 4) state.drag.moved = true;
    if (state.drag.moved) {
      const rect = timelineCanvas.getBoundingClientRect();
      const plotW = Math.max(10, rect.width - 42);
      const span = state.drag.startViewEnd - state.drag.startViewStart;
      const dt = -(dx / plotW) * span;
      let ns = Math.max(0, Math.min(state.duration - span, state.drag.startViewStart + dt));
      state.viewStart = ns;
      state.viewEnd = ns + span;
      drawMinimap();
      drawTimeline();
      if ($("chkBandFollowZoom").checked) drawBandFluxChart();
    }
  });

  window.addEventListener("mouseup", (e) => {
    if (!state.drag) return;
    const wasClick = !state.drag.moved;
    state.drag = null;
    if (wasClick && state.duration > 0) {
      const rect = timelineCanvas.getBoundingClientRect();
      const padLeft = 34, padRight = 8;
      const plotW = Math.max(10, rect.width - padLeft - padRight);
      const frac = Math.min(1, Math.max(0, (e.clientX - rect.left - padLeft) / plotW));
      const t = state.viewStart + frac * (state.viewEnd - state.viewStart);
      state.playhead = t;
      audioPlayer.currentTime = t;
      currentTimeEl.textContent = formatTime(t);
      drawMinimap();
      drawTimeline();
    }
  });

  timelineCanvas.addEventListener("mousemove", (e) => {
    if (!state.analysis) return;
    const rect = timelineCanvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const padLeft = 34, padRight = 8;
    const plotW = Math.max(10, rect.width - padLeft - padRight);
    if (x < padLeft || x > padLeft + plotW) {
      state.hoverX = null;
      timelineTooltip.classList.add("hidden");
      drawTimeline();
      return;
    }
    state.hoverX = x;
    state.hoverY = y;
    const t = state.viewStart + ((x - padLeft) / plotW) * (state.viewEnd - state.viewStart);
    const rmsArr = state.analysis.rms;
    const rIdx = Math.min(rmsArr.values.length - 1, Math.max(0, Math.round(t / rmsArr.dt_sec)));
    const rmsVal = rmsArr.values[rIdx] ?? 0;

    let posText = "";
    if (state.funscript?.actions?.length) {
      const acts = state.funscript.actions;
      const idx = Math.min(acts.length - 1, lowerBound(acts, t * 1000, (a) => a.at));
      posText = ` | pos: ${acts[idx].pos}`;
    }
    timelineTooltip.textContent = `t=${formatTime(t)} | RMS=${rmsVal.toFixed(3)}${posText}`;
    timelineTooltip.style.left = `${Math.min(rect.width - 210, x + 12)}px`;
    timelineTooltip.style.top = `${Math.max(8, y - 28)}px`;
    timelineTooltip.classList.remove("hidden");
    if (!state.isPlaying) drawTimeline();
  });

  timelineCanvas.addEventListener("mouseleave", () => {
    state.hoverX = null;
    timelineTooltip.classList.add("hidden");
    if (!state.isPlaying) drawTimeline();
  });

  // Minimap scrub/pan
  function jumpMinimap(e) {
    if (!state.duration) return;
    const rect = minimapCanvas.getBoundingClientRect();
    const frac = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
    const center = frac * state.duration;
    const span = state.viewEnd - state.viewStart;
    let ns = Math.max(0, Math.min(state.duration - span, center - span / 2));
    state.viewStart = ns;
    state.viewEnd = Math.min(state.duration, ns + span);
    drawMinimap();
    drawTimeline();
    if ($("chkBandFollowZoom").checked) drawBandFluxChart();
  }
  minimapCanvas.addEventListener("mousedown", (e) => { state.minimapDrag = true; jumpMinimap(e); });
  window.addEventListener("mousemove", (e) => { if (state.minimapDrag) jumpMinimap(e); });
  window.addEventListener("mouseup", () => { state.minimapDrag = false; });

  // Click Lag Scatter to seek
  $("lagScatterCanvas").addEventListener("click", (e) => {
    if (!state.lagScatterPoints.length || !state.duration) return;
    const rect = e.target.getBoundingClientRect();
    const cx = e.clientX - rect.left;
    const cy = e.clientY - rect.top;
    let best = null, bestD = 144;
    for (const p of state.lagScatterPoints) {
      const d = (p.x - cx) ** 2 + (p.y - cy) ** 2;
      if (d < bestD) { bestD = d; best = p; }
    }
    if (best) {
      state.playhead = best.time;
      audioPlayer.currentTime = best.time;
      currentTimeEl.textContent = formatTime(best.time);
      const span = state.viewEnd - state.viewStart;
      if (best.time < state.viewStart || best.time > state.viewEnd) {
        const ns = Math.max(0, Math.min(state.duration - span, best.time - span * 0.5));
        state.viewStart = ns;
        state.viewEnd = Math.min(state.duration, ns + span);
      }
      drawMinimap();
      drawTimeline();
    }
  });

  // =========================================================================
  // Event Wiring & Initialization
  // =========================================================================
  function initEvents() {
    bindSliders();

    $("btnRefreshFiles").addEventListener("click", () => refreshFileLists());
    mediaSelect.addEventListener("change", () => {
      if (mediaSelect.value) loadMediaFile(mediaSelect.value);
    });
    refSelect.addEventListener("change", () => loadReferenceFunscript(refSelect.value));
    $("btnClearRef").addEventListener("click", () => {
      refSelect.value = "";
      loadReferenceFunscript("");
    });

    // Uploads
    const dropZone = $("dropZone");
    $("btnBrowseMedia").addEventListener("click", () => $("mediaUploadInput").click());
    $("mediaUploadInput").addEventListener("change", (e) => {
      if (e.target.files[0]) uploadFile(e.target.files[0]);
    });
    $("btnUploadRef").addEventListener("click", () => $("refUploadInput").click());
    $("refUploadInput").addEventListener("change", (e) => {
      if (e.target.files[0]) uploadFile(e.target.files[0]);
    });

    dropZone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropZone.classList.add("dragover");
    });
    dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
    dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropZone.classList.remove("dragover");
      if (e.dataTransfer.files[0]) uploadFile(e.dataTransfer.files[0]);
    });

    // Generate & Export
    btnGenerate.addEventListener("click", runGenerateAndEvaluate);
    btnExport.addEventListener("click", () => {
      if (!state.funscript) return;
      const blob = new Blob([JSON.stringify(state.funscript, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      const baseName = (state.analysis?.filename || "output").replace(/\.[^.]+$/, "");
      a.href = url;
      a.download = `${baseName}_${state.params.style}.funscript`;
      a.click();
      URL.revokeObjectURL(url);
    });

    // Transport
    btnPlayPause.addEventListener("click", togglePlayPause);
    btnStop.addEventListener("click", stopPlayback);
    document.querySelectorAll(".rate-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".rate-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.playbackRate = parseFloat(btn.dataset.rate);
        audioPlayer.playbackRate = state.playbackRate;
      });
    });

    // Zoom buttons
    $("btnZoomIn").addEventListener("click", () => zoomAround((state.viewStart + state.viewEnd) / 2, 0.6));
    $("btnZoomOut").addEventListener("click", () => zoomAround((state.viewStart + state.viewEnd) / 2, 1.6));
    $("btnZoomFit").addEventListener("click", () => {
      if (!state.duration) return;
      state.viewStart = 0;
      state.viewEnd = state.duration;
      drawMinimap();
      drawTimeline();
      if ($("chkBandFollowZoom").checked) drawBandFluxChart();
    });

    // Layer toggles & Colormap
    ["layerWaveform", "layerMelspec", "layerKicks", "layerBeats", "layerOnsets", "layerLagVectors", "layerGenerated", "layerReference"].forEach((id) => {
      $(id).addEventListener("change", drawTimeline);
    });
    $("melColormap").addEventListener("change", (e) => {
      state.melColormap = e.target.value;
      rebuildMelOffscreen();
      drawTimeline();
    });
    $("chkBandFollowZoom").addEventListener("change", drawBandFluxChart);

    // Tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        $(`tab-${btn.dataset.tab}`).classList.add("active");
        requestAnimationFrame(drawAnalyticsCharts);
      });
    });

    // Lag mode segmented control
    document.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.lagMode = btn.dataset.lagMode;
        updateAnalyticsDOM();
        drawLagHistogram();
        drawLagScatter();
        drawTimeline();
      });
    });

    // Spacebar Play/Pause shortcut
    window.addEventListener("keydown", (e) => {
      if (e.code === "Space" && !["INPUT", "SELECT", "TEXTAREA", "BUTTON"].includes(document.activeElement.tagName)) {
        e.preventDefault();
        togglePlayPause();
      }
    });

    // ResizeObserver for crisp redraws
    const ro = new ResizeObserver(() => drawAll());
    ro.observe(document.querySelector(".main-pane"));
  }

  initEvents();
  syncUIWithParams(DEFAULT_PARAMS);
  refreshFileLists();
})();
