// Keep Voice Live — Offscreen Audio Pipeline (GPL-3.0-or-later)
// Dedicated single-thread DeepFilterNet3 WebAssembly Worker via MessageChannel (zero SharedArrayBuffer).
// Falls back cleanly to kvl-worklet.js (causal stereo Mid/Side DSP) if WASM initialization fails.
// Explicitly disables Chromium WebRTC processing flags and verifies native 48 kHz AudioContext.
"use strict";

let mediaStream = null;
let audioCtx = null;
let sourceNode = null;
let workletNode = null;
let activeWorker = null;
let compiledDf3Module = null;
let workletModulesLoaded = new Set();

let currentBypass = false;
let currentSideCut = true;
let currentSmoothTransitions = false;
let currentAttenuationLimit = 45;
let currentPostFilterBeta = 0.005;
let currentLevelerEnabled = true;
let currentDryBlendPct = 0;

async function loadDf3WasmModule() {
  if (compiledDf3Module) return compiledDf3Module;
  const wasmUrl = chrome.runtime.getURL("models/df_bg.wasm");
  const resp = await fetch(wasmUrl);
  if (!resp.ok) {
    throw new Error(`Bundled DeepFilterNet3 WASM missing (${resp.status}).`);
  }
  const bytes = await resp.arrayBuffer();
  compiledDf3Module = await WebAssembly.compile(bytes);
  return compiledDf3Module;
}

function sendSafeMessage(payload) {
  try {
    chrome.runtime.sendMessage(payload).catch(() => {});
  } catch {
    // Ignore when service worker is asleep
  }
}

function teardownProcessorAndWorker() {
  if (activeWorker) {
    try {
      activeWorker.postMessage({ type: "destroy" });
      activeWorker.terminate();
    } catch {
      // ignore
    }
    activeWorker = null;
  }
  if (sourceNode && workletNode) {
    try {
      sourceNode.disconnect(workletNode);
    } catch {
      // ignore
    }
  }
  if (workletNode) {
    try {
      workletNode.disconnect();
    } catch {
      // ignore
    }
    workletNode = null;
  }
}

async function ensureWorkletModule(fileName) {
  if (!audioCtx || workletModulesLoaded.has(fileName)) return;
  await audioCtx.audioWorklet.addModule(chrome.runtime.getURL(fileName));
  workletModulesLoaded.add(fileName);
}

async function attachProcessor() {
  if (!audioCtx || !sourceNode) return;
  teardownProcessorAndWorker();

  const sr = audioCtx.sampleRate;
  const srMismatch = sr !== 48000;
  let activeRuntimeLabel = "Causal Stereo M/S DSP (Fallback)";

  try {
    const wasmModule = await loadDf3WasmModule();
    await ensureWorkletModule("df3-worklet.js");

    const channel = new MessageChannel();
    const worker = new Worker(chrome.runtime.getURL("df3-worker.js"));

    const frameLength = await new Promise((resolve, reject) => {
      const timer = setTimeout(
        () => reject(new Error("DeepFilterNet3 Worker init timed out")),
        10000
      );
      worker.onmessage = (ev) => {
        const msg = ev.data || {};
        if (msg.type === "ready") {
          clearTimeout(timer);
          resolve(msg.frameLength || 480);
        } else if (msg.type === "init-error") {
          clearTimeout(timer);
          reject(new Error(msg.error || "Worker init failed"));
        }
      };
      worker.onerror = (e) => {
        clearTimeout(timer);
        reject(new Error(e.message || "Worker script error"));
      };
      worker.postMessage(
        {
          type: "init",
          wasmModule,
          attenuationLimit: currentAttenuationLimit,
          postFilterBeta: currentPostFilterBeta,
          port: channel.port2,
        },
        [channel.port2]
      );
    });

    activeWorker = worker;
    activeRuntimeLabel = "DeepFilterNet3 Worker WASM (48 kHz)";
    workletNode = new AudioWorkletNode(audioCtx, "kvl-df3-processor", {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      outputChannelCount: [2],
      processorOptions: {
        frameLength,
        modelLookaheadSamples: frameLength * 3,
        runtimeLabel: activeRuntimeLabel,
        bypass: currentBypass,
        sideCutEnabled: currentSideCut,
        smoothTransitionsEnabled: currentSmoothTransitions,
        levelerEnabled: currentLevelerEnabled,
        dryBlendPct: currentDryBlendPct,
      },
    });
    workletNode.port.postMessage({ type: "attach-worker-port", port: channel.port1 }, [
      channel.port1,
    ]);
  } catch (err) {
    teardownProcessorAndWorker();
    sendSafeMessage({
      type: "OFFSCREEN_STATUS",
      runtimeLabel: "Causal Stereo M/S DSP (Worker Fallback)",
      sampleRate: sr,
      sampleRateMismatch: srMismatch,
      lastError: err instanceof Error ? err.message : "DeepFilterNet3 Worker failed to start",
    });
  }

  // Live fallback path: if DeepFilterNet3 WASM fails to initialize, attach causal stereo M/S DSP
  if (!workletNode) {
    await ensureWorkletModule("kvl-worklet.js");
    workletNode = new AudioWorkletNode(audioCtx, "kvl-single-thread-processor", {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      outputChannelCount: [2],
      processorOptions: {
        bypass: currentBypass,
      },
    });
  }

  workletNode.port.onmessage = (event) => {
    const data = event.data || {};
    const track = mediaStream ? mediaStream.getAudioTracks()[0] : null;
    const streamTrackState = !track
      ? "missing"
      : track.readyState === "ended"
      ? "ended"
      : track.muted
      ? "muted"
      : "live";
    if (data.type === "telemetry") {
      sendSafeMessage({
        type: "OFFSCREEN_TELEMETRY",
        frameLength: data.frameLength || 480,
        avgFrameMs: data.avgFrameMs,
        estimatedDeltaMs: data.estimatedDeltaMs,
        arrivalP50Ms: data.arrivalP50Ms ?? 0,
        arrivalP99Ms: data.arrivalP99Ms ?? 0,
        arrivalMaxMs: data.arrivalMaxMs ?? 0,
        targetBufferFrames: data.targetBufferFrames ?? 2,
        underrunCount: data.underrunCount || 0,
        levelerPhase: data.levelerPhase || (currentLevelerEnabled ? "learning" : "off"),
        levelerRefDb: data.levelerRefDb ?? null,
        levelerGainDb: data.levelerGainDb ?? 0,
        drmSilentInput: Boolean(data.drmSilentInput),
        streamTrackState,
        sampleRate: sr,
        sampleRateMismatch: srMismatch,
        runtimeLabel: data.runtimeLabel || activeRuntimeLabel,
      });
    } else if (data.type === "watchdog-tripped") {
      sendSafeMessage({
        type: "WATCHDOG_TRIPPED",
        reason: data.reason || "Worker processing stall detected",
      });
    }
  };

  sourceNode.connect(workletNode);
  workletNode.connect(audioCtx.destination);

  sendSafeMessage({
    type: "OFFSCREEN_STATUS",
    runtimeLabel: activeRuntimeLabel,
    sampleRate: sr,
    sampleRateMismatch: srMismatch,
    lastError: null,
  });
}

async function stopCapture() {
  teardownProcessorAndWorker();
  if (sourceNode) {
    try {
      sourceNode.disconnect();
    } catch {
      // ignore
    }
    sourceNode = null;
  }
  if (mediaStream) {
    mediaStream.getTracks().forEach((t) => t.stop());
    mediaStream = null;
  }
  if (audioCtx) {
    try {
      await audioCtx.close();
    } catch {
      // ignore
    }
    audioCtx = null;
  }
  workletModulesLoaded = new Set();
}

async function startCapture(opts) {
  await stopCapture();
  currentBypass = Boolean(opts.bypass);
  currentSideCut = opts.sideCutEnabled !== false;
  currentSmoothTransitions = Boolean(opts.smoothTransitionsEnabled);
  currentAttenuationLimit =
    typeof opts.attenuationLimit === "number" ? opts.attenuationLimit : 45;
  currentPostFilterBeta =
    typeof opts.postFilterBeta === "number" ? opts.postFilterBeta : 0.005;
  currentLevelerEnabled = opts.levelerEnabled !== false;
  currentDryBlendPct =
    typeof opts.dryBlendPct === "number" ? Math.max(0, Math.min(25, opts.dryBlendPct)) : 0;

  // Explicitly disable WebRTC speech-telephony processing flags on tab capture
  mediaStream = await navigator.mediaDevices.getUserMedia({
    audio: {
      mandatory: {
        chromeMediaSource: "tab",
        chromeMediaSourceId: opts.streamId,
        googEchoCancellation: false,
        googAutoGainControl: false,
        googNoiseSuppression: false,
        googHighpassFilter: false,
        googTypingNoiseDetection: false,
        googAudioMirroring: false,
      },
    },
    video: false,
  });

  // Rely on Chromium's native 48 kHz AudioContext resampling first; surface actual ctx.sampleRate
  audioCtx = new AudioContext({ sampleRate: 48000, latencyHint: "interactive" });
  if (audioCtx.state === "suspended") {
    await audioCtx.resume();
  }
  sourceNode = audioCtx.createMediaStreamSource(mediaStream);

  await attachProcessor();
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  (async () => {
    try {
      if (msg.type === "OFFSCREEN_START") {
        await startCapture(msg);
        sendResponse({ ok: true });
      } else if (msg.type === "OFFSCREEN_STOP") {
        await stopCapture();
        sendResponse({ ok: true });
      } else if (msg.type === "OFFSCREEN_BYPASS") {
        currentBypass = Boolean(msg.bypass);
        workletNode?.port.postMessage({ bypass: currentBypass });
        sendResponse({ ok: true });
      } else if (msg.type === "OFFSCREEN_CONFIG") {
        if (typeof msg.sideCutEnabled === "boolean") {
          currentSideCut = msg.sideCutEnabled;
          workletNode?.port.postMessage({ sideCutEnabled: currentSideCut });
        }
        sendResponse({ ok: true });
      }
    } catch (err) {
      sendResponse({
        ok: false,
        error: err instanceof Error ? err.message : "Offscreen pipeline error",
      });
    }
  })();
  return true;
});
