// Keep Voice Live v1.2.0 — Offscreen Hybrid Audio Pipeline (GPL-3.0-or-later)
// Tier 1 (<40 ms): Dedicated single-thread DeepFilterNet3 WebAssembly Worker via MessageChannel.
// Tier 2 (~270–415 ms): Parallel 2-Worker Dual-Stem FP16 T=64 Spleeter ONNX + Stereo 11 dB DF3 Post-Polish.
// Falls back cleanly to Tier 1 on CPU RTF overload/offline first-run, and to kvl-worklet.js if DF3 WASM fails.
"use strict";

let mediaStream = null;
let audioCtx = null;
let sourceNode = null;
let workletNode = null;
let activeDf3Worker = null;
let activeSpleeterWorker = null;
let activeSpleeterAccompWorker = null;
let spleeterTerminateTimer = null;
let spleeterTransitionSeq = 0;

let compiledDf3Module = null;
let cachedOrtWasmBytes = null;
let workletModulesLoaded = new Set();

let currentBypass = false;
let currentSideCut = true;
let currentProcessingMode = "live";
let currentSmoothTransitions = true;
let currentAttenuationLimit = 20;
let currentPostFilterBeta = 0.0;
let currentLevelerEnabled = true;
let currentDryBlendPct = 10;

const TIER1_LABEL = "DeepFilterNet3 Worker WASM (48 kHz)";
const TIER2_LABEL = "Spleeter Dual-Stem FP16 T=64 + DF3 Polish (Stereo)";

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

async function loadOrtWasmBinaryCopy() {
  if (!cachedOrtWasmBytes) {
    const ortWasmUrl = chrome.runtime.getURL("ort/ort-wasm-simd-threaded.wasm");
    const resp = await fetch(ortWasmUrl);
    if (!resp.ok) {
      throw new Error(`Bundled ONNX Runtime WASM missing (${resp.status}).`);
    }
    cachedOrtWasmBytes = await resp.arrayBuffer();
  }
  return cachedOrtWasmBytes.slice(0);
}

function sendSafeMessage(payload) {
  try {
    chrome.runtime.sendMessage(payload).catch(() => {});
  } catch {
    // Ignore when service worker is asleep
  }
}

function stopSpleeterWorker(immediate) {
  spleeterTransitionSeq++;
  if (spleeterTerminateTimer) {
    clearTimeout(spleeterTerminateTimer);
    spleeterTerminateTimer = null;
  }
  if (workletNode) {
    try {
      workletNode.port.postMessage({
        type: "detach-spleeter-port",
        runtimeLabel: TIER1_LABEL,
      });
      workletNode.port.postMessage({ runtimeLabel: TIER1_LABEL });
    } catch {
      // ignore
    }
  }
  if (!activeSpleeterWorker && !activeSpleeterAccompWorker) return;
  const workerToClose = activeSpleeterWorker;
  const accompToClose = activeSpleeterAccompWorker;
  activeSpleeterWorker = null;
  activeSpleeterAccompWorker = null;

  const finalize = () => {
    if (workerToClose) {
      try {
        workerToClose.postMessage({ type: "destroy" });
        workerToClose.terminate();
      } catch {
        // ignore
      }
    }
    if (accompToClose) {
      try {
        accompToClose.postMessage({ type: "destroy" });
        accompToClose.terminate();
      } catch {
        // ignore
      }
    }
  };

  if (immediate) {
    finalize();
  } else {
    // Allow 40 ms AudioWorklet raised-cosine crossfade back to Tier 1 to complete smoothly
    spleeterTerminateTimer = setTimeout(finalize, 85);
  }
}

async function activateTier2SpleeterIfDesired() {
  if (currentProcessingMode !== "music" || !audioCtx || !workletNode) return;
  if (activeSpleeterWorker) return;

  const mySeq = ++spleeterTransitionSeq;
  const modelCache = globalThis.KvlModelCache;
  if (!modelCache || typeof modelCache.ensureSpleeterModelsLoaded !== "function") {
    sendSafeMessage({
      type: "OFFSCREEN_MODEL_PROGRESS",
      modelCacheState: "unavailable",
      modelDownloadPct: 0,
      activeTier: "tier1-df3",
      runtimeLabel: TIER1_LABEL,
      noticeText: "Music model cache unavailable — filtering with Zero-Lag mode.",
    });
    return;
  }

  let lastReportedPct = -1;
  const cacheRes = await modelCache.ensureSpleeterModelsLoaded(({ state, pct }) => {
    if (mySeq !== spleeterTransitionSeq || currentProcessingMode !== "music") return;
    if (pct !== lastReportedPct || state === "verifying" || state === "ready") {
      lastReportedPct = pct;
      const notice =
        state === "verifying"
          ? "Verifying music separation model SHA-256…"
          : state === "downloading"
          ? `Downloading music model · ${pct}% (Zero-Lag active)`
          : null;
      sendSafeMessage({
        type: "OFFSCREEN_MODEL_PROGRESS",
        modelCacheState: state,
        modelDownloadPct: pct,
        noticeText: notice,
      });
    }
  });

  if (mySeq !== spleeterTransitionSeq || currentProcessingMode !== "music" || !workletNode) {
    return;
  }

  if (!cacheRes.ok) {
    sendSafeMessage({
      type: "OFFSCREEN_MODEL_PROGRESS",
      modelCacheState: "unavailable",
      modelDownloadPct: 0,
      activeTier: "tier1-df3",
      runtimeLabel: TIER1_LABEL,
      noticeText: cacheRes.userMessage || "Music model unavailable — filtering with Zero-Lag mode.",
    });
    return;
  }

  let spWorker = null;
  let accompWorker = null;
  try {
    const [wasmBinaryVocals, wasmBinaryAccomp, df3WasmModule] = await Promise.all([
      loadOrtWasmBinaryCopy(),
      loadOrtWasmBinaryCopy(),
      loadDf3WasmModule().catch(() => null),
    ]);
    if (mySeq !== spleeterTransitionSeq || currentProcessingMode !== "music" || !workletNode) {
      return;
    }

    const vocalsCopy = cacheRes.vocalsBytes.slice(0);
    const accompCopy = cacheRes.accompanimentBytes.slice(0);

    const workletChannel = new MessageChannel();
    const stemChannel = new MessageChannel();

    accompWorker = new Worker(chrome.runtime.getURL("spleeter-accomp-worker.js"), {
      type: "module",
    });

    await new Promise((resolve, reject) => {
      const timer = setTimeout(
        () => reject(new Error("Accompaniment ONNX Worker warmup timed out")),
        20000
      );
      accompWorker.onmessage = (ev) => {
        const msg = ev.data || {};
        if (msg.type === "ready") {
          clearTimeout(timer);
          resolve(msg);
        } else if (msg.type === "init-error") {
          clearTimeout(timer);
          reject(new Error(msg.error || "Accompaniment ONNX init failed"));
        }
      };
      accompWorker.onerror = (e) => {
        clearTimeout(timer);
        reject(new Error(e.message || "Accompaniment Worker script error"));
      };
      accompWorker.postMessage(
        {
          type: "init",
          wasmBinary: wasmBinaryAccomp,
          accompanimentBytes: accompCopy,
          coordPort: stemChannel.port2,
        },
        [stemChannel.port2, wasmBinaryAccomp, accompCopy]
      );
    });

    spWorker = new Worker(chrome.runtime.getURL("spleeter-worker.js"), {
      type: "module",
    });

    const readyInfo = await new Promise((resolve, reject) => {
      const timer = setTimeout(
        () => reject(new Error("Music Separation ONNX Worker warmup timed out")),
        20000
      );
      spWorker.onmessage = (ev) => {
        const msg = ev.data || {};
        if (msg.type === "ready" || msg.type === "init-overload") {
          clearTimeout(timer);
          resolve(msg);
        } else if (msg.type === "init-error") {
          clearTimeout(timer);
          reject(new Error(msg.error || "Spleeter ONNX init failed"));
        }
      };
      spWorker.onerror = (e) => {
        clearTimeout(timer);
        reject(new Error(e.message || "Spleeter Worker script error"));
      };

      spWorker.postMessage(
        {
          type: "init",
          wasmBinary: wasmBinaryVocals,
          vocalsBytes: vocalsCopy,
          accompPort: stemChannel.port1,
          df3WasmModule,
          df3PolishAttenDb: 11.0,
          timeFrames: cacheRes.timeFrames || 64,
          tierAStrideFrames: cacheRes.tierAStrideFrames || 3,
          tierALookaheadFrames: cacheRes.tierALookaheadFrames || 3,
          tierBStrideFrames: cacheRes.tierBStrideFrames || 6,
          tierBLookaheadFrames: cacheRes.tierBLookaheadFrames || 4,
          strideFrames: cacheRes.strideFrames || 6,
          lookaheadFrames: cacheRes.lookaheadFrames || 4,
          port: workletChannel.port2,
        },
        [workletChannel.port2, stemChannel.port1, wasmBinaryVocals, vocalsCopy]
      );
    });

    if (
      readyInfo.type === "init-overload" ||
      mySeq !== spleeterTransitionSeq ||
      currentProcessingMode !== "music" ||
      !workletNode
    ) {
      for (const w of [spWorker, accompWorker]) {
        if (w) {
          try {
            w.postMessage({ type: "destroy" });
            w.terminate();
          } catch {
            // ignore
          }
        }
      }
      if (readyInfo.type === "init-overload") {
        sendSafeMessage({
          type: "OFFSCREEN_MODEL_PROGRESS",
          modelCacheState: "ready",
          modelDownloadPct: 100,
          activeTier: "tier1-df3",
          runtimeLabel: TIER1_LABEL,
          noticeText:
            readyInfo.error ||
            "Switched to Zero-Lag mode to prevent audio stutter on this device.",
        });
      }
      return;
    }

    // Monitor runtime RTF watchdog or fatal errors after startup
    spWorker.onmessage = (ev) => {
      const msg = ev.data || {};
      if (msg.type === "rtf-overload" || msg.type === "worker-fatal") {
        stopSpleeterWorker(false);
        sendSafeMessage({
          type: "OFFSCREEN_MODEL_PROGRESS",
          modelCacheState: "ready",
          modelDownloadPct: 100,
          activeTier: "tier1-df3",
          runtimeLabel: TIER1_LABEL,
          noticeText:
            msg.type === "rtf-overload"
              ? "Switched to Zero-Lag mode to prevent audio stutter on this device."
              : "Music separator restarted in Zero-Lag mode.",
        });
      }
    };

    activeSpleeterWorker = spWorker;
    activeSpleeterAccompWorker = accompWorker;
    workletNode.port.postMessage({ runtimeLabel: TIER2_LABEL });
    workletNode.port.postMessage(
      {
        type: "attach-spleeter-port",
        port: workletChannel.port1,
        targetPrebuffer48k: readyInfo.targetPrebuffer48k,
        maxQueue48k: readyInfo.maxQueue48k,
        intrinsicDelayFrames: readyInfo.intrinsicDelayFrames,
        backend: readyInfo.backend,
        df3PolishActive: readyInfo.df3PolishActive,
      },
      [workletChannel.port1]
    );

    sendSafeMessage({
      type: "OFFSCREEN_MODEL_PROGRESS",
      modelCacheState: "ready",
      modelDownloadPct: 100,
      activeTier: "tier2-spleeter",
      spleeterBackend: readyInfo.backend || "simd2w-tierB",
      df3PolishActive: Boolean(readyInfo.df3PolishActive),
      runtimeLabel: TIER2_LABEL,
      noticeText: null,
    });
  } catch (err) {
    for (const w of [spWorker, accompWorker]) {
      if (w) {
        try {
          w.postMessage({ type: "destroy" });
          w.terminate();
        } catch {
          // ignore
        }
      }
    }
    stopSpleeterWorker(true);
    sendSafeMessage({
      type: "OFFSCREEN_MODEL_PROGRESS",
      modelCacheState: "unavailable",
      modelDownloadPct: 0,
      activeTier: "tier1-df3",
      runtimeLabel: TIER1_LABEL,
      noticeText: "Heavy Music mode could not start — filtering with Zero-Lag mode.",
    });
    console.warn("[KeepVoiceLive] Tier 2 Spleeter fallback:", err);
  }
}

function teardownProcessorAndWorkers() {
  stopSpleeterWorker(true);
  if (activeDf3Worker) {
    try {
      activeDf3Worker.postMessage({ type: "destroy" });
      activeDf3Worker.terminate();
    } catch {
      // ignore
    }
    activeDf3Worker = null;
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
  teardownProcessorAndWorkers();

  const sr = audioCtx.sampleRate;
  const srMismatch = sr !== 48000;
  let activeRuntimeLabel = "Causal Stereo M/S DSP (Fallback)";
  let df3Succeeded = false;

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

    activeDf3Worker = worker;
    activeRuntimeLabel = TIER1_LABEL;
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
    df3Succeeded = true;
  } catch (err) {
    teardownProcessorAndWorkers();
    sendSafeMessage({
      type: "OFFSCREEN_STATUS",
      runtimeLabel: "Causal Stereo M/S DSP (Worker Fallback)",
      activeTier: "fallback-ms",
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
      const ctxOutLatencyMs = audioCtx
        ? ((Number(audioCtx.baseLatency) || 0) + (Number(audioCtx.outputLatency) || 0)) * 1000
        : 0;
      const measuredAudioDelayMs = (Number(data.estimatedDeltaMs) || 0) + ctxOutLatencyMs;
      sendSafeMessage({
        type: "OFFSCREEN_TELEMETRY",
        activeTier: data.activeTier || "tier1-df3",
        spleeterRtf: data.spleeterRtf ?? 0,
        spleeterBackend: data.spleeterBackend ?? null,
        df3PolishActive: Boolean(data.df3PolishActive),
        measuredAudioDelayMs,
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
    } else if (data.type === "spleeter-fallback") {
      stopSpleeterWorker(false);
      sendSafeMessage({
        type: "OFFSCREEN_MODEL_PROGRESS",
        modelCacheState: "ready",
        modelDownloadPct: 100,
        activeTier: "tier1-df3",
        runtimeLabel: TIER1_LABEL,
        noticeText: data.reason || "Switched to Zero-Lag mode to prevent audio stutter.",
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
    activeTier: df3Succeeded ? "tier1-df3" : "fallback-ms",
    sampleRate: sr,
    sampleRateMismatch: srMismatch,
    lastError: null,
  });

  if (df3Succeeded && currentProcessingMode === "music") {
    void activateTier2SpleeterIfDesired();
  }
}

async function stopCapture() {
  teardownProcessorAndWorkers();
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
  currentProcessingMode = opts.processingMode === "music" ? "music" : "live";
  currentSmoothTransitions = opts.smoothTransitionsEnabled !== false;
  currentAttenuationLimit =
    typeof opts.attenuationLimit === "number" ? opts.attenuationLimit : 20;
  currentPostFilterBeta =
    typeof opts.postFilterBeta === "number" ? opts.postFilterBeta : 0.0;
  currentLevelerEnabled = opts.levelerEnabled !== false;
  currentDryBlendPct =
    typeof opts.dryBlendPct === "number" ? Math.max(0, Math.min(25, opts.dryBlendPct)) : 10;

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

  // Continuous 48 kHz AudioContext across both Tier 1 and Tier 2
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
        if (typeof msg.processingMode === "string") {
          const nextMode = msg.processingMode === "music" ? "music" : "live";
          if (nextMode !== currentProcessingMode) {
            currentProcessingMode = nextMode;
            if (currentProcessingMode === "music") {
              void activateTier2SpleeterIfDesired();
            } else {
              stopSpleeterWorker(false);
            }
          }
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
