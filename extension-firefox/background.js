// Keep Voice Live v1.2.0 — Firefox 140+ MV3 Background Event Page & Hybrid Audio Engine (GPL-3.0-or-later)
// Runs inside moz-extension:// (immune to YouTube CSP & Trusted Types) with minimal permissions:
// activeTab, scripting, storage (zero host_permissions / <all_urls>).
// Receives 512-sample stereo Int16 PCM over runtime.Port from content-bridge.js and processes it
// through Tier 1 (Retuned DeepFilterNet3 48 kHz WASM + 1024-pt Stereo Side-Cut) or Tier 2
// (Parallel 2-Worker Dual-Stem FP16 T=64 Spleeter ONNX + Stereo 11 dB DF3 Post-Polish).
"use strict";

const extApi = typeof browser !== "undefined" ? browser : chrome;

const SETTINGS_VERSION = 7;

// Retuned Tier 1 DeepFilterNet3 production preset (48 kHz Worker WASM):
// 20 dB ceiling + 0.0 post-filter + 10% phase-aligned dry Mid blend + smooth -4.5 dB pause dip
const DF3_PRESET = {
  attenuationLimit: 20,
  postFilterBeta: 0.0,
  smoothTransitionsEnabled: true,
  levelerEnabled: true,
  dryBlendPct: 10,
};

const TIER1_LABEL = "DeepFilterNet3 Worker WASM (48 kHz)";
const TIER2_LABEL = "Spleeter Dual-Stem FP16 T=64 + DF3 Polish (Stereo)";
const FIREFOX_BRIDGE_FEEDER_DELAY_MS = 32;

const DEFAULT_SESSION = {
  active: false,
  pickerActive: false,
  bypass: false,
  tabId: null,
  capturedTabTitle: "",
  runtimeLabel: "Idle",
  activeTier: "tier1-df3",
  modelCacheState: "idle",
  modelDownloadPct: 0,
  spleeterRtf: 0,
  spleeterBackend: null,
  df3PolishActive: false,
  measuredAudioDelayMs: 0,
  videoSyncState: "off",
  frameLength: 480,
  sampleRate: null,
  sampleRateMismatch: false,
  avgFrameMs: 0,
  estimatedDeltaMs: 0,
  arrivalP50Ms: 0,
  arrivalP99Ms: 0,
  arrivalMaxMs: 0,
  targetBufferFrames: 2,
  underrunCount: 0,
  levelerPhase: "off",
  levelerRefDb: null,
  levelerGainDb: 0,
  workerStallTripped: false,
  watchdogReason: null,
  drmSilentInput: false,
  streamTrackState: "unknown",
  noticeText: null,
  lastError: null,
};

const telemetryPorts = new Set();

let audioCtx = null;
let feederNode = null;
let workletNode = null;
let activeDf3Worker = null;
let activeSpleeterWorker = null;
let activeSpleeterAccompWorker = null;
let spleeterTerminateTimer = null;
let spleeterTransitionSeq = 0;

let compiledDf3Module = null;
let cachedOrtWasmBytes = null;
let workletModulesLoaded = new Set();

let activeBridgePort = null;
let activeBridgeTabId = null;
let currentBypass = false;
let currentSideCut = true;
let currentProcessingMode = "live";
let currentVideoSyncEnabled = false;

let lastVideoSyncTabId = null;
let lastVideoSyncActive = false;
let lastVideoSyncDelayMs = 0;
let videoSyncBusy = false;

let spikeStats = {
  ipcChunks: 0,
  feederUnderruns: 0,
  feederTrims: 0,
  reconnectCount: 0,
  lastLogMs: 0,
};

let memorySession = { ...DEFAULT_SESSION };

function normalizeMode(val) {
  return val === "music" ? "music" : "live";
}

function broadcastSnapshot(snapshot) {
  for (const port of telemetryPorts) {
    try {
      port.postMessage({ type: "state", state: snapshot });
    } catch {
      telemetryPorts.delete(port);
    }
  }
}

async function getSettings() {
  const stored = await extApi.storage.local.get(null);
  if (stored.settingsVersion !== SETTINGS_VERSION) {
    const migrated = {
      settingsVersion: SETTINGS_VERSION,
      sideCutEnabled: typeof stored.sideCutEnabled === "boolean" ? stored.sideCutEnabled : true,
      processingMode: normalizeMode(stored.processingMode),
      videoSyncEnabled:
        typeof stored.videoSyncEnabled === "boolean" ? stored.videoSyncEnabled : false,
    };
    await extApi.storage.local.set(migrated);
    return migrated;
  }
  return {
    settingsVersion: SETTINGS_VERSION,
    sideCutEnabled: typeof stored.sideCutEnabled === "boolean" ? stored.sideCutEnabled : true,
    processingMode: normalizeMode(stored.processingMode),
    videoSyncEnabled:
      typeof stored.videoSyncEnabled === "boolean" ? stored.videoSyncEnabled : false,
  };
}

async function saveSettings(patch) {
  const cur = await getSettings();
  const next = {
    settingsVersion: SETTINGS_VERSION,
    sideCutEnabled:
      typeof patch.sideCutEnabled === "boolean" ? patch.sideCutEnabled : cur.sideCutEnabled,
    processingMode:
      patch.processingMode !== undefined ? normalizeMode(patch.processingMode) : cur.processingMode,
    videoSyncEnabled:
      typeof patch.videoSyncEnabled === "boolean" ? patch.videoSyncEnabled : cur.videoSyncEnabled,
  };
  await extApi.storage.local.set(next);
  currentSideCut = next.sideCutEnabled;
  currentProcessingMode = next.processingMode;
  currentVideoSyncEnabled = next.videoSyncEnabled;
  return next;
}

async function getSession() {
  try {
    if (extApi.storage.session) {
      const stored = await extApi.storage.session.get(DEFAULT_SESSION);
      memorySession = { ...DEFAULT_SESSION, ...stored };
      return memorySession;
    }
  } catch {
    // Fallback to in-memory session state
  }
  return { ...memorySession };
}

async function getFullSnapshot() {
  const [settings, session, activeTabs] = await Promise.all([
    getSettings(),
    getSession(),
    extApi.tabs.query({ active: true, currentWindow: true }).catch(() => []),
  ]);
  const curTab = activeTabs && activeTabs[0] ? activeTabs[0] : null;
  return {
    ...settings,
    ...session,
    currentActiveTabId: curTab && typeof curTab.id === "number" ? curTab.id : null,
    currentActiveTabTitle: curTab && curTab.title ? curTab.title : "",
    currentActiveTabAudible: Boolean(curTab && curTab.audible),
  };
}

async function updateSession(patch) {
  const cur = await getSession();
  const next = { ...cur, ...patch };
  memorySession = next;
  if (extApi.storage.session) {
    try {
      await extApi.storage.session.set(next);
    } catch {
      // ignore
    }
  }
  if (telemetryPorts.size > 0) {
    broadcastSnapshot(await getFullSnapshot());
  }
  return next;
}

async function disableVideoSyncOnTab(tabId) {
  if (typeof tabId === "number") {
    try {
      await extApi.tabs.sendMessage(tabId, {
        type: "KVL_VIDEO_SYNC_UPDATE",
        enabled: false,
        delayMs: 0,
      });
    } catch {
      // ignore
    }
  }
  if (lastVideoSyncTabId === tabId || tabId === null) {
    lastVideoSyncTabId = null;
    lastVideoSyncActive = false;
    lastVideoSyncDelayMs = 0;
  }
}

async function syncVideoOverlayIfNeeded(forceSend = false) {
  if (videoSyncBusy) return;
  videoSyncBusy = true;
  try {
    const [settings, session] = await Promise.all([getSettings(), getSession()]);
    const delayMs = Math.round(
      Number(session.measuredAudioDelayMs || session.estimatedDeltaMs || 0)
    );
    const shouldSync = Boolean(
      session.active &&
        !session.bypass &&
        typeof session.tabId === "number" &&
        settings.processingMode === "music" &&
        settings.videoSyncEnabled &&
        session.activeTier === "tier2-spleeter" &&
        delayMs >= 40
    );

    if (!shouldSync) {
      if (lastVideoSyncActive && typeof lastVideoSyncTabId === "number") {
        await disableVideoSyncOnTab(lastVideoSyncTabId);
      }
      if (session.videoSyncState !== "off") {
        await updateSession({ videoSyncState: "off" });
      }
      return;
    }

    if (lastVideoSyncActive && lastVideoSyncTabId !== null && lastVideoSyncTabId !== session.tabId) {
      await disableVideoSyncOnTab(lastVideoSyncTabId);
    }

    const delayDelta = Math.abs(delayMs - lastVideoSyncDelayMs);
    if (
      !forceSend &&
      lastVideoSyncActive &&
      lastVideoSyncTabId === session.tabId &&
      delayDelta < 8
    ) {
      return;
    }

    let resp = null;
    try {
      resp = await extApi.tabs.sendMessage(session.tabId, {
        type: "KVL_VIDEO_SYNC_UPDATE",
        enabled: true,
        delayMs,
      });
    } catch {
      resp = null;
    }

    if (!resp || !resp.ok) {
      await extApi.scripting.executeScript({
        target: { tabId: session.tabId, allFrames: true },
        files: ["video-sync-bridge.js"],
      });
      resp = await extApi.tabs.sendMessage(session.tabId, {
        type: "KVL_VIDEO_SYNC_UPDATE",
        enabled: true,
        delayMs,
      });
    }

    lastVideoSyncTabId = session.tabId;
    lastVideoSyncActive = true;
    lastVideoSyncDelayMs = delayMs;

    const nextSyncState = (resp && resp.videoSyncState) || "syncing";
    if (session.videoSyncState !== nextSyncState) {
      await updateSession({ videoSyncState: nextSyncState });
    }
  } catch {
    lastVideoSyncActive = false;
  } finally {
    videoSyncBusy = false;
  }
}

function isRestrictedUrl(url) {
  if (!url) return true;
  if (
    url.startsWith("about:") ||
    url.startsWith("moz-extension:") ||
    url.startsWith("chrome:") ||
    url.startsWith("view-source:") ||
    url.startsWith("file:")
  ) {
    return true;
  }
  try {
    const parsed = new URL(url);
    if (parsed.hostname === "addons.mozilla.org" || parsed.hostname === "accounts.firefox.com") {
      return true;
    }
  } catch {
    return true;
  }
  return false;
}

async function loadDf3WasmModule() {
  if (compiledDf3Module) return compiledDf3Module;
  const wasmUrl = extApi.runtime.getURL("models/df_bg.wasm");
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
    const ortWasmUrl = extApi.runtime.getURL("ort/ort-wasm-simd-threaded.wasm");
    const resp = await fetch(ortWasmUrl);
    if (!resp.ok) {
      throw new Error(`Bundled ONNX Runtime WASM missing (${resp.status}).`);
    }
    cachedOrtWasmBytes = await resp.arrayBuffer();
  }
  return cachedOrtWasmBytes.slice(0);
}

async function ensureWorkletModule(fileName) {
  if (!audioCtx || workletModulesLoaded.has(fileName)) return;
  await audioCtx.audioWorklet.addModule(extApi.runtime.getURL(fileName));
  workletModulesLoaded.add(fileName);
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
    spleeterTerminateTimer = setTimeout(finalize, 85);
  }
}

async function activateTier2SpleeterIfDesired() {
  if (currentProcessingMode !== "music" || !audioCtx || !workletNode) return;
  if (activeSpleeterWorker) return;

  const mySeq = ++spleeterTransitionSeq;
  const modelCache = globalThis.KvlModelCache;
  if (!modelCache || typeof modelCache.ensureSpleeterModelsLoaded !== "function") {
    await updateSession({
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
      void updateSession({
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
    await updateSession({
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

    accompWorker = new Worker(extApi.runtime.getURL("spleeter-accomp-worker.js"), {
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

    spWorker = new Worker(extApi.runtime.getURL("spleeter-worker.js"), {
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
        await updateSession({
          modelCacheState: "ready",
          modelDownloadPct: 100,
          activeTier: "tier1-df3",
          spleeterBackend: null,
          df3PolishActive: false,
          runtimeLabel: TIER1_LABEL,
          noticeText:
            readyInfo.error ||
            "Switched to Zero-Lag mode to prevent audio stutter on this device.",
        });
        void syncVideoOverlayIfNeeded(true);
      }
      return;
    }

    spWorker.onmessage = (ev) => {
      const msg = ev.data || {};
      if (msg.type === "rtf-overload" || msg.type === "worker-fatal") {
        stopSpleeterWorker(false);
        void updateSession({
          modelCacheState: "ready",
          modelDownloadPct: 100,
          activeTier: "tier1-df3",
          spleeterBackend: null,
          df3PolishActive: false,
          runtimeLabel: TIER1_LABEL,
          noticeText:
            msg.type === "rtf-overload"
              ? "Switched to Zero-Lag mode to prevent audio stutter on this device."
              : "Music separator restarted in Zero-Lag mode.",
        });
        void syncVideoOverlayIfNeeded(true);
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

    await updateSession({
      modelCacheState: "ready",
      modelDownloadPct: 100,
      activeTier: "tier2-spleeter",
      spleeterBackend: readyInfo.backend || "simd2w-tierB",
      df3PolishActive: Boolean(readyInfo.df3PolishActive),
      runtimeLabel: TIER2_LABEL,
      noticeText: null,
    });
    void syncVideoOverlayIfNeeded(true);
  } catch {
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
    await updateSession({
      modelCacheState: "unavailable",
      modelDownloadPct: 0,
      activeTier: "tier1-df3",
      spleeterBackend: null,
      df3PolishActive: false,
      runtimeLabel: TIER1_LABEL,
      noticeText: "Heavy Music mode could not start — filtering with Zero-Lag mode.",
    });
    void syncVideoOverlayIfNeeded(true);
  }
}

function teardownAudioPipeline() {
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
  if (feederNode) {
    try {
      feederNode.disconnect();
    } catch {
      // ignore
    }
    feederNode = null;
  }
  if (workletNode) {
    try {
      workletNode.disconnect();
    } catch {
      // ignore
    }
    workletNode = null;
  }
  if (audioCtx) {
    try {
      void audioCtx.close();
    } catch {
      // ignore
    }
    audioCtx = null;
  }
  workletModulesLoaded = new Set();
}

async function startAudioPipeline(inputSampleRate) {
  teardownAudioPipeline();
  const settings = await getSettings();
  currentSideCut = settings.sideCutEnabled;
  currentProcessingMode = settings.processingMode;
  currentVideoSyncEnabled = settings.videoSyncEnabled;

  const targetSr = inputSampleRate === 48000 ? 48000 : 48000;
  audioCtx = new AudioContext({ sampleRate: targetSr, latencyHint: "interactive" });
  if (audioCtx.state === "suspended") {
    await audioCtx.resume();
  }

  const sr = audioCtx.sampleRate;
  const srMismatch = sr !== 48000;

  await ensureWorkletModule("firefox-feeder-worklet.js");
  feederNode = new AudioWorkletNode(audioCtx, "kvl-firefox-feeder", {
    numberOfInputs: 0,
    numberOfOutputs: 1,
    outputChannelCount: [2],
  });

  feederNode.port.onmessage = (ev) => {
    const data = ev.data || {};
    if (data.type === "feeder-stats") {
      spikeStats.feederUnderruns = data.underrunCount || 0;
      spikeStats.feederTrims = data.trimCount || 0;
    }
  };

  let activeRuntimeLabel = "Causal Stereo M/S DSP (Fallback)";
  let df3Succeeded = false;

  try {
    const wasmModule = await loadDf3WasmModule();
    await ensureWorkletModule("df3-worklet.js");

    const channel = new MessageChannel();
    const worker = new Worker(extApi.runtime.getURL("df3-worker.js"));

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
          attenuationLimit: DF3_PRESET.attenuationLimit,
          postFilterBeta: DF3_PRESET.postFilterBeta,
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
        smoothTransitionsEnabled: DF3_PRESET.smoothTransitionsEnabled,
        levelerEnabled: DF3_PRESET.levelerEnabled,
        dryBlendPct: DF3_PRESET.dryBlendPct,
      },
    });
    workletNode.port.postMessage({ type: "attach-worker-port", port: channel.port1 }, [
      channel.port1,
    ]);
    df3Succeeded = true;
  } catch (err) {
    if (activeDf3Worker) {
      try {
        activeDf3Worker.terminate();
      } catch {
        // ignore
      }
      activeDf3Worker = null;
    }
    await ensureWorkletModule("kvl-worklet.js");
    workletNode = new AudioWorkletNode(audioCtx, "kvl-single-thread-processor", {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      outputChannelCount: [2],
      processorOptions: {
        bypass: currentBypass,
      },
    });
    await updateSession({
      runtimeLabel: "Causal Stereo M/S DSP (Fallback)",
      activeTier: "fallback-ms",
      lastError: err instanceof Error ? err.message : "DeepFilterNet3 Worker fallback active",
    });
  }

  workletNode.port.onmessage = (event) => {
    const data = event.data || {};
    if (data.type === "telemetry") {
      const ctxOutLatencyMs = audioCtx
        ? ((Number(audioCtx.baseLatency) || 0) + (Number(audioCtx.outputLatency) || 0)) * 1000
        : 0;
      const measuredAudioDelayMs =
        (Number(data.estimatedDeltaMs) || 0) + ctxOutLatencyMs + FIREFOX_BRIDGE_FEEDER_DELAY_MS;
      const now = Date.now();
      if (now - spikeStats.lastLogMs >= 10000) {
        spikeStats.lastLogMs = now;
        console.info("[KeepVoiceLive Firefox v1.2]", {
          runtime: data.runtimeLabel || activeRuntimeLabel,
          activeTier: data.activeTier || "tier1-df3",
          spleeterBackend: data.spleeterBackend || null,
          df3PolishActive: Boolean(data.df3PolishActive),
          spleeterRtf: Number((data.spleeterRtf || 0).toFixed(2)),
          avgFrameMs: Number((data.avgFrameMs || 0).toFixed(2)),
          estimatedDeltaMs: Number((data.estimatedDeltaMs || 0).toFixed(1)),
          measuredAudioDelayMs: Number(measuredAudioDelayMs.toFixed(1)),
          df3Underruns: data.underrunCount || 0,
          feederUnderruns: spikeStats.feederUnderruns,
          feederTrims: spikeStats.feederTrims,
          ipcChunks: spikeStats.ipcChunks,
          reconnectCount: spikeStats.reconnectCount,
        });
      }
      void updateSession({
        activeTier: data.activeTier || "tier1-df3",
        spleeterRtf: data.spleeterRtf ?? 0,
        spleeterBackend: data.spleeterBackend ?? null,
        df3PolishActive: Boolean(data.df3PolishActive),
        measuredAudioDelayMs,
        frameLength: data.frameLength || 480,
        avgFrameMs: data.avgFrameMs || 0,
        estimatedDeltaMs: data.estimatedDeltaMs || 0,
        arrivalP50Ms: data.arrivalP50Ms ?? 0,
        arrivalP99Ms: data.arrivalP99Ms ?? 0,
        arrivalMaxMs: data.arrivalMaxMs ?? 0,
        targetBufferFrames: data.targetBufferFrames ?? 2,
        underrunCount: (data.underrunCount || 0) + spikeStats.feederUnderruns,
        levelerPhase: data.levelerPhase || (DF3_PRESET.levelerEnabled ? "learning" : "off"),
        levelerRefDb: data.levelerRefDb ?? null,
        levelerGainDb: data.levelerGainDb ?? 0,
        drmSilentInput: Boolean(data.drmSilentInput),
        streamTrackState: activeBridgePort ? "live" : "ended",
        sampleRate: sr,
        sampleRateMismatch: srMismatch,
        runtimeLabel: data.runtimeLabel || activeRuntimeLabel,
      }).then(() => {
        void syncVideoOverlayIfNeeded();
      });
    } else if (data.type === "spleeter-fallback") {
      stopSpleeterWorker(false);
      void updateSession({
        modelCacheState: "ready",
        modelDownloadPct: 100,
        activeTier: "tier1-df3",
        spleeterBackend: null,
        df3PolishActive: false,
        runtimeLabel: TIER1_LABEL,
        noticeText: data.reason || "Switched to Zero-Lag mode to prevent audio stutter.",
      }).then(() => {
        void syncVideoOverlayIfNeeded(true);
      });
    } else if (data.type === "watchdog-tripped") {
      currentBypass = true;
      void updateSession({
        bypass: true,
        workerStallTripped: true,
        watchdogReason: data.reason || "Worker processing stall detected",
      }).then(() => {
        void syncVideoOverlayIfNeeded(true);
      });
    }
  };

  feederNode.connect(workletNode);
  workletNode.connect(audioCtx.destination);

  await updateSession({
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

async function stopActiveCapture() {
  const prevTabId = activeBridgeTabId ?? (await getSession()).tabId;

  if (activeBridgePort) {
    try {
      activeBridgePort.postMessage({ type: "stop" });
      activeBridgePort.disconnect();
    } catch {
      // ignore
    }
    activeBridgePort = null;
  }
  activeBridgeTabId = null;
  currentBypass = false;
  teardownAudioPipeline();

  if (typeof prevTabId === "number") {
    await disableVideoSyncOnTab(prevTabId);
    try {
      await extApi.tabs.sendMessage(prevTabId, { type: "KVL_STOP_BRIDGE" });
    } catch {
      // Tab may already be closed or not injected
    }
  }

  await updateSession({ ...DEFAULT_SESSION });
}

async function startCaptureOnActiveTab() {
  const [tab] = await extApi.tabs.query({ active: true, currentWindow: true });
  if (!tab || typeof tab.id !== "number") {
    await updateSession({ lastError: "No active tab found." });
    return false;
  }

  if (isRestrictedUrl(tab.url || "")) {
    await updateSession({
      active: false,
      pickerActive: false,
      capturedTabTitle: tab.title || "Restricted Tab",
      noticeText:
        "Browser system pages and add-on stores cannot be filtered. Open a video or audio tab and try again.",
      lastError: null,
    });
    return false;
  }

  if (activeBridgeTabId !== null && activeBridgeTabId !== tab.id) {
    await stopActiveCapture();
  }

  let results = [];
  try {
    results = await extApi.scripting.executeScript({
      target: { tabId: tab.id, allFrames: true },
      files: ["content-bridge.js"],
    });
  } catch (err) {
    await updateSession({
      active: false,
      pickerActive: false,
      capturedTabTitle: tab.title || `Tab #${tab.id}`,
      noticeText: null,
      lastError:
        err instanceof Error
          ? err.message
          : "Could not access this tab. Reload the page and click Turn ON again.",
    });
    return false;
  }

  const frames = (results || [])
    .filter((r) => r && r.result)
    .map((r) => ({ frameId: r.frameId, ...r.result }));

  const framesWithPlayable = frames.filter((f) => f.playableCount > 0);
  const totalPlayable = framesWithPlayable.reduce((sum, f) => sum + f.playableCount, 0);
  const topFrame = frames.find((f) => f.isTop) || frames[0] || null;
  const anyCrossOriginIframes = frames.some((f) => f.hasCrossOriginIframes);

  if (totalPlayable === 0) {
    const noticeText = anyCrossOriginIframes
      ? "Embedded third-party players can't be captured on this page — open the video in its own tab."
      : "No playable video or audio found in this tab. Start playback and click Turn ON again.";
    await updateSession({
      active: false,
      pickerActive: false,
      tabId: tab.id,
      capturedTabTitle: tab.title || `Tab #${tab.id}`,
      noticeText,
      lastError: null,
    });
    return false;
  }

  if (totalPlayable === 1 && framesWithPlayable.length === 1) {
    const targetFrameId = framesWithPlayable[0].frameId;
    await updateSession({
      pickerActive: false,
      tabId: tab.id,
      capturedTabTitle: tab.title || `Tab #${tab.id}`,
      noticeText: null,
      lastError: null,
    });
    const resp = await extApi.tabs.sendMessage(
      tab.id,
      { type: "KVL_AUTO_HOOK" },
      { frameId: targetFrameId }
    );
    return Boolean(resp && resp.ok);
  }

  await updateSession({
    active: false,
    pickerActive: true,
    tabId: tab.id,
    capturedTabTitle: tab.title || `Tab #${tab.id}`,
    noticeText: null,
    lastError: null,
  });

  const bannerFrameId = topFrame ? topFrame.frameId : framesWithPlayable[0].frameId;
  await Promise.all(
    framesWithPlayable.map((f) =>
      extApi.tabs
        .sendMessage(
          tab.id,
          { type: "KVL_START_PICKER", showBanner: f.frameId === bannerFrameId },
          { frameId: f.frameId }
        )
        .catch(() => {})
    )
  );
  return true;
}

extApi.runtime.onConnect.addListener((port) => {
  if (port.name === "telemetry") {
    telemetryPorts.add(port);
    port.onDisconnect.addListener(() => {
      telemetryPorts.delete(port);
    });
    void getFullSnapshot().then((snapshot) => {
      try {
        port.postMessage({ type: "state", state: snapshot });
      } catch {
        telemetryPorts.delete(port);
      }
    });
    return;
  }

  if (port.name === "kvl-audio-bridge") {
    const senderTab = port.sender && port.sender.tab ? port.sender.tab : null;
    const tabId = senderTab && typeof senderTab.id === "number" ? senderTab.id : null;
    const tabTitle = senderTab && senderTab.title ? senderTab.title : "";

    if (activeBridgePort && activeBridgePort !== port) {
      try {
        activeBridgePort.postMessage({ type: "stop" });
        activeBridgePort.disconnect();
      } catch {
        // ignore
      }
    }

    activeBridgePort = port;
    activeBridgeTabId = tabId;

    port.onMessage.addListener((msg) => {
      if (!msg || port !== activeBridgePort) return;

      if (msg.type === "hello") {
        if (msg.isReconnect) {
          spikeStats.reconnectCount = msg.reconnectCount || spikeStats.reconnectCount + 1;
        } else {
          spikeStats = {
            ipcChunks: 0,
            feederUnderruns: 0,
            feederTrims: 0,
            reconnectCount: 0,
            lastLogMs: Date.now(),
          };
        }

        void (async () => {
          try {
            if (msg.isReconnect) {
              const prevSession = await getSession();
              currentBypass = Boolean(prevSession.bypass);
            } else {
              currentBypass = false;
            }
            const settings = await getSettings();
            await updateSession({
              active: true,
              pickerActive: false,
              bypass: currentBypass,
              tabId,
              capturedTabTitle:
                tabTitle || msg.pageTitle || (tabId ? `Tab #${tabId}` : "Active Tab"),
              runtimeLabel: "Starting DeepFilterNet3 Worker WASM...",
              activeTier: "tier1-df3",
              modelCacheState: settings.processingMode === "music" ? "checking" : "idle",
              modelDownloadPct: 0,
              streamTrackState: "live",
              noticeText: null,
              lastError: null,
            });
            await startAudioPipeline(msg.sampleRate || 48000);
            if (port === activeBridgePort) {
              port.postMessage({ type: "engine-ready" });
            }
          } catch (err) {
            await updateSession({
              active: false,
              lastError:
                err instanceof Error ? err.message : "Audio engine failed to start in background.",
            });
            try {
              port.postMessage({ type: "stop" });
              port.disconnect();
            } catch {
              // ignore
            }
          }
        })();
      } else if (msg.type === "pcm" && msg.pcm && feederNode) {
        spikeStats.ipcChunks++;
        let buf = null;
        if (ArrayBuffer.isView(msg.pcm)) {
          buf = msg.pcm.buffer.slice(msg.pcm.byteOffset, msg.pcm.byteOffset + msg.pcm.byteLength);
        } else if (msg.pcm && typeof msg.pcm.byteLength === "number") {
          buf = msg.pcm;
        }
        if (buf) {
          feederNode.port.postMessage({ type: "pcm", buffer: buf }, [buf]);
        }
      } else if (msg.type === "bridge-stopping") {
        teardownAudioPipeline();
        activeBridgePort = null;
        activeBridgeTabId = null;
        void updateSession({ ...DEFAULT_SESSION });
      }
    });

    port.onDisconnect.addListener(() => {
      if (port !== activeBridgePort) return;
      activeBridgePort = null;
      activeBridgeTabId = null;
      teardownAudioPipeline();
      void updateSession({ ...DEFAULT_SESSION });
    });
  }
});

extApi.tabs.onRemoved.addListener((removedTabId) => {
  if (removedTabId === activeBridgeTabId) {
    void stopActiveCapture();
  }
});

extApi.commands.onCommand.addListener((command) => {
  if (command !== "toggle-filtering") return;
  void (async () => {
    try {
      const [session, activeTabs] = await Promise.all([
        getSession(),
        extApi.tabs.query({ active: true, currentWindow: true }),
      ]);
      const curTab = activeTabs && activeTabs[0] ? activeTabs[0] : null;
      const isActiveOnCurrentTab =
        (session.active || session.pickerActive) &&
        curTab &&
        typeof curTab.id === "number" &&
        session.tabId === curTab.id;

      if (isActiveOnCurrentTab) {
        await stopActiveCapture();
      } else {
        await startCaptureOnActiveTab();
      }
    } catch (err) {
      await updateSession({
        active: false,
        pickerActive: false,
        lastError: err instanceof Error ? err.message : "Extension capture error",
      });
    }
  })();
});

extApi.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (!msg || typeof msg.type !== "string") return false;
  (async () => {
    try {
      if (msg.type === "TOGGLE_ON") {
        const ok = await startCaptureOnActiveTab();
        sendResponse({ ok });
      } else if (msg.type === "RESTORE_ORIGINAL") {
        await stopActiveCapture();
        sendResponse({ ok: true });
      } else if (msg.type === "SET_BYPASS") {
        currentBypass = Boolean(msg.bypass);
        workletNode?.port.postMessage({ bypass: currentBypass });
        await updateSession({
          bypass: currentBypass,
          workerStallTripped: false,
          watchdogReason: null,
        });
        void syncVideoOverlayIfNeeded(true);
        sendResponse({ ok: true });
      } else if (msg.type === "SET_CONFIG") {
        const patch = {};
        if (typeof msg.sideCutEnabled === "boolean") {
          patch.sideCutEnabled = msg.sideCutEnabled;
        }
        if (typeof msg.processingMode === "string") {
          patch.processingMode = normalizeMode(msg.processingMode);
        }
        if (typeof msg.videoSyncEnabled === "boolean") {
          patch.videoSyncEnabled = msg.videoSyncEnabled;
        }
        const prevMode = currentProcessingMode;
        const next = await saveSettings(patch);
        if (typeof patch.sideCutEnabled === "boolean") {
          workletNode?.port.postMessage({ sideCutEnabled: next.sideCutEnabled });
        }
        if (next.processingMode !== prevMode) {
          if (next.processingMode === "music") {
            if (audioCtx && workletNode) {
              await updateSession({ modelCacheState: "checking", noticeText: null });
              void activateTier2SpleeterIfDesired();
            }
          } else {
            stopSpleeterWorker(false);
            await updateSession({
              activeTier: "tier1-df3",
              modelCacheState: "idle",
              modelDownloadPct: 0,
              spleeterBackend: null,
              df3PolishActive: false,
              videoSyncState: "off",
              noticeText: null,
            });
          }
        }
        void syncVideoOverlayIfNeeded(true);
        if (telemetryPorts.size > 0) {
          broadcastSnapshot(await getFullSnapshot());
        }
        sendResponse({ ok: true });
      } else if (msg.type === "KVL_PICKER_CANCELLED") {
        const tabId = sender?.tab?.id ?? (await getSession()).tabId;
        if (typeof tabId === "number") {
          void extApi.tabs.sendMessage(tabId, { type: "KVL_CANCEL_PICKER" }).catch(() => {});
        }
        await updateSession({ pickerActive: false, noticeText: null });
        sendResponse({ ok: true });
      } else if (msg.type === "KVL_PICKER_SELECTED") {
        const tabId = sender?.tab?.id ?? (await getSession()).tabId;
        if (typeof tabId === "number") {
          void extApi.tabs.sendMessage(tabId, { type: "KVL_CANCEL_PICKER" }).catch(() => {});
        }
        await updateSession({ pickerActive: false });
        sendResponse({ ok: true });
      } else if (msg.type === "KVL_BRIDGE_NOTICE") {
        await updateSession({
          active: false,
          pickerActive: false,
          noticeText: msg.noticeText || null,
          lastError: null,
        });
        sendResponse({ ok: true });
      } else {
        sendResponse({ ok: false });
      }
    } catch (err) {
      await updateSession({
        active: false,
        pickerActive: false,
        lastError: err instanceof Error ? err.message : "Extension capture error",
      });
      sendResponse({ ok: false });
    }
  })();
  return true;
});
