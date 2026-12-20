// Keep Voice Live — Firefox 140+ MV3 Background Event Page & Local Audio Engine (GPL-3.0-or-later)
// Runs inside moz-extension:// (immune to YouTube CSP & Trusted Types) with minimal permissions:
// activeTab, scripting, storage (zero host_permissions / <all_urls>).
// Receives 512-sample stereo Int16 PCM over runtime.Port from content-bridge.js and processes it
// through DeepFilterNet3 Worker WASM (48 kHz) with automatic fallback to kvl-worklet.js.
"use strict";

const extApi = typeof browser !== "undefined" ? browser : chrome;

const SETTINGS_VERSION = 5;

const DF3_PRESET = {
  attenuationLimit: 45,
  postFilterBeta: 0.005,
  smoothTransitionsEnabled: false,
  levelerEnabled: true,
  dryBlendPct: 0,
};

const DEFAULT_SESSION = {
  active: false,
  pickerActive: false,
  bypass: false,
  tabId: null,
  capturedTabTitle: "",
  runtimeLabel: "Idle",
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
let activeWorker = null;
let compiledDf3Module = null;
let workletModulesLoaded = new Set();

let activeBridgePort = null;
let activeBridgeTabId = null;
let currentBypass = false;
let currentSideCut = true;

// Spike telemetry counters (for empirical 1-day Firefox latency & sleep-recovery check)
let spikeStats = {
  ipcChunks: 0,
  feederUnderruns: 0,
  feederTrims: 0,
  reconnectCount: 0,
  lastLogMs: 0,
};

let memorySession = { ...DEFAULT_SESSION };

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
    };
    await extApi.storage.local.set(migrated);
    return migrated;
  }
  return {
    settingsVersion: SETTINGS_VERSION,
    sideCutEnabled: typeof stored.sideCutEnabled === "boolean" ? stored.sideCutEnabled : true,
  };
}

async function saveSettings(patch) {
  const cur = await getSettings();
  const next = {
    settingsVersion: SETTINGS_VERSION,
    sideCutEnabled:
      typeof patch.sideCutEnabled === "boolean" ? patch.sideCutEnabled : cur.sideCutEnabled,
  };
  await extApi.storage.local.set(next);
  currentSideCut = next.sideCutEnabled;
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

async function ensureWorkletModule(fileName) {
  if (!audioCtx || workletModulesLoaded.has(fileName)) return;
  await audioCtx.audioWorklet.addModule(extApi.runtime.getURL(fileName));
  workletModulesLoaded.add(fileName);
}

function teardownAudioPipeline() {
  if (activeWorker) {
    try {
      activeWorker.postMessage({ type: "destroy" });
      activeWorker.terminate();
    } catch {
      // ignore
    }
    activeWorker = null;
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
        smoothTransitionsEnabled: DF3_PRESET.smoothTransitionsEnabled,
        levelerEnabled: DF3_PRESET.levelerEnabled,
        dryBlendPct: DF3_PRESET.dryBlendPct,
      },
    });
    workletNode.port.postMessage({ type: "attach-worker-port", port: channel.port1 }, [
      channel.port1,
    ]);
  } catch (err) {
    if (activeWorker) {
      try {
        activeWorker.terminate();
      } catch {
        // ignore
      }
      activeWorker = null;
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
      lastError: err instanceof Error ? err.message : "DeepFilterNet3 Worker fallback active",
    });
  }

  workletNode.port.onmessage = (event) => {
    const data = event.data || {};
    if (data.type === "telemetry") {
      const now = Date.now();
      if (now - spikeStats.lastLogMs >= 10000) {
        spikeStats.lastLogMs = now;
        console.info("[KeepVoiceLive Firefox Spike]", {
          runtime: data.runtimeLabel || activeRuntimeLabel,
          avgFrameMs: Number((data.avgFrameMs || 0).toFixed(2)),
          estimatedDeltaMs: Number((data.estimatedDeltaMs || 0).toFixed(1)),
          df3Underruns: data.underrunCount || 0,
          feederUnderruns: spikeStats.feederUnderruns,
          feederTrims: spikeStats.feederTrims,
          ipcChunks: spikeStats.ipcChunks,
          reconnectCount: spikeStats.reconnectCount,
        });
      }
      void updateSession({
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
      });
    } else if (data.type === "watchdog-tripped") {
      currentBypass = true;
      void updateSession({
        bypass: true,
        workerStallTripped: true,
        watchdogReason: data.reason || "Worker processing stall detected",
      });
    }
  };

  feederNode.connect(workletNode);
  workletNode.connect(audioCtx.destination);

  await updateSession({
    runtimeLabel: activeRuntimeLabel,
    sampleRate: sr,
    sampleRateMismatch: srMismatch,
    lastError: null,
  });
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
      noticeText: "Browser system pages and add-on stores cannot be filtered. Open a video or audio tab and try again.",
      lastError: null,
    });
    return false;
  }

  // Stop any previous tab capture first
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

  // Multiple players detected -> trigger Point-and-Pick teal highlight prompt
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
            await updateSession({
              active: true,
              pickerActive: false,
              bypass: currentBypass,
              tabId,
              capturedTabTitle: tabTitle || msg.pageTitle || (tabId ? `Tab #${tabId}` : "Active Tab"),
              runtimeLabel: "Starting DeepFilterNet3 Worker WASM...",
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
        // Cross-realm safe buffer extraction for 2 KB Int16Array PCM chunks over Firefox runtime.Port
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
        sendResponse({ ok: true });
      } else if (msg.type === "SET_CONFIG") {
        const patch = {};
        if (typeof msg.sideCutEnabled === "boolean") {
          patch.sideCutEnabled = msg.sideCutEnabled;
        }
        const next = await saveSettings(patch);
        workletNode?.port.postMessage({ sideCutEnabled: next.sideCutEnabled });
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
