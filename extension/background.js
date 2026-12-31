// Keep Voice Live v1.2.0 — MV3 Background Service Worker (GPL-3.0-or-later)
// Minimal required permissions: activeTab, tabCapture, offscreen (reasons: ['USER_MEDIA', 'WORKERS']), storage.
// Optional user-gesture permission: scripting (used strictly when the user opts into "Sync Video to Voice").
// Persistent storage saves only local user preferences (Music Side-Cut, Separation Mode, Video Sync toggle).
// Ephemeral session state lives in chrome.storage.session and streams to the popup while open.

const OFFSCREEN_PATH = 'offscreen.html';

const SETTINGS_VERSION = 7;

const DEFAULT_SETTINGS = {
  settingsVersion: SETTINGS_VERSION,
  sideCutEnabled: true,
  processingMode: 'live', // 'live' (Tier 1 Zero-Lag DF3) | 'music' (Tier 2 Low-Latency T=64 Spleeter + DF3 Polish)
  videoSyncEnabled: false,
};

// Retuned Tier 1 DeepFilterNet3 production preset (48 kHz Worker WASM):
// 20 dB ceiling + 0.0 post-filter + 10% phase-aligned dry Mid blend + smooth -4.5 dB pause dip
const DF3_PRESET = {
  attenuationLimit: 20,
  postFilterBeta: 0.0,
  smoothTransitionsEnabled: true,
  levelerEnabled: true,
  dryBlendPct: 10,
};

const DEFAULT_SESSION = {
  active: false,
  bypass: false,
  tabId: null,
  capturedTabTitle: '',
  runtimeLabel: 'Idle',
  activeTier: 'tier1-df3',
  modelCacheState: 'idle',
  modelDownloadPct: 0,
  spleeterRtf: 0,
  spleeterBackend: null,
  df3PolishActive: false,
  measuredAudioDelayMs: 0,
  videoSyncState: 'off',
  noticeText: null,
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
  levelerPhase: 'off',
  levelerRefDb: null,
  levelerGainDb: 0,
  workerStallTripped: false,
  watchdogReason: null,
  drmSilentInput: false,
  streamTrackState: 'unknown',
  lastError: null,
};

const telemetryPorts = new Set();

let lastVideoSyncTabId = null;
let lastVideoSyncActive = false;
let lastVideoSyncDelayMs = 0;
let videoSyncBusy = false;

function normalizeMode(val) {
  return val === 'music' ? 'music' : 'live';
}

function broadcastSnapshot(snapshot) {
  for (const port of telemetryPorts) {
    try {
      port.postMessage({ type: 'state', state: snapshot });
    } catch {
      telemetryPorts.delete(port);
    }
  }
}

async function getSettings() {
  const stored = await chrome.storage.local.get(null);
  if (stored.settingsVersion !== SETTINGS_VERSION) {
    const migrated = {
      settingsVersion: SETTINGS_VERSION,
      sideCutEnabled: typeof stored.sideCutEnabled === 'boolean' ? stored.sideCutEnabled : true,
      processingMode: normalizeMode(stored.processingMode),
      videoSyncEnabled:
        typeof stored.videoSyncEnabled === 'boolean' ? stored.videoSyncEnabled : false,
    };
    await chrome.storage.local.clear();
    await chrome.storage.local.set(migrated);
    return migrated;
  }
  return {
    settingsVersion: SETTINGS_VERSION,
    sideCutEnabled: typeof stored.sideCutEnabled === 'boolean' ? stored.sideCutEnabled : true,
    processingMode: normalizeMode(stored.processingMode),
    videoSyncEnabled:
      typeof stored.videoSyncEnabled === 'boolean' ? stored.videoSyncEnabled : false,
  };
}

async function saveSettings(patch) {
  const cur = await getSettings();
  const next = {
    settingsVersion: SETTINGS_VERSION,
    sideCutEnabled:
      typeof patch.sideCutEnabled === 'boolean' ? patch.sideCutEnabled : cur.sideCutEnabled,
    processingMode:
      patch.processingMode !== undefined ? normalizeMode(patch.processingMode) : cur.processingMode,
    videoSyncEnabled:
      typeof patch.videoSyncEnabled === 'boolean' ? patch.videoSyncEnabled : cur.videoSyncEnabled,
  };
  await chrome.storage.local.set(next);
  return next;
}

async function getSession() {
  return chrome.storage.session.get(DEFAULT_SESSION);
}

async function getFullSnapshot() {
  const [settings, session, activeTabs] = await Promise.all([
    getSettings(),
    getSession(),
    chrome.tabs.query({ active: true, currentWindow: true }).catch(() => []),
  ]);
  const curTab = activeTabs && activeTabs[0] ? activeTabs[0] : null;
  return {
    ...settings,
    ...session,
    currentActiveTabId: curTab && typeof curTab.id === 'number' ? curTab.id : null,
    currentActiveTabTitle: curTab && curTab.title ? curTab.title : '',
    currentActiveTabAudible: Boolean(curTab && curTab.audible),
  };
}

async function updateSession(patch) {
  const cur = await getSession();
  const next = { ...cur, ...patch };
  await chrome.storage.session.set(next);
  if (telemetryPorts.size > 0) {
    broadcastSnapshot(await getFullSnapshot());
  }
  return next;
}

async function disableVideoSyncOnTab(tabId) {
  if (typeof tabId === 'number') {
    try {
      await chrome.tabs.sendMessage(tabId, {
        type: 'KVL_VIDEO_SYNC_UPDATE',
        enabled: false,
        delayMs: 0,
      });
    } catch {
      // Tab may not have video-sync-bridge injected or may be closed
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
        typeof session.tabId === 'number' &&
        settings.processingMode === 'music' &&
        settings.videoSyncEnabled &&
        session.activeTier === 'tier2-spleeter' &&
        delayMs >= 40
    );

    if (!shouldSync) {
      if (lastVideoSyncActive && typeof lastVideoSyncTabId === 'number') {
        await disableVideoSyncOnTab(lastVideoSyncTabId);
      }
      if (session.videoSyncState !== 'off') {
        await updateSession({ videoSyncState: 'off' });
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

    const hasScripting =
      Boolean(chrome.scripting) &&
      (await chrome.permissions.contains({ permissions: ['scripting'] }).catch(() => false));
    if (!hasScripting) {
      if (session.videoSyncState !== 'permission-needed') {
        await updateSession({ videoSyncState: 'permission-needed' });
      }
      return;
    }

    let resp = null;
    try {
      resp = await chrome.tabs.sendMessage(session.tabId, {
        type: 'KVL_VIDEO_SYNC_UPDATE',
        enabled: true,
        delayMs,
      });
    } catch {
      resp = null;
    }

    if (!resp || !resp.ok) {
      await chrome.scripting.executeScript({
        target: { tabId: session.tabId },
        files: ['video-sync-bridge.js'],
      });
      resp = await chrome.tabs.sendMessage(session.tabId, {
        type: 'KVL_VIDEO_SYNC_UPDATE',
        enabled: true,
        delayMs,
      });
    }

    lastVideoSyncTabId = session.tabId;
    lastVideoSyncActive = true;
    lastVideoSyncDelayMs = delayMs;

    const nextSyncState = (resp && resp.videoSyncState) || 'syncing';
    if (session.videoSyncState !== nextSyncState) {
      await updateSession({ videoSyncState: nextSyncState });
    }
  } catch {
    lastVideoSyncActive = false;
  } finally {
    videoSyncBusy = false;
  }
}

chrome.runtime.onConnect.addListener((port) => {
  if (port.name !== 'telemetry') return;
  telemetryPorts.add(port);
  port.onDisconnect.addListener(() => {
    telemetryPorts.delete(port);
  });
  void getFullSnapshot().then((snapshot) => {
    try {
      port.postMessage({ type: 'state', state: snapshot });
    } catch {
      telemetryPorts.delete(port);
    }
  });
});

async function ensureOffscreenDocument() {
  const contexts = await chrome.runtime.getContexts({
    contextTypes: ['OFFSCREEN_DOCUMENT'],
    documentUrls: [chrome.runtime.getURL(OFFSCREEN_PATH)],
  });
  if (contexts.length > 0) return;

  await chrome.offscreen.createDocument({
    url: OFFSCREEN_PATH,
    reasons: ['USER_MEDIA', 'WORKERS'],
    justification:
      'Capture the active tab audio stream via tabCapture and run the local single-threaded DeepFilterNet3 and Spleeter ONNX WebAssembly workers and AudioWorklet.',
  });
}

async function closeOffscreenDocument() {
  const contexts = await chrome.runtime.getContexts({
    contextTypes: ['OFFSCREEN_DOCUMENT'],
    documentUrls: [chrome.runtime.getURL(OFFSCREEN_PATH)],
  });
  if (contexts.length > 0) {
    await chrome.offscreen.closeDocument();
  }
}

async function startCaptureOnActiveTab() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tab || typeof tab.id !== 'number') {
    await updateSession({ lastError: 'No active tab found.' });
    return false;
  }

  const prevSession = await getSession();
  if (typeof prevSession.tabId === 'number') {
    await disableVideoSyncOnTab(prevSession.tabId);
  }

  try {
    await chrome.runtime.sendMessage({ type: 'OFFSCREEN_STOP' });
  } catch {
    // Offscreen may not exist yet
  }

  const streamId = await chrome.tabCapture.getMediaStreamId({ targetTabId: tab.id });
  await ensureOffscreenDocument();
  const settings = await getSettings();

  await updateSession({
    active: true,
    bypass: false,
    tabId: tab.id,
    capturedTabTitle: tab.title || `Tab #${tab.id}`,
    runtimeLabel: 'Starting DeepFilterNet3 Worker WASM...',
    activeTier: 'tier1-df3',
    modelCacheState: settings.processingMode === 'music' ? 'checking' : 'idle',
    modelDownloadPct: 0,
    spleeterRtf: 0,
    spleeterBackend: null,
    df3PolishActive: false,
    measuredAudioDelayMs: 0,
    videoSyncState: 'off',
    noticeText: null,
    frameLength: 480,
    avgFrameMs: 0,
    estimatedDeltaMs: 0,
    arrivalP50Ms: 0,
    arrivalP99Ms: 0,
    arrivalMaxMs: 0,
    targetBufferFrames: 2,
    underrunCount: 0,
    levelerPhase: DF3_PRESET.levelerEnabled ? 'learning' : 'off',
    levelerRefDb: null,
    levelerGainDb: 0,
    workerStallTripped: false,
    watchdogReason: null,
    drmSilentInput: false,
    streamTrackState: 'starting',
    lastError: null,
  });

  await chrome.runtime.sendMessage({
    type: 'OFFSCREEN_START',
    streamId,
    bypass: false,
    sideCutEnabled: settings.sideCutEnabled,
    processingMode: settings.processingMode,
    smoothTransitionsEnabled: DF3_PRESET.smoothTransitionsEnabled,
    attenuationLimit: DF3_PRESET.attenuationLimit,
    postFilterBeta: DF3_PRESET.postFilterBeta,
    levelerEnabled: DF3_PRESET.levelerEnabled,
    dryBlendPct: DF3_PRESET.dryBlendPct,
  });

  return true;
}

async function stopCaptureAndCloseOffscreen() {
  const prevSession = await getSession();
  if (typeof prevSession.tabId === 'number') {
    await disableVideoSyncOnTab(prevSession.tabId);
  }
  try {
    await chrome.runtime.sendMessage({ type: 'OFFSCREEN_STOP' });
  } catch {
    // Offscreen may already be closed
  }
  await closeOffscreenDocument();
  await updateSession({ ...DEFAULT_SESSION });
}

chrome.commands.onCommand.addListener((command) => {
  if (command !== 'toggle-filtering') return;
  (async () => {
    try {
      const [session, activeTabs] = await Promise.all([
        getSession(),
        chrome.tabs.query({ active: true, currentWindow: true }),
      ]);
      const curTab = activeTabs && activeTabs[0] ? activeTabs[0] : null;
      const isActiveOnCurrentTab =
        session.active &&
        curTab &&
        typeof curTab.id === 'number' &&
        session.tabId === curTab.id;

      if (isActiveOnCurrentTab) {
        await stopCaptureAndCloseOffscreen();
      } else {
        await startCaptureOnActiveTab();
      }
    } catch (err) {
      await updateSession({
        active: false,
        lastError: err instanceof Error ? err.message : 'Extension capture error',
      });
    }
  })();
});

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  (async () => {
    try {
      if (msg.type === 'TOGGLE_ON') {
        const ok = await startCaptureOnActiveTab();
        sendResponse({ ok });
      } else if (msg.type === 'RESTORE_ORIGINAL') {
        await stopCaptureAndCloseOffscreen();
        sendResponse({ ok: true });
      } else if (msg.type === 'SET_BYPASS') {
        await updateSession({
          bypass: Boolean(msg.bypass),
          workerStallTripped: false,
          watchdogReason: null,
        });
        void syncVideoOverlayIfNeeded(true);
        try {
          await chrome.runtime.sendMessage({
            type: 'OFFSCREEN_BYPASS',
            bypass: Boolean(msg.bypass),
          });
        } catch {
          // Not active yet
        }
        sendResponse({ ok: true });
      } else if (msg.type === 'SET_CONFIG') {
        const patch = {};
        if (typeof msg.sideCutEnabled === 'boolean') {
          patch.sideCutEnabled = msg.sideCutEnabled;
        }
        if (typeof msg.processingMode === 'string') {
          patch.processingMode = normalizeMode(msg.processingMode);
        }
        if (typeof msg.videoSyncEnabled === 'boolean') {
          patch.videoSyncEnabled = msg.videoSyncEnabled;
        }
        const saved = await saveSettings(patch);
        if (patch.processingMode === 'live') {
          await updateSession({
            activeTier: 'tier1-df3',
            modelCacheState: 'idle',
            modelDownloadPct: 0,
            spleeterBackend: null,
            df3PolishActive: false,
            videoSyncState: 'off',
            noticeText: null,
          });
        } else if (patch.processingMode === 'music') {
          const curSess = await getSession();
          if (curSess.active && curSess.activeTier !== 'tier2-spleeter') {
            await updateSession({
              modelCacheState: 'checking',
              noticeText: null,
            });
          }
        }
        void syncVideoOverlayIfNeeded(true);
        if (telemetryPorts.size > 0) {
          broadcastSnapshot(await getFullSnapshot());
        }
        try {
          await chrome.runtime.sendMessage({
            type: 'OFFSCREEN_CONFIG',
            sideCutEnabled: saved.sideCutEnabled,
            processingMode: saved.processingMode,
          });
        } catch {
          // Not active yet
        }
        sendResponse({ ok: true });
      } else if (msg.type === 'OFFSCREEN_STATUS') {
        const patch = {
          runtimeLabel: msg.runtimeLabel || 'Active',
          sampleRate: msg.sampleRate ?? null,
          sampleRateMismatch: Boolean(msg.sampleRateMismatch),
          lastError: msg.lastError ?? null,
        };
        if (typeof msg.activeTier === 'string') patch.activeTier = msg.activeTier;
        if (typeof msg.modelCacheState === 'string') patch.modelCacheState = msg.modelCacheState;
        if (typeof msg.modelDownloadPct === 'number') patch.modelDownloadPct = msg.modelDownloadPct;
        if ('noticeText' in msg) patch.noticeText = msg.noticeText;
        await updateSession(patch);
        void syncVideoOverlayIfNeeded();
        sendResponse({ ok: true });
      } else if (msg.type === 'OFFSCREEN_MODEL_PROGRESS') {
        await updateSession({
          modelCacheState: msg.modelCacheState || 'downloading',
          modelDownloadPct: typeof msg.modelDownloadPct === 'number' ? msg.modelDownloadPct : 0,
          ...(msg.noticeText !== undefined ? { noticeText: msg.noticeText } : {}),
          ...(msg.activeTier ? { activeTier: msg.activeTier } : {}),
          ...(msg.spleeterBackend !== undefined ? { spleeterBackend: msg.spleeterBackend } : {}),
          ...(typeof msg.df3PolishActive === 'boolean'
            ? { df3PolishActive: msg.df3PolishActive }
            : {}),
          ...(msg.runtimeLabel ? { runtimeLabel: msg.runtimeLabel } : {}),
        });
        void syncVideoOverlayIfNeeded(true);
        sendResponse({ ok: true });
      } else if (msg.type === 'OFFSCREEN_TELEMETRY') {
        await updateSession({
          activeTier: msg.activeTier || 'tier1-df3',
          spleeterRtf: msg.spleeterRtf ?? 0,
          spleeterBackend: msg.spleeterBackend ?? null,
          df3PolishActive: Boolean(msg.df3PolishActive),
          measuredAudioDelayMs: msg.measuredAudioDelayMs ?? msg.estimatedDeltaMs ?? 0,
          frameLength: msg.frameLength ?? 480,
          avgFrameMs: msg.avgFrameMs,
          estimatedDeltaMs: msg.estimatedDeltaMs,
          arrivalP50Ms: msg.arrivalP50Ms ?? 0,
          arrivalP99Ms: msg.arrivalP99Ms ?? 0,
          arrivalMaxMs: msg.arrivalMaxMs ?? 0,
          targetBufferFrames: msg.targetBufferFrames ?? 2,
          underrunCount: msg.underrunCount || 0,
          levelerPhase: msg.levelerPhase || 'off',
          levelerRefDb: msg.levelerRefDb ?? null,
          levelerGainDb: msg.levelerGainDb ?? 0,
          drmSilentInput: Boolean(msg.drmSilentInput),
          streamTrackState: msg.streamTrackState || 'live',
          sampleRate: msg.sampleRate ?? null,
          sampleRateMismatch: Boolean(msg.sampleRateMismatch),
          ...(msg.runtimeLabel ? { runtimeLabel: msg.runtimeLabel } : {}),
        });
        void syncVideoOverlayIfNeeded();
        sendResponse({ ok: true });
      } else if (msg.type === 'WATCHDOG_TRIPPED') {
        await updateSession({
          bypass: true,
          workerStallTripped: true,
          watchdogReason: msg.reason || 'Worker processing stall detected',
        });
        void syncVideoOverlayIfNeeded(true);
        sendResponse({ ok: true });
      }
    } catch (err) {
      await updateSession({
        active: false,
        lastError: err instanceof Error ? err.message : 'Extension capture error',
      });
      sendResponse({ ok: false });
    }
  })();
  return true;
});
