// Keep Voice Live — MV3 Background Service Worker (GPL-3.0-or-later)
// Minimal permissions: activeTab, tabCapture, offscreen (reasons: ['USER_MEDIA', 'WORKERS']), storage.
// Persistent storage saves only the local Music Side-Cut preference on user action.
// Ephemeral session state (including transient capturedTabTitle for popup display) lives in chrome.storage.session
// and streams to the popup over a runtime.Port only while the popup is open.

const OFFSCREEN_PATH = 'offscreen.html';

const SETTINGS_VERSION = 5;

const DEFAULT_SETTINGS = {
  settingsVersion: SETTINGS_VERSION,
  sideCutEnabled: true,
};

// Locked DeepFilterNet3 production preset (48 kHz Worker WASM)
const DF3_PRESET = {
  attenuationLimit: 45,
  postFilterBeta: 0.005,
  smoothTransitionsEnabled: false,
  levelerEnabled: true,
  dryBlendPct: 0,
};

const DEFAULT_SESSION = {
  active: false,
  bypass: false,
  tabId: null,
  capturedTabTitle: '',
  runtimeLabel: 'Idle',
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
    };
    await chrome.storage.local.clear();
    await chrome.storage.local.set(migrated);
    return migrated;
  }
  return {
    settingsVersion: SETTINGS_VERSION,
    sideCutEnabled: typeof stored.sideCutEnabled === 'boolean' ? stored.sideCutEnabled : true,
  };
}

async function saveSettings(patch) {
  const cur = await getSettings();
  const next = {
    settingsVersion: SETTINGS_VERSION,
    sideCutEnabled:
      typeof patch.sideCutEnabled === 'boolean' ? patch.sideCutEnabled : cur.sideCutEnabled,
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
      'Capture the active tab audio stream via tabCapture and run the local single-threaded DeepFilterNet3 WebAssembly worker and AudioWorklet.',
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
    smoothTransitionsEnabled: DF3_PRESET.smoothTransitionsEnabled,
    attenuationLimit: DF3_PRESET.attenuationLimit,
    postFilterBeta: DF3_PRESET.postFilterBeta,
    levelerEnabled: DF3_PRESET.levelerEnabled,
    dryBlendPct: DF3_PRESET.dryBlendPct,
  });

  return true;
}

async function stopCaptureAndCloseOffscreen() {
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
        await saveSettings(patch);
        if (telemetryPorts.size > 0) {
          broadcastSnapshot(await getFullSnapshot());
        }
        try {
          await chrome.runtime.sendMessage({
            type: 'OFFSCREEN_CONFIG',
            ...patch,
          });
        } catch {
          // Not active yet
        }
        sendResponse({ ok: true });
      } else if (msg.type === 'OFFSCREEN_STATUS') {
        await updateSession({
          runtimeLabel: msg.runtimeLabel || 'Active',
          sampleRate: msg.sampleRate ?? null,
          sampleRateMismatch: Boolean(msg.sampleRateMismatch),
          lastError: msg.lastError ?? null,
        });
        sendResponse({ ok: true });
      } else if (msg.type === 'OFFSCREEN_TELEMETRY') {
        await updateSession({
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
        sendResponse({ ok: true });
      } else if (msg.type === 'WATCHDOG_TRIPPED') {
        await updateSession({
          bypass: true,
          workerStallTripped: true,
          watchdogReason: msg.reason || 'Worker processing stall detected',
        });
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
