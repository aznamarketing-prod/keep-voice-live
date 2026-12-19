// Keep Voice Live — MV3 Background Service Worker (GPL-3.0-or-later)
// Minimal permissions: activeTab, tabCapture, offscreen (reasons: ['USER_MEDIA'] ONLY), storage.
// Settings persist in chrome.storage.local ONLY on user action.
// Ephemeral runtime & telemetry state lives in chrome.storage.session and streams to the popup
// over a runtime.Port only while the popup is open (zero background storage.local churn).

const OFFSCREEN_PATH = 'offscreen.html';

const SETTINGS_VERSION = 4;

const DEFAULT_SETTINGS = {
  settingsVersion: SETTINGS_VERSION,
  model: 'deepfilternet3',
  sideCutEnabled: true,
  smoothTransitionsEnabled: false,
  attenuationLimit: 45,
  postFilterBeta: 0.005,
  levelerEnabled: true,
  dryBlendPct: 0,
  customFastEnhancerMeta: null,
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
      ...DEFAULT_SETTINGS,
      customFastEnhancerMeta: stored.customFastEnhancerMeta ?? null,
      settingsVersion: SETTINGS_VERSION,
    };
    await chrome.storage.local.set(migrated);
    return migrated;
  }
  return { ...DEFAULT_SETTINGS, ...stored };
}

async function saveSettings(patch) {
  const cur = await getSettings();
  const next = { ...cur, ...patch };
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
    reasons: ['USER_MEDIA'],
    justification:
      'Capture active tab audio stream via tabCapture and process locally in a single-thread AudioWorklet + dedicated Worker.',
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

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  (async () => {
    try {
      if (msg.type === 'TOGGLE_ON') {
        const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
        if (!tab || typeof tab.id !== 'number') {
          await updateSession({ lastError: 'No active tab found.' });
          sendResponse({ ok: false });
          return;
        }
        try {
          await chrome.runtime.sendMessage({ type: 'OFFSCREEN_STOP' });
        } catch {
          // Offscreen may not exist yet
        }
        const streamId = await chrome.tabCapture.getMediaStreamId({ targetTabId: tab.id });
        await ensureOffscreenDocument();
        const settings = await getSettings();

        const startingLabel =
          settings.model === 'causal-mid-side-dsp'
            ? 'Causal Stereo M/S DSP (0.00 MB)'
            : settings.model === 'fastenhancer-l-48k'
            ? 'Starting FastEnhancer-L 48k ONNX Worker...'
            : 'Starting DeepFilterNet3 Worker WASM...';

        await updateSession({
          active: true,
          bypass: false,
          tabId: tab.id,
          capturedTabTitle: tab.title || `Tab #${tab.id}`,
          runtimeLabel: startingLabel,
          frameLength: settings.model === 'fastenhancer-l-48k' ? 200 : 480,
          avgFrameMs: 0,
          estimatedDeltaMs: 0,
          arrivalP50Ms: 0,
          arrivalP99Ms: 0,
          arrivalMaxMs: 0,
          targetBufferFrames: settings.model === 'fastenhancer-l-48k' ? 5 : 2,
          underrunCount: 0,
          levelerPhase: settings.levelerEnabled !== false ? 'learning' : 'off',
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
          model: settings.model,
          sideCutEnabled: settings.sideCutEnabled,
          smoothTransitionsEnabled: settings.smoothTransitionsEnabled,
          attenuationLimit: settings.attenuationLimit,
          postFilterBeta: settings.postFilterBeta,
          levelerEnabled: settings.levelerEnabled,
          dryBlendPct: settings.dryBlendPct,
        });

        sendResponse({ ok: true });
      } else if (msg.type === 'RESTORE_ORIGINAL') {
        try {
          await chrome.runtime.sendMessage({ type: 'OFFSCREEN_STOP' });
        } catch {
          // Offscreen may already be closed
        }
        await closeOffscreenDocument();
        await updateSession({ ...DEFAULT_SESSION });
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
      } else if (msg.type === 'SET_MODEL') {
        await saveSettings({ model: msg.model });
        if (telemetryPorts.size > 0) {
          broadcastSnapshot(await getFullSnapshot());
        }
        try {
          await chrome.runtime.sendMessage({
            type: 'OFFSCREEN_MODEL',
            model: msg.model,
          });
        } catch {
          // Not active yet
        }
        sendResponse({ ok: true });
      } else if (msg.type === 'SET_CONFIG') {
        const patch = {};
        if (typeof msg.sideCutEnabled === 'boolean') patch.sideCutEnabled = msg.sideCutEnabled;
        if (typeof msg.smoothTransitionsEnabled === 'boolean') {
          patch.smoothTransitionsEnabled = msg.smoothTransitionsEnabled;
        }
        if (typeof msg.attenuationLimit === 'number') patch.attenuationLimit = msg.attenuationLimit;
        if (typeof msg.postFilterBeta === 'number') patch.postFilterBeta = msg.postFilterBeta;
        if (typeof msg.levelerEnabled === 'boolean') patch.levelerEnabled = msg.levelerEnabled;
        if (typeof msg.dryBlendPct === 'number') {
          patch.dryBlendPct = Math.max(0, Math.min(25, msg.dryBlendPct));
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
      } else if (msg.type === 'RESET_SMOOTH_DEFAULTS') {
        const cur = await getSettings();
        const resetPatch = {
          ...DEFAULT_SETTINGS,
          customFastEnhancerMeta: cur.customFastEnhancerMeta ?? null,
          settingsVersion: SETTINGS_VERSION,
        };
        await chrome.storage.local.set(resetPatch);
        if (telemetryPorts.size > 0) {
          broadcastSnapshot(await getFullSnapshot());
        }
        try {
          await chrome.runtime.sendMessage({
            type: 'OFFSCREEN_MODEL',
            model: resetPatch.model,
          });
          await chrome.runtime.sendMessage({
            type: 'OFFSCREEN_CONFIG',
            sideCutEnabled: resetPatch.sideCutEnabled,
            smoothTransitionsEnabled: resetPatch.smoothTransitionsEnabled,
            attenuationLimit: resetPatch.attenuationLimit,
            postFilterBeta: resetPatch.postFilterBeta,
            levelerEnabled: resetPatch.levelerEnabled,
            dryBlendPct: resetPatch.dryBlendPct,
          });
        } catch {
          // Not active yet
        }
        sendResponse({ ok: true });
      } else if (msg.type === 'RELOAD_MODEL_WEIGHTS') {
        if ('customFastEnhancerMeta' in msg) {
          await saveSettings({ customFastEnhancerMeta: msg.customFastEnhancerMeta || null });
          if (telemetryPorts.size > 0) {
            broadcastSnapshot(await getFullSnapshot());
          }
        }
        try {
          await chrome.runtime.sendMessage({ type: 'OFFSCREEN_RELOAD_WEIGHTS' });
        } catch {
          // Offscreen may not be running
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
