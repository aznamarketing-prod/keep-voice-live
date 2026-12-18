// Keep Voice Live — MV3 Background Service Worker (GPL-3.0-or-later)
// Minimal permissions: activeTab, tabCapture, offscreen (USER_MEDIA only), storage.

const OFFSCREEN_PATH = 'offscreen.html';

async function ensureOffscreenDocument() {
  const contexts = await chrome.runtime.getContexts({
    contextTypes: ['OFFSCREEN_DOCUMENT'],
    documentUrls: [chrome.runtime.getURL(OFFSCREEN_PATH)],
  });
  if (contexts.length > 0) return;

  await chrome.offscreen.createDocument({
    url: OFFSCREEN_PATH,
    reasons: ['USER_MEDIA'],
    justification: 'Capture active tab audio stream via tabCapture and process locally in a single-thread AudioWorklet.',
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

async function setState(patch) {
  const cur = await chrome.storage.local.get({
    active: false,
    bypass: false,
    model: 'deepfilternet3',
    runtimeLabel: 'Idle',
    tabId: null,
    avgBlockMs: 0,
    deltaMs: 0,
    watchdogTripped: false,
    lastError: null,
  });
  const next = { ...cur, ...patch };
  await chrome.storage.local.set(next);
  return next;
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  (async () => {
    try {
      if (msg.type === 'TOGGLE_ON') {
        const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
        if (!tab || typeof tab.id !== 'number') {
          await setState({ lastError: 'No active tab found.' });
          sendResponse({ ok: false });
          return;
        }
        const streamId = await chrome.tabCapture.getMediaStreamId({ targetTabId: tab.id });
        await ensureOffscreenDocument();
        const stored = await chrome.storage.local.get({ bypass: false, model: 'deepfilternet3' });

        await setState({
          active: true,
          tabId: tab.id,
          runtimeLabel: stored.model === 'causal-mid-side-dsp' ? 'Causal Stereo M/S DSP (0.00 MB)' : 'Initializing DeepFilterNet3 WASM...',
          watchdogTripped: false,
          lastError: null,
        });

        await chrome.runtime.sendMessage({
          type: 'OFFSCREEN_START',
          streamId,
          bypass: stored.bypass,
          model: stored.model,
        });

        sendResponse({ ok: true });
      } else if (msg.type === 'RESTORE_ORIGINAL') {
        try {
          await chrome.runtime.sendMessage({ type: 'OFFSCREEN_STOP' });
        } catch {
          // Offscreen may already be closed
        }
        await closeOffscreenDocument();
        await setState({
          active: false,
          tabId: null,
          bypass: false,
          runtimeLabel: 'Idle',
          avgBlockMs: 0,
          deltaMs: 0,
          watchdogTripped: false,
          lastError: null,
        });
        sendResponse({ ok: true });
      } else if (msg.type === 'SET_BYPASS') {
        await setState({ bypass: Boolean(msg.bypass), watchdogTripped: false });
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
        await setState({ model: msg.model });
        try {
          await chrome.runtime.sendMessage({
            type: 'OFFSCREEN_MODEL',
            model: msg.model,
          });
        } catch {
          // Not active yet
        }
        sendResponse({ ok: true });
      } else if (msg.type === 'OFFSCREEN_STATUS') {
        await setState({
          runtimeLabel: msg.runtimeLabel || 'Active',
          lastError: msg.lastError ?? null,
        });
        sendResponse({ ok: true });
      } else if (msg.type === 'OFFSCREEN_TELEMETRY') {
        await setState({
          avgBlockMs: msg.avgBlockMs,
          deltaMs: msg.deltaMs,
          ...(msg.runtimeLabel ? { runtimeLabel: msg.runtimeLabel } : {}),
        });
        sendResponse({ ok: true });
      } else if (msg.type === 'WATCHDOG_TRIPPED') {
        await setState({
          bypass: true,
          watchdogTripped: true,
        });
        sendResponse({ ok: true });
      }
    } catch (err) {
      await setState({
        active: false,
        lastError: err instanceof Error ? err.message : 'Extension capture error',
      });
      sendResponse({ ok: false });
    }
  })();
  return true;
});
