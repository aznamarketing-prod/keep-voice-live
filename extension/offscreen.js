// Keep Voice Live — Offscreen Audio Pipeline (GPL-3.0-or-later)
// Single-thread AudioWorklet only; no SharedArrayBuffer / COOP / COEP.

let mediaStream = null;
let audioCtx = null;
let sourceNode = null;
let workletNode = null;

async function stopCapture() {
  if (sourceNode) {
    try {
      sourceNode.disconnect();
    } catch {}
    sourceNode = null;
  }
  if (workletNode) {
    try {
      workletNode.disconnect();
    } catch {}
    workletNode = null;
  }
  if (mediaStream) {
    mediaStream.getTracks().forEach((t) => t.stop());
    mediaStream = null;
  }
  if (audioCtx) {
    try {
      await audioCtx.close();
    } catch {}
    audioCtx = null;
  }
}

async function startCapture(streamId, bypass, model) {
  await stopCapture();

  mediaStream = await navigator.mediaDevices.getUserMedia({
    audio: {
      mandatory: {
        chromeMediaSource: 'tab',
        chromeMediaSourceId: streamId,
      },
    },
    video: false,
  });

  audioCtx = new AudioContext({ sampleRate: 48000, latencyHint: 'interactive' });
  await audioCtx.audioWorklet.addModule(chrome.runtime.getURL('kvl-worklet.js'));

  sourceNode = audioCtx.createMediaStreamSource(mediaStream);
  workletNode = new AudioWorkletNode(audioCtx, 'kvl-single-thread-processor', {
    numberOfInputs: 1,
    numberOfOutputs: 1,
    outputChannelCount: [2],
  });

  workletNode.port.postMessage({ bypass: Boolean(bypass), mode: model || 'deepfilternet3' });

  workletNode.port.onmessage = (event) => {
    const data = event.data || {};
    if (data.type === 'telemetry') {
      const frameLatencyMs = (128 / audioCtx.sampleRate) * 1000;
      chrome.runtime.sendMessage({
        type: 'OFFSCREEN_TELEMETRY',
        avgBlockMs: data.avgBlockMs,
        deltaMs: frameLatencyMs + data.avgBlockMs,
      });
    } else if (data.type === 'watchdog-tripped') {
      chrome.runtime.sendMessage({
        type: 'WATCHDOG_TRIPPED',
        reason: data.reason,
      });
    }
  };

  sourceNode.connect(workletNode);
  workletNode.connect(audioCtx.destination);
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  (async () => {
    if (msg.type === 'OFFSCREEN_START') {
      await startCapture(msg.streamId, msg.bypass, msg.model);
      sendResponse({ ok: true });
    } else if (msg.type === 'OFFSCREEN_STOP') {
      await stopCapture();
      sendResponse({ ok: true });
    } else if (msg.type === 'OFFSCREEN_BYPASS') {
      workletNode?.port.postMessage({ bypass: Boolean(msg.bypass) });
      sendResponse({ ok: true });
    } else if (msg.type === 'OFFSCREEN_MODEL') {
      workletNode?.port.postMessage({ mode: msg.model });
      sendResponse({ ok: true });
    }
  })();
  return true;
});
