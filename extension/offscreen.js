// Keep Voice Live — Offscreen Audio Pipeline (GPL-3.0-or-later)
// Single-thread AudioWorklet only; zero SharedArrayBuffer / COOP / COEP.
// Runs real 48 kHz DeepFilterNet3 WASM (models/df_bg.wasm) or Causal Stereo M/S DSP baseline.

let mediaStream = null;
let audioCtx = null;
let sourceNode = null;
let workletNode = null;
let compiledDf3Module = null;
let currentBypass = false;
let currentModel = 'deepfilternet3';

async function loadDf3WasmModule() {
  if (compiledDf3Module) return compiledDf3Module;
  const wasmUrl = chrome.runtime.getURL('models/df_bg.wasm');
  const resp = await fetch(wasmUrl);
  if (!resp.ok) {
    throw new Error(`Bundled DeepFilterNet3 WASM missing (${resp.status}). Use GitHub Actions ZIP.`);
  }
  const bytes = await resp.arrayBuffer();
  compiledDf3Module = await WebAssembly.compile(bytes);
  return compiledDf3Module;
}

function disconnectWorklet() {
  if (sourceNode && workletNode) {
    try {
      sourceNode.disconnect(workletNode);
    } catch {}
  }
  if (workletNode) {
    try {
      workletNode.disconnect();
    } catch {}
    workletNode = null;
  }
}

async function attachProcessorNode(model, bypass) {
  if (!audioCtx || !sourceNode) return;
  disconnectWorklet();

  const useDf3 = model === 'deepfilternet3';
  let activeRuntimeLabel = 'Causal Stereo M/S DSP (0.00 MB)';

  if (useDf3) {
    try {
      const wasmModule = await loadDf3WasmModule();
      await audioCtx.audioWorklet.addModule(chrome.runtime.getURL('df3-worklet.js'));
      workletNode = new AudioWorkletNode(audioCtx, 'kvl-df3-processor', {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        outputChannelCount: [2],
        processorOptions: {
          wasmModule,
          attenuationLimit: 100,
          bypass: Boolean(bypass),
        },
      });
      activeRuntimeLabel = 'DeepFilterNet3 WASM (48 kHz)';
    } catch (err) {
      // Fail safe to pure Causal Stereo M/S DSP if WASM asset is unavailable
      chrome.runtime.sendMessage({
        type: 'OFFSCREEN_STATUS',
        runtimeLabel: 'Causal Stereo M/S DSP (WASM Fallback)',
        lastError: err instanceof Error ? err.message : 'DeepFilterNet3 WASM failed to load',
      });
      workletNode = null;
    }
  }

  if (!workletNode) {
    await audioCtx.audioWorklet.addModule(chrome.runtime.getURL('kvl-worklet.js'));
    workletNode = new AudioWorkletNode(audioCtx, 'kvl-single-thread-processor', {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      outputChannelCount: [2],
    });
    workletNode.port.postMessage({ bypass: Boolean(bypass), mode: 'causal-mid-side-dsp' });
  }

  workletNode.port.onmessage = (event) => {
    const data = event.data || {};
    if (data.type === 'ready') {
      chrome.runtime.sendMessage({
        type: 'OFFSCREEN_STATUS',
        runtimeLabel: activeRuntimeLabel,
        lastError: null,
      });
    } else if (data.type === 'wasm-error') {
      chrome.runtime.sendMessage({
        type: 'OFFSCREEN_STATUS',
        runtimeLabel: 'Bypass (WASM Error)',
        lastError: data.error || 'WASM processor error',
      });
    } else if (data.type === 'telemetry') {
      const frameLatencyMs = (128 / audioCtx.sampleRate) * 1000;
      chrome.runtime.sendMessage({
        type: 'OFFSCREEN_TELEMETRY',
        avgBlockMs: data.avgBlockMs,
        deltaMs: typeof data.deltaMs === 'number' ? data.deltaMs : frameLatencyMs + data.avgBlockMs,
        runtimeLabel: data.runtimeLabel || activeRuntimeLabel,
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

  chrome.runtime.sendMessage({
    type: 'OFFSCREEN_STATUS',
    runtimeLabel: activeRuntimeLabel,
    lastError: null,
  });
}

async function stopCapture() {
  disconnectWorklet();
  if (sourceNode) {
    try {
      sourceNode.disconnect();
    } catch {}
    sourceNode = null;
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
  currentBypass = Boolean(bypass);
  currentModel = model === 'causal-mid-side-dsp' ? 'causal-mid-side-dsp' : 'deepfilternet3';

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
  sourceNode = audioCtx.createMediaStreamSource(mediaStream);

  await attachProcessorNode(currentModel, currentBypass);
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  (async () => {
    try {
      if (msg.type === 'OFFSCREEN_START') {
        await startCapture(msg.streamId, msg.bypass, msg.model);
        sendResponse({ ok: true });
      } else if (msg.type === 'OFFSCREEN_STOP') {
        await stopCapture();
        sendResponse({ ok: true });
      } else if (msg.type === 'OFFSCREEN_BYPASS') {
        currentBypass = Boolean(msg.bypass);
        workletNode?.port.postMessage({ bypass: currentBypass });
        sendResponse({ ok: true });
      } else if (msg.type === 'OFFSCREEN_MODEL') {
        currentModel = msg.model === 'causal-mid-side-dsp' ? 'causal-mid-side-dsp' : 'deepfilternet3';
        if (audioCtx && sourceNode) {
          await attachProcessorNode(currentModel, currentBypass);
        }
        sendResponse({ ok: true });
      }
    } catch (err) {
      sendResponse({
        ok: false,
        error: err instanceof Error ? err.message : 'Offscreen pipeline error',
      });
    }
  })();
  return true;
});
