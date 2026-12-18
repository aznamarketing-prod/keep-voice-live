// Keep Voice Live — Offscreen Audio Pipeline (GPL-3.0-or-later)
// Dedicated single-thread DeepFilterNet3 Web Worker via MessageChannel (zero SharedArrayBuffer).
// Explicitly disables Chromium WebRTC processing flags and verifies native 48 kHz AudioContext.

let mediaStream = null;
let audioCtx = null;
let sourceNode = null;
let workletNode = null;
let df3Worker = null;
let compiledDf3Module = null;
let workletModulesLoaded = new Set();

let currentBypass = false;
let currentModel = 'deepfilternet3';
let currentSideCut = true;
let currentAttenuationLimit = 28;
let currentPostFilterBeta = 0.02;
let currentLevelerEnabled = true;
let currentDryBlendPct = 0;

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

function sendSafeMessage(payload) {
  try {
    chrome.runtime.sendMessage(payload).catch(() => {});
  } catch {
    // Ignore when service worker is asleep
  }
}

function teardownProcessorAndWorker() {
  if (df3Worker) {
    try {
      df3Worker.postMessage({ type: 'destroy' });
      df3Worker.terminate();
    } catch {
      // ignore
    }
    df3Worker = null;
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
  let activeRuntimeLabel = 'Causal Stereo M/S DSP (0.00 MB)';

  if (currentModel === 'deepfilternet3') {
    try {
      const wasmModule = await loadDf3WasmModule();
      await ensureWorkletModule('df3-worklet.js');

      const channel = new MessageChannel();
      const worker = new Worker(chrome.runtime.getURL('df3-worker.js'));

      const frameLength = await new Promise((resolve, reject) => {
        const timer = setTimeout(() => reject(new Error('DeepFilterNet3 Worker init timed out')), 8000);
        worker.onmessage = (ev) => {
          const msg = ev.data || {};
          if (msg.type === 'ready') {
            clearTimeout(timer);
            resolve(msg.frameLength || 480);
          } else if (msg.type === 'init-error') {
            clearTimeout(timer);
            reject(new Error(msg.error || 'Worker init failed'));
          }
        };
        worker.onerror = (e) => {
          clearTimeout(timer);
          reject(new Error(e.message || 'Worker script error'));
        };
        worker.postMessage(
          {
            type: 'init',
            wasmModule,
            attenuationLimit: currentAttenuationLimit,
            postFilterBeta: currentPostFilterBeta,
            port: channel.port2,
          },
          [channel.port2]
        );
      });

      df3Worker = worker;
      workletNode = new AudioWorkletNode(audioCtx, 'kvl-df3-processor', {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        outputChannelCount: [2],
        processorOptions: {
          frameLength,
          bypass: currentBypass,
          sideCutEnabled: currentSideCut,
          levelerEnabled: currentLevelerEnabled,
          dryBlendPct: currentDryBlendPct,
        },
      });
      workletNode.port.postMessage({ type: 'attach-worker-port', port: channel.port1 }, [channel.port1]);
      activeRuntimeLabel = 'DeepFilterNet3 Worker WASM (48 kHz)';
    } catch (err) {
      teardownProcessorAndWorker();
      sendSafeMessage({
        type: 'OFFSCREEN_STATUS',
        runtimeLabel: 'Causal Stereo M/S DSP (Worker Fallback)',
        sampleRate: sr,
        sampleRateMismatch: srMismatch,
        lastError: err instanceof Error ? err.message : 'DeepFilterNet3 Worker failed to start',
      });
    }
  }

  if (!workletNode) {
    await ensureWorkletModule('kvl-worklet.js');
    workletNode = new AudioWorkletNode(audioCtx, 'kvl-single-thread-processor', {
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
    if (data.type === 'telemetry') {
      sendSafeMessage({
        type: 'OFFSCREEN_TELEMETRY',
        avgFrameMs: data.avgFrameMs,
        estimatedDeltaMs: data.estimatedDeltaMs,
        arrivalP50Ms: data.arrivalP50Ms ?? 0,
        arrivalP99Ms: data.arrivalP99Ms ?? 0,
        arrivalMaxMs: data.arrivalMaxMs ?? 0,
        targetBufferFrames: data.targetBufferFrames ?? 2,
        underrunCount: data.underrunCount || 0,
        levelerPhase: data.levelerPhase || (currentLevelerEnabled ? 'learning' : 'off'),
        levelerRefDb: data.levelerRefDb ?? null,
        levelerGainDb: data.levelerGainDb ?? 0,
        drmSilentInput: Boolean(data.drmSilentInput),
        sampleRate: sr,
        sampleRateMismatch: srMismatch,
        runtimeLabel: data.runtimeLabel || activeRuntimeLabel,
      });
    } else if (data.type === 'watchdog-tripped') {
      sendSafeMessage({
        type: 'WATCHDOG_TRIPPED',
        reason: data.reason || 'Worker processing stall detected',
      });
    }
  };

  sourceNode.connect(workletNode);
  workletNode.connect(audioCtx.destination);

  sendSafeMessage({
    type: 'OFFSCREEN_STATUS',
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
  currentModel = opts.model === 'causal-mid-side-dsp' ? 'causal-mid-side-dsp' : 'deepfilternet3';
  currentSideCut = opts.sideCutEnabled !== false;
  currentAttenuationLimit =
    typeof opts.attenuationLimit === 'number' ? opts.attenuationLimit : 28;
  currentPostFilterBeta =
    typeof opts.postFilterBeta === 'number' ? opts.postFilterBeta : 0.02;
  currentLevelerEnabled = opts.levelerEnabled !== false;
  currentDryBlendPct =
    typeof opts.dryBlendPct === 'number' ? Math.max(0, Math.min(25, opts.dryBlendPct)) : 0;

  // Explicitly disable WebRTC speech-telephony processing flags on tab capture
  mediaStream = await navigator.mediaDevices.getUserMedia({
    audio: {
      mandatory: {
        chromeMediaSource: 'tab',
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
  audioCtx = new AudioContext({ sampleRate: 48000, latencyHint: 'interactive' });
  sourceNode = audioCtx.createMediaStreamSource(mediaStream);

  await attachProcessor();
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  (async () => {
    try {
      if (msg.type === 'OFFSCREEN_START') {
        await startCapture(msg);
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
          await attachProcessor();
        }
        sendResponse({ ok: true });
      } else if (msg.type === 'OFFSCREEN_CONFIG') {
        if (typeof msg.sideCutEnabled === 'boolean') {
          currentSideCut = msg.sideCutEnabled;
          workletNode?.port.postMessage({ sideCutEnabled: currentSideCut });
        }
        if (typeof msg.levelerEnabled === 'boolean') {
          currentLevelerEnabled = msg.levelerEnabled;
          workletNode?.port.postMessage({ levelerEnabled: currentLevelerEnabled });
        }
        if (typeof msg.dryBlendPct === 'number') {
          currentDryBlendPct = Math.max(0, Math.min(25, msg.dryBlendPct));
          workletNode?.port.postMessage({ dryBlendPct: currentDryBlendPct });
        }
        if (typeof msg.attenuationLimit === 'number') {
          currentAttenuationLimit = msg.attenuationLimit;
        }
        if (typeof msg.postFilterBeta === 'number') {
          currentPostFilterBeta = msg.postFilterBeta;
        }
        if (df3Worker) {
          df3Worker.postMessage({
            type: 'config',
            attenuationLimit: currentAttenuationLimit,
            postFilterBeta: currentPostFilterBeta,
          });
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
