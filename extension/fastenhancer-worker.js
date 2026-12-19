// Keep Voice Live — Dedicated Single-Thread FastEnhancer-L 48k ONNX Web Worker
// License: GPL-3.0-or-later
// Runs stateful causal conv_stft ONNX graph (wav_in[1,200] + cache_in_0..6) inside a single-threaded
// ONNX Runtime Web WASM session off the Web Audio render thread via MessageChannel.
"use strict";

(() => {
  const HOP_SAMPLES = 200; // 4.167 ms @ 48 kHz
  const DELAY_SAMPLES = 824; // 17.17 ms algorithmic conv_stft delay
  const NUM_CACHES = 7;

  // Persistent 2-pole Butterworth biquad coefficients for 48 kHz speech band (300 - 3400 Hz)
  function designBiquad(type, fc, fs) {
    const w0 = (2 * Math.PI * fc) / fs;
    const cosW0 = Math.cos(w0);
    const alpha = Math.sin(w0) / Math.SQRT2;
    const a0 = 1 + alpha;
    if (type === "hp") {
      return {
        b0: ((1 + cosW0) / 2) / a0,
        b1: -(1 + cosW0) / a0,
        b2: ((1 + cosW0) / 2) / a0,
        a1: (-2 * cosW0) / a0,
        a2: (1 - alpha) / a0,
      };
    }
    return {
      b0: ((1 - cosW0) / 2) / a0,
      b1: (1 - cosW0) / a0,
      b2: ((1 - cosW0) / 2) / a0,
      a1: (-2 * cosW0) / a0,
      a2: (1 - alpha) / a0,
    };
  }

  const HP_300 = designBiquad("hp", 300, 48000);
  const LP_3400 = designBiquad("lp", 3400, 48000);
  let hpZ1 = 0;
  let hpZ2 = 0;
  let lpZ1 = 0;
  let lpZ2 = 0;

  function resetBandpassState() {
    hpZ1 = 0;
    hpZ2 = 0;
    lpZ1 = 0;
    lpZ2 = 0;
  }

  function computeRmsDb(buf) {
    let sumSq = 0;
    for (let i = 0; i < buf.length; i++) {
      const s = buf[i];
      sumSq += s * s;
    }
    return 10 * Math.log10(sumSq / Math.max(1, buf.length) + 1e-12);
  }

  function computeOutputAndSpeechBandMetrics(buf) {
    let fullSq = 0;
    let bandSq = 0;
    for (let i = 0; i < buf.length; i++) {
      const x = buf[i];
      fullSq += x * x;

      const hpOut = HP_300.b0 * x + hpZ1;
      hpZ1 = HP_300.b1 * x - HP_300.a1 * hpOut + hpZ2;
      hpZ2 = HP_300.b2 * x - HP_300.a2 * hpOut;

      const bpOut = LP_3400.b0 * hpOut + lpZ1;
      lpZ1 = LP_3400.b1 * hpOut - LP_3400.a1 * bpOut + lpZ2;
      lpZ2 = LP_3400.b2 * hpOut - LP_3400.a2 * bpOut;

      bandSq += bpOut * bpOut;
    }
    const len = Math.max(1, buf.length);
    const outRmsDb = 10 * Math.log10(fullSq / len + 1e-12);
    const speechBandRatio = fullSq > 1e-10 ? Math.min(1, bandSq / (fullSq + 1e-12)) : 0;
    return { outRmsDb, speechBandRatio };
  }

  let ortLoaded = false;
  let session = null;
  let caches = [];
  let wavInBuf = null;
  let wavInTensor = null;
  let workletPort = null;
  let destroyed = false;

  const pendingQueue = [];
  let draining = false;

  function safeDisposeTensor(t) {
    if (t && typeof t.dispose === "function") {
      try {
        t.dispose();
      } catch {
        // Ignore disposal errors
      }
    }
  }

  function allocateZeroCaches(ort) {
    for (let i = 0; i < caches.length; i++) {
      safeDisposeTensor(caches[i]);
    }
    caches = [
      new ort.Tensor("float32", new Float32Array(DELAY_SAMPLES), [1, DELAY_SAMPLES]),
      new ort.Tensor("float32", new Float32Array(DELAY_SAMPLES), [1, DELAY_SAMPLES]),
      new ort.Tensor("float32", new Float32Array(96 * 96), [1, 96, 96]),
      new ort.Tensor("float32", new Float32Array(96 * 96), [1, 96, 96]),
      new ort.Tensor("float32", new Float32Array(96 * 96), [1, 96, 96]),
      new ort.Tensor("float32", new Float32Array(96 * 96), [1, 96, 96]),
      new ort.Tensor("float32", new Float32Array(96 * 96), [1, 96, 96]),
    ];
  }

  async function cleanupSession() {
    while (pendingQueue.length > 0) {
      const item = pendingQueue.shift();
      if (item && item.buffer && workletPort) {
        try {
          workletPort.postMessage(
            {
              type: "frame-out",
              buffer: item.buffer,
              seq: item.seq,
              computeMs: 0,
              inRmsDb: -120,
              outRmsDb: -120,
              speechBandRatio: 0,
              ok: false,
            },
            [item.buffer]
          );
        } catch {
          // ignore
        }
      }
    }
    for (let i = 0; i < caches.length; i++) {
      safeDisposeTensor(caches[i]);
    }
    caches = [];
    safeDisposeTensor(wavInTensor);
    wavInTensor = null;
    wavInBuf = null;
    if (session && typeof session.release === "function") {
      try {
        await session.release();
      } catch {
        // ignore
      }
    }
    session = null;
    resetBandpassState();
  }

  async function runOneHop(frame) {
    wavInBuf.set(frame);
    const res = await session.run({
      wav_in: wavInTensor,
      cache_in_0: caches[0],
      cache_in_1: caches[1],
      cache_in_2: caches[2],
      cache_in_3: caches[3],
      cache_in_4: caches[4],
      cache_in_5: caches[5],
      cache_in_6: caches[6],
    });

    for (let k = 0; k < NUM_CACHES; k++) {
      const nextCache = res[`cache_out_${k}`];
      if (caches[k] && caches[k] !== nextCache) {
        safeDisposeTensor(caches[k]);
      }
      caches[k] = nextCache;
    }

    const wavOutTensor = res.wav_out;
    const outData = wavOutTensor.data;
    frame.set(outData);
    safeDisposeTensor(wavOutTensor);
  }

  async function drainQueue() {
    if (draining) return;
    draining = true;
    try {
      while (pendingQueue.length > 0 && !destroyed) {
        const item = pendingQueue.shift();
        const frame = new Float32Array(item.buffer);

        if (!session || frame.length !== HOP_SAMPLES) {
          workletPort?.postMessage(
            {
              type: "frame-out",
              buffer: frame.buffer,
              seq: item.seq,
              computeMs: 0,
              inRmsDb: -120,
              outRmsDb: -120,
              speechBandRatio: 0,
              ok: false,
            },
            [frame.buffer]
          );
          continue;
        }

        const t0 = performance.now();
        try {
          const inRmsDb = computeRmsDb(frame);
          await runOneHop(frame);
          const { outRmsDb, speechBandRatio } = computeOutputAndSpeechBandMetrics(frame);
          const computeMs = performance.now() - t0;

          workletPort?.postMessage(
            {
              type: "frame-out",
              buffer: frame.buffer,
              seq: item.seq,
              computeMs,
              inRmsDb,
              outRmsDb,
              speechBandRatio,
              ok: true,
            },
            [frame.buffer]
          );
        } catch (err) {
          workletPort?.postMessage(
            {
              type: "worker-error",
              buffer: frame.buffer,
              seq: item.seq,
              error: err instanceof Error ? err.message : "FastEnhancer ONNX session.run error",
            },
            [frame.buffer]
          );
        }
      }
    } finally {
      draining = false;
    }
  }

  function handleWorkletMessage(event) {
    const data = event.data;
    if (!data || data.type !== "frame" || destroyed) return;
    pendingQueue.push({ buffer: data.buffer, seq: data.seq });
    void drainQueue();
  }

  self.onmessage = async (event) => {
    const msg = event.data || {};
    if (msg.type === "init") {
      try {
        destroyed = false;
        await cleanupSession();

        if (!ortLoaded) {
          importScripts(msg.ortJsUrl);
          ortLoaded = true;
        }
        const ort = self.ort;
        if (!ort || !ort.InferenceSession) {
          throw new Error("ONNX Runtime Web failed to load inside Worker.");
        }

        ort.env.wasm.numThreads = 1;
        ort.env.wasm.simd = true;
        ort.env.wasm.wasmPaths = {
          mjs: msg.ortMjsUrl,
          wasm: msg.ortWasmUrl,
        };

        const modelBytes = new Uint8Array(msg.modelBytes);
        session = await ort.InferenceSession.create(modelBytes, {
          executionProviders: ["wasm"],
          graphOptimizationLevel: "all",
        });

        const hasExpectedInputs =
          session.inputNames.includes("wav_in") &&
          session.inputNames.includes("cache_in_0") &&
          session.inputNames.includes("cache_in_6");
        if (!hasExpectedInputs) {
          throw new Error(
            `Invalid FastEnhancer ONNX graph inputs (${session.inputNames.join(", ")}). Expected wav_in and cache_in_0..6.`
          );
        }

        wavInBuf = new Float32Array(HOP_SAMPLES);
        wavInTensor = new ort.Tensor("float32", wavInBuf, [1, HOP_SAMPLES]);
        allocateZeroCaches(ort);

        // Pre-warm WASM kernels & arenas on 2 silent hops before audio starts
        const warmup = new Float32Array(HOP_SAMPLES);
        await runOneHop(warmup);
        warmup.fill(0);
        await runOneHop(warmup);
        allocateZeroCaches(ort);
        resetBandpassState();

        workletPort = msg.port;
        workletPort.onmessage = handleWorkletMessage;
        self.postMessage({
          type: "ready",
          frameLength: HOP_SAMPLES,
          lookaheadSamples: DELAY_SAMPLES,
        });
      } catch (err) {
        await cleanupSession();
        self.postMessage({
          type: "init-error",
          error: err instanceof Error ? err.message : "FastEnhancer-L 48k Worker init failed",
        });
      }
    } else if (msg.type === "destroy") {
      destroyed = true;
      if (workletPort) {
        workletPort.onmessage = null;
        try {
          workletPort.close();
        } catch {
          // ignore
        }
        workletPort = null;
      }
      await cleanupSession();
    }
  };
})();
