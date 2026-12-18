// Keep Voice Live — Lightweight AudioWorkletProcessor (Worker-Offloaded DeepFilterNet3)
// GPL-3.0-or-later · Zero SharedArrayBuffer · Pooled transferable 480-sample buffers (zero GC churn)
// Includes toggleable causal 256-pt STFT Stereo Side-Cut pre-stage, stall-based watchdog,
// and separate DRM / input-silence indicator.
"use strict";

(() => {
  const STFT_N = 256;
  const STFT_HOP = 128; // Matches Web Audio 128-sample render quantum exactly
  const STFT_BINS = STFT_N / 2 + 1;
  const POOL_SIZE = 6;

  // Periodic sine window: with hop = N/2, sin^2(x) + sin^2(x + pi/2) === 1.0 identically (perfect COLA)
  const SINE_WIN = new Float32Array(STFT_N);
  for (let i = 0; i < STFT_N; i++) {
    SINE_WIN[i] = Math.sin((Math.PI * (i + 0.5)) / STFT_N);
  }

  // Precomputed bit-reversal & twiddle tables for fast zero-allocation 256-pt radix-2 FFT
  const BIT_REV = new Uint16Array(STFT_N);
  for (let i = 1, j = 0; i < STFT_N; i++) {
    let bit = STFT_N >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    BIT_REV[i] = j;
  }

  function fft256(re, im, inverse) {
    for (let i = 0; i < STFT_N; i++) {
      const j = BIT_REV[i];
      if (i < j) {
        const tr = re[i];
        re[i] = re[j];
        re[j] = tr;
        const ti = im[i];
        im[i] = im[j];
        im[j] = ti;
      }
    }
    for (let len = 2; len <= STFT_N; len <<= 1) {
      const ang = ((inverse ? 2 : -2) * Math.PI) / len;
      const wlenRe = Math.cos(ang);
      const wlenIm = Math.sin(ang);
      const half = len >> 1;
      for (let i = 0; i < STFT_N; i += len) {
        let wRe = 1;
        let wIm = 0;
        for (let j = 0; j < half; j++) {
          const idx1 = i + j;
          const idx2 = idx1 + half;
          const uRe = re[idx1];
          const uIm = im[idx1];
          const vRe = re[idx2] * wRe - im[idx2] * wIm;
          const vIm = re[idx2] * wIm + im[idx2] * wRe;
          re[idx1] = uRe + vRe;
          im[idx1] = uIm + vIm;
          re[idx2] = uRe - vRe;
          im[idx2] = uIm - vIm;
          const nextWRe = wRe * wlenRe - wIm * wlenIm;
          wIm = wRe * wlenIm + wIm * wlenRe;
          wRe = nextWRe;
        }
      }
    }
    if (inverse) {
      const invN = 1 / STFT_N;
      for (let i = 0; i < STFT_N; i++) {
        re[i] *= invN;
        im[i] *= invN;
      }
    }
  }

  class KvlDf3WorkletProcessor extends AudioWorkletProcessor {
    constructor(options) {
      super();
      const opts = options?.processorOptions || {};
      this.frameLength = opts.frameLength || 480;
      this.bypass = Boolean(opts.bypass);
      this.sideCutEnabled = opts.sideCutEnabled !== false;
      this.workerPort = null;
      this.workerReady = false;

      // Pre-allocated pool of transferable 480-sample ArrayBuffers (zero per-frame allocation)
      this.freePool = [];
      for (let i = 0; i < POOL_SIZE; i++) {
        this.freePool.push(new ArrayBuffer(this.frameLength * 4));
      }

      // Causal 256-pt STFT Stereo Side-Cut state (zero allocation inside process)
      this.prevMid = new Float32Array(STFT_HOP);
      this.prevSide = new Float32Array(STFT_HOP);
      this.prevOutTail = new Float32Array(STFT_HOP);
      this.sideCutMono = new Float32Array(STFT_HOP);
      this.mRe = new Float32Array(STFT_N);
      this.mIm = new Float32Array(STFT_N);
      this.sRe = new Float32Array(STFT_N);
      this.sIm = new Float32Array(STFT_N);
      this.prevBinGain = new Float32Array(STFT_BINS).fill(1.0);

      // Input framing ring & output jitter ring
      this.ringSize = this.frameLength * 6; // 2880 samples (60 ms capacity)
      this.inRing = new Float32Array(this.ringSize);
      this.inWrite = 0;
      this.inRead = 0;

      this.outRing = new Float32Array(this.ringSize);
      this.outWrite = 0;
      this.outRead = 0;
      this.primed = false;
      this.prebufferSamples = this.frameLength; // 1 frame (10 ms) jitter absorption

      // Stall-based watchdog & telemetry state (NEVER trips on music-only silence)
      this.seqCounter = 0;
      this.inFlightCount = 0;
      this.quantaSinceWorkerReturn = 0;
      this.consecutiveUnderruns = 0;
      this.totalUnderruns = 0;
      this.watchdogTripped = false;

      // Separate informational input-silence / DRM guard
      this.silentInputQuanta = 0;
      this.drmSilentInput = false;

      // Compute telemetry accumulators
      this.computeSumMs = 0;
      this.computeSamples = 0;
      this.telemetryQuanta = 0;

      this.port.onmessage = (event) => {
        const data = event.data || {};
        if (data.type === "attach-worker-port" && data.port) {
          this.workerPort = data.port;
          this.workerReady = true;
          this.workerPort.onmessage = (ev) => this.handleWorkerReturn(ev.data);
        } else if (typeof data.bypass === "boolean") {
          const wasBypassed = this.bypass;
          this.bypass = data.bypass;
          if (wasBypassed && !this.bypass) {
            this.inWrite = 0;
            this.inRead = 0;
            this.outWrite = 0;
            this.outRead = 0;
            this.primed = false;
            this.watchdogTripped = false;
            this.quantaSinceWorkerReturn = 0;
            this.consecutiveUnderruns = 0;
          }
        } else if (typeof data.sideCutEnabled === "boolean") {
          this.sideCutEnabled = data.sideCutEnabled;
        }
      };
    }

    ringAvailable(write, read) {
      return (write - read + this.ringSize) % this.ringSize;
    }

    handleWorkerReturn(msg) {
      if (!msg) return;
      if (msg.buffer) {
        if (msg.type === "frame-out" && msg.ok) {
          const outSamples = new Float32Array(msg.buffer);
          let hasNonFinite = false;
          for (let i = 0; i < outSamples.length; i++) {
            const s = outSamples[i];
            if (!Number.isFinite(s)) {
              hasNonFinite = true;
              break;
            }
            this.outRing[this.outWrite] = Math.max(-0.98, Math.min(0.98, s));
            this.outWrite = (this.outWrite + 1) % this.ringSize;
          }
          if (hasNonFinite) {
            this.tripStallWatchdog("Non-finite NaN/Inf sample from DeepFilterNet3 Worker");
          } else {
            this.computeSumMs += msg.computeMs || 0;
            this.computeSamples++;
            this.quantaSinceWorkerReturn = 0;
          }
        } else if (msg.type === "worker-error") {
          this.tripStallWatchdog(msg.error || "DeepFilterNet3 Worker frame error");
        }
        // Return ArrayBuffer to reusable pool (zero GC allocation)
        if (this.freePool.length < POOL_SIZE) {
          this.freePool.push(msg.buffer);
        }
      }
      if (this.inFlightCount > 0) this.inFlightCount--;
    }

    tripStallWatchdog(reason) {
      if (this.watchdogTripped) return;
      this.watchdogTripped = true;
      this.bypass = true;
      this.port.postMessage({ type: "watchdog-tripped", reason });
    }

    runCausalSideCut(inL, inR, len) {
      // len is always 128 in Web Audio; guard just in case
      if (len !== STFT_HOP) {
        for (let i = 0; i < len; i++) {
          this.sideCutMono[i] = 0.5 * (inL[i] + inR[i]);
        }
        return;
      }

      // Build 256-sample frame from [prevHalf, currentHalf]
      for (let i = 0; i < STFT_HOP; i++) {
        const w0 = SINE_WIN[i];
        this.mRe[i] = this.prevMid[i] * w0;
        this.mIm[i] = 0;
        this.sRe[i] = this.prevSide[i] * w0;
        this.sIm[i] = 0;

        const m = 0.5 * (inL[i] + inR[i]);
        const s = 0.5 * (inL[i] - inR[i]);
        this.prevMid[i] = m;
        this.prevSide[i] = s;

        const w1 = SINE_WIN[STFT_HOP + i];
        this.mRe[STFT_HOP + i] = m * w1;
        this.mIm[STFT_HOP + i] = 0;
        this.sRe[STFT_HOP + i] = s * w1;
        this.sIm[STFT_HOP + i] = 0;
      }

      fft256(this.mRe, this.mIm, false);
      fft256(this.sRe, this.sIm, false);

      for (let k = 0; k < STFT_BINS; k++) {
        const mPow = this.mRe[k] * this.mRe[k] + this.mIm[k] * this.mIm[k];
        const sPow = this.sRe[k] * this.sRe[k] + this.sIm[k] * this.sIm[k];
        const sideRatio = sPow / (mPow + 1e-10);
        // Penalize stereo-wide bins where Side dominates; preserve center-panned speech (sPow << mPow)
        const targetGain = Math.max(0.12, 1.0 / (1.0 + 2.2 * sideRatio));
        const alpha = targetGain > this.prevBinGain[k] ? 0.55 : 0.28;
        const g = this.prevBinGain[k] + alpha * (targetGain - this.prevBinGain[k]);
        this.prevBinGain[k] = g;

        this.mRe[k] *= g;
        this.mIm[k] *= g;
        if (k > 0 && k < STFT_N / 2) {
          const mirror = STFT_N - k;
          this.mRe[mirror] *= g;
          this.mIm[mirror] *= g;
        }
      }

      fft256(this.mRe, this.mIm, true);

      // Overlap-add: output first 128 samples with previous tail, save second 128 as new tail
      for (let i = 0; i < STFT_HOP; i++) {
        this.sideCutMono[i] = this.prevOutTail[i] + this.mRe[i] * SINE_WIN[i];
        this.prevOutTail[i] = this.mRe[STFT_HOP + i] * SINE_WIN[STFT_HOP + i];
      }
    }

    process(inputs, outputs) {
      const input = inputs[0];
      const output = outputs[0];
      if (!input || !output || input.length === 0) return true;

      const inL = input[0];
      const inR = input[1] || input[0];
      const outL = output[0];
      const outR = output[1] || output[0];
      if (!inL || !outL) return true;

      const len = inL.length;

      // Check input energy solely for informational DRM / paused-tab indicator (never trips bypass)
      let inEnergy = 0;
      for (let i = 0; i < len; i++) {
        const l = inL[i];
        const r = inR[i];
        inEnergy += l * l + r * r;
      }
      if (inEnergy < 1e-9) {
        this.silentInputQuanta++;
        if (this.silentInputQuanta >= 75) {
          this.drmSilentInput = true;
        }
      } else {
        this.silentInputQuanta = 0;
        this.drmSilentInput = false;
      }

      // True stereo passthrough when bypassed or before Worker is attached
      if (this.bypass || !this.workerReady || !this.workerPort) {
        outL.set(inL);
        if (outR !== outL) outR.set(inR);
        return true;
      }

      // Stage 1: Causal Stereo Side-Cut pre-stage (or clean Mid sum when toggled OFF)
      if (this.sideCutEnabled && input.length > 1) {
        this.runCausalSideCut(inL, inR, len);
        for (let i = 0; i < len; i++) {
          this.inRing[this.inWrite] = this.sideCutMono[i];
          this.inWrite = (this.inWrite + 1) % this.ringSize;
        }
      } else {
        for (let i = 0; i < len; i++) {
          this.inRing[this.inWrite] = 0.5 * (inL[i] + inR[i]);
          this.inWrite = (this.inWrite + 1) % this.ringSize;
        }
      }

      // Stage 2: Dispatch 480-sample frames to dedicated Worker using pooled ArrayBuffers
      while (this.ringAvailable(this.inWrite, this.inRead) >= this.frameLength) {
        if (this.freePool.length === 0) {
          // Pool exhausted -> Worker is stalled/backed up
          this.quantaSinceWorkerReturn++;
          break;
        }
        const buf = this.freePool.pop();
        const view = new Float32Array(buf);
        for (let i = 0; i < this.frameLength; i++) {
          view[i] = this.inRing[this.inRead];
          this.inRead = (this.inRead + 1) % this.ringSize;
        }
        this.inFlightCount++;
        this.workerPort.postMessage({ type: "frame", buffer: buf, seq: ++this.seqCounter }, [buf]);
      }

      // Track Worker stall deadline while frames are in flight (~75 quanta ≈ 200 ms @ 48 kHz)
      if (this.inFlightCount > 0) {
        this.quantaSinceWorkerReturn++;
        if (this.quantaSinceWorkerReturn >= 75) {
          this.tripStallWatchdog("Worker heartbeat stall (>200 ms without frame return)");
          outL.set(inL);
          if (outR !== outL) outR.set(inR);
          return true;
        }
      }

      // Stage 3: Read enhanced frames from jitter ring buffer
      const availOut = this.ringAvailable(this.outWrite, this.outRead);
      if (!this.primed) {
        if (availOut >= this.prebufferSamples) {
          this.primed = true;
        } else {
          outL.fill(0);
          if (outR !== outL) outR.fill(0);
          return true;
        }
      }

      if (availOut >= len) {
        this.consecutiveUnderruns = 0;
        let pos = this.outRead;
        for (let i = 0; i < len; i++) {
          const y = this.outRing[pos];
          outL[i] = y;
          if (outR !== outL) outR[i] = y;
          pos = (pos + 1) % this.ringSize;
        }
        this.outRead = (this.outRead + len) % this.ringSize;
      } else {
        // Real ring underrun (Worker missed deadline)
        this.totalUnderruns++;
        this.consecutiveUnderruns++;
        outL.fill(0);
        if (outR !== outL) outR.fill(0);
        if (this.consecutiveUnderruns >= 15) {
          this.tripStallWatchdog("Sustained audio ring underruns (Worker missed frame deadlines)");
        }
      }

      this.telemetryQuanta++;
      if (this.telemetryQuanta >= 75) {
        const avgFrameMs =
          this.computeSamples > 0 ? this.computeSumMs / this.computeSamples : 0;
        // Estimated pipeline delay: 10 ms framing + 30 ms DF3 lookahead + 10 ms jitter buffer + compute
        // (Estimate only — physical wired clap test is the Gate 2 latency arbiter)
        const sideCutDelayMs = this.sideCutEnabled ? (STFT_HOP / sampleRate) * 1000 : 0;
        const estimatedDeltaMs =
          30.0 + (this.frameLength / sampleRate) * 1000 * 2 + sideCutDelayMs + avgFrameMs;

        this.port.postMessage({
          type: "telemetry",
          avgFrameMs,
          estimatedDeltaMs,
          underrunCount: this.totalUnderruns,
          drmSilentInput: this.drmSilentInput,
          runtimeLabel: "DeepFilterNet3 Worker WASM (48 kHz)",
        });

        this.computeSumMs = 0;
        this.computeSamples = 0;
        this.telemetryQuanta = 0;
      }

      return true;
    }
  }

  registerProcessor("kvl-df3-processor", KvlDf3WorkletProcessor);
})();
