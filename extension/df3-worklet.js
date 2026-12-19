// Keep Voice Live — Adaptive Jitter-Buffered AudioWorkletProcessor + Speech-Gated Leveler
// GPL-3.0-or-later · Zero SharedArrayBuffer · Zero per-frame heap allocations
//
// Features:
// - Pooled transferable 480-sample buffers (POOL_SIZE = 10) over MessageChannel
// - Adaptive 2-to-4 frame jitter buffer (20 ms start, 40 ms cap) driven by live arrival-gap telemetry (p50/p99/max)
// - Smooth underrun concealment (128-sample decay + 96-sample / 2.0 ms raised-cosine recovery crossfade)
// - Optional gentler causal 256-pt STFT Stereo Side-Cut pre-stage (floor 0.22, slope 1.6)
// - Optional time-aligned Dry Mid Blend (0-25%) for fast beat-level ducking mitigation
// - Speech-Gated Adaptive Volume Leveler (DF3 preservation-ratio + 300-3400 Hz band gate,
//   2.5s natural-voice reference learner, >4.5 dB / 3s YouTube-autoplay re-learner,
//   slow glide [-9, +6 dB] cap, soft-knee peak limiter at -1.5 dBFS)
// - Processing-stall watchdog (Worker heartbeat >200 ms, sustained underruns, NaN/Inf)
//   strictly separated from informational DRM / input-silence indicator.
"use strict";

(() => {
  const STFT_N = 256;
  const STFT_HOP = 128; // Matches Web Audio 128-sample render quantum
  const STFT_BINS = STFT_N / 2 + 1;
  const POOL_SIZE = 16;

  const CROSSFADE_SAMPLES = 192; // 4.0 ms raised-cosine ramp @ 48 kHz for imperceptible buffer transitions
  const GAP_RING_SIZE = 200;
  const META_RING_SIZE = 32;

  // Periodic sine window (perfect COLA at 50% overlap: sin^2(x) + sin^2(x + pi/2) === 1.0)
  const SINE_WIN = new Float32Array(STFT_N);
  for (let i = 0; i < STFT_N; i++) {
    SINE_WIN[i] = Math.sin((Math.PI * (i + 0.5)) / STFT_N);
  }

  // Precomputed 96-sample raised-cosine recovery ramp
  const COS_RAMP = new Float32Array(CROSSFADE_SAMPLES);
  for (let i = 0; i < CROSSFADE_SAMPLES; i++) {
    COS_RAMP[i] = 0.5 * (1.0 - Math.cos((Math.PI * (i + 1)) / CROSSFADE_SAMPLES));
  }

  // Precomputed bit-reversal table for zero-allocation 256-pt radix-2 FFT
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

  function nowMs() {
    return typeof performance !== "undefined" && typeof performance.now === "function"
      ? performance.now()
      : Date.now();
  }

  function softLimit(x) {
    const ax = Math.abs(x);
    if (ax <= 0.84) return x;
    return (x < 0 ? -1 : 1) * (0.84 + 0.14 * Math.tanh((ax - 0.84) / 0.14));
  }

  // Zero-allocation insertion sort into pre-allocated scratch array for percentile stats
  function percentileFromRing(ring, count, scratch, pct) {
    if (count <= 0) return 0;
    for (let i = 0; i < count; i++) {
      const v = ring[i];
      let j = i - 1;
      while (j >= 0 && scratch[j] > v) {
        scratch[j + 1] = scratch[j];
        j--;
      }
      scratch[j + 1] = v;
    }
    const idx = Math.min(count - 1, Math.max(0, Math.floor((count - 1) * pct)));
    return scratch[idx];
  }

  class KvlDf3WorkletProcessor extends AudioWorkletProcessor {
    constructor(options) {
      super();
      const opts = options?.processorOptions || {};
      this.frameLength = opts.frameLength || 480;
      this.modelLookaheadSamples =
        typeof opts.modelLookaheadSamples === "number"
          ? opts.modelLookaheadSamples
          : this.frameLength * 3;
      this.runtimeLabel = opts.runtimeLabel || "DeepFilterNet3 Worker WASM (48 kHz)";
      this.minBufferFrames = Math.max(2, Math.round((0.02 * 48000) / this.frameLength));
      this.maxBufferFrames = Math.max(4, Math.round((0.04 * 48000) / this.frameLength));
      this.trimHeadroomFrames = Math.max(2, Math.ceil((this.minBufferFrames * 0.6)));
      this.shrinkP99ThresholdMs = Math.max(7.0, (this.frameLength / 48000) * 1000 * 1.4);

      this.bypass = Boolean(opts.bypass);
      this.sideCutEnabled = opts.sideCutEnabled !== false;
      this.levelerEnabled = opts.levelerEnabled !== false;
      this.smoothTransitionsEnabled = opts.smoothTransitionsEnabled !== false;
      this.dryBlendMix = Math.max(0, Math.min(0.25, (Number(opts.dryBlendPct) || 0) / 100));
      this.adaptiveGlueMix = 0;
      this.currentDryMix = this.dryBlendMix;
      this.workerPort = null;
      this.workerReady = false;

      // Pre-allocated pool of transferable frame-sized ArrayBuffers
      this.freePool = [];
      for (let i = 0; i < POOL_SIZE; i++) {
        this.freePool.push(new ArrayBuffer(this.frameLength * 4));
      }

      // Causal 256-pt STFT Stereo Side-Cut state (smooth floor 0.30, slope 1.25 + 3-bin spectral smoothing)
      this.prevMid = new Float32Array(STFT_HOP);
      this.prevSide = new Float32Array(STFT_HOP);
      this.prevOutTail = new Float32Array(STFT_HOP);
      this.sideCutMono = new Float32Array(STFT_HOP);
      this.mRe = new Float32Array(STFT_N);
      this.mIm = new Float32Array(STFT_N);
      this.sRe = new Float32Array(STFT_N);
      this.sIm = new Float32Array(STFT_N);
      this.rawBinGain = new Float32Array(STFT_BINS).fill(1.0);
      this.prevBinGain = new Float32Array(STFT_BINS).fill(1.0);
      this.binPenalty = new Float32Array(STFT_BINS);
      for (let k = 0; k < STFT_BINS; k++) {
        const freq = (k * sampleRate) / STFT_N;
        this.binPenalty[k] = freq >= 250 && freq <= 3400 ? 0.85 : 1.15;
      }

      // Input framing ring & adaptive output jitter ring (minimum 4096 samples headroom)
      this.ringSize = Math.max(4096, this.frameLength * 16);
      this.inRing = new Float32Array(this.ringSize);
      this.inWrite = 0;
      this.inRead = 0;

      this.outRing = new Float32Array(this.ringSize);
      this.outWrite = 0;
      this.outRead = 0;
      this.primed = false;
      this.targetBufferFrames = this.minBufferFrames;

      // Time-aligned dry Mid delay ring for optional 0-25% Dry Blend
      this.dryRingSize = 8192;
      this.dryRing = new Float32Array(this.dryRingSize);
      this.dryWrite = 0;
      this.dryRead = 0;
      this.dryAligned = false;

      // Per-frame Worker metadata ring synchronized with outRing
      this.metaInDb = new Float32Array(META_RING_SIZE);
      this.metaOutDb = new Float32Array(META_RING_SIZE);
      this.metaBand = new Float32Array(META_RING_SIZE);
      this.metaWrite = 0;
      this.metaRead = 0;
      this.samplesIntoCurrentFrame = 0;
      this.curInDb = -120;
      this.curOutDb = -120;
      this.curBand = 0;

      // Underrun concealment & smooth 96-sample crossfade state
      this.lastOutSample = 0;
      this.concealSample = 0;
      this.inUnderrunConceal = false;
      this.recoveryFadeIdx = CROSSFADE_SAMPLES;

      // Trim crossfade state (used when shrinking buffer or trimming backlog drift)
      this.trimActive = false;
      this.trimFadeIdx = CROSSFADE_SAMPLES;
      this.trimOldSamples = new Float32Array(CROSSFADE_SAMPLES);

      // Arrival-gap telemetry ring (p50 / p99 / max)
      this.lastFrameReturnMs = 0;
      this.gapRing = new Float32Array(GAP_RING_SIZE);
      this.gapSortScratch = new Float32Array(GAP_RING_SIZE);
      this.gapWrite = 0;
      this.gapCount = 0;
      this.arrivalP50Ms = 0;
      this.arrivalP99Ms = 0;
      this.arrivalMaxMs = 0;

      // Adaptive buffer growth/shrink tracking
      this.quantumCounter = 0;
      this.underrunQuantaRing = new Int32Array(8).fill(-999999);
      this.underrunRingIdx = 0;
      this.cleanQuantaSinceUnderrun = 0;

      // Speech-Gated Adaptive Volume Leveler state
      // Initial 2.5s active-speech window (64 samples @ ~40 ms) + 3.0s shift-detection window (75 samples)
      this.refRing = new Float32Array(64);
      this.refSortScratch = new Float32Array(64);
      this.refWrite = 0;
      this.refCount = 0;

      this.recentRing = new Float32Array(75);
      this.recentSortScratch = new Float32Array(75);
      this.recentWrite = 0;
      this.recentCount = 0;

      this.speechSampleTick = 0;
      this.speechHangoverQuanta = 0;
      this.nonSpeechQuanta = 0;
      this.shiftQuanta = 0;

      this.levelerPhase = this.levelerEnabled ? "learning" : "off";
      this.targetSpeechDb = null;
      this.speechEnvDb = -24;
      this.currentGainDb = 0;
      this.currentLinearGain = 1.0;

      // Stall-based watchdog & telemetry state (NEVER trips on music-only silence)
      this.seqCounter = 0;
      this.inFlightCount = 0;
      this.quantaSinceWorkerReturn = 0;
      this.consecutiveUnderruns = 0;
      this.totalUnderruns = 0;
      this.watchdogTripped = false;

      // Separate informational DRM / input-silence indicator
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
            this.resetAudioRingsPreserveRef();
          }
        } else if (typeof data.sideCutEnabled === "boolean") {
          this.sideCutEnabled = data.sideCutEnabled;
        } else if (typeof data.smoothTransitionsEnabled === "boolean") {
          this.smoothTransitionsEnabled = data.smoothTransitionsEnabled;
        } else if (typeof data.levelerEnabled === "boolean") {
          this.levelerEnabled = data.levelerEnabled;
          if (!this.levelerEnabled) {
            this.levelerPhase = "off";
          } else {
            this.levelerPhase = this.targetSpeechDb === null ? "learning" : "active";
          }
        } else if (typeof data.dryBlendPct === "number") {
          this.dryBlendMix = Math.max(0, Math.min(0.25, data.dryBlendPct / 100));
        }
      };
    }

    resetAudioRingsPreserveRef() {
      this.inWrite = 0;
      this.inRead = 0;
      this.outWrite = 0;
      this.outRead = 0;
      this.metaWrite = 0;
      this.metaRead = 0;
      this.samplesIntoCurrentFrame = 0;
      this.primed = false;
      this.dryAligned = false;
      this.inUnderrunConceal = false;
      this.recoveryFadeIdx = CROSSFADE_SAMPLES;
      this.trimActive = false;
      this.watchdogTripped = false;
      this.quantaSinceWorkerReturn = 0;
      this.consecutiveUnderruns = 0;
      this.lastFrameReturnMs = 0;
    }

    ringAvailable(write, read) {
      return (write - read + this.ringSize) % this.ringSize;
    }

    metaAvailable() {
      return (this.metaWrite - this.metaRead + META_RING_SIZE) % META_RING_SIZE;
    }

    startCrossfadeTrim(dropSamples) {
      const avail = this.ringAvailable(this.outWrite, this.outRead);
      if (avail < dropSamples + CROSSFADE_SAMPLES) return;
      // Save next 96 samples at current read pointer for smooth crossfade into jumped position
      let p = this.outRead;
      for (let i = 0; i < CROSSFADE_SAMPLES; i++) {
        this.trimOldSamples[i] = this.outRing[p];
        p = (p + 1) % this.ringSize;
      }
      this.outRead = (this.outRead + dropSamples) % this.ringSize;
      if (this.dryAligned) {
        this.dryRead = (this.dryRead + dropSamples) % this.dryRingSize;
      }
      // Advance metadata ring proportionally
      const framesSkipped = Math.floor((this.samplesIntoCurrentFrame + dropSamples) / this.frameLength);
      this.samplesIntoCurrentFrame = (this.samplesIntoCurrentFrame + dropSamples) % this.frameLength;
      for (let f = 0; f < framesSkipped && this.metaAvailable() > 1; f++) {
        this.metaRead = (this.metaRead + 1) % META_RING_SIZE;
      }
      this.trimActive = true;
      this.trimFadeIdx = 0;
    }

    handleWorkerReturn(msg) {
      if (!msg) return;

      const tNow = nowMs();
      if (this.lastFrameReturnMs > 0) {
        const gap = Math.max(0, tNow - this.lastFrameReturnMs);
        this.gapRing[this.gapWrite] = gap;
        this.gapWrite = (this.gapWrite + 1) % GAP_RING_SIZE;
        if (this.gapCount < GAP_RING_SIZE) this.gapCount++;
      }
      this.lastFrameReturnMs = tNow;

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
            this.outRing[this.outWrite] = s;
            this.outWrite = (this.outWrite + 1) % this.ringSize;
          }
          if (hasNonFinite) {
            this.tripStallWatchdog(`Non-finite NaN/Inf sample from Worker`);
          } else {
            this.metaInDb[this.metaWrite] = typeof msg.inRmsDb === "number" ? msg.inRmsDb : -120;
            this.metaOutDb[this.metaWrite] = typeof msg.outRmsDb === "number" ? msg.outRmsDb : -120;
            this.metaBand[this.metaWrite] =
              typeof msg.speechBandRatio === "number" ? msg.speechBandRatio : 0;
            this.metaWrite = (this.metaWrite + 1) % META_RING_SIZE;

            this.computeSumMs += msg.computeMs || 0;
            this.computeSamples++;
            this.quantaSinceWorkerReturn = 0;
          }
        } else if (msg.type === "worker-error") {
          this.tripStallWatchdog(msg.error || "Worker frame error");
        }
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
      if (len !== STFT_HOP) {
        for (let i = 0; i < len; i++) {
          this.sideCutMono[i] = 0.5 * (inL[i] + inR[i]);
        }
        return;
      }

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
        // Smooth floor (0.30) and gentle slope (1.25) prevent pre-stage modulation wobble
        const targetGain = Math.max(0.30, 1.0 / (1.0 + 1.25 * sideRatio * this.binPenalty[k]));
        const alpha = targetGain > this.prevBinGain[k] ? 0.22 : 0.10;
        const g = this.prevBinGain[k] + alpha * (targetGain - this.prevBinGain[k]);
        this.prevBinGain[k] = g;
        this.rawBinGain[k] = g;
      }

      // 3-bin spectral smoothing eliminates metallic bin-edge pumping across adjacent frequencies
      for (let k = 0; k < STFT_BINS; k++) {
        const gPrev = k > 0 ? this.rawBinGain[k - 1] : this.rawBinGain[k];
        const gCurr = this.rawBinGain[k];
        const gNext = k + 1 < STFT_BINS ? this.rawBinGain[k + 1] : this.rawBinGain[k];
        const g = 0.15 * gPrev + 0.70 * gCurr + 0.15 * gNext;

        this.mRe[k] *= g;
        this.mIm[k] *= g;
        if (k > 0 && k < STFT_N / 2) {
          const mirror = STFT_N - k;
          this.mRe[mirror] *= g;
          this.mIm[mirror] *= g;
        }
      }

      fft256(this.mRe, this.mIm, true);

      for (let i = 0; i < STFT_HOP; i++) {
        this.sideCutMono[i] = this.prevOutTail[i] + this.mRe[i] * SINE_WIN[i];
        this.prevOutTail[i] = this.mRe[STFT_HOP + i] * SINE_WIN[STFT_HOP + i];
      }
    }

    updateLevelerPerQuantum(quantumRmsDb) {
      const dt = STFT_HOP / sampleRate; // ~0.002667 s @ 48 kHz

      // Adaptive anti-gating room-ambience continuity floor:
      // During heavy suppression dips (>6 dB ducking), feather in up to +8% time-aligned dry Mid
      // so pauses glide naturally instead of collapsing into vacuum/underwater warble.
      let targetGlue = 0;
      if (this.smoothTransitionsEnabled && this.curInDb > -65.0) {
        const suppressionDepthDb = Math.max(0, this.curInDb - this.curOutDb);
        if (suppressionDepthDb > 6.0) {
          targetGlue = Math.min(0.08, ((suppressionDepthDb - 6.0) / 22.0) * 0.08);
        }
      }
      const glueTau = targetGlue > this.adaptiveGlueMix ? 0.11 : 0.045;
      const glueAlpha = 1.0 - Math.exp(-dt / glueTau);
      this.adaptiveGlueMix += glueAlpha * (targetGlue - this.adaptiveGlueMix);

      // DF3 preservation-ratio + 300-3400 Hz speech-band gate
      const preservationDb = this.curOutDb - this.curInDb;
      const isDirectSpeech =
        this.curOutDb > -44.0 && preservationDb > -8.5 && this.curBand > 0.42;

      if (isDirectSpeech) {
        this.speechHangoverQuanta = 180; // ~480 ms hangover bridges natural breath/clause gaps
        this.nonSpeechQuanta = 0;
        // Slow phrase-averaging RMS envelope (250 ms attack, 650 ms release) prevents syllable chasing
        const clampedQuantumDb = Math.max(-44, Math.min(-6, quantumRmsDb));
        const envTau = clampedQuantumDb > this.speechEnvDb ? 0.25 : 0.65;
        const envAlpha = 1.0 - Math.exp(-dt / envTau);
        this.speechEnvDb += envAlpha * (clampedQuantumDb - this.speechEnvDb);

        // Sample the SAME smoothed speechEnvDb every ~40 ms (15 quanta) so ref and live envelope match
        this.speechSampleTick++;
        if (this.speechSampleTick >= 15) {
          this.speechSampleTick = 0;
          const clampedDb = Math.max(-36, Math.min(-8, this.speechEnvDb));

          this.refRing[this.refWrite] = clampedDb;
          this.refWrite = (this.refWrite + 1) % this.refRing.length;
          if (this.refCount < this.refRing.length) this.refCount++;

          this.recentRing[this.recentWrite] = clampedDb;
          this.recentWrite = (this.recentWrite + 1) % this.recentRing.length;
          if (this.recentCount < this.recentRing.length) this.recentCount++;

          const ref75 = percentileFromRing(this.refRing, this.refCount, this.refSortScratch, 0.75);
          const recent75 = percentileFromRing(
            this.recentRing,
            this.recentCount,
            this.recentSortScratch,
            0.75
          );
          const clampedRef = Math.max(-32, Math.min(-12, ref75));
          const clampedRecent = Math.max(-32, Math.min(-12, recent75));

          if (this.refCount < 55) {
            // Learning phase (~2.2-2.5 s of active speech); soft-seed after ~0.6 s for smooth entry
            if (this.refCount >= 15) {
              this.targetSpeechDb =
                this.targetSpeechDb === null
                  ? clampedRef
                  : this.targetSpeechDb + 0.12 * (clampedRef - this.targetSpeechDb);
            }
            if (this.levelerEnabled) this.levelerPhase = "learning";
          } else {
            if (this.targetSpeechDb === null) {
              this.targetSpeechDb = clampedRef;
            }
            if (this.levelerPhase === "learning") {
              this.levelerPhase = this.levelerEnabled ? "active" : "off";
            }

            // Detect sustained shift (> 4.5 dB for >= 3.0 s, e.g. YouTube autoplay / intro ending)
            if (this.recentCount >= 50 && Math.abs(clampedRecent - this.targetSpeechDb) > 4.5) {
              this.shiftQuanta += 15;
              if (this.shiftQuanta >= 1125 && this.levelerEnabled) {
                this.levelerPhase = "relearning";
              }
            } else {
              this.shiftQuanta = Math.max(0, this.shiftQuanta - 30);
            }

            if (this.levelerPhase === "relearning") {
              // Smooth ~1.8 s re-learn toward new video's natural voice level
              const relearnAlpha = 1.0 - Math.exp(-0.04 / 1.8);
              this.targetSpeechDb += relearnAlpha * (clampedRecent - this.targetSpeechDb);
              if (Math.abs(clampedRecent - this.targetSpeechDb) < 1.0) {
                this.levelerPhase = this.levelerEnabled ? "active" : "off";
                this.shiftQuanta = 0;
              }
            } else {
              // Ultra-slow ~24 s drift during steady active playback
              const driftAlpha = 1.0 - Math.exp(-0.04 / 24.0);
              this.targetSpeechDb += driftAlpha * (clampedRef - this.targetSpeechDb);
            }
          }
        }
      } else {
        if (this.speechHangoverQuanta > 0) this.speechHangoverQuanta--;
        this.nonSpeechQuanta++;
      }

      if (!this.levelerEnabled) {
        this.levelerPhase = "off";
        const offAlpha = 1.0 - Math.exp(-dt / 0.25);
        this.currentGainDb += offAlpha * (0 - this.currentGainDb);
        return;
      }

      if (this.targetSpeechDb === null) {
        this.currentGainDb *= 0.995;
        return;
      }

      const activeSpeech = isDirectSpeech || this.speechHangoverQuanta > 0;
      if (activeSpeech) {
        const errDb = this.targetSpeechDb - this.speechEnvDb;
        // Wide ±2.5 dB deadband preserves natural vocal expression with zero syllable pumping
        let desiredGainDb = 0;
        if (errDb > 2.5) desiredGainDb = errDb - 2.5;
        else if (errDb < -2.5) desiredGainDb = errDb + 2.5;
        // Conservative broadcast gain window [-6.0 dB, +4.5 dB] eliminates volume volatility
        desiredGainDb = Math.max(-6.0, Math.min(4.5, desiredGainDb));

        // Imperceptibly smooth glide: ~650 ms down on sustained loudness, ~1.8 s up on quiet speakers
        const tau = desiredGainDb < this.currentGainDb ? 0.65 : 1.8;
        const alpha = 1.0 - Math.exp(-dt / tau);
        this.currentGainDb += alpha * (desiredGainDb - this.currentGainDb);
      } else if (this.nonSpeechQuanta > 2250) {
        // After > 6.0 s of non-speech/music-only, gently relax gain toward 0 dB (tau = 4.5 s)
        const relaxAlpha = 1.0 - Math.exp(-dt / 4.5);
        this.currentGainDb += relaxAlpha * (0 - this.currentGainDb);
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
      this.quantumCounter++;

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

      // Record raw Mid into dry delay ring for optional time-aligned Dry Blend
      for (let i = 0; i < len; i++) {
        this.dryRing[this.dryWrite] = 0.5 * (inL[i] + inR[i]);
        this.dryWrite = (this.dryWrite + 1) % this.dryRingSize;
      }

      // Stage 1: Optional gentler Causal Stereo Side-Cut (or clean Mid sum when OFF)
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

      // Worker heartbeat stall watchdog (~75 quanta ≈ 200 ms @ 48 kHz)
      if (this.inFlightCount > 0) {
        this.quantaSinceWorkerReturn++;
        if (this.quantaSinceWorkerReturn >= 75) {
          this.tripStallWatchdog("Worker heartbeat stall (>200 ms without frame return)");
          outL.set(inL);
          if (outR !== outL) outR.set(inR);
          return true;
        }
      }

      // Stage 3: Adaptive 2-4 frame jitter ring + smooth underrun concealment
      const targetPrebufferSamples = this.targetBufferFrames * this.frameLength;
      let availOut = this.ringAvailable(this.outWrite, this.outRead);

      if (!this.primed) {
        if (availOut >= targetPrebufferSamples) {
          this.primed = true;
          // Align dry Mid read pointer to exact pipeline delay (model lookahead + queued samples)
          const availIn = this.ringAvailable(this.inWrite, this.inRead);
          const sideCutSamples = this.sideCutEnabled && input.length > 1 ? STFT_HOP : 0;
          const totalDelaySamples =
            this.modelLookaheadSamples + availIn + this.inFlightCount * this.frameLength + availOut + sideCutSamples;
          this.dryRead =
            (this.dryWrite - Math.min(this.dryRingSize - 256, totalDelaySamples) + this.dryRingSize) %
            this.dryRingSize;
          this.dryAligned = true;
        } else {
          if (this.inUnderrunConceal) {
            for (let i = 0; i < len; i++) {
              this.concealSample *= 0.96;
              this.lastOutSample = this.concealSample;
              outL[i] = this.concealSample;
              if (outR !== outL) outR[i] = this.concealSample;
            }
          } else {
            outL.fill(0);
            if (outR !== outL) outR.fill(0);
          }
          return true;
        }
      }

      // Backlog drift guard: smoothly crossfade-trim if > (target + headroom) frames queued
      if (!this.trimActive && availOut > (this.targetBufferFrames + this.trimHeadroomFrames) * this.frameLength) {
        this.startCrossfadeTrim(availOut - targetPrebufferSamples);
        availOut = this.ringAvailable(this.outWrite, this.outRead);
      }

      if (availOut >= len) {
        this.consecutiveUnderruns = 0;
        this.cleanQuantaSinceUnderrun++;

        // Slow adaptive shrink back toward minBufferFrames after 20 s clean playback & p99 below threshold
        if (
          this.cleanQuantaSinceUnderrun >= 7500 &&
          this.targetBufferFrames > this.minBufferFrames &&
          this.arrivalP99Ms > 0 &&
          this.arrivalP99Ms < this.shrinkP99ThresholdMs &&
          !this.trimActive
        ) {
          this.targetBufferFrames--;
          this.cleanQuantaSinceUnderrun = 0;
          if (availOut > this.targetBufferFrames * this.frameLength + CROSSFADE_SAMPLES) {
            this.startCrossfadeTrim(this.frameLength);
            availOut = this.ringAvailable(this.outWrite, this.outRead);
          }
        }

        // Advance synchronized per-frame Worker metadata
        if (this.samplesIntoCurrentFrame === 0 && this.metaAvailable() > 0) {
          this.curInDb = this.metaInDb[this.metaRead];
          this.curOutDb = this.metaOutDb[this.metaRead];
          this.curBand = this.metaBand[this.metaRead];
          this.metaRead = (this.metaRead + 1) % META_RING_SIZE;
        }

        // Compute pre-leveler quantum RMS for smooth envelope tracking
        let qSq = 0;
        let pos = this.outRead;
        for (let i = 0; i < len; i++) {
          const s = this.outRing[pos];
          qSq += s * s;
          pos = (pos + 1) % this.ringSize;
        }
        const quantumRmsDb = 10 * Math.log10(qSq / len + 1e-12);
        this.updateLevelerPerQuantum(quantumRmsDb);

        const targetLinearGain = Math.pow(10, this.currentGainDb / 20);
        const gainStep = (targetLinearGain - this.currentLinearGain) / len;
        const targetDryMix = Math.min(0.28, this.dryBlendMix + this.adaptiveGlueMix);
        const dryMixStep = (targetDryMix - this.currentDryMix) / len;

        pos = this.outRead;
        let dPos = this.dryRead;
        for (let i = 0; i < len; i++) {
          let y = this.outRing[pos];
          pos = (pos + 1) % this.ringSize;

          // Smooth 192-sample (4.0 ms) crossfade if trimming excess buffer
          if (this.trimActive) {
            const w = COS_RAMP[this.trimFadeIdx];
            y = this.trimOldSamples[this.trimFadeIdx] * (1.0 - w) + y * w;
            this.trimFadeIdx++;
            if (this.trimFadeIdx >= CROSSFADE_SAMPLES) this.trimActive = false;
          }

          // Smooth 192-sample (4.0 ms) cosine recovery crossfade after an underrun
          if (this.inUnderrunConceal) {
            const w = COS_RAMP[this.recoveryFadeIdx];
            y = this.concealSample * (1.0 - w) + y * w;
            this.recoveryFadeIdx++;
            if (this.recoveryFadeIdx >= CROSSFADE_SAMPLES) {
              this.inUnderrunConceal = false;
            }
          }

          // Sample-interpolated Dry Mid Blend + Adaptive Anti-Gating Glue (zero step clicks)
          this.currentDryMix += dryMixStep;
          if (this.currentDryMix > 0.0005 && this.dryAligned) {
            y = (1.0 - this.currentDryMix) * y + this.currentDryMix * this.dryRing[dPos];
          }
          dPos = (dPos + 1) % this.dryRingSize;

          // Apply smoothly interpolated leveler gain + transparent soft-knee limiter
          this.currentLinearGain += gainStep;
          const outSample = softLimit(y * this.currentLinearGain);
          this.lastOutSample = outSample;
          outL[i] = outSample;
          if (outR !== outL) outR[i] = outSample;
        }

        this.outRead = pos;
        this.dryRead = dPos;
        this.samplesIntoCurrentFrame += len;
        if (this.samplesIntoCurrentFrame >= this.frameLength) {
          this.samplesIntoCurrentFrame -= this.frameLength;
          if (this.metaAvailable() > 0) {
            this.curInDb = this.metaInDb[this.metaRead];
            this.curOutDb = this.metaOutDb[this.metaRead];
            this.curBand = this.metaBand[this.metaRead];
            this.metaRead = (this.metaRead + 1) % META_RING_SIZE;
          }
        }
      } else {
        // Real ring underrun -> smooth 128-sample exponential decay (NO hard zero cliff!)
        this.totalUnderruns++;
        this.consecutiveUnderruns++;
        this.cleanQuantaSinceUnderrun = 0;

        // Track underruns inside 5 s (1875 quanta) window for adaptive buffer growth
        this.underrunQuantaRing[this.underrunRingIdx] = this.quantumCounter;
        this.underrunRingIdx = (this.underrunRingIdx + 1) % this.underrunQuantaRing.length;
        let recentUnderruns = 0;
        for (let k = 0; k < this.underrunQuantaRing.length; k++) {
          if (this.quantumCounter - this.underrunQuantaRing[k] <= 1875) {
            recentUnderruns++;
          }
        }
        if (recentUnderruns >= 3 && this.targetBufferFrames < this.maxBufferFrames) {
          this.targetBufferFrames++;
          this.underrunQuantaRing.fill(-999999);
          this.primed = false; // Re-prime cleanly to new targetBufferFrames on recovery
        }

        if (!this.inUnderrunConceal) {
          this.concealSample = this.lastOutSample;
          this.inUnderrunConceal = true;
        }
        this.recoveryFadeIdx = 0;

        for (let i = 0; i < len; i++) {
          this.concealSample *= 0.96;
          this.lastOutSample = this.concealSample;
          outL[i] = this.concealSample;
          if (outR !== outL) outR[i] = this.concealSample;
        }

        if (this.consecutiveUnderruns >= 15) {
          this.tripStallWatchdog("Sustained audio ring underruns (Worker missed frame deadlines)");
        }
      }

      this.telemetryQuanta++;
      if (this.telemetryQuanta >= 75) {
        const avgFrameMs =
          this.computeSamples > 0 ? this.computeSumMs / this.computeSamples : 0;

        if (this.gapCount > 0) {
          this.arrivalP50Ms = percentileFromRing(
            this.gapRing,
            this.gapCount,
            this.gapSortScratch,
            0.5
          );
          this.arrivalP99Ms = percentileFromRing(
            this.gapRing,
            this.gapCount,
            this.gapSortScratch,
            0.99
          );
          this.arrivalMaxMs = percentileFromRing(
            this.gapRing,
            this.gapCount,
            this.gapSortScratch,
            1.0
          );
        }

        // Estimated pipeline delay: framing + model lookahead + adaptive buffer + Side-Cut + compute
        // (Unmeasured estimate only — physical wired clap test < 100 ms decides Gate 2)
        const sideCutDelayMs = this.sideCutEnabled ? (STFT_HOP / sampleRate) * 1000 : 0;
        const estimatedDeltaMs =
          (this.modelLookaheadSamples / sampleRate) * 1000 +
          (((1 + this.targetBufferFrames) * this.frameLength) / sampleRate) * 1000 +
          sideCutDelayMs +
          avgFrameMs;

        this.port.postMessage({
          type: "telemetry",
          frameLength: this.frameLength,
          avgFrameMs,
          estimatedDeltaMs,
          arrivalP50Ms: this.arrivalP50Ms,
          arrivalP99Ms: this.arrivalP99Ms,
          arrivalMaxMs: this.arrivalMaxMs,
          targetBufferFrames: this.targetBufferFrames,
          underrunCount: this.totalUnderruns,
          levelerPhase: this.levelerPhase,
          levelerRefDb: this.targetSpeechDb,
          levelerGainDb: this.currentGainDb,
          drmSilentInput: this.drmSilentInput,
          runtimeLabel: this.runtimeLabel,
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
