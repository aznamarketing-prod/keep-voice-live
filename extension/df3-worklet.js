// Keep Voice Live v1.2.0 — Hybrid Two-Tier AudioWorkletProcessor + Speech-Gated Stereo Leveler
// GPL-3.0-or-later · Zero SharedArrayBuffer · Zero per-frame heap allocations
//
// Architecture:
// - Tier 1 ("tier1-df3", <40 ms Live / Zero-Lag Mode):
//   * Stage 1: 1024-pt FFT / 256-hop (46.875 Hz/bin @ 48 kHz, 75% overlap) Periodic Sqrt-Hann
//     Causal Stereo Side-Cut (0.5 COLA scale, 180-4000 Hz vocal-formant protection, 5-tap spectral smoothing,
//     asymmetric attack=0.12 / release=0.05). Introduces exact 896-sample (1024 - 128) framing+OLA delay.
//   * Stage 2 & 3: Pooled 480-sample transferable buffers to DeepFilterNet3 WASM Worker (20 dB cap, PF 0.0)
//     with adaptive 2-to-4 frame jitter ring and 192-sample raised-cosine underrun recovery.
//   * Stage 4 (Tier 1): Exact 896-sample phase-aligned 10% dry Mid blend (0 comb filtering) + loud-music
//     speech-gated leveler + -4.5 dB smooth pause dip + soft-knee peak limiter (-1.5 dBFS).
// - Tier 2 ("tier2-spleeter", ~270–415 ms Low-Latency Heavy Music Separation Mode):
//   * Streams interleaved 48 kHz stereo 480-frame (960-float) pooled buffers to parallel T=64 FP16 Dual-Stem
//     Spleeter ONNX Workers + synchronous Stereo 11 dB DeepFilterNet3 post-polish cascade.
//   * Preserves true 2-channel stereo L/R through Stage 4 via linked stereo leveler/limiter gain with 0% dry
//     music bleed, crossfading click-free (1920 samples = 40 ms raised cosine) from/to Tier 1, and reports
//     exact sample-accurate delay (`estimatedDeltaMs`) for opt-in HTML5 `<video>` lip-sync alignment.
"use strict";

(() => {
  const STFT_N = 1024;
  const STFT_HOP = 256; // 2 x 128-sample Web Audio render quanta (75% overlap, 5.33 ms @ 48 kHz)
  const QUANTUM_LEN = 128;
  const SIDE_CUT_ALGO_DELAY = STFT_N - QUANTUM_LEN; // Exact 896 samples OLA latency relative to 128-sample quantum
  const STFT_BINS = STFT_N / 2 + 1; // 513 bins (46.875 Hz/bin @ 48 kHz)

  const DF3_POOL_SIZE = 16;
  const SPLEETER_FRAME_SAMPLES = 480; // 480 stereo frames (10 ms @ 48 kHz) = 960 interleaved floats
  const SPLEETER_POOL_SIZE = 96; // Covers >960 ms in-flight window comfortably
  const SPLEETER_RING_FRAMES = 65536; // ~1.365 s stereo ring capacity @ 48 kHz

  const CROSSFADE_SAMPLES = 192; // 4.0 ms raised-cosine ramp @ 48 kHz for jitter trim/underrun recovery
  const TIER_CROSSFADE_SAMPLES = 1920; // 40.0 ms raised-cosine stereo crossfade between Tier 1 and Tier 2
  const GAP_RING_SIZE = 200;
  const META_RING_SIZE = 128;

  // Periodic sqrt-Hann window for 75% overlap (N=1024, HOP=256):
  // sum_{m=0..3} w[n + 256*m]^2 === sum_{m=0..3} hann[n + 256*m] === 2.0 identically -> 0.5 synthesis scale
  const SQRT_HANN_1024 = new Float32Array(STFT_N);
  const SYNTH_SQRT_HANN_1024 = new Float32Array(STFT_N);
  for (let i = 0; i < STFT_N; i++) {
    const hann = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * i) / STFT_N));
    const w = Math.sqrt(Math.max(0, hann));
    SQRT_HANN_1024[i] = w;
    SYNTH_SQRT_HANN_1024[i] = 0.5 * w;
  }

  // Precomputed 192-sample raised-cosine recovery ramp
  const COS_RAMP = new Float32Array(CROSSFADE_SAMPLES);
  for (let i = 0; i < CROSSFADE_SAMPLES; i++) {
    COS_RAMP[i] = 0.5 * (1.0 - Math.cos((Math.PI * (i + 1)) / CROSSFADE_SAMPLES));
  }

  // Precomputed 1920-sample (40 ms) raised-cosine tier crossfade ramp
  const TIER_RAMP = new Float32Array(TIER_CROSSFADE_SAMPLES);
  for (let i = 0; i < TIER_CROSSFADE_SAMPLES; i++) {
    TIER_RAMP[i] = 0.5 * (1.0 - Math.cos((Math.PI * (i + 1)) / TIER_CROSSFADE_SAMPLES));
  }

  // Precomputed bit-reversal & twiddle tables for zero-allocation 1024-pt radix-2 FFT
  const BIT_REV_1024 = new Uint16Array(STFT_N);
  for (let i = 1, j = 0; i < STFT_N; i++) {
    let bit = STFT_N >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    BIT_REV_1024[i] = j;
  }

  function fft1024(re, im, inverse) {
    for (let i = 0; i < STFT_N; i++) {
      const j = BIT_REV_1024[i];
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
      const sr = typeof sampleRate === "number" && sampleRate > 0 ? sampleRate : 48000;
      this.sr = sr;
      this.frameLength = opts.frameLength || 480;
      this.modelLookaheadSamples =
        typeof opts.modelLookaheadSamples === "number"
          ? opts.modelLookaheadSamples
          : this.frameLength * 3;
      this.runtimeLabel = opts.runtimeLabel || "DeepFilterNet3 Worker WASM (48 kHz)";
      this.minBufferFrames = Math.max(2, Math.round((0.02 * 48000) / this.frameLength));
      this.maxBufferFrames = Math.max(4, Math.round((0.04 * 48000) / this.frameLength));
      this.trimHeadroomFrames = Math.max(2, Math.ceil(this.minBufferFrames * 0.6));
      this.shrinkP99ThresholdMs = Math.max(7.0, (this.frameLength / 48000) * 1000 * 1.4);

      this.bypass = Boolean(opts.bypass);
      this.sideCutEnabled = opts.sideCutEnabled !== false;
      this.levelerEnabled = opts.levelerEnabled !== false;
      this.smoothTransitionsEnabled = opts.smoothTransitionsEnabled !== false;
      this.tier1DryBlendMix = Math.max(0, Math.min(0.25, (Number(opts.dryBlendPct) ?? 10) / 100));
      this.wetTransitionGainDb = 0;
      this.currentDryMix = this.tier1DryBlendMix;

      // Tier 1 Worker port
      this.workerPort = null;
      this.workerReady = false;

      // Tier 2 Spleeter ONNX Worker port & tier crossfade state
      this.spleeterPort = null;
      this.spleeterReady = false;
      this.desiredTier = opts.desiredTier === "tier2-spleeter" ? "tier2-spleeter" : "tier1-df3";
      this.activeTier = "tier1-df3";
      this.tierMix = 0; // 0.0 = 100% Tier 1, 1.0 = 100% Tier 2
      this.tierFadeDir = 0; // +1 fading to Tier 2, -1 fading to Tier 1, 0 steady
      this.tierFadeIdx = TIER_CROSSFADE_SAMPLES;

      // Pre-allocated pool of transferable Tier 1 frame-sized ArrayBuffers
      this.freePool = [];
      for (let i = 0; i < DF3_POOL_SIZE; i++) {
        this.freePool.push(new ArrayBuffer(this.frameLength * 4));
      }

      // Pre-allocated pool of transferable Tier 2 interleaved stereo ArrayBuffers (480 frames x 2 ch)
      this.spleeterFreePool = [];
      for (let i = 0; i < SPLEETER_POOL_SIZE; i++) {
        this.spleeterFreePool.push(new ArrayBuffer(SPLEETER_FRAME_SAMPLES * 2 * 4));
      }

      // Stage 1: Causal 1024-pt / 256-hop Sqrt-Hann Stereo Side-Cut state (exact 896-sample delay)
      this.stftInMid = new Float32Array(STFT_N);
      this.stftInSide = new Float32Array(STFT_N);
      this.stftOla = new Float32Array(STFT_N);
      this.stftOutFifo = new Float32Array(STFT_HOP);
      this.stftPhase = 0; // 0 = first 128-sample quantum of hop, 1 = second 128-sample quantum of hop
      this.sideCutMono = new Float32Array(QUANTUM_LEN);

      this.mRe = new Float32Array(STFT_N);
      this.mIm = new Float32Array(STFT_N);
      this.sRe = new Float32Array(STFT_N);
      this.sIm = new Float32Array(STFT_N);
      this.rawBinGain = new Float32Array(STFT_BINS).fill(1.0);
      this.prevBinGain = new Float32Array(STFT_BINS).fill(1.0);
      this.binPenalty = new Float32Array(STFT_BINS);
      this.binFloor = new Float32Array(STFT_BINS);
      for (let k = 0; k < STFT_BINS; k++) {
        const freq = (k * sr) / STFT_N;
        const isSpeechBand = freq >= 180 && freq <= 4000;
        this.binPenalty[k] = isSpeechBand ? 0.65 : 1.35;
        this.binFloor[k] = isSpeechBand ? 0.32 : 0.15;
      }

      // Tier 1 Input framing ring & adaptive output jitter ring
      this.ringSize = Math.max(8192, this.frameLength * 24);
      this.inRing = new Float32Array(this.ringSize);
      this.inWrite = 0;
      this.inRead = 0;

      this.outRing = new Float32Array(this.ringSize);
      this.outWrite = 0;
      this.outRead = 0;
      this.primed = false;
      this.targetBufferFrames = this.minBufferFrames;

      // Time-aligned dry Mid delay ring for Tier 1 10% Dry Blend (896 + 1440 + jitter <= ~4500 samples)
      this.dryRingSize = 16384;
      this.dryRing = new Float32Array(this.dryRingSize);
      this.dryWrite = 0;
      this.dryRead = 0;
      this.dryAligned = false;
      this.drySideCutApplied = false;

      // Tier 1 per-frame Worker metadata ring synchronized with outRing
      this.metaInDb = new Float32Array(META_RING_SIZE);
      this.metaOutDb = new Float32Array(META_RING_SIZE);
      this.metaBand = new Float32Array(META_RING_SIZE);
      this.metaWrite = 0;
      this.metaRead = 0;
      this.samplesIntoCurrentFrame = 0;
      this.curInDb = -120;
      this.curOutDb = -120;
      this.curBand = 0;

      // Tier 2 Spleeter stereo input/output rings & synchronized metadata ring
      this.spInL = new Float32Array(SPLEETER_RING_FRAMES);
      this.spInR = new Float32Array(SPLEETER_RING_FRAMES);
      this.spInWrite = 0;
      this.spInRead = 0;

      this.spOutL = new Float32Array(SPLEETER_RING_FRAMES);
      this.spOutR = new Float32Array(SPLEETER_RING_FRAMES);
      this.spOutWrite = 0;
      this.spOutRead = 0;
      this.spPrimed = false;
      // Adaptive Tier A (4320 frames = 90 ms) / Tier B (7680 frames = 160 ms) prebuffer
      this.spTargetPrebuffer = 4320;
      this.spMaxQueue = 10560;
      this.spIntrinsicDelayFrames = 6228;
      this.spBackend = "simd2w-tierB";
      this.spDf3PolishActive = false;
      this.spTotalWrittenIn = 0;
      this.spTotalReadOut = 0;
      this.spTrimActive = false;
      this.spTrimFadeIdx = CROSSFADE_SAMPLES;
      this.spTrimOldL = new Float32Array(CROSSFADE_SAMPLES);
      this.spTrimOldR = new Float32Array(CROSSFADE_SAMPLES);
      this.spInFlight = 0;
      this.spSeq = 0;
      this.spQuantaSinceReturn = 0;
      this.spComputeMs = 0;
      this.spRtf = 0;

      this.spMetaInDb = new Float32Array(META_RING_SIZE);
      this.spMetaOutDb = new Float32Array(META_RING_SIZE);
      this.spMetaBand = new Float32Array(META_RING_SIZE);
      this.spMetaWrite = 0;
      this.spMetaRead = 0;
      this.spSamplesIntoMeta = 0;
      this.spCurInDb = -120;
      this.spCurOutDb = -120;
      this.spCurBand = 0;

      // Underrun concealment & smooth 192-sample crossfade state (stereo-safe)
      this.lastOutL = 0;
      this.lastOutR = 0;
      this.concealL = 0;
      this.concealR = 0;
      this.inUnderrunConceal = false;
      this.recoveryFadeIdx = CROSSFADE_SAMPLES;

      // Trim crossfade state (used when shrinking Tier 1 buffer or trimming backlog drift)
      this.trimActive = false;
      this.trimFadeIdx = CROSSFADE_SAMPLES;
      this.trimOldSamples = new Float32Array(CROSSFADE_SAMPLES);

      // Scratch stereo quantum buffers for Tier 1 and Tier 2 mixing (pre-allocated, zero GC)
      this.t1BufL = new Float32Array(QUANTUM_LEN);
      this.t1BufR = new Float32Array(QUANTUM_LEN);
      this.t2BufL = new Float32Array(QUANTUM_LEN);
      this.t2BufR = new Float32Array(QUANTUM_LEN);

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

      // Stall-based watchdog & telemetry state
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
        } else if (data.type === "attach-spleeter-port" && data.port) {
          this.resetSpleeterRings();
          if (typeof data.targetPrebuffer48k === "number" && data.targetPrebuffer48k >= 960) {
            this.spTargetPrebuffer = data.targetPrebuffer48k;
          }
          if (typeof data.maxQueue48k === "number" && data.maxQueue48k > this.spTargetPrebuffer) {
            this.spMaxQueue = data.maxQueue48k;
          }
          if (typeof data.intrinsicDelayFrames === "number" && data.intrinsicDelayFrames >= 0) {
            this.spIntrinsicDelayFrames = data.intrinsicDelayFrames;
          }
          if (typeof data.backend === "string" && data.backend) {
            this.spBackend = data.backend;
          }
          if (typeof data.df3PolishActive === "boolean") {
            this.spDf3PolishActive = data.df3PolishActive;
          }
          this.spleeterPort = data.port;
          this.spleeterReady = true;
          this.desiredTier = "tier2-spleeter";
          this.spleeterPort.onmessage = (ev) => this.handleSpleeterReturn(ev.data);
        } else if (data.type === "detach-spleeter-port") {
          this.desiredTier = "tier1-df3";
          if (this.tierMix > 0.001) {
            this.beginTierFade(-1);
          } else {
            this.teardownSpleeterPort();
          }
        } else if (data.type === "set-desired-tier") {
          const nextTier = data.tier === "tier2-spleeter" ? "tier2-spleeter" : "tier1-df3";
          this.desiredTier = nextTier;
          if (nextTier === "tier1-df3" && this.tierMix > 0.001) {
            this.beginTierFade(-1);
          }
        } else if (typeof data.runtimeLabel === "string") {
          this.runtimeLabel = data.runtimeLabel;
        } else if (typeof data.bypass === "boolean") {
          const wasBypassed = this.bypass;
          this.bypass = data.bypass;
          if (wasBypassed && !this.bypass) {
            this.resetAudioRingsPreserveRef();
          }
        } else if (typeof data.sideCutEnabled === "boolean") {
          const prev = this.sideCutEnabled;
          this.sideCutEnabled = data.sideCutEnabled;
          if (prev !== this.sideCutEnabled) {
            this.resetSideCutState();
            // Adjust dryRead by exact +-896 samples so Tier 1 dry blend stays 100% phase-coherent
            if (this.dryAligned) {
              if (this.sideCutEnabled && !this.drySideCutApplied) {
                this.dryRead =
                  (this.dryRead - SIDE_CUT_ALGO_DELAY + this.dryRingSize) % this.dryRingSize;
                this.drySideCutApplied = true;
              } else if (!this.sideCutEnabled && this.drySideCutApplied) {
                this.dryRead = (this.dryRead + SIDE_CUT_ALGO_DELAY) % this.dryRingSize;
                this.drySideCutApplied = false;
              }
            }
          }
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
          this.tier1DryBlendMix = Math.max(0, Math.min(0.25, data.dryBlendPct / 100));
        }
      };
    }

    resetSideCutState() {
      this.stftInMid.fill(0);
      this.stftInSide.fill(0);
      this.stftOla.fill(0);
      this.stftOutFifo.fill(0);
      this.stftPhase = 0;
      this.rawBinGain.fill(1.0);
      this.prevBinGain.fill(1.0);
    }

    resetSpleeterRings() {
      this.spInWrite = 0;
      this.spInRead = 0;
      this.spOutWrite = 0;
      this.spOutRead = 0;
      this.spPrimed = false;
      this.spTotalWrittenIn = 0;
      this.spTotalReadOut = 0;
      this.spTrimActive = false;
      this.spTrimFadeIdx = CROSSFADE_SAMPLES;
      this.spInFlight = 0;
      this.spQuantaSinceReturn = 0;
      this.spMetaWrite = 0;
      this.spMetaRead = 0;
      this.spSamplesIntoMeta = 0;
    }

    teardownSpleeterPort() {
      this.spleeterReady = false;
      if (this.spleeterPort) {
        this.spleeterPort.onmessage = null;
        try {
          this.spleeterPort.close();
        } catch {
          // ignore
        }
        this.spleeterPort = null;
      }
      this.resetSpleeterRings();
      this.tierMix = 0;
      this.tierFadeDir = 0;
      this.activeTier = "tier1-df3";
    }

    beginTierFade(dir) {
      if (this.tierFadeDir === dir) return;
      this.tierFadeDir = dir;
      this.tierFadeIdx = 0;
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
      this.drySideCutApplied = false;
      this.resetSideCutState();
      this.resetSpleeterRings();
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

    spRingAvailable(write, read) {
      return (write - read + SPLEETER_RING_FRAMES) % SPLEETER_RING_FRAMES;
    }

    metaAvailable() {
      return (this.metaWrite - this.metaRead + META_RING_SIZE) % META_RING_SIZE;
    }

    spMetaAvailable() {
      return (this.spMetaWrite - this.spMetaRead + META_RING_SIZE) % META_RING_SIZE;
    }

    startCrossfadeTrim(dropSamples) {
      const avail = this.ringAvailable(this.outWrite, this.outRead);
      if (avail < dropSamples + CROSSFADE_SAMPLES) return;
      let p = this.outRead;
      for (let i = 0; i < CROSSFADE_SAMPLES; i++) {
        this.trimOldSamples[i] = this.outRing[p];
        p = (p + 1) % this.ringSize;
      }
      this.outRead = (this.outRead + dropSamples) % this.ringSize;
      if (this.dryAligned) {
        this.dryRead = (this.dryRead + dropSamples) % this.dryRingSize;
      }
      const framesSkipped = Math.floor(
        (this.samplesIntoCurrentFrame + dropSamples) / this.frameLength
      );
      this.samplesIntoCurrentFrame =
        (this.samplesIntoCurrentFrame + dropSamples) % this.frameLength;
      for (let f = 0; f < framesSkipped && this.metaAvailable() > 1; f++) {
        this.metaRead = (this.metaRead + 1) % META_RING_SIZE;
      }
      this.trimActive = true;
      this.trimFadeIdx = 0;
    }

    startSpleeterCrossfadeTrim(dropFrames) {
      const spAvail = this.spRingAvailable(this.spOutWrite, this.spOutRead);
      if (spAvail < dropFrames + CROSSFADE_SAMPLES) return;
      let p = this.spOutRead;
      for (let i = 0; i < CROSSFADE_SAMPLES; i++) {
        this.spTrimOldL[i] = this.spOutL[p];
        this.spTrimOldR[i] = this.spOutR[p];
        p = (p + 1) % SPLEETER_RING_FRAMES;
      }
      this.spOutRead = (this.spOutRead + dropFrames) % SPLEETER_RING_FRAMES;
      this.spTotalReadOut += dropFrames;
      const framesSkipped = Math.floor(
        (this.spSamplesIntoMeta + dropFrames) / SPLEETER_FRAME_SAMPLES
      );
      this.spSamplesIntoMeta = (this.spSamplesIntoMeta + dropFrames) % SPLEETER_FRAME_SAMPLES;
      for (let f = 0; f < framesSkipped && this.spMetaAvailable() > 1; f++) {
        this.spMetaRead = (this.spMetaRead + 1) % META_RING_SIZE;
      }
      this.spTrimActive = true;
      this.spTrimFadeIdx = 0;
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
            this.tripStallWatchdog("Non-finite NaN/Inf sample from Tier 1 Worker");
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
          this.tripStallWatchdog(msg.error || "Tier 1 Worker frame error");
        }
        if (this.freePool.length < DF3_POOL_SIZE) {
          this.freePool.push(msg.buffer);
        }
      }
      if (this.inFlightCount > 0) this.inFlightCount--;
    }

    handleSpleeterReturn(msg) {
      if (!msg) return;
      if (msg.buffer) {
        if (msg.type === "spleeter-out" && msg.ok) {
          const interleaved = new Float32Array(msg.buffer);
          const frames = interleaved.length >> 1;
          let hasNonFinite = false;
          for (let i = 0; i < interleaved.length; i++) {
            if (!Number.isFinite(interleaved[i])) {
              hasNonFinite = true;
              break;
            }
          }
          if (!hasNonFinite && frames > 0) {
            for (let f = 0; f < frames; f++) {
              this.spOutL[this.spOutWrite] = interleaved[f * 2];
              this.spOutR[this.spOutWrite] = interleaved[f * 2 + 1];
              this.spOutWrite = (this.spOutWrite + 1) % SPLEETER_RING_FRAMES;
            }
            this.spMetaInDb[this.spMetaWrite] =
              typeof msg.inRmsDb === "number" ? msg.inRmsDb : -120;
            this.spMetaOutDb[this.spMetaWrite] =
              typeof msg.outRmsDb === "number" ? msg.outRmsDb : -120;
            this.spMetaBand[this.spMetaWrite] =
              typeof msg.speechBandRatio === "number" ? msg.speechBandRatio : 0;
            this.spMetaWrite = (this.spMetaWrite + 1) % META_RING_SIZE;

            if (typeof msg.computeMs === "number" && msg.computeMs > 0) {
              this.spComputeMs = msg.computeMs;
            }
            if (typeof msg.rtf === "number" && msg.rtf > 0) {
              this.spRtf = msg.rtf;
            }
            if (typeof msg.df3PolishActive === "boolean") {
              this.spDf3PolishActive = msg.df3PolishActive;
            }
            if (typeof msg.backend === "string" && msg.backend) {
              this.spBackend = msg.backend;
            }
            this.spQuantaSinceReturn = 0;
          } else if (hasNonFinite) {
            this.port.postMessage({
              type: "spleeter-fallback",
              reason: "Non-finite output from Music Separation Worker",
            });
            this.desiredTier = "tier1-df3";
            this.beginTierFade(-1);
          }
        }
        if (this.spleeterFreePool.length < SPLEETER_POOL_SIZE) {
          this.spleeterFreePool.push(msg.buffer);
        }
      }
      if (typeof msg.releasedChunks === "number" && msg.releasedChunks > 0) {
        this.spInFlight = Math.max(0, this.spInFlight - msg.releasedChunks);
      } else if (this.spInFlight > 0) {
        this.spInFlight--;
      }
    }

    tripStallWatchdog(reason) {
      if (this.watchdogTripped) return;
      this.watchdogTripped = true;
      this.bypass = true;
      this.port.postMessage({ type: "watchdog-tripped", reason });
    }

    // Stage 1: 1024-pt FFT / 256-hop Periodic Sqrt-Hann Causal Stereo Side-Cut
    // Processes 128-sample Web Audio quanta with exact 896-sample (1024 - 128) constant delay.
    runCausalSideCut1024(inL, inR, len) {
      if (len !== QUANTUM_LEN) {
        for (let i = 0; i < len; i++) {
          this.sideCutMono[i] = 0.5 * (inL[i] + inR[i]);
        }
        return;
      }

      if (this.stftPhase === 0) {
        // First 128-sample quantum of 256-sample hop -> write into [768..895]
        const base = STFT_N - STFT_HOP; // 768
        for (let i = 0; i < QUANTUM_LEN; i++) {
          this.stftInMid[base + i] = 0.5 * (inL[i] + inR[i]);
          this.stftInSide[base + i] = 0.5 * (inL[i] - inR[i]);
          this.sideCutMono[i] = this.stftOutFifo[QUANTUM_LEN + i];
        }
        this.stftPhase = 1;
        return;
      }

      // Second 128-sample quantum of 256-sample hop -> write into [896..1023] and run 1024-pt STFT
      const base = STFT_N - QUANTUM_LEN; // 896
      for (let i = 0; i < QUANTUM_LEN; i++) {
        this.stftInMid[base + i] = 0.5 * (inL[i] + inR[i]);
        this.stftInSide[base + i] = 0.5 * (inL[i] - inR[i]);
      }

      for (let i = 0; i < STFT_N; i++) {
        const w = SQRT_HANN_1024[i];
        this.mRe[i] = this.stftInMid[i] * w;
        this.mIm[i] = 0;
        this.sRe[i] = this.stftInSide[i] * w;
        this.sIm[i] = 0;
      }

      fft1024(this.mRe, this.mIm, false);
      fft1024(this.sRe, this.sIm, false);

      // Gentle vocal-formant preserving Side-to-Mid attenuation (floor 0.32 inside 180-4000 Hz, 0.15 outside)
      for (let k = 0; k < STFT_BINS; k++) {
        const mPow = this.mRe[k] * this.mRe[k] + this.mIm[k] * this.mIm[k];
        const sPow = this.sRe[k] * this.sRe[k] + this.sIm[k] * this.sIm[k];
        const sideRatio = sPow / (mPow + 1e-10);
        const targetGain = Math.max(
          this.binFloor[k],
          1.0 / (1.0 + 1.5 * sideRatio * this.binPenalty[k])
        );
        // Slower asymmetric smoothing: attack = 0.12 (cuts music), release = 0.05 (prevents pumping)
        const alpha = targetGain < this.prevBinGain[k] ? 0.12 : 0.05;
        const g = this.prevBinGain[k] + alpha * (targetGain - this.prevBinGain[k]);
        this.prevBinGain[k] = g;
        this.rawBinGain[k] = g;
      }

      // 5-tap spectral smoothing [0.08, 0.22, 0.40, 0.22, 0.08] prevents narrowband comb ripples
      const maxBin = STFT_BINS - 1;
      for (let k = 0; k < STFT_BINS; k++) {
        const gM2 = this.rawBinGain[k > 1 ? k - 2 : 0];
        const gM1 = this.rawBinGain[k > 0 ? k - 1 : 0];
        const g0 = this.rawBinGain[k];
        const gP1 = this.rawBinGain[k < maxBin ? k + 1 : maxBin];
        const gP2 = this.rawBinGain[k + 1 < maxBin ? k + 2 : maxBin];
        const g = 0.08 * gM2 + 0.22 * gM1 + 0.40 * g0 + 0.22 * gP1 + 0.08 * gP2;

        this.mRe[k] *= g;
        this.mIm[k] *= g;
        if (k > 0 && k < STFT_N / 2) {
          const mirror = STFT_N - k;
          this.mRe[mirror] *= g;
          this.mIm[mirror] *= g;
        }
      }

      fft1024(this.mRe, this.mIm, true);

      // Overlap-add synthesis with 0.5 * sqrt-Hann (perfect COLA = 1.000000 at 75% overlap)
      for (let i = 0; i < STFT_N; i++) {
        this.stftOla[i] += this.mRe[i] * SYNTH_SQRT_HANN_1024[i];
      }

      for (let i = 0; i < STFT_HOP; i++) {
        this.stftOutFifo[i] = this.stftOla[i];
      }

      // Shift OLA and input sliding windows left by 256 samples (zero allocations)
      this.stftOla.copyWithin(0, STFT_HOP);
      this.stftOla.fill(0, STFT_N - STFT_HOP);
      this.stftInMid.copyWithin(0, STFT_HOP);
      this.stftInSide.copyWithin(0, STFT_HOP);

      for (let i = 0; i < QUANTUM_LEN; i++) {
        this.sideCutMono[i] = this.stftOutFifo[i];
      }
      this.stftPhase = 0;
    }

    updateLevelerPerQuantum(quantumRmsDb, inDb, outDb, bandRatio) {
      const dt = QUANTUM_LEN / this.sr; // ~0.002667 s @ 48 kHz

      // Retuned loud-music speech gate:
      // Allows leveler tracking when speech sits under loud music (+10 dB music -> preservation -12..-16 dB)
      // or when isolated voice output itself exceeds -30 dBFS with >=36% energy in 300-3400 Hz.
      const preservationDb = outDb - inDb;
      const isDirectSpeech =
        outDb > -44.0 && (preservationDb > -18.0 || outDb > -30.0) && bandRatio > 0.36;

      if (isDirectSpeech) {
        this.speechHangoverQuanta = 105; // ~280 ms hangover @ 48 kHz bridges natural inter-word gaps
        this.nonSpeechQuanta = 0;
        const clampedQuantumDb = Math.max(-44, Math.min(-6, quantumRmsDb));
        const envTau = clampedQuantumDb > this.speechEnvDb ? 0.25 : 0.65;
        const envAlpha = 1.0 - Math.exp(-dt / envTau);
        this.speechEnvDb += envAlpha * (clampedQuantumDb - this.speechEnvDb);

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

          const ref75 = percentileFromRing(
            this.refRing,
            this.refCount,
            this.refSortScratch,
            0.75
          );
          const recent75 = percentileFromRing(
            this.recentRing,
            this.recentCount,
            this.recentSortScratch,
            0.75
          );
          const clampedRef = Math.max(-32, Math.min(-12, ref75));
          const clampedRecent = Math.max(-32, Math.min(-12, recent75));

          if (this.refCount < 55) {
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

            if (this.recentCount >= 50 && Math.abs(clampedRecent - this.targetSpeechDb) > 4.5) {
              this.shiftQuanta += 15;
              if (this.shiftQuanta >= 1125 && this.levelerEnabled) {
                this.levelerPhase = "relearning";
              }
            } else {
              this.shiftQuanta = Math.max(0, this.shiftQuanta - 30);
            }

            if (this.levelerPhase === "relearning") {
              const relearnAlpha = 1.0 - Math.exp(-0.04 / 1.8);
              this.targetSpeechDb += relearnAlpha * (clampedRecent - this.targetSpeechDb);
              if (Math.abs(clampedRecent - this.targetSpeechDb) < 1.0) {
                this.levelerPhase = this.levelerEnabled ? "active" : "off";
                this.shiftQuanta = 0;
              }
            } else {
              const driftAlpha = 1.0 - Math.exp(-0.04 / 24.0);
              this.targetSpeechDb += driftAlpha * (clampedRef - this.targetSpeechDb);
            }
          }
        }
      } else {
        if (this.speechHangoverQuanta > 0) this.speechHangoverQuanta--;
        this.nonSpeechQuanta++;
      }

      const activeSpeech = isDirectSpeech || this.speechHangoverQuanta > 0;

      // Wet-only smooth transition guard (-4.5 dB settle during non-speech pauses, ~35 ms onset)
      const targetWetTransDb = this.smoothTransitionsEnabled && !activeSpeech ? -4.5 : 0.0;
      const wetTransTau = targetWetTransDb < this.wetTransitionGainDb ? 0.24 : 0.035;
      const wetTransAlpha = 1.0 - Math.exp(-dt / wetTransTau);
      this.wetTransitionGainDb += wetTransAlpha * (targetWetTransDb - this.wetTransitionGainDb);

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

      if (activeSpeech) {
        const errDb = this.targetSpeechDb - this.speechEnvDb;
        let desiredGainDb = 0;
        if (errDb > 2.5) desiredGainDb = errDb - 2.5;
        else if (errDb < -2.5) desiredGainDb = errDb + 2.5;
        desiredGainDb = Math.max(-5.0, Math.min(3.0, desiredGainDb));

        const tau = desiredGainDb < this.currentGainDb ? 0.65 : 2.0;
        const alpha = 1.0 - Math.exp(-dt / tau);
        this.currentGainDb += alpha * (desiredGainDb - this.currentGainDb);
      } else if (this.nonSpeechQuanta > 450) {
        const relaxAlpha = 1.0 - Math.exp(-dt / 1.5);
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

      // Informational DRM / paused-tab indicator (never trips bypass)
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

      if (this.bypass || (!this.workerReady && !this.spleeterReady)) {
        outL.set(inL);
        if (outR !== outL) outR.set(inR);
        return true;
      }

      const needTier1 = this.workerReady && this.workerPort && this.tierMix < 0.999;
      const needTier2 =
        this.spleeterReady &&
        this.spleeterPort &&
        (this.desiredTier === "tier2-spleeter" || this.tierMix > 0.001);

      // ------------------------------------------------------------------
      // 1. Feed Tier 2 Spleeter stereo ring whenever Tier 2 is desired/fading
      // ------------------------------------------------------------------
      if (needTier2) {
        for (let i = 0; i < len; i++) {
          this.spInL[this.spInWrite] = inL[i];
          this.spInR[this.spInWrite] = inR[i];
          this.spInWrite = (this.spInWrite + 1) % SPLEETER_RING_FRAMES;
        }
        this.spTotalWrittenIn += len;
        while (this.spRingAvailable(this.spInWrite, this.spInRead) >= SPLEETER_FRAME_SAMPLES) {
          if (this.spleeterFreePool.length === 0) break;
          const buf = this.spleeterFreePool.pop();
          const view = new Float32Array(buf);
          for (let f = 0; f < SPLEETER_FRAME_SAMPLES; f++) {
            view[f * 2] = this.spInL[this.spInRead];
            view[f * 2 + 1] = this.spInR[this.spInRead];
            this.spInRead = (this.spInRead + 1) % SPLEETER_RING_FRAMES;
          }
          this.spInFlight++;
          this.spleeterPort.postMessage(
            { type: "spleeter-in", buffer: buf, seq: ++this.spSeq },
            [buf]
          );
        }

        const spAvail = this.spRingAvailable(this.spOutWrite, this.spOutRead);
        if (!this.spPrimed && spAvail >= this.spTargetPrebuffer) {
          this.spPrimed = true;
          if (this.desiredTier === "tier2-spleeter" && this.tierMix < 0.999) {
            this.beginTierFade(1);
          }
        }

        // Smooth 192-sample raised-cosine drift trim if Tier 2 queue exceeds ceiling
        if (this.spPrimed && !this.spTrimActive && spAvail > this.spMaxQueue) {
          this.startSpleeterCrossfadeTrim(spAvail - this.spTargetPrebuffer);
        }

        // Spleeter stall guard (~2.5 s without any stride return once primed)
        if (this.spInFlight > 0) {
          this.spQuantaSinceReturn++;
          if (this.spQuantaSinceReturn >= 950) {
            this.port.postMessage({
              type: "spleeter-fallback",
              reason: "Heavy Music mode exceeded CPU budget — switched to Zero-Lag mode",
            });
            this.desiredTier = "tier1-df3";
            this.beginTierFade(-1);
          }
        }
      }

      // ------------------------------------------------------------------
      // 2. Feed Tier 1 DF3 pipeline whenever Tier 1 is active or crossfading
      // ------------------------------------------------------------------
      let t1Valid = false;
      if (needTier1) {
        // Record raw Mid into dry delay ring for exact 896-sample phase-aligned Tier 1 Dry Blend
        for (let i = 0; i < len; i++) {
          this.dryRing[this.dryWrite] = 0.5 * (inL[i] + inR[i]);
          this.dryWrite = (this.dryWrite + 1) % this.dryRingSize;
        }

        const useSideCut = this.sideCutEnabled && input.length > 1;
        if (useSideCut) {
          this.runCausalSideCut1024(inL, inR, len);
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
          this.workerPort.postMessage(
            { type: "frame", buffer: buf, seq: ++this.seqCounter },
            [buf]
          );
        }

        if (this.inFlightCount > 0) {
          this.quantaSinceWorkerReturn++;
          if (this.quantaSinceWorkerReturn >= 75) {
            this.tripStallWatchdog("Worker heartbeat stall (>200 ms without frame return)");
            outL.set(inL);
            if (outR !== outL) outR.set(inR);
            return true;
          }
        }

        const targetPrebufferSamples = this.targetBufferFrames * this.frameLength;
        let availOut = this.ringAvailable(this.outWrite, this.outRead);

        if (!this.primed) {
          if (availOut >= targetPrebufferSamples) {
            this.primed = true;
            // Exact dry-delay alignment:
            // (sideCutEnabled ? 896 : 0) + df3LookaheadSamples + availIn + inFlight + availOut
            const availIn = this.ringAvailable(this.inWrite, this.inRead);
            const sideCutDelay = useSideCut ? SIDE_CUT_ALGO_DELAY : 0;
            const totalDelaySamples =
              sideCutDelay +
              this.modelLookaheadSamples +
              availIn +
              this.inFlightCount * this.frameLength +
              availOut;
            this.dryRead =
              (this.dryWrite -
                Math.min(this.dryRingSize - 256, totalDelaySamples) +
                this.dryRingSize) %
              this.dryRingSize;
            this.dryAligned = true;
            this.drySideCutApplied = useSideCut;
          }
        }

        if (this.primed) {
          if (
            !this.trimActive &&
            availOut > (this.targetBufferFrames + this.trimHeadroomFrames) * this.frameLength
          ) {
            this.startCrossfadeTrim(availOut - targetPrebufferSamples);
            availOut = this.ringAvailable(this.outWrite, this.outRead);
          }

          if (availOut >= len) {
            this.consecutiveUnderruns = 0;
            this.cleanQuantaSinceUnderrun++;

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

            if (this.samplesIntoCurrentFrame === 0 && this.metaAvailable() > 0) {
              this.curInDb = this.metaInDb[this.metaRead];
              this.curOutDb = this.metaOutDb[this.metaRead];
              this.curBand = this.metaBand[this.metaRead];
              this.metaRead = (this.metaRead + 1) % META_RING_SIZE;
            }

            // Read Tier 1 wet mono + exact phase-aligned 10% dry Mid blend into t1BufL/t1BufR
            const targetDryMix = this.tier1DryBlendMix;
            const dryMixStep = (targetDryMix - this.currentDryMix) / len;
            let pos = this.outRead;
            let dPos = this.dryRead;
            for (let i = 0; i < len; i++) {
              let y = this.outRing[pos];
              pos = (pos + 1) % this.ringSize;

              if (this.trimActive) {
                const w = COS_RAMP[this.trimFadeIdx];
                y = this.trimOldSamples[this.trimFadeIdx] * (1.0 - w) + y * w;
                this.trimFadeIdx++;
                if (this.trimFadeIdx >= CROSSFADE_SAMPLES) this.trimActive = false;
              }

              if (this.inUnderrunConceal) {
                const w = COS_RAMP[this.recoveryFadeIdx];
                y = this.concealL * (1.0 - w) + y * w;
                this.recoveryFadeIdx++;
                if (this.recoveryFadeIdx >= CROSSFADE_SAMPLES) {
                  this.inUnderrunConceal = false;
                }
              }

              this.currentDryMix += dryMixStep;
              if (this.currentDryMix > 0.0005 && this.dryAligned) {
                y = (1.0 - this.currentDryMix) * y + this.currentDryMix * this.dryRing[dPos];
              }
              dPos = (dPos + 1) % this.dryRingSize;

              this.t1BufL[i] = y;
              this.t1BufR[i] = y;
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
            t1Valid = true;
          }
        }
      } else {
        // Keep Tier 1 primed flag reset while dormant so re-entry primes & dry-aligns cleanly
        if (this.primed) {
          this.inWrite = 0;
          this.inRead = 0;
          this.outWrite = 0;
          this.outRead = 0;
          this.metaWrite = 0;
          this.metaRead = 0;
          this.samplesIntoCurrentFrame = 0;
          this.primed = false;
          this.dryAligned = false;
          this.quantaSinceWorkerReturn = 0;
        }
      }

      // ------------------------------------------------------------------
      // 3. Read Tier 2 true-stereo output (0% dry music bleed!)
      // ------------------------------------------------------------------
      let t2Valid = false;
      if (needTier2 && this.spPrimed) {
        const spAvail = this.spRingAvailable(this.spOutWrite, this.spOutRead);
        if (spAvail >= len) {
          if (this.spSamplesIntoMeta === 0 && this.spMetaAvailable() > 0) {
            this.spCurInDb = this.spMetaInDb[this.spMetaRead];
            this.spCurOutDb = this.spMetaOutDb[this.spMetaRead];
            this.spCurBand = this.spMetaBand[this.spMetaRead];
            this.spMetaRead = (this.spMetaRead + 1) % META_RING_SIZE;
          }
          let p = this.spOutRead;
          for (let i = 0; i < len; i++) {
            let yL = this.spOutL[p];
            let yR = this.spOutR[p];
            p = (p + 1) % SPLEETER_RING_FRAMES;
            if (this.spTrimActive) {
              const w = COS_RAMP[this.spTrimFadeIdx];
              yL = this.spTrimOldL[this.spTrimFadeIdx] * (1.0 - w) + yL * w;
              yR = this.spTrimOldR[this.spTrimFadeIdx] * (1.0 - w) + yR * w;
              this.spTrimFadeIdx++;
              if (this.spTrimFadeIdx >= CROSSFADE_SAMPLES) {
                this.spTrimActive = false;
              }
            }
            this.t2BufL[i] = yL;
            this.t2BufR[i] = yR;
          }
          this.spOutRead = p;
          this.spTotalReadOut += len;
          this.spSamplesIntoMeta += len;
          if (this.spSamplesIntoMeta >= SPLEETER_FRAME_SAMPLES) {
            this.spSamplesIntoMeta -= SPLEETER_FRAME_SAMPLES;
            if (this.spMetaAvailable() > 0) {
              this.spCurInDb = this.spMetaInDb[this.spMetaRead];
              this.spCurOutDb = this.spMetaOutDb[this.spMetaRead];
              this.spCurBand = this.spMetaBand[this.spMetaRead];
              this.spMetaRead = (this.spMetaRead + 1) % META_RING_SIZE;
            }
          }
          t2Valid = true;
        } else if (this.tierMix > 0.5) {
          // Tier 2 underran -> crossfade gracefully back to Tier 1 if available, or conceal smoothly
          this.spPrimed = false;
          if (this.workerReady) {
            this.beginTierFade(-1);
          }
        }
      }

      // ------------------------------------------------------------------
      // 4. Advance Tier Crossfader & Handle Prebuffer / Underrun Concealment
      // ------------------------------------------------------------------
      if (!t1Valid && !t2Valid) {
        if (this.primed) {
          // Real Tier 1 underrun
          this.totalUnderruns++;
          this.consecutiveUnderruns++;
          this.cleanQuantaSinceUnderrun = 0;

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
            this.primed = false;
          }

          if (!this.inUnderrunConceal) {
            this.concealL = this.lastOutL;
            this.concealR = this.lastOutR;
            this.inUnderrunConceal = true;
          }
          this.recoveryFadeIdx = 0;

          for (let i = 0; i < len; i++) {
            this.concealL *= 0.96;
            this.concealR *= 0.96;
            this.lastOutL = this.concealL;
            this.lastOutR = this.concealR;
            outL[i] = this.concealL;
            if (outR !== outL) outR[i] = this.concealR;
          }

          if (this.consecutiveUnderruns >= 15) {
            this.tripStallWatchdog("Sustained audio ring underruns (Worker missed frame deadlines)");
          }
        } else {
          outL.fill(0);
          if (outR !== outL) outR.fill(0);
        }
        return true;
      }

      // Hold fade back to Tier 1 until Tier 1 has re-primed (~20 ms) so crossfade has zero silence gap
      const canAdvanceFadeToT2 = this.tierFadeDir === 1 && t2Valid;
      const canAdvanceFadeToT1 = this.tierFadeDir === -1 && t1Valid;

      // Compute linked stereo pre-leveler RMS across blended quantum
      let qSq = 0;
      for (let i = 0; i < len; i++) {
        if (canAdvanceFadeToT2) {
          this.tierMix = TIER_RAMP[this.tierFadeIdx];
          this.tierFadeIdx++;
          if (this.tierFadeIdx >= TIER_CROSSFADE_SAMPLES) {
            this.tierMix = 1.0;
            this.tierFadeDir = 0;
            this.activeTier = "tier2-spleeter";
          }
        } else if (canAdvanceFadeToT1) {
          this.tierMix = 1.0 - TIER_RAMP[this.tierFadeIdx];
          this.tierFadeIdx++;
          if (this.tierFadeIdx >= TIER_CROSSFADE_SAMPLES) {
            this.tierMix = 0.0;
            this.tierFadeDir = 0;
            this.activeTier = "tier1-df3";
            if (this.desiredTier === "tier1-df3") {
              this.teardownSpleeterPort();
            }
          }
        }

        const w2 = t2Valid ? (t1Valid ? this.tierMix : 1.0) : 0.0;
        const w1 = 1.0 - w2;
        const sL = (t1Valid ? this.t1BufL[i] * w1 : 0) + (t2Valid ? this.t2BufL[i] * w2 : 0);
        const sR = (t1Valid ? this.t1BufR[i] * w1 : 0) + (t2Valid ? this.t2BufR[i] * w2 : 0);
        this.t1BufL[i] = sL;
        this.t1BufR[i] = sR;
        qSq += 0.5 * (sL * sL + sR * sR);
      }

      const quantumRmsDb = 10 * Math.log10(qSq / len + 1e-12);
      const useT2Meta = this.tierMix >= 0.5 && t2Valid;
      const metaIn = useT2Meta ? this.spCurInDb : this.curInDb;
      const metaOut = useT2Meta ? this.spCurOutDb : this.curOutDb;
      const metaBand = useT2Meta ? this.spCurBand : this.curBand;

      this.updateLevelerPerQuantum(quantumRmsDb, metaIn, metaOut, metaBand);

      const targetLinearGain = Math.pow(
        10,
        (this.currentGainDb + this.wetTransitionGainDb) / 20
      );
      const gainStep = (targetLinearGain - this.currentLinearGain) / len;

      // Apply identical linked stereo gain + soft-knee peak limiter (-1.5 dBFS) preserving stereo image
      for (let i = 0; i < len; i++) {
        this.currentLinearGain += gainStep;
        const yL = softLimit(this.t1BufL[i] * this.currentLinearGain);
        const yR = softLimit(this.t1BufR[i] * this.currentLinearGain);
        this.lastOutL = yL;
        this.lastOutR = yR;
        outL[i] = yL;
        if (outR !== outL) outR[i] = yR;
      }

      // ------------------------------------------------------------------
      // 5. Periodic Telemetry Snapshot (~200 ms)
      // ------------------------------------------------------------------
      this.telemetryQuanta++;
      if (this.telemetryQuanta >= 75) {
        const isTier2 = this.activeTier === "tier2-spleeter" && this.tierMix >= 0.5;
        const avgFrameMs = isTier2
          ? this.spComputeMs
          : this.computeSamples > 0
          ? this.computeSumMs / this.computeSamples
          : 0;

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

        const sideCutDelayMs = this.sideCutEnabled ? (SIDE_CUT_ALGO_DELAY / this.sr) * 1000 : 0;
        const tier2DelayFrames = Math.max(
          0,
          this.spTotalWrittenIn - this.spTotalReadOut + this.spIntrinsicDelayFrames
        );
        const estimatedDeltaMs = isTier2
          ? (tier2DelayFrames / this.sr) * 1000
          : (this.modelLookaheadSamples / this.sr) * 1000 +
            (((1 + this.targetBufferFrames) * this.frameLength) / this.sr) * 1000 +
            sideCutDelayMs +
            avgFrameMs;

        this.port.postMessage({
          type: "telemetry",
          activeTier: this.activeTier,
          spleeterRtf: this.spRtf,
          spleeterBackend: isTier2 ? this.spBackend : null,
          df3PolishActive: isTier2 ? this.spDf3PolishActive : false,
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

  if (typeof globalThis !== "undefined" && globalThis.__KVL_TEST_HOOK__) {
    globalThis.__KVL_DF3_WORKLET_CLASS__ = KvlDf3WorkletProcessor;
  }
  if (typeof registerProcessor === "function") {
    registerProcessor("kvl-df3-processor", KvlDf3WorkletProcessor);
  }
})();
