// Keep Voice Live v1.2.0 — Tier 2 Low-Latency Dual-Stem FP16 T=64 Spleeter + Stereo DF3 Polish Worker
// GPL-3.0-or-later · Parallel 2-Worker WASM SIMD · Zero SharedArrayBuffer · Zero Dynamic .mjs Fetch
//
// DSP Specification (v1.2.0 Zero-Training Low-Latency Architecture):
// - Loads MV3 CSP-clean `ort.wasm.bundle.min.mjs` (`numThreads = 1, proxy = false, simd = true`)
// - Runs `vocals.t64.fp16.onnx` on Core A concurrently with `spleeter-accomp-worker.js` (`accompaniment.t64.fp16.onnx`)
//   on Core B via zero-copy transferable ping-pong buffers over MessageChannel (with automatic single-worker fallback).
// - 5-pass startup micro-benchmark (2 warm-up + 3 timed dual-stem T=64 passes) selects:
//     * Tier A (`p95 <= 35 ms`): T = 64, STRIDE = 3 hops (69.66 ms), LOOKAHEAD = 3 hops (69.66 ms), prebuffer = 4320 frames
//     * Tier B (`35 < p95 <= 95 ms`): T = 64, STRIDE = 6 hops (139.32 ms), LOOKAHEAD = 4 hops (92.88 ms), prebuffer = 7680 frames
//     * Startup/Runtime Overload (`p95 > 95 ms` or 3x RTF > 0.80): graceful fallback to <40 ms Tier 1 Zero-Lag Voice
// - Dual-Stem Power-2 Soft Wiener Ratio Mask: W_v = (Y_v^2 + 5e-11) / (Y_v^2 + Y_a^2 + 1e-10)
// - 1-hop linear Wiener mask crossfade at `s = 0` against previous stride's `t = T - L` boundary prediction
//   eliminating 7–14 Hz stride-boundary mask flutter.
// - Gated >11.025 kHz High-Frequency Vocal Air Restoration + Matched 2/3 Periodic Hann COLA ISTFT (>130 dB SNR).
// - Synchronous Stereo 11 dB DeepFilterNet3 Post-Polish Cascade (`dfHandleL`, `dfHandleR`, `postFilterBeta = 0.0`)
//   suppressing Spleeter's faint ~-7 dB watery residual music bed, backed by a parallel 1440-sample raw delay line
//   for 0-sample-jump auto-bypass when combined RTF > 0.75.

import * as ort from "./ort/ort.wasm.bundle.min.mjs";

const N_FFT = 4096;
const HOP = 1024;
const FULL_BINS = N_FFT / 2 + 1; // 2049 bins (0..22,050 Hz @ 44.1 kHz)
const UNET_BINS = 1024; // First 1024 bins (0..11,025 Hz) consumed by Spleeter U-Net
const OUT_CHUNK_FRAMES_48K = 480; // 10 ms stereo frames @ 48 kHz = 960 interleaved floats
const LEAD_IN_FRAMES_48K = 1440; // 30.0 ms initial lead-in so Stride 1 crosses spTargetPrebuffer immediately
const DF3_LOOKAHEAD_FRAMES_48K = 1440; // Exact 3-frame (30.0 ms @ 48 kHz) libDF STFT+DF lookahead
const STFT_RESAMP_DELAY_48K = 3348; // Exact 48 kHz delay of 44.1 kHz 4096/1024 STFT/OLA (3343.67) + Catmull-Rom resamplers (~4)
const CROSSFADE_SAMPLES_48K = 192; // 4.0 ms raised-cosine ramp for zero-click DF3 polish auto-bypass

const MAX_RETAINED_POOL_BUFFERS = 48;
const RTF_WATCHDOG_LIMIT = 0.8;
const RTF_STRIKE_LIMIT = 3;
const DF3_POLISH_BYPASS_RTF = 0.75;
const DF3_POLISH_RESUME_RTF = 0.62;
const DF3_POLISH_RESUME_STRIDES = 4;

const TIER_A_MAX_P95_MS = 35.0;
const TIER_B_MAX_P95_MS = 95.0;

// Precomputed 4096-pt unnormalized periodic Hann analysis window & 2/3 COLA-normalized synthesis window
const HANN_4096 = new Float32Array(N_FFT);
const SYNTH_HANN_4096 = new Float32Array(N_FFT);
for (let i = 0; i < N_FFT; i++) {
  const w = 0.5 - 0.5 * Math.cos((2.0 * Math.PI * i) / N_FFT);
  HANN_4096[i] = w;
  SYNTH_HANN_4096[i] = (2.0 / 3.0) * w;
}

const COS_RAMP_192 = new Float32Array(CROSSFADE_SAMPLES_48K);
for (let i = 0; i < CROSSFADE_SAMPLES_48K; i++) {
  COS_RAMP_192[i] = 0.5 * (1.0 - Math.cos((Math.PI * (i + 1)) / CROSSFADE_SAMPLES_48K));
}

// Precomputed bit-reversal table for zero-allocation 4096-pt radix-2 FFT
const BIT_REV_4096 = new Uint16Array(N_FFT);
for (let i = 1, j = 0; i < N_FFT; i++) {
  let bit = N_FFT >> 1;
  for (; j & bit; bit >>= 1) j ^= bit;
  j ^= bit;
  BIT_REV_4096[i] = j;
}

function fft4096(re, im, inverse) {
  for (let i = 0; i < N_FFT; i++) {
    const j = BIT_REV_4096[i];
    if (i < j) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      const ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
  }
  for (let len = 2; len <= N_FFT; len <<= 1) {
    const ang = ((inverse ? 2 : -2) * Math.PI) / len;
    const wlenRe = Math.cos(ang);
    const wlenIm = Math.sin(ang);
    const half = len >> 1;
    for (let i = 0; i < N_FFT; i += len) {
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
    const invN = 1 / N_FFT;
    for (let i = 0; i < N_FFT; i++) {
      re[i] *= invN;
      im[i] *= invN;
    }
  }
}

function designBiquad(type, fc, fs) {
  const w0 = (2 * Math.PI * fc) / fs;
  const cosW0 = Math.cos(w0);
  const alpha = Math.sin(w0) / Math.SQRT2;
  const a0 = 1 + alpha;
  if (type === "hp") {
    return {
      b0: (1 + cosW0) / 2 / a0,
      b1: -(1 + cosW0) / a0,
      b2: (1 + cosW0) / 2 / a0,
      a1: (-2 * cosW0) / a0,
      a2: (1 - alpha) / a0,
    };
  }
  return {
    b0: (1 - cosW0) / 2 / a0,
    b1: (1 - cosW0) / a0,
    b2: (1 - cosW0) / 2 / a0,
    a1: (-2 * cosW0) / a0,
    a2: (1 - alpha) / a0,
  };
}

// 20 kHz anti-aliasing lowpass before 48 kHz -> 44.1 kHz decimation
const AA_LP_20K = designBiquad("lp", 20000, 48000);
// 300 - 3400 Hz speech-band metering filter @ 48 kHz for Stage 4 Leveler gate
const METER_HP_300 = designBiquad("hp", 300, 48000);
const METER_LP_3400 = designBiquad("lp", 3400, 48000);

// 4-point Catmull-Rom cubic Hermite interpolation
function hermite4(t, xm1, x0, x1, x2) {
  const c0 = x0;
  const c1 = 0.5 * (x1 - xm1);
  const c2 = xm1 - 2.5 * x0 + 2.0 * x1 - 0.5 * x2;
  const c3 = 0.5 * (x2 - xm1) + 1.5 * (x0 - x1);
  return ((c3 * t + c2) * t + c1) * t + c0;
}

class StreamingStereoResampler {
  constructor(stepRatio) {
    this.step = stepRatio;
    this.reset();
  }

  reset() {
    this.phase = 0;
    this.l0 = 0;
    this.l1 = 0;
    this.l2 = 0;
    this.l3 = 0;
    this.r0 = 0;
    this.r1 = 0;
    this.r2 = 0;
    this.r3 = 0;
    this.primedCount = 0;
  }

  process(srcL, srcR, count, onSample) {
    for (let i = 0; i < count; i++) {
      this.l0 = this.l1;
      this.l1 = this.l2;
      this.l2 = this.l3;
      this.l3 = srcL[i];

      this.r0 = this.r1;
      this.r1 = this.r2;
      this.r2 = this.r3;
      this.r3 = srcR[i];

      if (this.primedCount < 3) {
        this.primedCount++;
        continue;
      }

      while (this.phase < 1.0) {
        const yL = hermite4(this.phase, this.l0, this.l1, this.l2, this.l3);
        const yR = hermite4(this.phase, this.r0, this.r1, this.r2, this.r3);
        onSample(yL, yR);
        this.phase += this.step;
      }
      this.phase -= 1.0;
    }
  }
}

// ============================================================================
// Embedded Minimal libDF (DeepFilterNet3) Stereo Post-Polish Bindings (11 dB)
// ============================================================================
let dfWasm = null;
let dfWasmVecLen = 0;
let dfCachedF32Mem = null;
let dfCachedU8Mem = null;
let dfTextDecoder = new TextDecoder("utf-8", { ignoreBOM: true, fatal: true });
dfTextDecoder.decode();
let dfActiveOutputTarget = null;
let dfHandleL = 0;
let dfHandleR = 0;
let dfPolishAvailable = false;

function dfGetF32Mem() {
  if (dfCachedF32Mem === null || dfCachedF32Mem.byteLength === 0) {
    dfCachedF32Mem = new Float32Array(dfWasm.memory.buffer);
  }
  return dfCachedF32Mem;
}

function dfGetU8Mem() {
  if (dfCachedU8Mem === null || dfCachedU8Mem.byteLength === 0) {
    dfCachedU8Mem = new Uint8Array(dfWasm.memory.buffer);
  }
  return dfCachedU8Mem;
}

function dfPassF32(arg) {
  const ptr = dfWasm.__wbindgen_malloc_command_export(arg.length * 4, 4) >>> 0;
  dfGetF32Mem().set(arg, ptr / 4);
  dfWasmVecLen = arg.length;
  return ptr;
}

function initStereoDf3Polish(wasmModule, attenuationDb = 11.0) {
  cleanupStereoDf3Polish();
  if (!wasmModule) return false;
  try {
    if (!dfWasm) {
      const import0 = {
        __proto__: null,
        __wbg___wbindgen_throw_6b64449b9b9ed33c(ptr, len) {
          const msg = dfTextDecoder.decode(dfGetU8Mem().subarray(ptr >>> 0, (ptr >>> 0) + len));
          throw new Error(msg);
        },
        __wbg_getRandomValues_cc7f052a444bb2ce(ptr, len) {
          try {
            globalThis.crypto.getRandomValues(dfGetU8Mem().subarray(ptr >>> 0, (ptr >>> 0) + len));
          } catch (e) {
            const idx = dfWasm.__externref_table_alloc_command_export();
            dfWasm.__wbindgen_externrefs.set(idx, e);
            dfWasm.__wbindgen_exn_store_command_export(idx);
          }
        },
        __wbg_new_from_slice_b6858b485924da4e(ptr, len) {
          const p = (ptr >>> 0) / 4;
          const src = dfGetF32Mem().subarray(p, p + len);
          if (dfActiveOutputTarget && dfActiveOutputTarget.length === src.length) {
            dfActiveOutputTarget.set(src);
            return dfActiveOutputTarget;
          }
          return new Float32Array(src);
        },
        __wbindgen_init_externref_table() {
          const table = dfWasm.__wbindgen_externrefs;
          const offset = table.grow(4);
          table.set(0, void 0);
          table.set(offset + 0, void 0);
          table.set(offset + 1, null);
          table.set(offset + 2, true);
          table.set(offset + 3, false);
        },
      };
      const mod =
        wasmModule instanceof WebAssembly.Module ? wasmModule : new WebAssembly.Module(wasmModule);
      const instance = new WebAssembly.Instance(mod, { __proto__: null, "./df_bg.js": import0 });
      dfWasm = instance.exports;
      dfCachedF32Mem = null;
      dfCachedU8Mem = null;
      dfWasm.__wbindgen_start();
    }

    dfHandleL = dfWasm.df_create_default(attenuationDb) >>> 0;
    dfHandleR = dfWasm.df_create_default(attenuationDb) >>> 0;
    const fl = dfWasm.df_get_frame_length(dfHandleL) >>> 0;
    if (fl !== OUT_CHUNK_FRAMES_48K) {
      cleanupStereoDf3Polish();
      return false;
    }
    if (typeof dfWasm.df_set_post_filter_beta === "function") {
      dfWasm.df_set_post_filter_beta(dfHandleL, 0.0);
      dfWasm.df_set_post_filter_beta(dfHandleR, 0.0);
    }
    dfPolishAvailable = true;
    return true;
  } catch {
    cleanupStereoDf3Polish();
    return false;
  }
}

function cleanupStereoDf3Polish() {
  if (dfWasm && typeof dfWasm.df_free === "function") {
    if (dfHandleL) {
      try {
        dfWasm.df_free(dfHandleL);
      } catch {
        // ignore
      }
    }
    if (dfHandleR) {
      try {
        dfWasm.df_free(dfHandleR);
      } catch {
        // ignore
      }
    }
  }
  dfHandleL = 0;
  dfHandleR = 0;
  dfPolishAvailable = false;
}

function runDf3MonoFrameInPlace(handle, frame480) {
  const ptr = dfPassF32(frame480);
  dfActiveOutputTarget = frame480;
  dfWasm.df_process_frame(handle, ptr, dfWasmVecLen);
  dfActiveOutputTarget = null;
}

// ============================================================================
// Spleeter Dual-Stem Coordinator & DSP State
// ============================================================================
let vocalsSession = null;
let accompanimentSession = null; // Fallback local session if accompPort is omitted
let vocalsInName = "x";
let vocalsOutName = "y";
let accompInName = "x";
let accompOutName = "y";

let workletPort = null;
let accompPort = null;
let accompReqSeq = 0;
const accompPending = new Map();
let pingMagBuffer = null;
let pingOutBuffer = null;

let T_FRAMES = 64;
let STRIDE_FRAMES = 6;
let LOOKAHEAD_FRAMES = 4;
let activeBackendLabel = "simd2w-tierB";

let inputMagTensor = null; // Float32Array(2 * T_FRAMES * UNET_BINS)
let histReL = null;
let histImL = null;
let histReR = null;
let histImR = null;
let histFramesCapacity = 64;
let histWriteFrame = 0;
let totalHopsCollected = 0;
let hopsSinceInference = 0;

// 1-hop linear Wiener mask crossfade state across stride boundaries
const prevBoundaryMaskL = new Float32Array(UNET_BINS);
const prevBoundaryMaskR = new Float32Array(UNET_BINS);
let hasPrevBoundaryMask = false;

const stftWinL = new Float32Array(N_FFT);
const stftWinR = new Float32Array(N_FFT);
let stftFill = 0;

const fftRe = new Float32Array(N_FFT);
const fftIm = new Float32Array(N_FFT);

const olaL = new Float32Array(N_FFT);
const olaR = new Float32Array(N_FFT);

const downBlockL = new Float32Array(OUT_CHUNK_FRAMES_48K);
const downBlockR = new Float32Array(OUT_CHUNK_FRAMES_48K);
const hopOut44L = new Float32Array(HOP);
const hopOut44R = new Float32Array(HOP);

// Pre-allocated DF3 post-polish scratch & 1440-sample phase-matched raw delay line
const rawChunkL = new Float32Array(OUT_CHUNK_FRAMES_48K);
const rawChunkR = new Float32Array(OUT_CHUNK_FRAMES_48K);
const delayedChunkL = new Float32Array(OUT_CHUNK_FRAMES_48K);
const delayedChunkR = new Float32Array(OUT_CHUNK_FRAMES_48K);
const rawDelayL = new Float32Array(DF3_LOOKAHEAD_FRAMES_48K);
const rawDelayR = new Float32Array(DF3_LOOKAHEAD_FRAMES_48K);
let rawDelayPos = 0;

let dfPolishEnabled = true; // True when DF3 polish output is selected (not auto-bypassed)
let dfPolishWarmupChunks = 0; // Counts 3 warm-up chunks before crossfading DF3 back in
let dfPolishFadeDir = 0; // -1 fading DF3 -> delayedRaw, +1 fading delayedRaw -> DF3, 0 steady
let dfPolishFadeIdx = CROSSFADE_SAMPLES_48K;
let lowRtfStridesForPolish = 0;
let lastDf3ChunkMs = 0;

// 48 kHz output stereo ring (~2.7 s capacity) + input RMS sync ring
const OUT48_RING_SIZE = 131072;
const out48L = new Float32Array(OUT48_RING_SIZE);
const out48R = new Float32Array(OUT48_RING_SIZE);
let out48Write = 0;
let out48Read = 0;

const IN_RMS_RING_SIZE = 256;
const inRmsRing = new Float32Array(IN_RMS_RING_SIZE).fill(-60);
let inRmsWrite = 0;
let inRmsRead = 0;

const retainedPool = [];
let pendingRecycledCount = 0;

let aaLz1 = 0,
  aaLz2 = 0,
  aaRz1 = 0,
  aaRz2 = 0;
let meterHpZ1 = 0,
  meterHpZ2 = 0,
  meterLpZ1 = 0,
  meterLpZ2 = 0;

const downsampler = new StreamingStereoResampler(48000 / 44100);
const upsampler = new StreamingStereoResampler(44100 / 48000);

let inferenceBusy = false;
let pendingDestroy = false;
let highRtfStrikes = 0;
let lastComputeMs = 0;
let lastSpleeterRtf = 0;
let lastTotalRtf = 0;

function currentIntrinsicDelayFrames() {
  return (
    LEAD_IN_FRAMES_48K +
    STFT_RESAMP_DELAY_48K +
    (dfPolishAvailable ? DF3_LOOKAHEAD_FRAMES_48K : 0)
  );
}

function allocateDspBuffers(tFrames, strideFrames, lookaheadFrames) {
  T_FRAMES = tFrames;
  STRIDE_FRAMES = strideFrames;
  LOOKAHEAD_FRAMES = lookaheadFrames;

  const tensorFloats = 2 * T_FRAMES * UNET_BINS;
  inputMagTensor = new Float32Array(tensorFloats);
  pingMagBuffer = new ArrayBuffer(tensorFloats * 4);
  pingOutBuffer = new ArrayBuffer(tensorFloats * 4);

  histFramesCapacity = Math.max(64, T_FRAMES + 16);
  histReL = new Float32Array(histFramesCapacity * FULL_BINS);
  histImL = new Float32Array(histFramesCapacity * FULL_BINS);
  histReR = new Float32Array(histFramesCapacity * FULL_BINS);
  histImR = new Float32Array(histFramesCapacity * FULL_BINS);
  resetDspState();
}

function resetDspState() {
  if (inputMagTensor) inputMagTensor.fill(0);
  if (histReL) {
    histReL.fill(0);
    histImL.fill(0);
    histReR.fill(0);
    histImR.fill(0);
  }
  histWriteFrame = 0;
  totalHopsCollected = 0;
  hopsSinceInference = 0;
  prevBoundaryMaskL.fill(0);
  prevBoundaryMaskR.fill(0);
  hasPrevBoundaryMask = false;

  stftWinL.fill(0);
  stftWinR.fill(0);
  stftFill = 0;
  olaL.fill(0);
  olaR.fill(0);

  // Pre-seed 1440 silent lead-in frames so Stride 1 primes df3-worklet immediately without a 2nd stride wait
  out48L.fill(0, 0, LEAD_IN_FRAMES_48K);
  out48R.fill(0, 0, LEAD_IN_FRAMES_48K);
  out48Read = 0;
  out48Write = LEAD_IN_FRAMES_48K;

  // Delay input RMS metering by the exact intrinsic pipeline chunk latency (~13 chunks = 6228 frames)
  const delayChunks = Math.min(
    IN_RMS_RING_SIZE - 16,
    Math.max(1, Math.round(currentIntrinsicDelayFrames() / OUT_CHUNK_FRAMES_48K))
  );
  inRmsRing.fill(-60);
  inRmsRead = 0;
  inRmsWrite = delayChunks;

  rawDelayL.fill(0);
  rawDelayR.fill(0);
  rawDelayPos = 0;
  dfPolishEnabled = dfPolishAvailable;
  dfPolishWarmupChunks = 0;
  dfPolishFadeDir = 0;
  dfPolishFadeIdx = CROSSFADE_SAMPLES_48K;
  lowRtfStridesForPolish = 0;
  lastDf3ChunkMs = 0;

  aaLz1 = aaLz2 = aaRz1 = aaRz2 = 0;
  meterHpZ1 = meterHpZ2 = meterLpZ1 = meterLpZ2 = 0;
  downsampler.reset();
  upsampler.reset();
  highRtfStrikes = 0;
}

function out48Available() {
  return (out48Write - out48Read + OUT48_RING_SIZE) % OUT48_RING_SIZE;
}

function pushSample44k(sL, sR) {
  const idx = N_FFT - HOP + stftFill;
  stftWinL[idx] = sL;
  stftWinR[idx] = sR;
  stftFill++;
  if (stftFill >= HOP) {
    processNewStftHop();
    stftWinL.copyWithin(0, HOP);
    stftWinR.copyWithin(0, HOP);
    stftFill = 0;
  }
}

function pushSample48kOut(yL, yR) {
  out48L[out48Write] = yL;
  out48R[out48Write] = yR;
  out48Write = (out48Write + 1) % OUT48_RING_SIZE;
}

function processNewStftHop() {
  const planeSize = T_FRAMES * UNET_BINS;
  inputMagTensor.copyWithin(0, UNET_BINS, planeSize);
  inputMagTensor.copyWithin(planeSize, planeSize + UNET_BINS, planeSize * 2);

  const lMagOffset = (T_FRAMES - 1) * UNET_BINS;
  const rMagOffset = planeSize + (T_FRAMES - 1) * UNET_BINS;
  const histOffset = histWriteFrame * FULL_BINS;

  for (let i = 0; i < N_FFT; i++) {
    fftRe[i] = stftWinL[i] * HANN_4096[i];
    fftIm[i] = 0;
  }
  fft4096(fftRe, fftIm, false);
  for (let f = 0; f < FULL_BINS; f++) {
    const r = fftRe[f];
    const m = fftIm[f];
    histReL[histOffset + f] = r;
    histImL[histOffset + f] = m;
    if (f < UNET_BINS) {
      inputMagTensor[lMagOffset + f] = Math.hypot(r, m);
    }
  }

  for (let i = 0; i < N_FFT; i++) {
    fftRe[i] = stftWinR[i] * HANN_4096[i];
    fftIm[i] = 0;
  }
  fft4096(fftRe, fftIm, false);
  for (let f = 0; f < FULL_BINS; f++) {
    const r = fftRe[f];
    const m = fftIm[f];
    histReR[histOffset + f] = r;
    histImR[histOffset + f] = m;
    if (f < UNET_BINS) {
      inputMagTensor[rMagOffset + f] = Math.hypot(r, m);
    }
  }

  histWriteFrame = (histWriteFrame + 1) % histFramesCapacity;
  totalHopsCollected++;
  hopsSinceInference++;
}

function computeChunkMetering(interleaved) {
  const frames = interleaved.length >> 1;
  let fullSq = 0;
  let bandSq = 0;
  for (let i = 0; i < frames; i++) {
    const x = 0.5 * (interleaved[i * 2] + interleaved[i * 2 + 1]);
    fullSq += x * x;

    const hpOut = METER_HP_300.b0 * x + meterHpZ1;
    meterHpZ1 = METER_HP_300.b1 * x - METER_HP_300.a1 * hpOut + meterHpZ2;
    meterHpZ2 = METER_HP_300.b2 * x - METER_HP_300.a2 * hpOut;

    const bpOut = METER_LP_3400.b0 * hpOut + meterLpZ1;
    meterLpZ1 = METER_LP_3400.b1 * hpOut - METER_LP_3400.a1 * bpOut + meterLpZ2;
    meterLpZ2 = METER_LP_3400.b2 * hpOut - METER_LP_3400.a2 * bpOut;

    bandSq += bpOut * bpOut;
  }
  const outRmsDb = 10 * Math.log10(fullSq / Math.max(1, frames) + 1e-12);
  const speechBandRatio = fullSq > 1e-10 ? Math.min(1, bandSq / (fullSq + 1e-12)) : 0;
  return { outRmsDb, speechBandRatio };
}

function polishStereoChunk480(outInterleaved) {
  if (!dfPolishAvailable || !dfHandleL || !dfHandleR) {
    for (let f = 0; f < OUT_CHUNK_FRAMES_48K; f++) {
      outInterleaved[f * 2] = rawChunkL[f];
      outInterleaved[f * 2 + 1] = rawChunkR[f];
    }
    return;
  }

  // Advance parallel 1440-sample raw stereo delay line so raw & DF3 paths stay 0-sample phase-aligned
  for (let f = 0; f < OUT_CHUNK_FRAMES_48K; f++) {
    delayedChunkL[f] = rawDelayL[rawDelayPos];
    delayedChunkR[f] = rawDelayR[rawDelayPos];
    rawDelayL[rawDelayPos] = rawChunkL[f];
    rawDelayR[rawDelayPos] = rawChunkR[f];
    rawDelayPos = (rawDelayPos + 1) % DF3_LOOKAHEAD_FRAMES_48K;
  }

  const needDfRun =
    dfPolishEnabled || dfPolishFadeDir !== 0 || dfPolishWarmupChunks > 0;

  if (!needDfRun) {
    // Auto-bypassed under CPU load: zero DF3 CPU cost and zero latency/phase shift
    for (let f = 0; f < OUT_CHUNK_FRAMES_48K; f++) {
      outInterleaved[f * 2] = delayedChunkL[f];
      outInterleaved[f * 2 + 1] = delayedChunkR[f];
    }
    lastDf3ChunkMs = 0;
    return;
  }

  const tDf0 = performance.now();
  runDf3MonoFrameInPlace(dfHandleL, rawChunkL);
  runDf3MonoFrameInPlace(dfHandleR, rawChunkR);
  lastDf3ChunkMs = performance.now() - tDf0;

  if (dfPolishWarmupChunks > 0) {
    dfPolishWarmupChunks--;
    for (let f = 0; f < OUT_CHUNK_FRAMES_48K; f++) {
      outInterleaved[f * 2] = delayedChunkL[f];
      outInterleaved[f * 2 + 1] = delayedChunkR[f];
    }
    if (dfPolishWarmupChunks === 0) {
      dfPolishEnabled = true;
      dfPolishFadeDir = 1;
      dfPolishFadeIdx = 0;
    }
    return;
  }

  for (let f = 0; f < OUT_CHUNK_FRAMES_48K; f++) {
    let yL = dfPolishEnabled ? rawChunkL[f] : delayedChunkL[f];
    let yR = dfPolishEnabled ? rawChunkR[f] : delayedChunkR[f];

    if (dfPolishFadeDir !== 0 && dfPolishFadeIdx < CROSSFADE_SAMPLES_48K) {
      const w = COS_RAMP_192[dfPolishFadeIdx];
      if (dfPolishFadeDir === 1) {
        // Crossfade from phase-aligned delayed raw Spleeter -> stereo 11 dB DF3 polish
        yL = delayedChunkL[f] * (1.0 - w) + rawChunkL[f] * w;
        yR = delayedChunkR[f] * (1.0 - w) + rawChunkR[f] * w;
      } else {
        // Crossfade from stereo 11 dB DF3 polish -> phase-aligned delayed raw Spleeter
        yL = rawChunkL[f] * (1.0 - w) + delayedChunkL[f] * w;
        yR = rawChunkR[f] * (1.0 - w) + delayedChunkR[f] * w;
      }
      dfPolishFadeIdx++;
      if (dfPolishFadeIdx >= CROSSFADE_SAMPLES_48K) {
        dfPolishFadeDir = 0;
      }
    }

    outInterleaved[f * 2] = yL;
    outInterleaved[f * 2 + 1] = yR;
  }
}

function drainOutputToWorklet() {
  if (!workletPort) return;
  while (out48Available() >= OUT_CHUNK_FRAMES_48K && retainedPool.length > 0) {
    const buf = retainedPool.pop();
    const outView = new Float32Array(buf);
    for (let f = 0; f < OUT_CHUNK_FRAMES_48K; f++) {
      rawChunkL[f] = out48L[out48Read];
      rawChunkR[f] = out48R[out48Read];
      out48Read = (out48Read + 1) % OUT48_RING_SIZE;
    }

    polishStereoChunk480(outView);

    let inRmsDb = -45;
    if (inRmsRead !== inRmsWrite) {
      inRmsDb = inRmsRing[inRmsRead];
      inRmsRead = (inRmsRead + 1) % IN_RMS_RING_SIZE;
    }
    const { outRmsDb, speechBandRatio } = computeChunkMetering(outView);
    const released = 1 + pendingRecycledCount;
    pendingRecycledCount = 0;

    workletPort.postMessage(
      {
        type: "spleeter-out",
        ok: true,
        buffer: buf,
        releasedChunks: released,
        inRmsDb,
        outRmsDb,
        speechBandRatio,
        computeMs: lastComputeMs,
        rtf: lastTotalRtf,
        spleeterRtf: lastSpleeterRtf,
        df3PolishActive: dfPolishAvailable && dfPolishEnabled,
        backend: activeBackendLabel,
      },
      [buf]
    );
  }
}

function handleAccompPortMessage(event) {
  const data = event.data || {};
  const entry = accompPending.get(data.id);
  if (!entry) return;
  accompPending.delete(data.id);
  if (data.magBuffer instanceof ArrayBuffer && data.magBuffer.byteLength > 0) {
    pingMagBuffer = data.magBuffer;
  }
  if (data.outBuffer instanceof ArrayBuffer && data.outBuffer.byteLength > 0) {
    pingOutBuffer = data.outBuffer;
  }
  if (data.ok) {
    entry.resolve(data);
  } else {
    entry.reject(new Error(data.error || "Accompaniment worker failed"));
  }
}

function callAccompPortProbe(timeFrames) {
  return new Promise((resolve, reject) => {
    if (!accompPort) {
      reject(new Error("Accompaniment worker port missing"));
      return;
    }
    const id = ++accompReqSeq;
    accompPending.set(id, { resolve, reject });
    accompPort.postMessage({ type: "probe", id, timeFrames });
  });
}

function callAccompPortRun(magSourceF32, timeFrames) {
  return new Promise((resolve, reject) => {
    if (!accompPort) {
      reject(new Error("Accompaniment worker port missing"));
      return;
    }
    const byteLen = magSourceF32.byteLength;
    if (!(pingMagBuffer instanceof ArrayBuffer) || pingMagBuffer.byteLength !== byteLen) {
      pingMagBuffer = new ArrayBuffer(byteLen);
    }
    if (!(pingOutBuffer instanceof ArrayBuffer) || pingOutBuffer.byteLength !== byteLen) {
      pingOutBuffer = new ArrayBuffer(byteLen);
    }
    new Float32Array(pingMagBuffer).set(magSourceF32);
    const sendMag = pingMagBuffer;
    const sendOut = pingOutBuffer;
    pingMagBuffer = null;
    pingOutBuffer = null;

    const id = ++accompReqSeq;
    accompPending.set(id, { resolve, reject });
    accompPort.postMessage(
      {
        type: "run",
        id,
        timeFrames,
        magBuffer: sendMag,
        outBuffer: sendOut,
      },
      [sendMag, sendOut]
    );
  });
}

async function runDualStemPass(magSnapshot, tFrames) {
  const inTensorV = new ort.Tensor("float32", magSnapshot, [2, 1, tFrames, UNET_BINS]);
  if (accompPort) {
    const [resV, remoteA] = await Promise.all([
      vocalsSession.run({ [vocalsInName]: inTensorV }),
      callAccompPortRun(magSnapshot, tFrames),
    ]);
    return {
      yV: resV[vocalsOutName].data,
      yA: new Float32Array(pingOutBuffer || remoteA.outBuffer),
    };
  }
  const resV = await vocalsSession.run({ [vocalsInName]: inTensorV });
  const inTensorA =
    accompInName === vocalsInName
      ? inTensorV
      : new ort.Tensor("float32", magSnapshot, [2, 1, tFrames, UNET_BINS]);
  const resA = await accompanimentSession.run({ [accompInName]: inTensorA });
  return {
    yV: resV[vocalsOutName].data,
    yA: resA[accompOutName].data,
  };
}

async function maybeRunSlidingInference() {
  if (
    inferenceBusy ||
    !vocalsSession ||
    (!accompPort && !accompanimentSession) ||
    hopsSinceInference < STRIDE_FRAMES ||
    totalHopsCollected < STRIDE_FRAMES + LOOKAHEAD_FRAMES
  ) {
    return;
  }

  inferenceBusy = true;
  try {
    while (
      !pendingDestroy &&
      vocalsSession &&
      (accompPort || accompanimentSession) &&
      hopsSinceInference >= STRIDE_FRAMES
    ) {
      const magSnapshot = new Float32Array(inputMagTensor);
      const snapshotHistWrite = histWriteFrame;
      hopsSinceInference -= STRIDE_FRAMES;

      const t0 = performance.now();
      const { yV, yA } = await runDualStemPass(magSnapshot, T_FRAMES);
      const spleeterElapsedMs = performance.now() - t0;

      const strideAudioMs = ((STRIDE_FRAMES * HOP) / 44100) * 1000;
      const spleeterRtf = spleeterElapsedMs / strideAudioMs;
      const estDf3StrideMs =
        dfPolishAvailable && dfPolishEnabled
          ? lastDf3ChunkMs * (strideAudioMs / 10.0)
          : 0;
      const totalRtf = (spleeterElapsedMs + estDf3StrideMs) / strideAudioMs;

      lastComputeMs = spleeterElapsedMs;
      lastSpleeterRtf = spleeterRtf;
      lastTotalRtf = totalRtf;

      // Adaptive DF3 post-polish auto-bypass before Spleeter ever approaches stutter
      if (dfPolishAvailable) {
        if (dfPolishEnabled && totalRtf > DF3_POLISH_BYPASS_RTF) {
          dfPolishEnabled = false;
          dfPolishWarmupChunks = 0;
          dfPolishFadeDir = -1;
          dfPolishFadeIdx = 0;
          lowRtfStridesForPolish = 0;
        } else if (!dfPolishEnabled && dfPolishWarmupChunks === 0) {
          if (spleeterRtf < DF3_POLISH_RESUME_RTF) {
            lowRtfStridesForPolish++;
            if (lowRtfStridesForPolish >= DF3_POLISH_RESUME_STRIDES) {
              lowRtfStridesForPolish = 0;
              dfPolishWarmupChunks = 3; // Prime 1440-sample DF3 state before crossfading back in
            }
          } else {
            lowRtfStridesForPolish = 0;
          }
        }
      }

      if (spleeterRtf > RTF_WATCHDOG_LIMIT) {
        highRtfStrikes++;
        if (highRtfStrikes >= RTF_STRIKE_LIMIT) {
          self.postMessage({
            type: "rtf-overload",
            rtf: spleeterRtf,
            computeMs: spleeterElapsedMs,
            strideAudioMs,
          });
          return;
        }
      } else {
        highRtfStrikes = 0;
      }

      // Extract valid interior frames [T - STRIDE - LOOKAHEAD .. T - LOOKAHEAD)
      const startFrameInWindow = T_FRAMES - STRIDE_FRAMES - LOOKAHEAD_FRAMES;
      const nextBoundaryFrame = T_FRAMES - LOOKAHEAD_FRAMES;
      const planeStride = T_FRAMES * UNET_BINS;

      for (let s = 0; s < STRIDE_FRAMES; s++) {
        const tIdx = startFrameInWindow + s;
        const ageFromNewest = T_FRAMES - 1 - tIdx;
        const histIdx =
          (snapshotHistWrite - 1 - ageFromNewest + histFramesCapacity * 4) % histFramesCapacity;
        const histBase = histIdx * FULL_BINS;
        const applyBoundaryCrossfade = s === 0 && hasPrevBoundaryMask;

        for (let c = 0; c < 2; c++) {
          const histRe = c === 0 ? histReL : histReR;
          const histIm = c === 0 ? histImL : histImR;
          const ola = c === 0 ? olaL : olaR;
          const hopOut = c === 0 ? hopOut44L : hopOut44R;
          const prevMask = c === 0 ? prevBoundaryMaskL : prevBoundaryMaskR;
          const maskBase = c * planeStride + tIdx * UNET_BINS;

          let upperVocalSum = 0;
          for (let f = 0; f < UNET_BINS; f++) {
            const mv = yV[maskBase + f];
            const ma = yA[maskBase + f];
            const mv2 = mv * mv;
            const ma2 = ma * ma;
            let wMask = (mv2 + 5e-11) / (mv2 + ma2 + 1e-10);
            if (applyBoundaryCrossfade) {
              wMask = 0.5 * prevMask[f] + 0.5 * wMask;
            }
            fftRe[f] = histRe[histBase + f] * wMask;
            fftIm[f] = histIm[histBase + f] * wMask;
            if (f >= 180 && f <= 750) {
              upperVocalSum += wMask;
            }
          }

          // Gated >11.025 kHz High-Frequency Vocal Air Restoration (bins 1024..2048)
          const meanUpper = Math.min(1.0, Math.max(0.0, upperVocalSum / (750 - 180 + 1)));
          const hfGain = meanUpper * meanUpper * 0.35;
          for (let f = UNET_BINS; f < FULL_BINS; f++) {
            fftRe[f] = histRe[histBase + f] * hfGain;
            fftIm[f] = histIm[histBase + f] * hfGain;
          }

          fftIm[0] = 0;
          fftIm[N_FFT / 2] = 0;
          for (let f = 1; f < N_FFT / 2; f++) {
            fftRe[N_FFT - f] = fftRe[f];
            fftIm[N_FFT - f] = -fftIm[f];
          }

          fft4096(fftRe, fftIm, true);

          for (let n = 0; n < N_FFT; n++) {
            ola[n] += fftRe[n] * SYNTH_HANN_4096[n];
          }
          for (let n = 0; n < HOP; n++) {
            hopOut[n] = ola[n];
          }
          ola.copyWithin(0, HOP);
          ola.fill(0, N_FFT - HOP);
        }

        upsampler.process(hopOut44L, hopOut44R, HOP, pushSample48kOut);
      }

      // Save frame `T - LOOKAHEAD` Wiener mask for 1-hop linear crossfade at `s = 0` of the next stride
      if (nextBoundaryFrame >= 0 && nextBoundaryFrame < T_FRAMES) {
        const bBaseL = nextBoundaryFrame * UNET_BINS;
        const bBaseR = planeStride + nextBoundaryFrame * UNET_BINS;
        for (let f = 0; f < UNET_BINS; f++) {
          const mvL = yV[bBaseL + f];
          const maL = yA[bBaseL + f];
          const mvL2 = mvL * mvL;
          prevBoundaryMaskL[f] = (mvL2 + 5e-11) / (mvL2 + maL * maL + 1e-10);

          const mvR = yV[bBaseR + f];
          const maR = yA[bBaseR + f];
          const mvR2 = mvR * mvR;
          prevBoundaryMaskR[f] = (mvR2 + 5e-11) / (mvR2 + maR * maR + 1e-10);
        }
        hasPrevBoundaryMask = true;
      }

      drainOutputToWorklet();
    }
  } catch (err) {
    self.postMessage({
      type: "worker-fatal",
      error: err instanceof Error ? err.message : "Spleeter ONNX inference failed",
    });
  } finally {
    inferenceBusy = false;
  }
}

function handleWorkletChunk(event) {
  const data = event.data;
  if (!data || data.type !== "spleeter-in" || !data.buffer) return;

  const interleaved = new Float32Array(data.buffer);
  const frames = interleaved.length >> 1;

  let sumSq = 0;
  for (let i = 0; i < frames; i++) {
    const l = interleaved[i * 2];
    const r = interleaved[i * 2 + 1];
    const m = 0.5 * (l + r);
    sumSq += m * m;

    const fL = AA_LP_20K.b0 * l + aaLz1;
    aaLz1 = AA_LP_20K.b1 * l - AA_LP_20K.a1 * fL + aaLz2;
    aaLz2 = AA_LP_20K.b2 * l - AA_LP_20K.a2 * fL;

    const fR = AA_LP_20K.b0 * r + aaRz1;
    aaRz1 = AA_LP_20K.b1 * r - AA_LP_20K.a1 * fR + aaRz2;
    aaRz2 = AA_LP_20K.b2 * r - AA_LP_20K.a2 * fR;

    downBlockL[i] = fL;
    downBlockR[i] = fR;
  }

  inRmsRing[inRmsWrite] = 10 * Math.log10(sumSq / Math.max(1, frames) + 1e-12);
  inRmsWrite = (inRmsWrite + 1) % IN_RMS_RING_SIZE;
  if (inRmsWrite === inRmsRead) {
    inRmsRead = (inRmsRead + 1) % IN_RMS_RING_SIZE;
  }

  if (retainedPool.length < MAX_RETAINED_POOL_BUFFERS) {
    retainedPool.push(data.buffer);
  } else if (workletPort) {
    workletPort.postMessage(
      {
        type: "spleeter-recycle",
        buffer: data.buffer,
        releasedChunks: 1,
      },
      [data.buffer]
    );
  }

  downsampler.process(downBlockL, downBlockR, frames, pushSample44k);
  drainOutputToWorklet();
  void maybeRunSlidingInference();
}

async function probeBenchmarkAndSelectTier(msg) {
  const requestedFrames = msg.timeFrames || 64;
  const candidateTs =
    requestedFrames === 64
      ? [64, 128, 512]
      : requestedFrames === 128
        ? [128, 512]
        : [requestedFrames];

  let matchedT = 0;
  let lastErr = null;
  for (const candT of candidateTs) {
    try {
      const dummy = new Float32Array(2 * candT * UNET_BINS);
      const tns = new ort.Tensor("float32", dummy, [2, 1, candT, UNET_BINS]);
      if (accompPort) {
        const [, probeRes] = await Promise.all([
          vocalsSession.run({ [vocalsInName]: tns }),
          callAccompPortProbe(candT),
        ]);
        if (!probeRes.ok) throw new Error(probeRes.error || "Accompaniment probe failed");
      } else {
        await vocalsSession.run({ [vocalsInName]: tns });
        await accompanimentSession.run({ [accompInName]: tns });
      }
      matchedT = candT;
      break;
    } catch (err) {
      lastErr = err;
    }
  }

  if (!matchedT) {
    throw lastErr || new Error("Spleeter ONNX tensor warmup failed");
  }

  // Allocate ping-pong buffers at matchedT before running 5-pass startup micro-benchmark
  const benchFloats = 2 * matchedT * UNET_BINS;
  pingMagBuffer = new ArrayBuffer(benchFloats * 4);
  pingOutBuffer = new ArrayBuffer(benchFloats * 4);
  const benchInput = new Float32Array(benchFloats);
  for (let i = 0; i < benchFloats; i += 31) {
    benchInput[i] = 0.015;
  }

  if (matchedT === 64) {
    // Pass 1 already warmed above during shape probe; run 1 more warmup + 3 timed passes (5 passes total)
    await runDualStemPass(benchInput, 64);

    const timings = [];
    for (let p = 0; p < 3; p++) {
      const t0 = performance.now();
      await runDualStemPass(benchInput, 64);
      timings.push(performance.now() - t0);
    }
    timings.sort((a, b) => a - b);
    const p95Ms = 0.2 * timings[1] + 0.8 * timings[2];

    if (p95Ms > TIER_B_MAX_P95_MS && !msg.disableStartupOverloadFallback) {
      return {
        overloaded: true,
        p95Ms,
        timeFrames: 64,
      };
    }

    const isTierA = p95Ms <= TIER_A_MAX_P95_MS;
    const stride = isTierA ? msg.tierAStrideFrames || 3 : msg.tierBStrideFrames || 6;
    const lookahead = isTierA ? msg.tierALookaheadFrames || 3 : msg.tierBLookaheadFrames || 4;
    const targetPrebuffer48k = isTierA ? 4320 : 7680;
    const maxQueue48k = isTierA ? 6720 : 10560;
    const prefix = accompPort ? "simd2w" : "simd1w";
    activeBackendLabel = `${prefix}-${isTierA ? "tierA" : "tierB"}`;

    allocateDspBuffers(64, stride, lookahead);
    return {
      overloaded: false,
      p95Ms,
      timeFrames: 64,
      strideFrames: stride,
      lookaheadFrames: lookahead,
      targetPrebuffer48k,
      maxQueue48k,
      backend: activeBackendLabel,
    };
  }

  // Fallback legacy T=128 or T=512 model support
  const fallbackStride = matchedT === 128 ? msg.strideFrames || 24 : 64;
  const fallbackLookahead = msg.lookaheadFrames || 8;
  activeBackendLabel = `${accompPort ? "simd2w" : "simd1w"}-t${matchedT}`;
  allocateDspBuffers(matchedT, fallbackStride, fallbackLookahead);
  return {
    overloaded: false,
    p95Ms: 0,
    timeFrames: matchedT,
    strideFrames: fallbackStride,
    lookaheadFrames: fallbackLookahead,
    targetPrebuffer48k: 7680,
    maxQueue48k: 48000,
    backend: activeBackendLabel,
  };
}

async function cleanupSessions() {
  pendingDestroy = true;
  if (workletPort) {
    workletPort.onmessage = null;
    try {
      workletPort.close();
    } catch {
      // ignore
    }
    workletPort = null;
  }
  if (accompPort) {
    accompPort.onmessage = null;
    try {
      accompPort.close();
    } catch {
      // ignore
    }
    accompPort = null;
  }
  for (const [, pending] of accompPending) {
    pending.reject(new Error("Spleeter coordinator destroyed"));
  }
  accompPending.clear();
  retainedPool.length = 0;
  cleanupStereoDf3Polish();

  if (vocalsSession) {
    try {
      await vocalsSession.release();
    } catch {
      // ignore
    }
    vocalsSession = null;
  }
  if (accompanimentSession) {
    try {
      await accompanimentSession.release();
    } catch {
      // ignore
    }
    accompanimentSession = null;
  }
}

self.onmessage = (event) => {
  const msg = event.data || {};
  if (msg.type === "init") {
    void (async () => {
      try {
        await cleanupSessions();
        pendingDestroy = false;

        ort.env.wasm.numThreads = 1;
        ort.env.wasm.proxy = false;
        ort.env.wasm.simd = true;
        if (msg.wasmBinary instanceof ArrayBuffer) {
          ort.env.wasm.wasmBinary = msg.wasmBinary;
        }

        const sessOpts = {
          executionProviders: ["wasm"],
          graphOptimizationLevel: "all",
        };

        vocalsSession = await ort.InferenceSession.create(
          new Uint8Array(msg.vocalsBytes),
          sessOpts
        );
        vocalsInName = vocalsSession.inputNames[0] || "x";
        vocalsOutName = vocalsSession.outputNames[0] || "y";

        if (msg.accompPort) {
          accompPort = msg.accompPort;
          accompPort.onmessage = handleAccompPortMessage;
        } else if (msg.accompanimentBytes) {
          accompanimentSession = await ort.InferenceSession.create(
            new Uint8Array(msg.accompanimentBytes),
            sessOpts
          );
          accompInName = accompanimentSession.inputNames[0] || "x";
          accompOutName = accompanimentSession.outputNames[0] || "y";
        } else {
          throw new Error("Missing accompaniment worker port or accompaniment ONNX bytes");
        }

        if (msg.df3WasmModule) {
          initStereoDf3Polish(
            msg.df3WasmModule,
            typeof msg.df3PolishAttenDb === "number" ? msg.df3PolishAttenDb : 11.0
          );
        }

        const tierConfig = await probeBenchmarkAndSelectTier(msg);
        if (tierConfig.overloaded) {
          await cleanupSessions();
          self.postMessage({
            type: "init-overload",
            p95Ms: tierConfig.p95Ms,
            error: `Heavy Music benchmark (${Math.round(tierConfig.p95Ms)} ms) exceeded real-time CPU budget — keeping Zero-Lag Voice active`,
          });
          return;
        }

        workletPort = msg.port;
        workletPort.onmessage = handleWorkletChunk;

        self.postMessage({
          type: "ready",
          timeFrames: tierConfig.timeFrames,
          strideFrames: tierConfig.strideFrames,
          lookaheadFrames: tierConfig.lookaheadFrames,
          targetPrebuffer48k: tierConfig.targetPrebuffer48k,
          maxQueue48k: tierConfig.maxQueue48k,
          intrinsicDelayFrames: currentIntrinsicDelayFrames(),
          backend: tierConfig.backend,
          benchP95Ms: tierConfig.p95Ms,
          df3PolishActive: dfPolishAvailable && dfPolishEnabled,
        });
      } catch (err) {
        await cleanupSessions();
        self.postMessage({
          type: "init-error",
          error: err instanceof Error ? err.message : "Failed to initialize Spleeter ONNX Worker",
        });
      }
    })();
  } else if (msg.type === "destroy") {
    void cleanupSessions();
  }
};
