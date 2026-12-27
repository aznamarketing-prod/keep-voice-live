// Keep Voice Live v1.1.0 — Tier 2 Dual-Stem INT8 Spleeter ONNX Music Separation Worker
// GPL-3.0-or-later · Single-Threaded WASM SIMD · Zero SharedArrayBuffer · Zero Dynamic .mjs Fetch
//
// DSP Specification:
// - Loads slim CPU-only `ort.wasm.bundle.min.mjs` statically as a module Worker with:
//     ort.env.wasm.numThreads = 1;
//     ort.env.wasm.proxy = false;
//     ort.env.wasm.wasmBinary = preloadedArrayBuffer;
// - Stateful anti-aliased 48,000 Hz <-> 44,100 Hz stereo resampler (20 kHz Butterworth LP + 4-pt Catmull-Rom)
// - Native Spleeter 44,100 Hz STFT: N_FFT = 4096, HOP = 1024 (75% overlap), unnormalized periodic Hann analysis
// - Sliding T = 128 frame U-Net spectrogram ring ([2, 1, 128, 1024], 4x faster than T = 512; auto-supports 512 fallback)
// - 24-hop stride (557.28 ms) + 8-hop future lookahead (185.76 ms) discarding U-Net right-edge padding artifacts
// - Dual-Stem Power-2 Soft Wiener Ratio Mask: W_v = (Y_v^2 + 5e-11) / (Y_v^2 + Y_a^2 + 1e-10)
// - Gated >11.025 kHz High-Frequency Vocal Air Restoration (bins 1024..2048 scaled by clamp(mean(W_v[180..750]),0,1)^2 * 0.35)
// - Matched Periodic Hann Synthesis Window with exact 2/3 COLA normalization (sum(hann^2) === 1.5 -> >130 dB ISTFT SNR)
// - 3-consecutive-stride Real-Time Factor watchdog (RTF > 0.80 x 3 -> signals graceful fallback to Tier 1)

import * as ort from "./ort/ort.wasm.bundle.min.mjs";

const N_FFT = 4096;
const HOP = 1024;
const FULL_BINS = N_FFT / 2 + 1; // 2049 bins (0..22,050 Hz @ 44.1 kHz)
const UNET_BINS = 1024; // First 1024 bins (0..11,025 Hz) consumed by Spleeter U-Net
const OUT_CHUNK_FRAMES_48K = 480; // 10 ms stereo frames @ 48 kHz = 960 interleaved floats
const MAX_RETAINED_POOL_BUFFERS = 64;
const RTF_WATCHDOG_LIMIT = 0.8;
const RTF_STRIKE_LIMIT = 3;

// Precomputed 4096-pt unnormalized periodic Hann analysis window & 2/3 COLA-normalized synthesis window
const HANN_4096 = new Float32Array(N_FFT);
const SYNTH_HANN_4096 = new Float32Array(N_FFT);
for (let i = 0; i < N_FFT; i++) {
  const w = 0.5 - 0.5 * Math.cos((2.0 * Math.PI * i) / N_FFT);
  HANN_4096[i] = w;
  SYNTH_HANN_4096[i] = (2.0 / 3.0) * w;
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
    this.step = stepRatio; // source samples advanced per 1 output sample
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

  // Feeds stereo samples (srcL[0..n-1], srcR[0..n-1]) and appends resampled output into dst ring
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

let vocalsSession = null;
let accompanimentSession = null;
let vocalsInName = "x";
let vocalsOutName = "y";
let accompInName = "x";
let accompOutName = "y";
let workletPort = null;

let T_FRAMES = 128;
let STRIDE_FRAMES = 24;
let LOOKAHEAD_FRAMES = 8;

// Pre-allocated DSP state (sized dynamically in allocateDspBuffers for T=128 or T=512)
let inputMagTensor = null; // Float32Array(2 * T_FRAMES * UNET_BINS)
let histReL = null; // Circular history of full 2049-bin complex spectra
let histImL = null;
let histReR = null;
let histImR = null;
let histFramesCapacity = 64;
let histWriteFrame = 0;
let totalHopsCollected = 0;
let hopsSinceInference = 0;

const stftWinL = new Float32Array(N_FFT);
const stftWinR = new Float32Array(N_FFT);
let stftFill = 0; // Counts new samples accumulated toward next 1024-sample hop

const fftRe = new Float32Array(N_FFT);
const fftIm = new Float32Array(N_FFT);

const olaL = new Float32Array(N_FFT);
const olaR = new Float32Array(N_FFT);

const downBlockL = new Float32Array(OUT_CHUNK_FRAMES_48K);
const downBlockR = new Float32Array(OUT_CHUNK_FRAMES_48K);
const hopOut44L = new Float32Array(HOP);
const hopOut44R = new Float32Array(HOP);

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

// Retained transferable ArrayBuffers from worklet so 24-hop burst drains with zero allocations
const retainedPool = [];
let pendingRecycledCount = 0;

// Filter & resampler state
let aaLz1 = 0,
  aaLz2 = 0,
  aaRz1 = 0,
  aaRz2 = 0;
let meterHpZ1 = 0,
  meterHpZ2 = 0,
  meterLpZ1 = 0,
  meterLpZ2 = 0;

const downsampler = new StreamingStereoResampler(48000 / 44100); // 160 / 147
const upsampler = new StreamingStereoResampler(44100 / 48000); // 147 / 160

let inferenceBusy = false;
let pendingDestroy = false;
let highRtfStrikes = 0;
let lastComputeMs = 0;
let lastRtf = 0;

function allocateDspBuffers(tFrames, strideFrames, lookaheadFrames) {
  T_FRAMES = tFrames;
  STRIDE_FRAMES = strideFrames;
  LOOKAHEAD_FRAMES = lookaheadFrames;

  inputMagTensor = new Float32Array(2 * T_FRAMES * UNET_BINS);
  // Keep enough complex history frames to cover STRIDE + LOOKAHEAD + safety margin
  histFramesCapacity = Math.max(64, STRIDE_FRAMES + LOOKAHEAD_FRAMES + 16);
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
  stftWinL.fill(0);
  stftWinR.fill(0);
  stftFill = 0;
  olaL.fill(0);
  olaR.fill(0);
  out48Write = 0;
  out48Read = 0;
  inRmsWrite = 0;
  inRmsRead = 0;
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
  // Shift Channel 0 (Left) and Channel 1 (Right) rolling T-frame spectrogram planes left by 1 frame
  inputMagTensor.copyWithin(0, UNET_BINS, planeSize);
  inputMagTensor.copyWithin(planeSize, planeSize + UNET_BINS, planeSize * 2);

  const lMagOffset = (T_FRAMES - 1) * UNET_BINS;
  const rMagOffset = planeSize + (T_FRAMES - 1) * UNET_BINS;
  const histOffset = histWriteFrame * FULL_BINS;

  // Left channel 4096-pt periodic-Hann STFT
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

  // Right channel 4096-pt periodic-Hann STFT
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

function drainOutputToWorklet() {
  if (!workletPort) return;
  while (
    out48Available() >= OUT_CHUNK_FRAMES_48K &&
    retainedPool.length > 0
  ) {
    const buf = retainedPool.pop();
    const outView = new Float32Array(buf);
    for (let f = 0; f < OUT_CHUNK_FRAMES_48K; f++) {
      outView[f * 2] = out48L[out48Read];
      outView[f * 2 + 1] = out48R[out48Read];
      out48Read = (out48Read + 1) % OUT48_RING_SIZE;
    }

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
        rtf: lastRtf,
      },
      [buf]
    );
  }
}

async function maybeRunSlidingInference() {
  if (
    inferenceBusy ||
    !vocalsSession ||
    !accompanimentSession ||
    hopsSinceInference < STRIDE_FRAMES ||
    totalHopsCollected < STRIDE_FRAMES + LOOKAHEAD_FRAMES
  ) {
    return;
  }

  inferenceBusy = true;
  try {
    // Process accumulated strides (normally 1 stride = 24 hops)
    while (
      !pendingDestroy &&
      vocalsSession &&
      accompanimentSession &&
      hopsSinceInference >= STRIDE_FRAMES
    ) {
      // Snapshot current tensor & complex pointer before async await
      const magSnapshot = new Float32Array(inputMagTensor);
      const snapshotHistWrite = histWriteFrame;
      hopsSinceInference -= STRIDE_FRAMES;

      const t0 = performance.now();
      const inTensorV = new ort.Tensor("float32", magSnapshot, [2, 1, T_FRAMES, UNET_BINS]);
      const resV = await vocalsSession.run({ [vocalsInName]: inTensorV });
      const yV = resV[vocalsOutName].data;

      const inTensorA =
        accompInName === vocalsInName
          ? inTensorV
          : new ort.Tensor("float32", magSnapshot, [2, 1, T_FRAMES, UNET_BINS]);
      const resA = await accompanimentSession.run({ [accompInName]: inTensorA });
      const yA = resA[accompOutName].data;

      const elapsedMs = performance.now() - t0;
      const strideAudioMs = ((STRIDE_FRAMES * HOP) / 44100) * 1000;
      const rtf = elapsedMs / strideAudioMs;
      lastComputeMs = elapsedMs;
      lastRtf = rtf;

      if (rtf > RTF_WATCHDOG_LIMIT) {
        highRtfStrikes++;
        if (highRtfStrikes >= RTF_STRIKE_LIMIT) {
          self.postMessage({
            type: "rtf-overload",
            rtf,
            computeMs: elapsedMs,
            strideAudioMs,
          });
          return;
        }
      } else {
        highRtfStrikes = 0;
      }

      // Extract valid interior frames [T - STRIDE - LOOKAHEAD .. T - LOOKAHEAD)
      const startFrameInWindow = T_FRAMES - STRIDE_FRAMES - LOOKAHEAD_FRAMES;
      const planeStride = T_FRAMES * UNET_BINS;

      for (let s = 0; s < STRIDE_FRAMES; s++) {
        const tIdx = startFrameInWindow + s;
        // Corresponding frame age relative to snapshotHistWrite:
        // tIdx === T_FRAMES - 1 corresponds to (snapshotHistWrite - 1)
        const ageFromNewest = T_FRAMES - 1 - tIdx;
        const histIdx =
          (snapshotHistWrite - 1 - ageFromNewest + histFramesCapacity * 4) % histFramesCapacity;
        const histBase = histIdx * FULL_BINS;

        // ---- Reconstruct Left (c=0) and Right (c=1) ----
        for (let c = 0; c < 2; c++) {
          const histRe = c === 0 ? histReL : histReR;
          const histIm = c === 0 ? histImL : histImR;
          const ola = c === 0 ? olaL : olaR;
          const hopOut = c === 0 ? hopOut44L : hopOut44R;
          const maskBase = c * planeStride + tIdx * UNET_BINS;

          let upperVocalSum = 0;
          for (let f = 0; f < UNET_BINS; f++) {
            const mv = yV[maskBase + f];
            const ma = yA[maskBase + f];
            const mv2 = mv * mv;
            const ma2 = ma * ma;
            // Power-2 soft Wiener ratio mask
            const wMask = (mv2 + 5e-11) / (mv2 + ma2 + 1e-10);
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

          // Enforce exact real DC & Nyquist bins + Hermitian conjugate symmetry
          fftIm[0] = 0;
          fftIm[N_FFT / 2] = 0;
          for (let f = 1; f < N_FFT / 2; f++) {
            fftRe[N_FFT - f] = fftRe[f];
            fftIm[N_FFT - f] = -fftIm[f];
          }

          fft4096(fftRe, fftIm, true);

          // Matched periodic-Hann synthesis window with 2/3 COLA normalization
          for (let n = 0; n < N_FFT; n++) {
            ola[n] += fftRe[n] * SYNTH_HANN_4096[n];
          }
          for (let n = 0; n < HOP; n++) {
            hopOut[n] = ola[n];
          }
          ola.copyWithin(0, HOP);
          ola.fill(0, N_FFT - HOP);
        }

        // Upsample reconstructed 1024-sample 44.1 kHz stereo hop back to continuous 48 kHz
        upsampler.process(hopOut44L, hopOut44R, HOP, pushSample48kOut);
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

  // Record input Mid RMS for Stage 4 speech-preservation gate
  let sumSq = 0;
  for (let i = 0; i < frames; i++) {
    const l = interleaved[i * 2];
    const r = interleaved[i * 2 + 1];
    const m = 0.5 * (l + r);
    sumSq += m * m;

    // 20 kHz Butterworth anti-aliasing filter prior to 48 kHz -> 44.1 kHz decimation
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

  // Retained pool management: hold up to 64 ArrayBuffers for 24-hop stride burst;
  // immediately recycle surplus buffers back to AudioWorklet so its free pool never starves.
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

async function probeAndWarmupModelShape(requestedFrames, reqStride, reqLookahead) {
  const candidates =
    requestedFrames === 128
      ? [
          { t: 128, s: reqStride || 24, l: reqLookahead || 8 },
          { t: 512, s: 64, l: 8 },
        ]
      : [{ t: requestedFrames || 512, s: reqStride || 64, l: reqLookahead || 8 }];

  let lastErr = null;
  for (const cand of candidates) {
    try {
      const dummy = new Float32Array(2 * cand.t * UNET_BINS);
      const tns = new ort.Tensor("float32", dummy, [2, 1, cand.t, UNET_BINS]);
      await vocalsSession.run({ [vocalsInName]: tns });
      await accompanimentSession.run({ [accompInName]: tns });
      allocateDspBuffers(cand.t, cand.s, cand.l);
      return cand;
    } catch (err) {
      lastErr = err;
    }
  }
  throw lastErr || new Error("Spleeter ONNX tensor warmup failed");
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
  retainedPool.length = 0;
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

        // MV3 CSP-safe single-thread CPU WASM configuration (zero sub-workers, zero dynamic .mjs fetch)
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
        accompanimentSession = await ort.InferenceSession.create(
          new Uint8Array(msg.accompanimentBytes),
          sessOpts
        );

        vocalsInName = vocalsSession.inputNames[0] || "x";
        vocalsOutName = vocalsSession.outputNames[0] || "y";
        accompInName = accompanimentSession.inputNames[0] || "x";
        accompOutName = accompanimentSession.outputNames[0] || "y";

        const activeShape = await probeAndWarmupModelShape(
          msg.timeFrames || 128,
          msg.strideFrames || 24,
          msg.lookaheadFrames || 8
        );

        workletPort = msg.port;
        workletPort.onmessage = handleWorkletChunk;

        self.postMessage({
          type: "ready",
          timeFrames: activeShape.t,
          strideFrames: activeShape.s,
          lookaheadFrames: activeShape.l,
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
