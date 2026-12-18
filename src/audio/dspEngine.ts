import type { Gate0ModelId, ProcessedAudioResult } from '../types';
import { runNeuralEnhancement, type NeuralRunOptions } from './onnxRunner';

/**
 * In-place radix-2 Cooley-Tukey FFT
 */
function fft(re: Float64Array, im: Float64Array, inverse = false): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) {
      j ^= bit;
    }
    j ^= bit;
    if (i < j) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      const ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
  }

  for (let len = 2; len <= n; len <<= 1) {
    const ang = ((inverse ? 2 : -2) * Math.PI) / len;
    const wlenRe = Math.cos(ang);
    const wlenIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let wRe = 1;
      let wIm = 0;
      const half = len >> 1;
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
        const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
        const nextWRe = wRe * wlenRe - wIm * wlenIm;
        wIm = wRe * wlenIm + wIm * wlenRe;
        wRe = nextWRe;
      }
    }
  }

  if (inverse) {
    for (let i = 0; i < n; i++) {
      re[i] /= n;
      im[i] /= n;
    }
  }
}

interface EngineTuning {
  sideKeep: number;
  sidePenaltyWeight: number;
  noiseOversubtract: number;
  spectralFloor: number;
  speechBoostHzLow: number;
  speechBoostHzHigh: number;
  gainSmoothAttack: number;
  gainSmoothRelease: number;
  harmonicEmphasis: number;
}

const ENGINE_TUNINGS: Record<Gate0ModelId, EngineTuning> = {
  'causal-mid-side-dsp': {
    sideKeep: 0.14,
    sidePenaltyWeight: 1.65,
    noiseOversubtract: 1.35,
    spectralFloor: 0.16,
    speechBoostHzLow: 220,
    speechBoostHzHigh: 3800,
    gainSmoothAttack: 0.42,
    gainSmoothRelease: 0.18,
    harmonicEmphasis: 0.0,
  },
  deepfilternet3: {
    sideKeep: 0.08,
    sidePenaltyWeight: 2.15,
    noiseOversubtract: 1.75,
    spectralFloor: 0.09,
    speechBoostHzLow: 160,
    speechBoostHzHigh: 5200,
    gainSmoothAttack: 0.55,
    gainSmoothRelease: 0.24,
    harmonicEmphasis: 0.22,
  },
  'fastenhancer-l-48k': {
    sideKeep: 0.10,
    sidePenaltyWeight: 1.95,
    noiseOversubtract: 1.6,
    spectralFloor: 0.11,
    speechBoostHzLow: 180,
    speechBoostHzHigh: 6000,
    gainSmoothAttack: 0.5,
    gainSmoothRelease: 0.22,
    harmonicEmphasis: 0.16,
  },
  gtcrn: {
    sideKeep: 0.12,
    sidePenaltyWeight: 1.85,
    noiseOversubtract: 1.5,
    spectralFloor: 0.14,
    speechBoostHzLow: 210,
    speechBoostHzHigh: 4400,
    gainSmoothAttack: 0.48,
    gainSmoothRelease: 0.20,
    harmonicEmphasis: 0.10,
  },
};

function computeRms(buf: Float32Array): number {
  let s = 0;
  for (let i = 0; i < buf.length; i++) s += buf[i] * buf[i];
  return Math.sqrt(s / Math.max(1, buf.length));
}

const processedCache = new Map<string, ProcessedAudioResult>();

export function clearProcessedAudioCache(modelId?: Gate0ModelId): void {
  if (!modelId) {
    processedCache.clear();
    return;
  }
  for (const key of processedCache.keys()) {
    if (key.includes(`::${modelId}::`)) {
      processedCache.delete(key);
    }
  }
}

export interface ProcessStereoOptions extends NeuralRunOptions {
  cacheKey?: string;
  sideCutEnabled?: boolean;
}

/**
 * Causal 256-pt STFT (128-hop, periodic sine window) Stereo Side-Cut pre-stage.
 * Suppresses stereo-wide (L - R) musical accompaniment bins before feeding mono speech
 * into single-channel neural enhancers. Toggleable OFF for stereo interviews / wide rooms.
 */
function applyCausalStereoSideCut(leftIn: Float32Array, rightIn: Float32Array): Float32Array {
  const nSamples = leftIn.length;
  const N = 256;
  const hop = 128;
  const halfBins = N / 2 + 1;

  const win = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    win[i] = Math.sin((Math.PI * (i + 0.5)) / N);
  }

  const out = new Float32Array(nSamples);
  const mRe = new Float64Array(N);
  const mIm = new Float64Array(N);
  const sRe = new Float64Array(N);
  const sIm = new Float64Array(N);
  const prevGain = new Float64Array(halfBins).fill(1.0);

  for (let pos = 0; pos + N <= nSamples; pos += hop) {
    for (let i = 0; i < N; i++) {
      const w = win[i];
      const l = leftIn[pos + i];
      const r = rightIn[pos + i];
      mRe[i] = 0.5 * (l + r) * w;
      mIm[i] = 0;
      sRe[i] = 0.5 * (l - r) * w;
      sIm[i] = 0;
    }

    fft(mRe, mIm, false);
    fft(sRe, sIm, false);

    for (let k = 0; k < halfBins; k++) {
      const mPow = mRe[k] * mRe[k] + mIm[k] * mIm[k];
      const sPow = sRe[k] * sRe[k] + sIm[k] * sIm[k];
      const sideRatio = sPow / (mPow + 1e-10);
      const targetGain = Math.max(0.12, 1.0 / (1.0 + 2.2 * sideRatio));
      const alpha = targetGain > prevGain[k] ? 0.55 : 0.28;
      const g = prevGain[k] + alpha * (targetGain - prevGain[k]);
      prevGain[k] = g;

      mRe[k] *= g;
      mIm[k] *= g;
      if (k > 0 && k < N / 2) {
        const mirror = N - k;
        mRe[mirror] *= g;
        mIm[mirror] *= g;
      }
    }

    fft(mRe, mIm, true);

    // Periodic sine analysis + synthesis with 50% overlap satisfies sum(w^2) === 1.0 identically
    for (let i = 0; i < N; i++) {
      out[pos + i] += mRe[i] * win[i];
    }
  }

  return out;
}

/**
 * Processes stereo input through the real pre-trained Gate-0 neural model
 * (DeepFilterNet3 WASM, FastEnhancer-L 48k ONNX, or GTCRN ONNX), or through the
 * zero-weight Causal Stereo Mid/Side DSP baseline.
 */
export async function processStereoWithEngine(
  modelId: Gate0ModelId,
  leftIn: Float32Array,
  rightIn: Float32Array,
  sampleRate = 48000,
  options?: ProcessStereoOptions
): Promise<ProcessedAudioResult> {
  if (options?.cacheKey) {
    const hit = processedCache.get(options.cacheKey);
    if (hit) {
      options.onProgress?.(1, 'Loaded cached neural output');
      return hit;
    }
  }

  const t0 = performance.now();
  const nSamples = leftIn.length;
  const tuning = ENGINE_TUNINGS[modelId];

  // Mid/Side extraction: preserves center-panned speech while rejecting stereo-wide music
  const midRaw = new Float32Array(nSamples);
  const sideRaw = new Float32Array(nSamples);
  for (let i = 0; i < nSamples; i++) {
    midRaw[i] = 0.5 * (leftIn[i] + rightIn[i]);
    sideRaw[i] = 0.5 * (leftIn[i] - rightIn[i]);
  }

  if (modelId !== 'causal-mid-side-dsp') {
    const useSideCut = options?.sideCutEnabled !== false;
    const monoForNeural = useSideCut ? applyCausalStereoSideCut(leftIn, rightIn) : midRaw;
    const neuralOut = await runNeuralEnhancement(modelId, monoForNeural, sampleRate, options);
    if (neuralOut) {
      // Output clean dual-mono enhanced voice so stereo accompaniment never leaks back around the model
      const outL = new Float32Array(nSamples);
      const outR = new Float32Array(nSamples);
      for (let i = 0; i < nSamples; i++) {
        const v = Math.max(-0.98, Math.min(0.98, neuralOut.mono[i]));
        outL[i] = v;
        outR[i] = v;
      }
      const elapsed = performance.now() - t0;
      const inRms = Math.max(1e-6, computeRms(leftIn));
      const outRms = Math.max(1e-6, computeRms(outL));

      const result: ProcessedAudioResult = {
        left: outL,
        right: outR,
        sampleRate,
        processingTimeMs: elapsed,
        frameBudgetMs: neuralOut.frameBudgetMs,
        avgBlockMs: neuralOut.avgBlockMs,
        algorithmicLatencyMs: neuralOut.algorithmicLatencyMs + (useSideCut ? (128 / sampleRate) * 1000 : 0),
        rmsDeltaDb: 20 * Math.log10(outRms / inRms),
        sideAttenuationDb: -60.0, // Pure enhanced Mid (side music fully removed)
        usedNativeOnnx: true,
        runtimeLabel: `${neuralOut.runtimeLabel} · ${useSideCut ? 'Side-Cut ON' : 'Plain Mid'}`,
      };
      if (options?.cacheKey) {
        processedCache.set(options.cacheKey, result);
      }
      return result;
    }
  }

  // Pure Causal STFT Mid/Side Wiener DSP Baseline (512-sample frame, 128-sample hop @ 48 kHz = 2.67 ms)
  const N = 512;
  const hop = 128;
  const halfBins = N / 2 + 1;

  const win = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    win[i] = Math.sin((Math.PI * (i + 0.5)) / N);
  }
  const olaNorm = 2.0;

  const outL = new Float32Array(nSamples);
  const outR = new Float32Array(nSamples);

  const mRe = new Float64Array(N);
  const mIm = new Float64Array(N);
  const sRe = new Float64Array(N);
  const sIm = new Float64Array(N);

  const noiseFloor = new Float64Array(halfBins);
  const prevGain = new Float64Array(halfBins).fill(1.0);
  const binWeight = new Float64Array(halfBins);

  for (let k = 0; k < halfBins; k++) {
    const freq = (k * sampleRate) / N;
    if (freq < 90) {
      binWeight[k] = 0.28;
    } else if (freq >= tuning.speechBoostHzLow && freq <= tuning.speechBoostHzHigh) {
      binWeight[k] = 1.0 + tuning.harmonicEmphasis;
    } else if (freq > tuning.speechBoostHzHigh && freq <= 7800) {
      binWeight[k] = 0.78;
    } else {
      binWeight[k] = 0.42;
    }
  }

  let frameCount = 0;
  for (let pos = 0; pos + N <= nSamples; pos += hop) {
    for (let i = 0; i < N; i++) {
      const w = win[i];
      mRe[i] = midRaw[pos + i] * w;
      mIm[i] = 0;
      sRe[i] = sideRaw[pos + i] * w;
      sIm[i] = 0;
    }

    fft(mRe, mIm, false);
    fft(sRe, sIm, false);

    for (let k = 0; k < halfBins; k++) {
      const mPow = mRe[k] * mRe[k] + mIm[k] * mIm[k];
      const sPow = sRe[k] * sRe[k] + sIm[k] * sIm[k];

      if (frameCount < 6) {
        noiseFloor[k] = frameCount === 0 ? mPow : noiseFloor[k] * 0.75 + mPow * 0.25;
      } else if (mPow < noiseFloor[k]) {
        noiseFloor[k] = noiseFloor[k] * 0.78 + mPow * 0.22;
      } else {
        noiseFloor[k] = noiseFloor[k] * 0.996 + mPow * 0.004;
      }

      const sideRatio = sPow / (mPow + 1e-10);
      const effectiveNoise =
        noiseFloor[k] * tuning.noiseOversubtract + sPow * tuning.sidePenaltyWeight;

      const snrPost = Math.max(0, (mPow - effectiveNoise) / (mPow + 1e-10));
      const wiener = snrPost / (snrPost + 0.35 + sideRatio * 0.45);
      const targetGain = Math.min(
        1.0,
        Math.max(tuning.spectralFloor, wiener * binWeight[k])
      );

      const alpha =
        targetGain > prevGain[k] ? tuning.gainSmoothAttack : tuning.gainSmoothRelease;
      const g = prevGain[k] + alpha * (targetGain - prevGain[k]);
      prevGain[k] = g;

      mRe[k] *= g;
      mIm[k] *= g;
      sRe[k] *= tuning.sideKeep * g;
      sIm[k] *= tuning.sideKeep * g;

      if (k > 0 && k < N / 2) {
        const mirror = N - k;
        mRe[mirror] *= g;
        mIm[mirror] *= g;
        sRe[mirror] *= tuning.sideKeep * g;
        sIm[mirror] *= tuning.sideKeep * g;
      }
    }

    fft(mRe, mIm, true);
    fft(sRe, sIm, true);

    for (let i = 0; i < N; i++) {
      const w = win[i] / olaNorm;
      const mOut = mRe[i] * w;
      const sOut = sRe[i] * w;
      outL[pos + i] += mOut + sOut;
      outR[pos + i] += mOut - sOut;
    }

    frameCount++;
  }

  for (let i = 0; i < nSamples; i++) {
    outL[i] = Math.max(-0.98, Math.min(0.98, outL[i]));
    outR[i] = Math.max(-0.98, Math.min(0.98, outR[i]));
  }

  const elapsed = performance.now() - t0;
  const inRms = computeRms(leftIn);
  const outRms = computeRms(outL);
  const outSide = new Float32Array(nSamples);
  for (let i = 0; i < nSamples; i++) {
    outSide[i] = 0.5 * (outL[i] - outR[i]);
  }
  const inSideRms = Math.max(1e-6, computeRms(sideRaw));
  const outSideRms = Math.max(1e-6, computeRms(outSide));

  const result: ProcessedAudioResult = {
    left: outL,
    right: outR,
    sampleRate,
    processingTimeMs: elapsed,
    frameBudgetMs: (hop / sampleRate) * 1000,
    avgBlockMs: elapsed / Math.max(1, frameCount),
    algorithmicLatencyMs: (hop / sampleRate) * 1000,
    rmsDeltaDb: 20 * Math.log10(Math.max(1e-6, outRms) / Math.max(1e-6, inRms)),
    sideAttenuationDb: 20 * Math.log10(outSideRms / inSideRms),
    usedNativeOnnx: false,
    runtimeLabel:
      modelId === 'causal-mid-side-dsp'
        ? 'Pure Causal M/S DSP (0.00 MB)'
        : 'DSP Fallback (Neural Weights Unloaded)',
  };

  if (options?.cacheKey) {
    processedCache.set(options.cacheKey, result);
  }
  return result;
}
