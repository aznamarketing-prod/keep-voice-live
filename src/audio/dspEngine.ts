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
  /** Default false in offline Gate 1 harness so baseline model scores are not confounded by gain */
  levelerEnabled?: boolean;
  /** Optional 0-25% dry Mid blend for fast per-beat ducking smoothing (default 0) */
  dryBlendPct?: number;
}

function softLimit(x: number): number {
  const ax = Math.abs(x);
  if (ax <= 0.84) return x;
  return (x < 0 ? -1 : 1) * (0.84 + 0.14 * Math.tanh((ax - 0.84) / 0.14));
}

function designBiquad(type: 'hp' | 'lp', fc: number, fs: number) {
  const w0 = (2 * Math.PI * fc) / fs;
  const cosW0 = Math.cos(w0);
  const alpha = Math.sin(w0) / Math.SQRT2;
  const a0 = 1 + alpha;
  if (type === 'hp') {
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

function percentileSorted(vals: number[], pct: number): number {
  if (vals.length === 0) return -24;
  const sorted = [...vals].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor((sorted.length - 1) * pct)));
  return sorted[idx];
}

/**
 * Mirrors extension/df3-worklet.js Speech-Gated Adaptive Volume Leveler:
 * - DF3 preservation-ratio (outRmsDb - inRmsDb > -8.5 dB) + 300-3400 Hz speech-band gate
 * - 2.5s natural-voice 75th-percentile reference learner + >4.5 dB / 3s shift re-learner
 * - ±1.5 dB deadband, [-9, +6 dB] conservative cap, 200 ms down / 750 ms up glide
 * - Frozen during non-speech pauses (gently relaxes after > 4 s), followed by soft-knee limiter.
 */
function applySpeechGatedLeveler(
  preMono: Float32Array,
  postMono: Float32Array,
  sampleRate: number
): Float32Array {
  const n = postMono.length;
  const out = new Float32Array(n);
  const blockLen = 128;
  const dt = blockLen / sampleRate;

  const hp = designBiquad('hp', 300, sampleRate);
  const lp = designBiquad('lp', 3400, sampleRate);
  let hpZ1 = 0;
  let hpZ2 = 0;
  let lpZ1 = 0;
  let lpZ2 = 0;

  const refWindow: number[] = [];
  const recentWindow: number[] = [];
  let speechTick = 0;
  let hangover = 0;
  let nonSpeech = 0;
  let shiftQuanta = 0;
  let relearning = false;
  let targetSpeechDb: number | null = null;
  let speechEnvDb = -24;
  let currentGainDb = 0;
  let currentLinGain = 1.0;

  for (let pos = 0; pos < n; pos += blockLen) {
    const end = Math.min(n, pos + blockLen);
    const len = end - pos;

    let inSq = 0;
    let outSq = 0;
    let bandSq = 0;
    for (let i = pos; i < end; i++) {
      const xi = preMono[i];
      const xo = postMono[i];
      inSq += xi * xi;
      outSq += xo * xo;

      const hpOut = hp.b0 * xo + hpZ1;
      hpZ1 = hp.b1 * xo - hp.a1 * hpOut + hpZ2;
      hpZ2 = hp.b2 * xo - hp.a2 * hpOut;

      const bpOut = lp.b0 * hpOut + lpZ1;
      lpZ1 = lp.b1 * hpOut - lp.a1 * bpOut + lpZ2;
      lpZ2 = lp.b2 * hpOut - lp.a2 * bpOut;
      bandSq += bpOut * bpOut;
    }

    const inRmsDb = 10 * Math.log10(inSq / len + 1e-12);
    const outRmsDb = 10 * Math.log10(outSq / len + 1e-12);
    const bandRatio = outSq > 1e-10 ? Math.min(1, bandSq / (outSq + 1e-12)) : 0;
    const preservationDb = outRmsDb - inRmsDb;

    const isDirectSpeech = outRmsDb > -44.0 && preservationDb > -8.5 && bandRatio > 0.42;

    if (isDirectSpeech) {
      hangover = 94;
      nonSpeech = 0;
      const envAlpha = 1.0 - Math.exp(-dt / 0.06);
      speechEnvDb += envAlpha * (Math.max(-44, Math.min(-6, outRmsDb)) - speechEnvDb);

      speechTick++;
      if (speechTick >= 15) {
        speechTick = 0;
        const clamped = Math.max(-36, Math.min(-8, outRmsDb));
        refWindow.push(clamped);
        if (refWindow.length > 64) refWindow.shift();
        recentWindow.push(clamped);
        if (recentWindow.length > 75) recentWindow.shift();

        const ref75 = Math.max(-32, Math.min(-12, percentileSorted(refWindow, 0.75)));
        const recent75 = Math.max(-32, Math.min(-12, percentileSorted(recentWindow, 0.75)));

        if (refWindow.length < 55) {
          if (refWindow.length >= 15) {
            targetSpeechDb =
              targetSpeechDb === null ? ref75 : targetSpeechDb + 0.12 * (ref75 - targetSpeechDb);
          }
        } else {
          if (targetSpeechDb === null) targetSpeechDb = ref75;
          if (recentWindow.length >= 50 && Math.abs(recent75 - targetSpeechDb) > 4.5) {
            shiftQuanta += 15;
            if (shiftQuanta >= 1125) relearning = true;
          } else {
            shiftQuanta = Math.max(0, shiftQuanta - 30);
          }

          if (relearning) {
            const alpha = 1.0 - Math.exp(-0.04 / 1.5);
            targetSpeechDb += alpha * (recent75 - targetSpeechDb);
            if (Math.abs(recent75 - targetSpeechDb) < 1.0) {
              relearning = false;
              shiftQuanta = 0;
            }
          } else {
            const driftAlpha = 1.0 - Math.exp(-0.04 / 20.0);
            targetSpeechDb += driftAlpha * (ref75 - targetSpeechDb);
          }
        }
      }
    } else {
      if (hangover > 0) hangover--;
      nonSpeech++;
    }

    if (targetSpeechDb !== null) {
      const activeSpeech = isDirectSpeech || hangover > 0;
      if (activeSpeech) {
        const errDb = targetSpeechDb - speechEnvDb;
        let desiredDb = 0;
        if (errDb > 1.5) desiredDb = errDb - 1.5;
        else if (errDb < -1.5) desiredDb = errDb + 1.5;
        desiredDb = Math.max(-9.0, Math.min(6.0, desiredDb));
        const tau = desiredDb < currentGainDb ? 0.2 : 0.75;
        const alpha = 1.0 - Math.exp(-dt / tau);
        currentGainDb += alpha * (desiredDb - currentGainDb);
      } else if (nonSpeech > 1500) {
        const relaxAlpha = 1.0 - Math.exp(-dt / 3.0);
        currentGainDb += relaxAlpha * (0 - currentGainDb);
      }
    }

    const targetLin = Math.pow(10, currentGainDb / 20);
    const step = (targetLin - currentLinGain) / len;
    for (let i = pos; i < end; i++) {
      currentLinGain += step;
      out[i] = softLimit(postMono[i] * currentLinGain);
    }
  }

  return out;
}

/**
 * Causal 256-pt STFT (128-hop, periodic sine window) Stereo Side-Cut pre-stage.
 * Matches extension/df3-worklet.js gentler floor (0.22), slope (1.6), and 250-3400 Hz speech-core bias.
 */
function applyCausalStereoSideCut(
  leftIn: Float32Array,
  rightIn: Float32Array,
  sampleRate = 48000
): Float32Array {
  const nSamples = leftIn.length;
  const N = 256;
  const hop = 128;
  const halfBins = N / 2 + 1;

  const win = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    win[i] = Math.sin((Math.PI * (i + 0.5)) / N);
  }
  const binPenalty = new Float64Array(halfBins);
  for (let k = 0; k < halfBins; k++) {
    const freq = (k * sampleRate) / N;
    binPenalty[k] = freq >= 250 && freq <= 3400 ? 0.85 : 1.15;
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
      const targetGain = Math.max(0.22, 1.0 / (1.0 + 1.6 * sideRatio * binPenalty[k]));
      const alpha = targetGain > prevGain[k] ? 0.55 : 0.25;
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
    const useLeveler = options?.levelerEnabled === true;
    const dryMix = Math.max(0, Math.min(0.25, (options?.dryBlendPct ?? 0) / 100));
    const monoForNeural = useSideCut
      ? applyCausalStereoSideCut(leftIn, rightIn, sampleRate)
      : midRaw;
    const neuralOut = await runNeuralEnhancement(modelId, monoForNeural, sampleRate, options);
    if (neuralOut) {
      let finalMono = neuralOut.mono;
      if (dryMix > 0) {
        const blended = new Float32Array(nSamples);
        const wetMix = 1.0 - dryMix;
        for (let i = 0; i < nSamples; i++) {
          blended[i] = wetMix * finalMono[i] + dryMix * midRaw[i];
        }
        finalMono = blended;
      }
      if (useLeveler) {
        finalMono = applySpeechGatedLeveler(monoForNeural, finalMono, sampleRate);
      }

      // Output clean dual-mono enhanced voice with transparent soft-knee peak limiting
      const outL = new Float32Array(nSamples);
      const outR = new Float32Array(nSamples);
      for (let i = 0; i < nSamples; i++) {
        const v = softLimit(finalMono[i]);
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
        runtimeLabel: `${neuralOut.runtimeLabel} · ${useSideCut ? 'Side-Cut ON' : 'Plain Mid'}${useLeveler ? ' · Auto-Level' : ''}${dryMix > 0 ? ` · Dry ${Math.round(dryMix * 100)}%` : ''}`,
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
