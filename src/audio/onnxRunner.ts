import * as ort from 'onnxruntime-web/wasm';
import { DeepFilter } from '@lofcz/deepfilternet-web';
import type { Gate0ModelId, OnnxWeightState } from '../types';
import { GATE0_MODELS } from './modelsCatalog';

// Strictly single-threaded WASM — zero COOP/COEP SharedArrayBuffer complexity, 100% local assets
ort.env.wasm.numThreads = 1;
ort.env.wasm.simd = true;
if (typeof window !== 'undefined') {
  ort.env.wasm.wasmPaths = {
    mjs: '/ort/ort-wasm-simd-threaded.mjs',
    wasm: '/ort/ort-wasm-simd-threaded.wasm',
  };
}

export interface NeuralRunOptions {
  onProgress?: (fraction: number, statusText: string) => void;
  signal?: AbortSignal;
  attenuationLimit?: number;
  postFilterBeta?: number;
}

export interface NeuralRunOutput {
  mono: Float32Array;
  avgBlockMs: number;
  frameBudgetMs: number;
  algorithmicLatencyMs: number;
  runtimeLabel: string;
}

interface LoadedOnnxEntry {
  session: ort.InferenceSession;
  meta: OnnxWeightState;
}

const onnxSessions = new Map<Gate0ModelId, LoadedOnnxEntry>();
const pendingLoads = new Map<Gate0ModelId, Promise<OnnxWeightState>>();
let df3Initialized = false;
let df3StateMeta: OnnxWeightState | null = null;
const unloadedByUser = new Set<Gate0ModelId>();

type StateListener = (modelId: Gate0ModelId, state: OnnxWeightState) => void;
const stateListeners = new Set<StateListener>();

export function subscribeWeightStates(listener: StateListener): () => void {
  stateListeners.add(listener);
  return () => {
    stateListeners.delete(listener);
  };
}

function emitWeightState(modelId: Gate0ModelId, state: OnnxWeightState): void {
  for (const fn of stateListeners) {
    fn(modelId, state);
  }
}

export function getInitialWeightStates(): Record<Gate0ModelId, OnnxWeightState> {
  return {
    deepfilternet3: {
      modelId: 'deepfilternet3',
      loaded: true,
      fileName: '/models/df_bg.wasm',
      byteSize: GATE0_MODELS.deepfilternet3.bundledByteSize ?? 34572144,
      inputNames: ['frame_48k_f32[480]'],
      outputNames: ['enhanced_48k_f32[480]'],
      runtimeMode: 'native-libdf-wasm',
      errorMessage: null,
    },
    'fastenhancer-l-48k': {
      modelId: 'fastenhancer-l-48k',
      loaded: true,
      fileName: '/models/fastenhancer_l_48k.onnx',
      byteSize: GATE0_MODELS['fastenhancer-l-48k'].bundledByteSize ?? 4593002,
      inputNames: ['wav_in[1,200]', 'cache_in_0..6'],
      outputNames: ['wav_out[1,200]', 'cache_out_0..6'],
      runtimeMode: 'native-onnx-wasm',
      errorMessage: null,
    },
    gtcrn: {
      modelId: 'gtcrn',
      loaded: true,
      fileName: '/models/gtcrn_simple.onnx',
      byteSize: GATE0_MODELS.gtcrn.bundledByteSize ?? 535638,
      inputNames: ['mix[1,257,1,2]', 'conv_cache', 'tra_cache', 'inter_cache'],
      outputNames: ['enh[1,257,1,2]', 'conv_cache_out', 'tra_cache_out', 'inter_cache_out'],
      runtimeMode: 'native-onnx-wasm',
      errorMessage: null,
    },
    'causal-mid-side-dsp': {
      modelId: 'causal-mid-side-dsp',
      loaded: true,
      fileName: 'Built-in Causal M/S DSP',
      byteSize: 0,
      inputNames: ['stereo_48k_pcm'],
      outputNames: ['enhanced_stereo_48k'],
      runtimeMode: 'pure-causal-dsp',
      errorMessage: null,
    },
  };
}

function getUnloadedFallbackState(modelId: Gate0ModelId): OnnxWeightState {
  return {
    modelId,
    loaded: false,
    fileName: null,
    byteSize: null,
    inputNames: [],
    outputNames: [],
    runtimeMode: 'calibrated-dsp-fallback',
    errorMessage: null,
  };
}

export async function ensureBundledModelLoaded(modelId: Gate0ModelId): Promise<OnnxWeightState> {
  if (modelId === 'causal-mid-side-dsp') {
    return getInitialWeightStates()['causal-mid-side-dsp'];
  }
  if (unloadedByUser.has(modelId)) {
    return getUnloadedFallbackState(modelId);
  }

  if (modelId === 'deepfilternet3') {
    if (df3Initialized && df3StateMeta) return df3StateMeta;
    const existing = pendingLoads.get(modelId);
    if (existing) return existing;

    const loadPromise = (async (): Promise<OnnxWeightState> => {
      try {
        const assetPath = GATE0_MODELS.deepfilternet3.bundledAssetPath || '/models/df_bg.wasm';
        // Verify initialization once; DeepFilter caches compiled wasm internally
        const probe = await DeepFilter.create({ wasmUrl: assetPath, attenuationLimit: 100 });
        const frameLen = probe.frameLength;
        probe.destroy();
        df3Initialized = true;
        const meta: OnnxWeightState = {
          modelId: 'deepfilternet3',
          loaded: true,
          fileName: assetPath,
          byteSize: GATE0_MODELS.deepfilternet3.bundledByteSize ?? 34572144,
          inputNames: [`frame_48k_f32[${frameLen}]`],
          outputNames: [`enhanced_48k_f32[${frameLen}]`],
          runtimeMode: 'native-libdf-wasm',
          errorMessage: null,
        };
        df3StateMeta = meta;
        emitWeightState(modelId, meta);
        return meta;
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Failed to initialize DeepFilterNet3 WASM';
        const failState: OnnxWeightState = {
          ...getUnloadedFallbackState(modelId),
          errorMessage: msg,
        };
        emitWeightState(modelId, failState);
        return failState;
      } finally {
        pendingLoads.delete(modelId);
      }
    })();

    pendingLoads.set(modelId, loadPromise);
    return loadPromise;
  }

  const cached = onnxSessions.get(modelId);
  if (cached) return cached.meta;

  const existing = pendingLoads.get(modelId);
  if (existing) return existing;

  const assetPath = GATE0_MODELS[modelId].bundledAssetPath;
  if (!assetPath) return getUnloadedFallbackState(modelId);

  const loadPromise = (async (): Promise<OnnxWeightState> => {
    try {
      const resp = await fetch(assetPath);
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status} loading ${assetPath}`);
      }
      const bytes = new Uint8Array(await resp.arrayBuffer());
      const session = await ort.InferenceSession.create(bytes, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
      const meta: OnnxWeightState = {
        modelId,
        loaded: true,
        fileName: assetPath,
        byteSize: bytes.byteLength,
        inputNames: [...session.inputNames],
        outputNames: [...session.outputNames],
        runtimeMode: 'native-onnx-wasm',
        errorMessage: null,
      };
      onnxSessions.set(modelId, { session, meta });
      emitWeightState(modelId, meta);
      return meta;
    } catch (err) {
      const msg = err instanceof Error ? err.message : `Failed to initialize ${assetPath}`;
      const failState: OnnxWeightState = {
        ...getUnloadedFallbackState(modelId),
        fileName: assetPath,
        errorMessage: msg,
      };
      emitWeightState(modelId, failState);
      return failState;
    } finally {
      pendingLoads.delete(modelId);
    }
  })();

  pendingLoads.set(modelId, loadPromise);
  return loadPromise;
}

export async function loadLocalOnnxModel(
  modelId: Gate0ModelId,
  file: File
): Promise<OnnxWeightState> {
  if (modelId === 'causal-mid-side-dsp') {
    return getInitialWeightStates()['causal-mid-side-dsp'];
  }

  unloadedByUser.delete(modelId);

  try {
    const buffer = await file.arrayBuffer();
    const session = await ort.InferenceSession.create(new Uint8Array(buffer), {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });

    const meta: OnnxWeightState = {
      modelId,
      loaded: true,
      fileName: file.name,
      byteSize: file.size,
      inputNames: [...session.inputNames],
      outputNames: [...session.outputNames],
      runtimeMode: 'native-onnx-wasm',
      errorMessage: null,
    };

    onnxSessions.set(modelId, { session, meta });
    emitWeightState(modelId, meta);
    return meta;
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'Failed to initialize ONNX WASM session';
    const fail: OnnxWeightState = {
      modelId,
      loaded: false,
      fileName: file.name,
      byteSize: file.size,
      inputNames: [],
      outputNames: [],
      runtimeMode: 'calibrated-dsp-fallback',
      errorMessage: msg,
    };
    emitWeightState(modelId, fail);
    return fail;
  }
}

export function unloadLocalOnnxModel(modelId: Gate0ModelId): OnnxWeightState {
  onnxSessions.delete(modelId);
  if (modelId !== 'causal-mid-side-dsp') {
    unloadedByUser.add(modelId);
  }
  const next =
    modelId === 'causal-mid-side-dsp'
      ? getInitialWeightStates()['causal-mid-side-dsp']
      : getUnloadedFallbackState(modelId);
  emitWeightState(modelId, next);
  return next;
}

export async function reloadBundledModel(modelId: Gate0ModelId): Promise<OnnxWeightState> {
  unloadedByUser.delete(modelId);
  onnxSessions.delete(modelId);
  return ensureBundledModelLoaded(modelId);
}

// ---------- Signal Processing Helpers for Real Neural Models ----------

function yieldToMain(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

/** In-place radix-2 Cooley-Tukey FFT matching torch.stft / torch.istft scaling */
function fft512(re: Float64Array, im: Float64Array, inverse = false): void {
  const n = 512;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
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
    const half = len >> 1;
    for (let i = 0; i < n; i += len) {
      let wRe = 1;
      let wIm = 0;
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

/** Symmetric Blackman-windowed sinc FIR kernel for anti-aliased 3:1 and 1:3 resampling */
function buildSincLowpass(taps: number, cutoffNorm: number): Float64Array {
  const half = (taps - 1) / 2;
  const h = new Float64Array(taps);
  let sum = 0;
  for (let i = 0; i < taps; i++) {
    const x = i - half;
    const sinc = x === 0 ? 2 * cutoffNorm : Math.sin(2 * Math.PI * cutoffNorm * x) / (Math.PI * x);
    const win =
      0.42 -
      0.5 * Math.cos((2 * Math.PI * i) / (taps - 1)) +
      0.08 * Math.cos((4 * Math.PI * i) / (taps - 1));
    h[i] = sinc * win;
    sum += h[i];
  }
  for (let i = 0; i < taps; i++) h[i] /= sum;
  return h;
}

const LP_FIR_48_TO_16 = buildSincLowpass(49, 7200 / 48000);

function downsample48To16(input48k: Float32Array): Float32Array {
  const outLen = Math.floor(input48k.length / 3);
  const out = new Float32Array(outLen);
  const taps = LP_FIR_48_TO_16.length;
  const half = (taps - 1) >> 1;
  const inLen = input48k.length;

  for (let n = 0; n < outLen; n++) {
    const center = n * 3;
    let acc = 0;
    for (let k = 0; k < taps; k++) {
      const idx = center + k - half;
      if (idx >= 0 && idx < inLen) {
        acc += input48k[idx] * LP_FIR_48_TO_16[k];
      }
    }
    out[n] = acc;
  }
  return out;
}

function upsample16To48(input16k: Float32Array, targetLen48k: number): Float32Array {
  const out = new Float32Array(targetLen48k);
  const taps = LP_FIR_48_TO_16.length;
  const half = (taps - 1) >> 1;
  const inLen = input16k.length;

  for (let n = 0; n < targetLen48k; n++) {
    let acc = 0;
    // Only non-zero zero-stuffed positions m where m % 3 === 0 contribute
    const startIdx = n - half;
    const firstMultiple = Math.ceil(startIdx / 3) * 3;
    for (let m = firstMultiple; m <= n + half; m += 3) {
      const srcIdx = m / 3;
      if (srcIdx >= 0 && srcIdx < inLen) {
        const tapIdx = n - m + half;
        acc += input16k[srcIdx] * LP_FIR_48_TO_16[tapIdx];
      }
    }
    out[n] = acc * 3.0;
  }
  return out;
}

function resampleLinearMono(input: Float32Array, fromRate: number, toRate: number): Float32Array {
  if (fromRate === toRate) return input;
  const ratio = fromRate / toRate;
  const outLen = Math.max(1, Math.floor(input.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = input[Math.min(idx, input.length - 1)];
    const s1 = input[Math.min(idx + 1, input.length - 1)];
    out[i] = s0 + (s1 - s0) * frac;
  }
  return out;
}

const SQRT_HANN_512 = (() => {
  const w = new Float64Array(512);
  for (let i = 0; i < 512; i++) {
    w[i] = Math.sqrt(0.5 * (1 - Math.cos((2 * Math.PI * i) / 512)));
  }
  return w;
})();

// ---------- Real Model Streaming Runners ----------

async function runDeepFilterNet3(
  mono48k: Float32Array,
  options?: NeuralRunOptions
): Promise<NeuralRunOutput> {
  const assetPath = GATE0_MODELS.deepfilternet3.bundledAssetPath || '/models/df_bg.wasm';
  const attenLim = options?.attenuationLimit ?? 28;
  const postFilterBeta = options?.postFilterBeta ?? 0.02;
  options?.onProgress?.(0.02, 'Initializing DeepFilterNet3 libDF WASM...');
  const df = await DeepFilter.create({ wasmUrl: assetPath, attenuationLimit: attenLim });
  df.setPostFilterBeta(postFilterBeta);
  try {
    const frameLen = df.frameLength; // 480 samples (10 ms @ 48 kHz)
    const delaySamples = frameLen * 3; // 1440 samples = 30.0 ms measured algorithmic delay
    const totalPaddedLen = mono48k.length + delaySamples + frameLen;
    const numFrames = Math.ceil(totalPaddedLen / frameLen);
    const rawOut = new Float32Array(numFrames * frameLen);
    const frameBuf = new Float32Array(frameLen);

    let computeMs = 0;
    for (let f = 0; f < numFrames; f++) {
      if (options?.signal?.aborted) {
        throw new DOMException('Aborted', 'AbortError');
      }
      const start = f * frameLen;
      frameBuf.fill(0);
      const copyLen = Math.min(frameLen, Math.max(0, mono48k.length - start));
      if (copyLen > 0) {
        frameBuf.set(mono48k.subarray(start, start + copyLen), 0);
      }

      const t0 = performance.now();
      const enhanced = df.process(frameBuf);
      computeMs += performance.now() - t0;

      rawOut.set(enhanced, start);

      if (f % 24 === 0) {
        options?.onProgress?.(
          Math.min(0.99, (f + 1) / numFrames),
          `Running DeepFilterNet3 WASM (${Math.round(((f + 1) / numFrames) * 100)}%)...`
        );
        await yieldToMain();
      }
    }

    const aligned = new Float32Array(mono48k.length);
    aligned.set(rawOut.subarray(delaySamples, delaySamples + mono48k.length));
    return {
      mono: aligned,
      avgBlockMs: computeMs / Math.max(1, numFrames),
      frameBudgetMs: (frameLen / 48000) * 1000,
      algorithmicLatencyMs: (delaySamples / 48000) * 1000,
      runtimeLabel: `DeepFilterNet3 libDF WASM (48 kHz · ${attenLim} dB · PF ${postFilterBeta.toFixed(2)})`,
    };
  } finally {
    df.destroy();
  }
}

async function runFastEnhancerL48k(
  session: ort.InferenceSession,
  mono48k: Float32Array,
  options?: NeuralRunOptions
): Promise<NeuralRunOutput> {
  const hop = 200; // 4.17 ms @ 48 kHz
  const delaySamples = 824; // 17.2 ms measured algorithmic delay
  const totalPaddedLen = mono48k.length + delaySamples + hop;
  const numFrames = Math.ceil(totalPaddedLen / hop);
  const rawOut = new Float32Array(numFrames * hop);

  const caches: ort.Tensor[] = [
    new ort.Tensor('float32', new Float32Array(824), [1, 824]),
    new ort.Tensor('float32', new Float32Array(824), [1, 824]),
    new ort.Tensor('float32', new Float32Array(96 * 96), [1, 96, 96]),
    new ort.Tensor('float32', new Float32Array(96 * 96), [1, 96, 96]),
    new ort.Tensor('float32', new Float32Array(96 * 96), [1, 96, 96]),
    new ort.Tensor('float32', new Float32Array(96 * 96), [1, 96, 96]),
    new ort.Tensor('float32', new Float32Array(96 * 96), [1, 96, 96]),
  ];

  let computeMs = 0;
  for (let f = 0; f < numFrames; f++) {
    if (options?.signal?.aborted) {
      throw new DOMException('Aborted', 'AbortError');
    }
    const start = f * hop;
    const frameBuf = new Float32Array(hop);
    const copyLen = Math.min(hop, Math.max(0, mono48k.length - start));
    if (copyLen > 0) {
      frameBuf.set(mono48k.subarray(start, start + copyLen), 0);
    }

    const t0 = performance.now();
    const res = await session.run({
      wav_in: new ort.Tensor('float32', frameBuf, [1, hop]),
      cache_in_0: caches[0],
      cache_in_1: caches[1],
      cache_in_2: caches[2],
      cache_in_3: caches[3],
      cache_in_4: caches[4],
      cache_in_5: caches[5],
      cache_in_6: caches[6],
    });
    computeMs += performance.now() - t0;

    for (let k = 0; k < 7; k++) {
      caches[k] = res[`cache_out_${k}`];
    }
    const outData = res.wav_out.data as Float32Array;
    rawOut.set(outData, start);

    if (f % 6 === 0) {
      options?.onProgress?.(
        Math.min(0.99, (f + 1) / numFrames),
        `Running FastEnhancer-L 48k ONNX (${Math.round(((f + 1) / numFrames) * 100)}%)...`
      );
      await yieldToMain();
    }
  }

  const aligned = new Float32Array(mono48k.length);
  aligned.set(rawOut.subarray(delaySamples, delaySamples + mono48k.length));
  return {
    mono: aligned,
    avgBlockMs: computeMs / Math.max(1, numFrames),
    frameBudgetMs: (hop / 48000) * 1000,
    algorithmicLatencyMs: (delaySamples / 48000) * 1000,
    runtimeLabel: 'FastEnhancer-L 48k ONNX WASM (48 kHz)',
  };
}

async function runGtcrn16k(
  session: ort.InferenceSession,
  mono48k: Float32Array,
  sampleRate: number,
  options?: NeuralRunOptions
): Promise<NeuralRunOutput> {
  options?.onProgress?.(0.03, 'Downsampling to 16 kHz for GTCRN ONNX...');
  const mono16k =
    sampleRate === 48000
      ? downsample48To16(mono48k)
      : resampleLinearMono(mono48k, sampleRate, 16000);

  const nFft = 512;
  const hop = 256;
  const bins = 257;

  // Center-pad by 256 samples on each side (matches torch.stft center=True)
  const pad = 256;
  const padded = new Float32Array(mono16k.length + pad * 2 + hop);
  padded.set(mono16k, pad);

  const numFrames = Math.floor((padded.length - nFft) / hop) + 1;
  const outPadded = new Float32Array(padded.length);

  let convCache: ort.Tensor = new ort.Tensor('float32', new Float32Array(2 * 1 * 16 * 16 * 33), [2, 1, 16, 16, 33]);
  let traCache: ort.Tensor = new ort.Tensor('float32', new Float32Array(2 * 3 * 1 * 1 * 16), [2, 3, 1, 1, 16]);
  let interCache: ort.Tensor = new ort.Tensor('float32', new Float32Array(2 * 1 * 33 * 16), [2, 1, 33, 16]);

  const re = new Float64Array(nFft);
  const im = new Float64Array(nFft);
  const mixData = new Float32Array(bins * 2);

  let computeMs = 0;
  for (let f = 0; f < numFrames; f++) {
    if (options?.signal?.aborted) {
      throw new DOMException('Aborted', 'AbortError');
    }

    const pos = f * hop;
    for (let i = 0; i < nFft; i++) {
      re[i] = padded[pos + i] * SQRT_HANN_512[i];
      im[i] = 0;
    }
    fft512(re, im, false);

    for (let k = 0; k < bins; k++) {
      mixData[k * 2] = re[k];
      mixData[k * 2 + 1] = im[k];
    }

    const t0 = performance.now();
    const res = await session.run({
      mix: new ort.Tensor('float32', mixData, [1, bins, 1, 2]),
      conv_cache: convCache,
      tra_cache: traCache,
      inter_cache: interCache,
    });
    computeMs += performance.now() - t0;

    convCache = res.conv_cache_out;
    traCache = res.tra_cache_out;
    interCache = res.inter_cache_out;

    const enh = res.enh.data as Float32Array;
    re[0] = enh[0];
    im[0] = 0;
    re[256] = enh[256 * 2];
    im[256] = 0;
    for (let k = 1; k < 256; k++) {
      const r = enh[k * 2];
      const m = enh[k * 2 + 1];
      re[k] = r;
      im[k] = m;
      re[nFft - k] = r;
      im[nFft - k] = -m;
    }

    fft512(re, im, true);

    // With sqrt(hann) analysis & synthesis and hop = N/2, sum(w^2) === 1.0 identically
    for (let i = 0; i < nFft; i++) {
      outPadded[pos + i] += re[i] * SQRT_HANN_512[i];
    }

    if (f % 16 === 0) {
      options?.onProgress?.(
        Math.min(0.97, (f + 1) / numFrames),
        `Running GTCRN ONNX (${Math.round(((f + 1) / numFrames) * 100)}%)...`
      );
      await yieldToMain();
    }
  }

  const enh16k = outPadded.subarray(pad, pad + mono16k.length);
  options?.onProgress?.(0.99, 'Upsampling enhanced speech to 48 kHz...');
  const enhOut =
    sampleRate === 48000
      ? upsample16To48(enh16k, mono48k.length)
      : resampleLinearMono(enh16k, 16000, sampleRate);

  return {
    mono: enhOut,
    avgBlockMs: computeMs / Math.max(1, numFrames),
    frameBudgetMs: (hop / 16000) * 1000,
    algorithmicLatencyMs: (hop / 16000) * 1000,
    runtimeLabel: 'GTCRN ONNX WASM (16 kHz -> 48 kHz)',
  };
}

/**
 * Runs real pre-trained Gate-0 neural inference (DeepFilterNet3 WASM, FastEnhancer-L 48k ONNX,
 * or GTCRN ONNX) locally in single-threaded WASM. Returns null only if the user explicitly
 * unloaded weights or initialization failed.
 */
export async function runNeuralEnhancement(
  modelId: Gate0ModelId,
  monoInput: Float32Array,
  sampleRate = 48000,
  options?: NeuralRunOptions
): Promise<NeuralRunOutput | null> {
  if (modelId === 'causal-mid-side-dsp' || unloadedByUser.has(modelId)) {
    return null;
  }

  const state = await ensureBundledModelLoaded(modelId);
  if (!state.loaded) {
    return null;
  }

  if (modelId === 'deepfilternet3' && state.runtimeMode === 'native-libdf-wasm') {
    const input48k =
      sampleRate === 48000 ? monoInput : resampleLinearMono(monoInput, sampleRate, 48000);
    const out = await runDeepFilterNet3(input48k, options);
    if (sampleRate !== 48000) {
      out.mono = resampleLinearMono(out.mono, 48000, sampleRate);
    }
    return out;
  }

  const entry = onnxSessions.get(modelId);
  if (!entry) return null;
  const { session } = entry;

  // Match exact ONNX graph signatures
  if (session.inputNames.includes('wav_in') && session.inputNames.includes('cache_in_0')) {
    const input48k =
      sampleRate === 48000 ? monoInput : resampleLinearMono(monoInput, sampleRate, 48000);
    const out = await runFastEnhancerL48k(session, input48k, options);
    if (sampleRate !== 48000) {
      out.mono = resampleLinearMono(out.mono, 48000, sampleRate);
    }
    return out;
  }

  if (session.inputNames.includes('mix') && session.inputNames.includes('conv_cache')) {
    return runGtcrn16k(session, monoInput, sampleRate, options);
  }

  // Generic single-tensor waveform ONNX fallback for custom user-uploaded .onnx files
  if (session.inputNames.length === 1 && session.outputNames.length >= 1) {
    const t0 = performance.now();
    const inputName = session.inputNames[0];
    const tensor = new ort.Tensor('float32', monoInput, [1, monoInput.length]);
    const results = await session.run({ [inputName]: tensor });
    const outTensor = results[session.outputNames[0]];
    if (outTensor && outTensor.data instanceof Float32Array && outTensor.data.length === monoInput.length) {
      const elapsed = performance.now() - t0;
      const blocks = Math.max(1, Math.floor(monoInput.length / 128));
      return {
        mono: new Float32Array(outTensor.data),
        avgBlockMs: elapsed / blocks,
        frameBudgetMs: (128 / sampleRate) * 1000,
        algorithmicLatencyMs: (128 / sampleRate) * 1000,
        runtimeLabel: `Custom ONNX WASM (${entry.meta.fileName})`,
      };
    }
  }

  return null;
}
