import type { Gate0ModelId, Gate0ModelMeta, ListenerId } from '../types';

export const GATE0_MODELS: Record<Gate0ModelId, Gate0ModelMeta> = {
  deepfilternet3: {
    id: 'deepfilternet3',
    name: 'DeepFilterNet3',
    license: 'MIT / Apache-2.0',
    role: 'Primary',
    footprintLabel: '33.0 MB WASM (libDF + weights)',
    architectureNote: '48 kHz two-stage ERB gain + deep filtering Rust libDF WASM SIMD (480-sample frames)',
    expectsSampleRate: 48000,
    bundledAssetPath: '/models/df_bg.wasm',
    bundledByteSize: 34572144,
  },
  'fastenhancer-l-48k': {
    id: 'fastenhancer-l-48k',
    name: 'FastEnhancer-L 48k',
    license: 'MIT',
    role: 'Candidate',
    footprintLabel: '4.38 MB ONNX',
    architectureNote: '48 kHz full-band causal streaming time-frequency ONNX with built-in STFT/iSTFT (200-sample frames)',
    expectsSampleRate: 48000,
    bundledAssetPath: '/models/fastenhancer_l_48k.onnx',
    bundledByteSize: 4593002,
  },
  gtcrn: {
    id: 'gtcrn',
    name: 'GTCRN',
    license: 'MIT',
    role: 'Fallback',
    footprintLabel: '0.51 MB ONNX',
    architectureNote: '16 kHz ultra-lightweight grouped temporal convolutional recurrent ONNX (512-pt STFT / 256-hop)',
    expectsSampleRate: 16000,
    bundledAssetPath: '/models/gtcrn_simple.onnx',
    bundledByteSize: 535638,
  },
  'causal-mid-side-dsp': {
    id: 'causal-mid-side-dsp',
    name: 'Causal Stereo Mid/Side DSP',
    license: 'GPL-3.0-or-later',
    role: 'Baseline',
    footprintLabel: '0.00 MB (Pure DSP)',
    architectureNote: 'Zero-weight causal M/S center extraction + Wiener spectral floor (512-pt STFT / 128-hop)',
    expectsSampleRate: 48000,
  },
};

export const GATE0_MODEL_ORDER: Gate0ModelId[] = [
  'deepfilternet3',
  'fastenhancer-l-48k',
  'gtcrn',
  'causal-mid-side-dsp',
];

const BLIND_SLOT_NAMES = ['Slot Alpha', 'Slot Beta', 'Slot Gamma', 'Slot Delta'] as const;

const LISTENER_ORDERS: Record<ListenerId, Gate0ModelId[]> = {
  'listener-1': ['gtcrn', 'deepfilternet3', 'causal-mid-side-dsp', 'fastenhancer-l-48k'],
  'listener-2': ['fastenhancer-l-48k', 'causal-mid-side-dsp', 'deepfilternet3', 'gtcrn'],
};

export function getModelOrderForListener(listenerId: ListenerId): Gate0ModelId[] {
  return LISTENER_ORDERS[listenerId];
}

export function getBlindSlotLabel(listenerId: ListenerId, modelId: Gate0ModelId): string {
  const order = LISTENER_ORDERS[listenerId];
  const idx = order.indexOf(modelId);
  return idx >= 0 ? BLIND_SLOT_NAMES[idx] : 'Slot Unknown';
}
