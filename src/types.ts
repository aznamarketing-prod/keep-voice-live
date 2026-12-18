export type Gate0ModelId =
  | 'causal-mid-side-dsp'
  | 'deepfilternet3'
  | 'fastenhancer-l-48k'
  | 'gtcrn';

export type ClipCategory = 'mix' | 'clean' | 'singing' | 'private';

export type SnrLevel = 0 | 3 | 6 | null;

export interface TestClipSpec {
  id: string;
  index: number;
  title: string;
  category: ClipCategory;
  snrDb: SnrLevel;
  speechProfile: string;
  backgroundProfile: string;
  licenseNote: string;
  durationSec: number;
  seed: number;
  isPrivate?: boolean;
  /** Stereo buffers @ 48000 Hz when decoded/synthesized */
  left?: Float32Array;
  right?: Float32Array;
  sampleRate?: number;
}

export interface Gate0ModelMeta {
  id: Gate0ModelId;
  name: string;
  license: string;
  role: 'Primary' | 'Candidate' | 'Fallback' | 'Baseline';
  footprintLabel: string;
  architectureNote: string;
  expectsSampleRate: number;
  bundledAssetPath?: string;
  bundledByteSize?: number;
}

export interface OnnxWeightState {
  modelId: Gate0ModelId;
  loaded: boolean;
  fileName: string | null;
  byteSize: number | null;
  inputNames: string[];
  outputNames: string[];
  runtimeMode: 'native-onnx-wasm' | 'native-libdf-wasm' | 'pure-causal-dsp' | 'calibrated-dsp-fallback';
  errorMessage: string | null;
}

export type ListenerId = 'listener-1' | 'listener-2';

export type SpeechIntegrity = 'undamaged' | 'minor-artifacts' | 'damaged';
export type SingingHandling = 'bleed-observed' | 'partial-bleed' | 'singing-reduced';

export interface ClipEvaluation {
  clipId: string;
  modelId: Gate0ModelId;
  listenerId: ListenerId;
  backgroundReduced: boolean | null; // Used for 'mix' and 'private'
  speechIntegrity: SpeechIntegrity | null; // Used for 'mix', 'clean', 'private'
  singingHandling: SingingHandling | null; // Used for 'singing'
  notes: string;
  updatedAt: string;
  evalSettings?: {
    loudnessMatched: boolean;
    levelerEnabled: boolean;
    sideCutEnabled: boolean;
    attenuationLimit: number;
    postFilterBeta: number;
    dryBlendPct: number;
  };
}

export interface ProcessedAudioResult {
  left: Float32Array;
  right: Float32Array;
  sampleRate: number;
  processingTimeMs: number;
  frameBudgetMs: number;
  avgBlockMs: number;
  algorithmicLatencyMs: number;
  rmsDeltaDb: number;
  sideAttenuationDb: number;
  usedNativeOnnx: boolean;
  runtimeLabel: string;
}

export interface Gate1ModelSummary {
  modelId: Gate0ModelId;
  mixTotal: number;
  mixScored: number;
  mixPassed: number;
  cleanTotal: number;
  cleanScored: number;
  cleanPassed: number;
  singingTotal: number;
  singingScored: number;
  singingBleedObserved: number;
  gate1Pass: boolean | null; // null = insufficient scores
}
