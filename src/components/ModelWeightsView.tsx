import React, { useRef, useState } from 'react';
import { FolderOpen, RotateCcw, Trash2 } from 'lucide-react';
import { GATE0_MODEL_ORDER, GATE0_MODELS } from '../audio/modelsCatalog';
import {
  loadLocalOnnxModel,
  reloadBundledModel,
  unloadLocalOnnxModel,
} from '../audio/onnxRunner';
import type { Gate0ModelId, OnnxWeightState } from '../types';

interface ModelWeightsViewProps {
  weightStates: Record<Gate0ModelId, OnnxWeightState>;
  onUpdateWeightState: (modelId: Gate0ModelId, state: OnnxWeightState) => void;
}

export const ModelWeightsView: React.FC<ModelWeightsViewProps> = ({
  weightStates,
  onUpdateWeightState,
}) => {
  const [loadingId, setLoadingId] = useState<Gate0ModelId | null>(null);
  const inputRefs = useRef<Partial<Record<Gate0ModelId, HTMLInputElement | null>>>({});

  const handleSelectFile = async (modelId: Gate0ModelId, file: File | undefined) => {
    if (!file) return;
    setLoadingId(modelId);
    const next = await loadLocalOnnxModel(modelId, file);
    onUpdateWeightState(modelId, next);
    setLoadingId(null);
  };

  const handleRestoreBundled = async (modelId: Gate0ModelId) => {
    setLoadingId(modelId);
    const next = await reloadBundledModel(modelId);
    onUpdateWeightState(modelId, next);
    setLoadingId(null);
  };

  return (
    <div className="space-y-6">
      <div className="bg-white border border-slate-200 rounded-lg p-6">
        <h1 className="text-xl font-semibold text-slate-900">
          Gate-0 Cleared Pre-Trained Models &amp; Local WASM Runtime
        </h1>
        <p className="text-sm text-slate-600 mt-1 max-w-3xl">
          Zero model training. All three ready-made Gate-0 neural models are bundled locally under <code className="font-mono text-xs bg-slate-100 px-1 py-0.5 rounded">/models/</code> and execute 100% locally in single-threaded WASM alongside the zero-weight Causal Stereo Mid/Side DSP baseline. Excluded by Gate 0 policy: HTDemucs, HarmoChrono, and DPDFNet.
        </p>
        <div className="mt-3 text-xs font-mono text-slate-500">
          Runtime: onnxruntime-web (/ort/, numThreads = 1, SIMD) + libDF WASM SIMD · Zero cloud calls · Zero SharedArrayBuffer
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {GATE0_MODEL_ORDER.map((id) => {
          const meta = GATE0_MODELS[id];
          const state = weightStates[id];
          const isPureDsp = id === 'causal-mid-side-dsp';
          const isRealNeural =
            state.runtimeMode === 'native-onnx-wasm' || state.runtimeMode === 'native-libdf-wasm';

          return (
            <div
              key={id}
              className="bg-white border border-slate-200 rounded-lg p-5 flex flex-col justify-between gap-4"
            >
              <div className="space-y-2">
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <h2 className="text-base font-semibold text-slate-900">{meta.name}</h2>
                    <div className="text-xs text-slate-500 mt-0.5">
                      {meta.role} · {meta.license} · {meta.footprintLabel}
                    </div>
                  </div>
                  <span
                    className={`text-xs font-mono shrink-0 ${
                      isRealNeural || state.runtimeMode === 'pure-causal-dsp'
                        ? 'text-emerald-700 font-semibold'
                        : 'text-amber-700'
                    }`}
                  >
                    {state.runtimeMode === 'native-libdf-wasm'
                      ? '● libDF WASM Ready'
                      : state.runtimeMode === 'native-onnx-wasm'
                      ? '● ONNX WASM Ready'
                      : state.runtimeMode === 'pure-causal-dsp'
                      ? '● Pure Causal DSP'
                      : '○ Unloaded (DSP Fallback)'}
                  </span>
                </div>

                <p className="text-xs text-slate-600 leading-relaxed">
                  {meta.architectureNote}
                </p>

                <div className="pt-2 border-t border-slate-100 text-xs font-mono space-y-1 text-slate-600">
                  <div>Expected Sample Rate: {meta.expectsSampleRate} Hz</div>
                  {state.fileName && (
                    <div>
                      Source: {state.fileName}
                      {state.byteSize ? ` (${(state.byteSize / 1024 / 1024).toFixed(2)} MB)` : ''}
                    </div>
                  )}
                  {state.inputNames.length > 0 && (
                    <div className="truncate">
                      Inputs: {state.inputNames.join(', ')} → Outputs: {state.outputNames.join(', ')}
                    </div>
                  )}
                  {state.errorMessage && (
                    <div className="text-rose-700">Error: {state.errorMessage}</div>
                  )}
                </div>
              </div>

              {!isPureDsp && (
                <div className="flex flex-wrap items-center gap-2 pt-2">
                  <input
                    ref={(el) => {
                      inputRefs.current[id] = el;
                    }}
                    type="file"
                    accept=".onnx"
                    className="hidden"
                    onChange={(e) => void handleSelectFile(id, e.target.files?.[0])}
                  />
                  <button
                    type="button"
                    disabled={loadingId === id}
                    onClick={() => inputRefs.current[id]?.click()}
                    className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium rounded-md border border-slate-200 text-slate-800 hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0"
                  >
                    <FolderOpen className="w-3.5 h-3.5" />
                    {loadingId === id
                      ? 'Initializing WASM...'
                      : 'Load Custom .onnx'}
                  </button>

                  {!state.loaded && meta.bundledAssetPath && (
                    <button
                      type="button"
                      disabled={loadingId === id}
                      onClick={() => void handleRestoreBundled(id)}
                      className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-md bg-blue-50 text-blue-700 border border-blue-200 hover:bg-blue-100 transition-colors whitespace-nowrap shrink-0"
                    >
                      <RotateCcw className="w-3.5 h-3.5" />
                      Restore Bundled Weights
                    </button>
                  )}

                  {state.loaded && (
                    <button
                      type="button"
                      onClick={() => onUpdateWeightState(id, unloadLocalOnnxModel(id))}
                      className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-md text-rose-700 hover:bg-rose-50 transition-colors whitespace-nowrap shrink-0"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                      Unload
                    </button>
                  )}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
};
