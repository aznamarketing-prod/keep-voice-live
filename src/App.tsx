import { useEffect, useMemo, useState } from 'react';
import { Check, ClipboardCopy } from 'lucide-react';
import { clearProcessedAudioCache } from './audio/dspEngine';
import { getInitialWeightStates, subscribeWeightStates } from './audio/onnxRunner';
import { buildGate1CorpusSpecs } from './audio/syntheticCorpus';
import { BlindHarnessView } from './components/BlindHarnessView';
import { ModelWeightsView } from './components/ModelWeightsView';
import { Phase2SpikeView } from './components/Phase2SpikeView';
import { ScorecardView } from './components/ScorecardView';
import type {
  ClipEvaluation,
  Gate0ModelId,
  ListenerId,
  OnnxWeightState,
  TestClipSpec,
} from './types';
import {
  buildGate1ClipboardReport,
  loadEvaluations,
  saveEvaluations,
  upsertEvaluation,
} from './utils/gate1Scoring';

type ActiveTab = 'harness' | 'scorecard' | 'weights' | 'phase2';

export function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('phase2');
  const [privateClips, setPrivateClips] = useState<TestClipSpec[]>([]);
  const baseCorpus = useMemo(() => buildGate1CorpusSpecs(), []);
  const allClips = useMemo(
    () => [...privateClips, ...baseCorpus],
    [baseCorpus, privateClips]
  );

  const [evaluations, setEvaluations] = useState<ClipEvaluation[]>(() => loadEvaluations());
  const [activeListener, setActiveListener] = useState<ListenerId>('listener-1');
  const [blindMode, setBlindMode] = useState(true);
  const [weightStates, setWeightStates] = useState<Record<Gate0ModelId, OnnxWeightState>>(() =>
    getInitialWeightStates()
  );
  const [copiedReport, setCopiedReport] = useState(false);

  useEffect(() => {
    return subscribeWeightStates((modelId, nextState) => {
      setWeightStates((prev) => ({ ...prev, [modelId]: nextState }));
    });
  }, []);

  const handleSaveEvaluation = (ev: ClipEvaluation) => {
    setEvaluations((prev) => {
      const next = upsertEvaluation(prev, ev);
      saveEvaluations(next);
      return next;
    });
  };

  const handleResetEvaluations = () => {
    setEvaluations([]);
    saveEvaluations([]);
  };

  const handleUpdateWeightState = (modelId: Gate0ModelId, state: OnnxWeightState) => {
    clearProcessedAudioCache(modelId);
    setWeightStates((prev) => ({ ...prev, [modelId]: state }));
  };

  const handleCopyReport = async () => {
    const report = buildGate1ClipboardReport(allClips, evaluations);
    try {
      await navigator.clipboard.writeText(report);
      setCopiedReport(true);
      setTimeout(() => setCopiedReport(false), 1800);
    } catch {
      // Clipboard fallback ignored cleanly
    }
  };

  const navItems: Array<{ id: ActiveTab; label: string }> = [
    { id: 'phase2', label: 'v1.2.0 Hybrid MV3' },
    { id: 'harness', label: 'Blind A/B Bench' },
    { id: 'scorecard', label: 'Gate 1 Scorecard' },
    { id: 'weights', label: 'Model Weights' },
  ];

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      {/* Strict 1-row, 3-zone Top Bar Contract */}
      <header className="bg-white border-b border-slate-200">
        <div className="max-w-[1400px] mx-auto px-6 h-14 flex items-center justify-between gap-8">
          <a
            href="#top"
            onClick={(e) => {
              e.preventDefault();
              setActiveTab('harness');
            }}
            className="text-base font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            Keep Voice Live
          </a>

          <nav className="flex items-center gap-6 overflow-x-auto">
            {navItems.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                className={`text-sm font-medium transition-colors whitespace-nowrap shrink-0 py-1 border-b-2 ${
                  activeTab === item.id
                    ? 'text-slate-900 border-blue-600'
                    : 'text-slate-600 border-transparent hover:text-slate-900'
                }`}
              >
                {item.label}
              </button>
            ))}
          </nav>

          <div className="shrink-0">
            <button
              type="button"
              onClick={() => void handleCopyReport()}
              className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold rounded-md bg-slate-900 text-white hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0"
            >
              {copiedReport ? (
                <Check className="w-3.5 h-3.5" />
              ) : (
                <ClipboardCopy className="w-3.5 h-3.5" />
              )}
              {copiedReport ? 'Copied Report' : 'Copy Gate 1 Report'}
            </button>
          </div>
        </div>
      </header>

      <main className="flex-1 max-w-[1400px] w-full mx-auto px-6 py-6">
        {activeTab === 'harness' && (
          <BlindHarnessView
            clips={allClips}
            onAddPrivateClips={(newClips) =>
              setPrivateClips((prev) => [...prev, ...newClips])
            }
            evaluations={evaluations}
            onSaveEvaluation={handleSaveEvaluation}
            activeListener={activeListener}
            onChangeListener={setActiveListener}
            blindMode={blindMode}
            onToggleBlindMode={() => setBlindMode((b) => !b)}
            weightStates={weightStates}
          />
        )}

        {activeTab === 'scorecard' && (
          <ScorecardView
            clips={allClips}
            evaluations={evaluations}
            onResetEvaluations={handleResetEvaluations}
            onJumpToPhase2={() => setActiveTab('phase2')}
          />
        )}

        {activeTab === 'weights' && (
          <ModelWeightsView
            weightStates={weightStates}
            onUpdateWeightState={handleUpdateWeightState}
          />
        )}

        {activeTab === 'phase2' && (
          <Phase2SpikeView clips={allClips} evaluations={evaluations} />
        )}
      </main>

      <footer className="border-t border-slate-200 bg-white">
        <div className="max-w-[1400px] mx-auto px-6 py-3 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
          <span>Keep Voice Live v1.2.0 · GPL-3.0-or-later · 100% Local Zero-Cloud Audio Processing</span>
          <span>Engines: DeepFilterNet3 48 kHz · Parallel T=64 FP16 Spleeter + 11 dB DF3 Polish · WebGL2 Video Lip-Sync</span>
        </div>
      </footer>
    </div>
  );
}

export default App;
