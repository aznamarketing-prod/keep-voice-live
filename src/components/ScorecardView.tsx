import React, { useState } from 'react';
import { GATE0_MODEL_ORDER, GATE0_MODELS } from '../audio/modelsCatalog';
import type { ClipEvaluation, Gate0ModelId, TestClipSpec } from '../types';
import { computeGate1Summary, isMixPassed } from '../utils/gate1Scoring';

interface ScorecardViewProps {
  clips: TestClipSpec[];
  evaluations: ClipEvaluation[];
  onResetEvaluations: () => void;
  onJumpToPhase2: () => void;
}

export const ScorecardView: React.FC<ScorecardViewProps> = ({
  clips,
  evaluations,
  onResetEvaluations,
  onJumpToPhase2,
}) => {
  const [confirmReset, setConfirmReset] = useState(false);

  const anyPass = GATE0_MODEL_ORDER.some(
    (id) => computeGate1Summary(clips, evaluations, id).gate1Pass === true
  );

  const computeSnrBreakdown = (modelId: Gate0ModelId, snr: 0 | 3 | 6) => {
    const snrClips = clips.filter((c) => c.category === 'mix' && c.snrDb === snr);
    const l1Pass = snrClips.filter((c) => {
      const ev = evaluations.find(
        (e) => e.clipId === c.id && e.modelId === modelId && e.listenerId === 'listener-1'
      );
      return isMixPassed(ev);
    }).length;
    const l2Pass = snrClips.filter((c) => {
      const ev = evaluations.find(
        (e) => e.clipId === c.id && e.modelId === modelId && e.listenerId === 'listener-2'
      );
      return isMixPassed(ev);
    }).length;
    return `${Math.min(l1Pass, l2Pass)}/${snrClips.length}`;
  };

  const renderStatusLabel = (pass: boolean | null) => {
    if (pass === null) {
      return <span className="text-slate-600 font-medium">○ In Progress</span>;
    }
    if (pass) {
      return <span className="text-emerald-700 font-semibold">✓ GATE 1 PASS (GO)</span>;
    }
    return <span className="text-rose-700 font-semibold">✕ GATE 1 FAIL (NO-GO)</span>;
  };

  return (
    <div className="space-y-6">
      {/* Gate 1 Criteria Summary Header */}
      <div className="bg-white border border-slate-200 rounded-lg p-6 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold text-slate-900">
            Gate 1 Blind Evaluation Scorecard
          </h1>
          <p className="text-sm text-slate-600 mt-1">
            Go/No-Go threshold per model across Listener 1 and Listener 2: &ge; 20 / 30 mixes reduced without speech damage AND &ge; 9 / 10 clean speech controls undamaged.
          </p>
        </div>

        <div className="flex items-center gap-3">
          {anyPass && (
            <button
              type="button"
              onClick={onJumpToPhase2}
              className="px-4 py-2 text-xs font-semibold rounded-md bg-blue-600 text-white hover:bg-blue-700 transition-colors whitespace-nowrap shrink-0"
            >
              Proceed to Phase 2 MV3 Spike
            </button>
          )}
          {!confirmReset ? (
            <button
              type="button"
              onClick={() => setConfirmReset(true)}
              className="px-3.5 py-2 text-xs font-medium rounded-md border border-slate-200 text-slate-700 hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0"
            >
              Reset All Scores
            </button>
          ) : (
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => {
                  onResetEvaluations();
                  setConfirmReset(false);
                }}
                className="px-3 py-2 text-xs font-semibold rounded-md bg-rose-600 text-white hover:bg-rose-700 whitespace-nowrap shrink-0"
              >
                Confirm Reset
              </button>
              <button
                type="button"
                onClick={() => setConfirmReset(false)}
                className="px-3 py-2 text-xs font-medium rounded-md border border-slate-200 text-slate-700 hover:bg-slate-50 whitespace-nowrap shrink-0"
              >
                Cancel
              </button>
            </div>
          )}
        </div>
      </div>

      {/* Main Model Comparison Table */}
      <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-xs font-semibold text-slate-600">
                <th className="py-3 px-4">Gate-0 Engine</th>
                <th className="py-3 px-4">Listener 1 (Mix / Clean)</th>
                <th className="py-3 px-4">Listener 2 (Mix / Clean)</th>
                <th className="py-3 px-4">SNR Consensus (0 / +3 / +6)</th>
                <th className="py-3 px-4">Singing Bleed Observed</th>
                <th className="py-3 px-4">Gate 1 Verdict</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 text-xs">
              {GATE0_MODEL_ORDER.map((id) => {
                const meta = GATE0_MODELS[id];
                const l1 = computeGate1Summary(clips, evaluations, id, 'listener-1');
                const l2 = computeGate1Summary(clips, evaluations, id, 'listener-2');
                const consensus = computeGate1Summary(clips, evaluations, id);

                return (
                  <tr key={id} className="hover:bg-slate-50/70">
                    <td className="py-3.5 px-4">
                      <div className="font-semibold text-slate-900">{meta.name}</div>
                      <div className="text-[11px] text-slate-500 mt-0.5">
                        {meta.role} · {meta.license} · {meta.footprintLabel}
                      </div>
                    </td>
                    <td className="py-3.5 px-4 font-mono tabular-nums text-slate-800">
                      <div>
                        Mix: <strong>{l1.mixPassed}</strong>/{l1.mixTotal}{' '}
                        <span className="text-slate-400">({l1.mixScored} scored)</span>
                      </div>
                      <div className="mt-0.5">
                        Clean: <strong>{l1.cleanPassed}</strong>/{l1.cleanTotal}{' '}
                        <span className="text-slate-400">({l1.cleanScored} scored)</span>
                      </div>
                    </td>
                    <td className="py-3.5 px-4 font-mono tabular-nums text-slate-800">
                      <div>
                        Mix: <strong>{l2.mixPassed}</strong>/{l2.mixTotal}{' '}
                        <span className="text-slate-400">({l2.mixScored} scored)</span>
                      </div>
                      <div className="mt-0.5">
                        Clean: <strong>{l2.cleanPassed}</strong>/{l2.cleanTotal}{' '}
                        <span className="text-slate-400">({l2.cleanScored} scored)</span>
                      </div>
                    </td>
                    <td className="py-3.5 px-4 font-mono tabular-nums text-slate-700">
                      {computeSnrBreakdown(id, 0)} · {computeSnrBreakdown(id, 3)} ·{' '}
                      {computeSnrBreakdown(id, 6)}
                    </td>
                    <td className="py-3.5 px-4 font-mono tabular-nums text-slate-700">
                      L1: {l1.singingBleedObserved}/{l1.singingTotal} · L2:{' '}
                      {l2.singingBleedObserved}/{l2.singingTotal}
                    </td>
                    <td className="py-3.5 px-4 whitespace-nowrap">
                      {renderStatusLabel(consensus.gate1Pass)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Recent Listener Notes */}
      <div className="bg-white border border-slate-200 rounded-lg p-5">
        <h2 className="text-sm font-semibold text-slate-900">Recorded Listener Notes</h2>
        {evaluations.filter((e) => e.notes.length > 0).length === 0 ? (
          <p className="text-xs text-slate-500 mt-2">
            No qualitative listener notes recorded yet. Add notes during blind scoring to inspect artifact patterns across SNR levels.
          </p>
        ) : (
          <div className="mt-3 divide-y divide-slate-100">
            {evaluations
              .filter((e) => e.notes.length > 0)
              .slice(-12)
              .reverse()
              .map((ev) => (
                <div
                  key={`${ev.clipId}-${ev.modelId}-${ev.listenerId}`}
                  className="py-2 flex flex-wrap items-center justify-between gap-2 text-xs"
                >
                  <div className="text-slate-800">
                    <span className="font-semibold">{GATE0_MODELS[ev.modelId].name}</span>
                    <span className="mx-1.5 text-slate-400">·</span>
                    <span className="font-mono text-slate-600">{ev.clipId}</span>
                    <span className="mx-1.5 text-slate-400">·</span>
                    <span>{ev.notes}</span>
                  </div>
                  <span className="font-mono text-[11px] text-slate-500">
                    {ev.listenerId === 'listener-1' ? 'Listener 1' : 'Listener 2'}
                  </span>
                </div>
              ))}
          </div>
        )}
      </div>
    </div>
  );
};
