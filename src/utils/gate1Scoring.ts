import { GATE0_MODEL_ORDER, GATE0_MODELS } from '../audio/modelsCatalog';
import type {
  ClipEvaluation,
  Gate0ModelId,
  Gate1ModelSummary,
  ListenerId,
  TestClipSpec,
} from '../types';

const STORAGE_KEY = 'kvl_gate1_evaluations_v1';

export function loadEvaluations(): ClipEvaluation[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export function saveEvaluations(evals: ClipEvaluation[]): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(evals));
  } catch {
    // Ignore storage quota errors gracefully
  }
}

export function upsertEvaluation(
  list: ClipEvaluation[],
  next: ClipEvaluation
): ClipEvaluation[] {
  const idx = list.findIndex(
    (e) =>
      e.clipId === next.clipId &&
      e.modelId === next.modelId &&
      e.listenerId === next.listenerId
  );
  if (idx === -1) return [...list, next];
  const copy = [...list];
  copy[idx] = next;
  return copy;
}

export function isMixPassed(ev: ClipEvaluation | undefined): boolean {
  if (!ev) return false;
  return ev.backgroundReduced === true && ev.speechIntegrity === 'undamaged';
}

export function isCleanPassed(ev: ClipEvaluation | undefined): boolean {
  if (!ev) return false;
  return ev.speechIntegrity === 'undamaged';
}

export function computeGate1Summary(
  clips: TestClipSpec[],
  evaluations: ClipEvaluation[],
  modelId: Gate0ModelId,
  listenerId?: ListenerId
): Gate1ModelSummary {
  const mixClips = clips.filter((c) => c.category === 'mix');
  const cleanClips = clips.filter((c) => c.category === 'clean');
  const singingClips = clips.filter((c) => c.category === 'singing');

  const evalMap = new Map<string, ClipEvaluation>();
  for (const ev of evaluations) {
    if (ev.modelId !== modelId) continue;
    if (listenerId && ev.listenerId !== listenerId) continue;
    evalMap.set(`${ev.clipId}:${ev.listenerId}`, ev);
  }

  const checkListener = (lid: ListenerId) => {
    let mixScored = 0;
    let mixPassed = 0;
    for (const c of mixClips) {
      const ev = evalMap.get(`${c.id}:${lid}`);
      if (ev && ev.backgroundReduced !== null && ev.speechIntegrity !== null) {
        mixScored++;
        if (isMixPassed(ev)) mixPassed++;
      }
    }

    let cleanScored = 0;
    let cleanPassed = 0;
    for (const c of cleanClips) {
      const ev = evalMap.get(`${c.id}:${lid}`);
      if (ev && ev.speechIntegrity !== null) {
        cleanScored++;
        if (isCleanPassed(ev)) cleanPassed++;
      }
    }

    let singingScored = 0;
    let singingBleedObserved = 0;
    for (const c of singingClips) {
      const ev = evalMap.get(`${c.id}:${lid}`);
      if (ev && ev.singingHandling !== null) {
        singingScored++;
        if (
          ev.singingHandling === 'bleed-observed' ||
          ev.singingHandling === 'partial-bleed'
        ) {
          singingBleedObserved++;
        }
      }
    }

    const complete = mixScored >= mixClips.length && cleanScored >= cleanClips.length;
    const passed = complete ? mixPassed >= 20 && cleanPassed >= 9 : null;
    return {
      mixScored,
      mixPassed,
      cleanScored,
      cleanPassed,
      singingScored,
      singingBleedObserved,
      passed,
    };
  };

  if (listenerId) {
    const r = checkListener(listenerId);
    return {
      modelId,
      mixTotal: mixClips.length,
      mixScored: r.mixScored,
      mixPassed: r.mixPassed,
      cleanTotal: cleanClips.length,
      cleanScored: r.cleanScored,
      cleanPassed: r.cleanPassed,
      singingTotal: singingClips.length,
      singingScored: r.singingScored,
      singingBleedObserved: r.singingBleedObserved,
      gate1Pass: r.passed,
    };
  }

  // Consensus across both Listener 1 and Listener 2
  const l1 = checkListener('listener-1');
  const l2 = checkListener('listener-2');
  const bothComplete = l1.passed !== null && l2.passed !== null;
  return {
    modelId,
    mixTotal: mixClips.length,
    mixScored: Math.min(l1.mixScored, l2.mixScored),
    mixPassed: Math.min(l1.mixPassed, l2.mixPassed),
    cleanTotal: cleanClips.length,
    cleanScored: Math.min(l1.cleanScored, l2.cleanScored),
    cleanPassed: Math.min(l1.cleanPassed, l2.cleanPassed),
    singingTotal: singingClips.length,
    singingScored: Math.min(l1.singingScored, l2.singingScored),
    singingBleedObserved: Math.max(l1.singingBleedObserved, l2.singingBleedObserved),
    gate1Pass: bothComplete ? Boolean(l1.passed && l2.passed) : null,
  };
}

export function hasAnyGate1Pass(
  clips: TestClipSpec[],
  evaluations: ClipEvaluation[]
): boolean {
  return GATE0_MODEL_ORDER.some(
    (id) => computeGate1Summary(clips, evaluations, id).gate1Pass === true
  );
}

export function buildGate1ClipboardReport(
  clips: TestClipSpec[],
  evaluations: ClipEvaluation[]
): string {
  const summaries = GATE0_MODEL_ORDER.map((id) => {
    const consensus = computeGate1Summary(clips, evaluations, id);
    const l1 = computeGate1Summary(clips, evaluations, id, 'listener-1');
    const l2 = computeGate1Summary(clips, evaluations, id, 'listener-2');
    return {
      model: GATE0_MODELS[id].name,
      license: GATE0_MODELS[id].license,
      role: GATE0_MODELS[id].role,
      gate1Consensus:
        consensus.gate1Pass === null
          ? 'IN_PROGRESS'
          : consensus.gate1Pass
          ? 'PASS'
          : 'FAIL',
      listener1: {
        mixesPassed: `${l1.mixPassed}/${l1.mixTotal}`,
        cleanUndamaged: `${l1.cleanPassed}/${l1.cleanTotal}`,
        singingBleedObserved: `${l1.singingBleedObserved}/${l1.singingTotal}`,
      },
      listener2: {
        mixesPassed: `${l2.mixPassed}/${l2.mixTotal}`,
        cleanUndamaged: `${l2.cleanPassed}/${l2.cleanTotal}`,
        singingBleedObserved: `${l2.singingBleedObserved}/${l2.singingTotal}`,
      },
    };
  });

  return JSON.stringify(
    {
      project: 'keep-voice-live',
      gate: 'Gate 1 Blind A/B Listening Evaluation',
      criteria: {
        mixesRequired: '>= 20/30 reduced without speech damage',
        cleanControlsRequired: '>= 9/10 undamaged',
      },
      generatedAt: new Date().toISOString(),
      summaries,
      rawEvaluationsCount: evaluations.length,
    },
    null,
    2
  );
}
