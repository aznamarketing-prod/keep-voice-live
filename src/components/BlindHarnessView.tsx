import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Check,
  Eye,
  EyeOff,
  FolderOpen,
  Pause,
  Play,
  Repeat,
  RotateCcw,
  SkipForward,
  Volume2,
} from 'lucide-react';
import {
  GATE0_MODELS,
  getBlindSlotLabel,
  getModelOrderForListener,
} from '../audio/modelsCatalog';
import { processStereoWithEngine } from '../audio/dspEngine';
import { decodeLocalAudioFile, materializeClipBuffersAsync } from '../audio/syntheticCorpus';
import type {
  ClipCategory,
  ClipEvaluation,
  Gate0ModelId,
  ListenerId,
  OnnxWeightState,
  ProcessedAudioResult,
  SingingHandling,
  SpeechIntegrity,
  TestClipSpec,
} from '../types';
import { isCleanPassed, isMixPassed } from '../utils/gate1Scoring';
import { WaveformStage } from './WaveformStage';

interface BlindHarnessViewProps {
  clips: TestClipSpec[];
  onAddPrivateClips: (newClips: TestClipSpec[]) => void;
  evaluations: ClipEvaluation[];
  onSaveEvaluation: (ev: ClipEvaluation) => void;
  activeListener: ListenerId;
  onChangeListener: (id: ListenerId) => void;
  blindMode: boolean;
  onToggleBlindMode: () => void;
  weightStates: Record<Gate0ModelId, OnnxWeightState>;
}

export const BlindHarnessView: React.FC<BlindHarnessViewProps> = ({
  clips,
  onAddPrivateClips,
  evaluations,
  onSaveEvaluation,
  activeListener,
  onChangeListener,
  blindMode,
  onToggleBlindMode,
  weightStates,
}) => {
  const modelOrder = useMemo(
    () => getModelOrderForListener(activeListener),
    [activeListener]
  );

  const [selectedModelId, setSelectedModelId] = useState<Gate0ModelId>(modelOrder[0]);
  const [selectedClipId, setSelectedClipId] = useState<string>(clips[0]?.id ?? '');
  const [categoryFilter, setCategoryFilter] = useState<'all' | ClipCategory>('all');
  const [snrFilter, setSnrFilter] = useState<'all' | 0 | 3 | 6>('all');

  // Audio playback state
  const [activeChannel, setActiveChannel] = useState<'original' | 'processed' | 'worklet'>('processed');
  const [isPlaying, setIsPlaying] = useState(false);
  const [isLooping, setIsLooping] = useState(true);
  const [currentTimeSec, setCurrentTimeSec] = useState(0);
  const [processingResult, setProcessingResult] = useState<ProcessedAudioResult | null>(null);
  const [origBuffers, setOrigBuffers] = useState<{ left: Float32Array; right: Float32Array; sampleRate: number } | null>(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [processingProgress, setProcessingProgress] = useState<{ pct: number; text: string } | null>(null);
  const [processingError, setProcessingError] = useState<string | null>(null);
  const [workletTelemetry, setWorkletTelemetry] = useState<{ avgBlockMs: number; maxBlockMs: number } | null>(null);
  const [watchdogNotice, setWatchdogNotice] = useState<string | null>(null);
  const [dropError, setDropError] = useState<string | null>(null);
  const [isDraggingOver, setIsDraggingOver] = useState(false);

  // Spike sweep controls (provisional defaults; tune defaults from 30-clip Gate 1 data)
  const [sideCutEnabled, setSideCutEnabled] = useState(true);
  const [attenuationLimit, setAttenuationLimit] = useState<number>(28);
  const [postFilterBeta, setPostFilterBeta] = useState<number>(0.02);
  // Gate 1 anti-confounding: Loudness-Match A/B defaults ON; Auto-Leveler defaults OFF as a separate variable
  const [loudnessMatchAB, setLoudnessMatchAB] = useState(true);
  const [levelerEnabled, setLevelerEnabled] = useState(false);
  const [dryBlendPct, setDryBlendPct] = useState<number>(0);

  // Draft rubric fields for active clip + model + listener
  const [draftBgReduced, setDraftBgReduced] = useState<boolean | null>(null);
  const [draftSpeech, setDraftSpeech] = useState<SpeechIntegrity | null>(null);
  const [draftSinging, setDraftSinging] = useState<SingingHandling | null>(null);
  const [draftNotes, setDraftNotes] = useState('');
  const [savedToast, setSavedToast] = useState(false);

  // Web Audio graph refs
  const audioCtxRef = useRef<AudioContext | null>(null);
  const origGainRef = useRef<GainNode | null>(null);
  const procGainRef = useRef<GainNode | null>(null);
  const workletGainRef = useRef<GainNode | null>(null);
  const workletNodeRef = useRef<AudioWorkletNode | null>(null);
  const workletLoadedRef = useRef(false);
  const origSrcRef = useRef<AudioBufferSourceNode | null>(null);
  const procSrcRef = useRef<AudioBufferSourceNode | null>(null);
  const workletSrcRef = useRef<AudioBufferSourceNode | null>(null);
  const playStartCtxTimeRef = useRef(0);
  const playOffsetRef = useRef(0);
  const rafRef = useRef<number | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Keep selected model valid when listener switches
  useEffect(() => {
    if (!modelOrder.includes(selectedModelId)) {
      setSelectedModelId(modelOrder[0]);
    }
  }, [modelOrder, selectedModelId]);

  const filteredClips = useMemo(() => {
    return clips.filter((c) => {
      if (categoryFilter !== 'all' && c.category !== categoryFilter) return false;
      if (snrFilter !== 'all' && c.snrDb !== snrFilter) return false;
      return true;
    });
  }, [clips, categoryFilter, snrFilter]);

  const selectedClip = useMemo(
    () => clips.find((c) => c.id === selectedClipId) ?? clips[0],
    [clips, selectedClipId]
  );

  const evalByClipMap = useMemo(() => {
    const map = new Map<string, ClipEvaluation>();
    for (const ev of evaluations) {
      if (ev.modelId === selectedModelId && ev.listenerId === activeListener) {
        map.set(ev.clipId, ev);
      }
    }
    return map;
  }, [evaluations, selectedModelId, activeListener]);

  // Sync draft form with stored evaluation
  useEffect(() => {
    if (!selectedClip) return;
    const existing = evalByClipMap.get(selectedClip.id);
    if (existing) {
      setDraftBgReduced(existing.backgroundReduced);
      setDraftSpeech(existing.speechIntegrity);
      setDraftSinging(existing.singingHandling);
      setDraftNotes(existing.notes);
    } else {
      setDraftBgReduced(null);
      setDraftSpeech(null);
      setDraftSinging(null);
      setDraftNotes('');
    }
  }, [selectedClip, evalByClipMap]);

  // Materialize & process active clip with active engine (real neural WASM/ONNX or Causal DSP)
  const activeWeightFile = weightStates[selectedModelId]?.fileName ?? 'none';
  const activeWeightMode = weightStates[selectedModelId]?.runtimeMode ?? 'calibrated-dsp-fallback';

  useEffect(() => {
    const controller = new AbortController();
    let cancelled = false;
    if (!selectedClip) return;

    setIsProcessing(true);
    setProcessingError(null);
    setWatchdogNotice(null);
    setProcessingProgress({ pct: 0, text: 'Preparing 48 kHz stereo buffer...' });

    const run = async () => {
      try {
        const bufs = await materializeClipBuffersAsync(selectedClip);
        if (cancelled) return;
        setOrigBuffers(bufs);

        const cacheKey = `${selectedClip.id}::${selectedModelId}::${activeWeightMode}::${activeWeightFile}::sc${sideCutEnabled ? 1 : 0}::att${attenuationLimit}::pf${postFilterBeta.toFixed(2)}::lv${levelerEnabled ? 1 : 0}::db${dryBlendPct}`;
        const res = await processStereoWithEngine(
          selectedModelId,
          bufs.left,
          bufs.right,
          bufs.sampleRate,
          {
            cacheKey,
            signal: controller.signal,
            sideCutEnabled,
            attenuationLimit,
            postFilterBeta,
            levelerEnabled,
            dryBlendPct,
            onProgress: (fraction, statusText) => {
              if (!cancelled) {
                const label = blindMode
                  ? `Running ${getBlindSlotLabel(activeListener, selectedModelId)} (${Math.round(fraction * 100)}%)...`
                  : statusText;
                setProcessingProgress({ pct: Math.round(fraction * 100), text: label });
              }
            },
          }
        );

        if (!cancelled) {
          setProcessingResult(res);
          setIsProcessing(false);
          setProcessingProgress(null);
        }
      } catch (err) {
        if (!cancelled && !(err instanceof DOMException && err.name === 'AbortError')) {
          setProcessingError(err instanceof Error ? err.message : 'Audio processing error');
          setIsProcessing(false);
          setProcessingProgress(null);
        }
      }
    };

    void run();

    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [
    selectedClip,
    selectedModelId,
    activeWeightMode,
    activeWeightFile,
    blindMode,
    activeListener,
    sideCutEnabled,
    attenuationLimit,
    postFilterBeta,
    levelerEnabled,
    dryBlendPct,
  ]);

  const stopSources = useCallback(() => {
    [origSrcRef, procSrcRef, workletSrcRef].forEach((ref) => {
      if (ref.current) {
        try {
          ref.current.stop();
          ref.current.disconnect();
        } catch {
          // ignore
        }
        ref.current = null;
      }
    });
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
  }, []);

  // Stop playback when changing clip
  useEffect(() => {
    stopSources();
    setIsPlaying(false);
    setCurrentTimeSec(0);
    playOffsetRef.current = 0;
  }, [selectedClipId, stopSources]);

  // Compute active-RMS loudness match gain so louder outputs cannot bias Gate 1 blind A/B scores
  const loudnessMatchGain = useMemo(() => {
    if (!origBuffers || !processingResult) return 1.0;
    const calcActiveRms = (a: Float32Array, b?: Float32Array) => {
      const step = 480;
      let sum = 0;
      let activeFrames = 0;
      for (let i = 0; i + step <= a.length; i += step) {
        let sq = 0;
        for (let k = 0; k < step; k++) {
          const s = b ? 0.5 * (a[i + k] + b[i + k]) : a[i + k];
          sq += s * s;
        }
        const rms = Math.sqrt(sq / step);
        if (rms > 0.01) {
          sum += sq / step;
          activeFrames++;
        }
      }
      return activeFrames > 0 ? Math.sqrt(sum / activeFrames) : 0;
    };
    const origRms = calcActiveRms(origBuffers.left, origBuffers.right);
    const procRms = calcActiveRms(processingResult.left);
    if (origRms <= 1e-5 || procRms <= 1e-5) return 1.0;
    // Clamp compensation safely within [-9 dB, +9 dB]
    return Math.max(0.355, Math.min(2.82, origRms / procRms));
  }, [origBuffers, processingResult]);

  // Update channel routing gains seamlessly
  const applyChannelGains = useCallback(
    (channel: 'original' | 'processed' | 'worklet') => {
      const ctx = audioCtxRef.current;
      if (!ctx) return;
      const now = ctx.currentTime;
      const fade = 0.015;
      const procTarget = channel === 'processed' ? (loudnessMatchAB ? loudnessMatchGain : 1) : 0;
      origGainRef.current?.gain.setTargetAtTime(channel === 'original' ? 1 : 0, now, fade);
      procGainRef.current?.gain.setTargetAtTime(procTarget, now, fade);
      workletGainRef.current?.gain.setTargetAtTime(channel === 'worklet' ? 1 : 0, now, fade);

      if (workletNodeRef.current) {
        workletNodeRef.current.port.postMessage({
          bypass: channel === 'original',
          mode: selectedModelId,
        });
      }
    },
    [selectedModelId, loudnessMatchAB, loudnessMatchGain]
  );

  useEffect(() => {
    applyChannelGains(activeChannel);
  }, [activeChannel, applyChannelGains]);

  const startPlaybackAt = useCallback(
    async (offsetSec: number) => {
      if (!origBuffers || !processingResult || !selectedClip) return;
      stopSources();

      if (!audioCtxRef.current) {
        audioCtxRef.current = new AudioContext({ sampleRate: 48000 });
      }
      const ctx = audioCtxRef.current;
      if (ctx.state === 'suspended') {
        await ctx.resume();
      }

      if (!origGainRef.current) {
        origGainRef.current = ctx.createGain();
        origGainRef.current.connect(ctx.destination);
      }
      if (!procGainRef.current) {
        procGainRef.current = ctx.createGain();
        procGainRef.current.connect(ctx.destination);
      }
      if (!workletGainRef.current) {
        workletGainRef.current = ctx.createGain();
        workletGainRef.current.connect(ctx.destination);
      }

      // Register single-thread AudioWorklet once
      if (!workletLoadedRef.current && ctx.audioWorklet) {
        try {
          await ctx.audioWorklet.addModule('/worklets/kvl-processor.js');
          const wn = new AudioWorkletNode(ctx, 'kvl-single-thread-processor', {
            numberOfInputs: 1,
            numberOfOutputs: 1,
            outputChannelCount: [2],
          });
          wn.port.onmessage = (e) => {
            if (e.data?.type === 'telemetry') {
              setWorkletTelemetry({
                avgBlockMs: e.data.avgBlockMs,
                maxBlockMs: e.data.maxBlockMs,
              });
            } else if (e.data?.type === 'watchdog-tripped') {
              setWatchdogNotice(e.data.reason || 'Silence watchdog failed safe to bypass');
            }
          };
          wn.connect(workletGainRef.current);
          workletNodeRef.current = wn;
          workletLoadedRef.current = true;
        } catch {
          // Graceful fallback if AudioWorklet unavailable
        }
      }

      const sr = origBuffers.sampleRate;
      const len = origBuffers.left.length;

      const makeStereoBuffer = (l: Float32Array, r: Float32Array) => {
        const ab = ctx.createBuffer(2, l.length, sr);
        ab.getChannelData(0).set(l);
        ab.getChannelData(1).set(r);
        return ab;
      };

      const origAb = makeStereoBuffer(origBuffers.left, origBuffers.right);
      const procAb = makeStereoBuffer(processingResult.left, processingResult.right);

      const safeOffset = Math.max(0, Math.min(offsetSec, len / sr - 0.05));

      const sOrig = ctx.createBufferSource();
      sOrig.buffer = origAb;
      sOrig.loop = isLooping;
      sOrig.connect(origGainRef.current);

      const sProc = ctx.createBufferSource();
      sProc.buffer = procAb;
      sProc.loop = isLooping;
      sProc.connect(procGainRef.current);

      let sWorklet: AudioBufferSourceNode | null = null;
      if (workletNodeRef.current) {
        sWorklet = ctx.createBufferSource();
        sWorklet.buffer = origAb;
        sWorklet.loop = isLooping;
        sWorklet.connect(workletNodeRef.current);
      }

      applyChannelGains(activeChannel);

      const startAt = ctx.currentTime + 0.015;
      playStartCtxTimeRef.current = startAt;
      playOffsetRef.current = safeOffset;

      sOrig.start(startAt, safeOffset);
      sProc.start(startAt, safeOffset);
      sWorklet?.start(startAt, safeOffset);

      origSrcRef.current = sOrig;
      procSrcRef.current = sProc;
      workletSrcRef.current = sWorklet;

      sOrig.onended = () => {
        if (!isLooping) {
          setIsPlaying(false);
          setCurrentTimeSec(0);
          playOffsetRef.current = 0;
        }
      };

      setIsPlaying(true);

      const dur = len / sr;
      const tick = () => {
        if (!audioCtxRef.current) return;
        const elapsed = audioCtxRef.current.currentTime - playStartCtxTimeRef.current;
        const pos = playOffsetRef.current + Math.max(0, elapsed);
        setCurrentTimeSec(isLooping ? pos % dur : Math.min(dur, pos));
        rafRef.current = requestAnimationFrame(tick);
      };
      rafRef.current = requestAnimationFrame(tick);
    },
    [origBuffers, processingResult, selectedClip, stopSources, isLooping, applyChannelGains, activeChannel]
  );

  const togglePlayPause = useCallback(() => {
    if (isPlaying) {
      playOffsetRef.current = currentTimeSec;
      stopSources();
      setIsPlaying(false);
    } else {
      void startPlaybackAt(currentTimeSec);
    }
  }, [isPlaying, currentTimeSec, stopSources, startPlaybackAt]);

  const handleSeek = useCallback(
    (t: number) => {
      setCurrentTimeSec(t);
      playOffsetRef.current = t;
      if (isPlaying) {
        void startPlaybackAt(t);
      }
    },
    [isPlaying, startPlaybackAt]
  );

  // Cleanup AudioContext on unmount
  useEffect(() => {
    return () => {
      stopSources();
      if (audioCtxRef.current) {
        void audioCtxRef.current.close();
        audioCtxRef.current = null;
      }
    };
  }, [stopSources]);

  const handleFiles = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setDropError(null);
    const decoded: TestClipSpec[] = [];
    for (let i = 0; i < files.length; i++) {
      try {
        const slicedClips = await decodeLocalAudioFile(files[i], clips.length + decoded.length + 1);
        decoded.push(...slicedClips);
      } catch {
        setDropError(`Could not decode ${files[i].name}. Supported: WAV, MP3, OGG, FLAC, M4A.`);
      }
    }
    if (decoded.length > 0) {
      onAddPrivateClips(decoded);
      setSelectedClipId(decoded[0].id);
    }
  };

  const canSaveDraft = useMemo(() => {
    if (!selectedClip) return false;
    if (selectedClip.category === 'clean') return draftSpeech !== null;
    if (selectedClip.category === 'singing') return draftSinging !== null;
    return draftBgReduced !== null && draftSpeech !== null;
  }, [selectedClip, draftBgReduced, draftSpeech, draftSinging]);

  const handleSaveAndAdvance = () => {
    if (!selectedClip || !canSaveDraft) return;
    onSaveEvaluation({
      clipId: selectedClip.id,
      modelId: selectedModelId,
      listenerId: activeListener,
      backgroundReduced:
        selectedClip.category === 'clean' || selectedClip.category === 'singing'
          ? null
          : draftBgReduced,
      speechIntegrity:
        selectedClip.category === 'singing' ? null : draftSpeech,
      singingHandling:
        selectedClip.category === 'singing' ? draftSinging : null,
      notes: draftNotes.trim(),
      updatedAt: new Date().toISOString(),
      evalSettings: {
        loudnessMatched: loudnessMatchAB,
        levelerEnabled,
        sideCutEnabled,
        attenuationLimit,
        postFilterBeta,
        dryBlendPct,
      },
    });
    setSavedToast(true);
    setTimeout(() => setSavedToast(false), 1400);

    // Advance to next unscored clip in filtered list
    const curIdx = filteredClips.findIndex((c) => c.id === selectedClip.id);
    const nextUnscored =
      filteredClips.slice(curIdx + 1).find((c) => !evalByClipMap.has(c.id)) ??
      filteredClips[curIdx + 1];
    if (nextUnscored) {
      setSelectedClipId(nextUnscored.id);
    }
  };

  // Keyboard shortcuts for rapid blind A/B testing
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA') return;

      if (e.code === 'Space') {
        e.preventDefault();
        togglePlayPause();
      } else if (e.key === '1') {
        setActiveChannel('original');
      } else if (e.key === '2') {
        setActiveChannel('processed');
      } else if (e.key === '3') {
        setActiveChannel('worklet');
      } else if (e.key === 'j' || e.key === 'J') {
        const idx = filteredClips.findIndex((c) => c.id === selectedClipId);
        if (idx >= 0 && idx + 1 < filteredClips.length) {
          setSelectedClipId(filteredClips[idx + 1].id);
        }
      } else if (e.key === 'k' || e.key === 'K') {
        const idx = filteredClips.findIndex((c) => c.id === selectedClipId);
        if (idx > 0) {
          setSelectedClipId(filteredClips[idx - 1].id);
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [togglePlayPause, filteredClips, selectedClipId]);

  const scoredCount = useMemo(() => {
    return clips.filter((c) => {
      const ev = evalByClipMap.get(c.id);
      if (!ev) return false;
      if (c.category === 'clean') return ev.speechIntegrity !== null;
      if (c.category === 'singing') return ev.singingHandling !== null;
      return ev.backgroundReduced !== null && ev.speechIntegrity !== null;
    }).length;
  }, [clips, evalByClipMap]);

  const formatModelTitle = (id: Gate0ModelId) => {
    if (blindMode) return getBlindSlotLabel(activeListener, id);
    return GATE0_MODELS[id].name;
  };

  const renderClipStatusText = (clip: TestClipSpec) => {
    const ev = evalByClipMap.get(clip.id);
    if (!ev) return <span className="text-slate-400">○ Pending</span>;
    if (clip.category === 'clean') {
      return isCleanPassed(ev) ? (
        <span className="text-emerald-700 font-medium">✓ Undamaged</span>
      ) : (
        <span className="text-rose-700 font-medium">✕ Damaged</span>
      );
    }
    if (clip.category === 'singing') {
      if (ev.singingHandling === 'singing-reduced') {
        return <span className="text-emerald-700 font-medium">✓ Singing Reduced</span>;
      }
      return ev.singingHandling === 'partial-bleed' ? (
        <span className="text-amber-700 font-medium">▲ Partial Bleed</span>
      ) : (
        <span className="text-rose-700 font-medium">▲ Bleed Observed</span>
      );
    }
    return isMixPassed(ev) ? (
      <span className="text-emerald-700 font-medium">✓ Pass</span>
    ) : (
      <span className="text-rose-700 font-medium">✕ Fail</span>
    );
  };

  const activeWeight = weightStates[selectedModelId];

  return (
    <div className="space-y-4">
      {/* Telemetry & Session Control Ribbon */}
      <div className="bg-white border border-slate-200 rounded-lg px-4 py-2.5 flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-4">
          <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
            {(['listener-1', 'listener-2'] as ListenerId[]).map((lid, idx) => (
              <button
                key={lid}
                type="button"
                onClick={() => onChangeListener(lid)}
                className={`px-3 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  activeListener === lid
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Listener {idx + 1}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md overflow-x-auto">
            {modelOrder.map((mid) => (
              <button
                key={mid}
                type="button"
                onClick={() => setSelectedModelId(mid)}
                className={`px-3 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  selectedModelId === mid
                    ? 'bg-blue-600 text-white'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {formatModelTitle(mid)}
              </button>
            ))}
          </div>
        </div>

        <div className="flex items-center gap-4 text-xs">
          <span className="font-mono tabular-nums text-slate-600">
            Scored: <strong className="text-slate-900">{scoredCount}</strong> / {clips.length}
          </span>
          <button
            type="button"
            onClick={onToggleBlindMode}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium border border-slate-200 rounded-md text-slate-700 hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0"
          >
            {blindMode ? <EyeOff className="w-3.5 h-3.5" /> : <Eye className="w-3.5 h-3.5" />}
            {blindMode ? 'Blind Mode Active' : 'Labels Revealed'}
          </button>
        </div>
      </div>

      {/* Asymmetric Split Console */}
      <div className="grid grid-cols-1 lg:grid-cols-[340px_1fr] gap-6 items-start">
        {/* Left Corpus & Filter Column */}
        <aside className="bg-white border border-slate-200 rounded-lg overflow-hidden flex flex-col">
          <div className="p-3 border-b border-slate-200 space-y-2.5">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-900">Gate 1 Test Corpus</h2>
              <span className="text-xs font-mono tabular-nums text-slate-500">
                {filteredClips.length} clips
              </span>
            </div>

            <div className="flex flex-wrap gap-1">
              {(
                [
                  ['all', 'All'],
                  ['mix', 'Mixes (30)'],
                  ['clean', 'Clean (10)'],
                  ['singing', 'Singing (4)'],
                  ['private', 'Private'],
                ] as Array<['all' | ClipCategory, string]>
              ).map(([cat, label]) => (
                <button
                  key={cat}
                  type="button"
                  onClick={() => setCategoryFilter(cat)}
                  className={`px-2.5 py-1 text-xs rounded font-medium transition-colors whitespace-nowrap shrink-0 ${
                    categoryFilter === cat
                      ? 'bg-slate-900 text-white'
                      : 'bg-slate-100 text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-1.5 text-xs">
              <span className="text-slate-500 shrink-0">SNR:</span>
              {(['all', 0, 3, 6] as Array<'all' | 0 | 3 | 6>).map((lvl) => (
                <button
                  key={String(lvl)}
                  type="button"
                  onClick={() => setSnrFilter(lvl)}
                  className={`px-2 py-0.5 rounded font-mono tabular-nums transition-colors whitespace-nowrap shrink-0 ${
                    snrFilter === lvl
                      ? 'bg-blue-50 text-blue-700 border border-blue-200 font-semibold'
                      : 'text-slate-600 hover:bg-slate-100'
                  }`}
                >
                  {lvl === 'all' ? 'All' : `${lvl >= 0 ? `+${lvl}` : lvl} dB`}
                </button>
              ))}
            </div>
          </div>

          {/* Scrollable Clip List */}
          <div className="max-h-[430px] overflow-y-auto divide-y divide-slate-100">
            {filteredClips.length === 0 ? (
              <div className="p-6 text-center text-xs text-slate-500">
                No clips match the active filter. Drop local audio files below or switch to All.
              </div>
            ) : (
              filteredClips.map((clip) => {
                const isSelected = clip.id === selectedClip?.id;
                return (
                  <button
                    key={clip.id}
                    type="button"
                    onClick={() => setSelectedClipId(clip.id)}
                    className={`w-full text-left px-3.5 py-2.5 transition-colors ${
                      isSelected ? 'bg-blue-50/70' : 'hover:bg-slate-50'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span
                        className={`text-xs font-medium truncate ${
                          isSelected ? 'text-blue-900' : 'text-slate-900'
                        }`}
                      >
                        {clip.title}
                      </span>
                      <span className="text-[11px] font-mono tabular-nums shrink-0">
                        {renderClipStatusText(clip)}
                      </span>
                    </div>
                    <div className="mt-1 flex items-center gap-1.5 text-[11px] text-slate-500 truncate">
                      <span>{clip.category.toUpperCase()}</span>
                      <span aria-hidden="true">·</span>
                      <span className="font-mono tabular-nums">
                        {clip.snrDb !== null ? `${clip.snrDb >= 0 ? `+${clip.snrDb}` : clip.snrDb} dB` : 'Dry'}
                      </span>
                      <span aria-hidden="true">·</span>
                      <span className="font-mono tabular-nums">{clip.durationSec.toFixed(1)}s</span>
                    </div>
                  </button>
                );
              })
            )}
          </div>

          {/* Local File Dropzone */}
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setIsDraggingOver(true);
            }}
            onDragLeave={() => setIsDraggingOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setIsDraggingOver(false);
              void handleFiles(e.dataTransfer.files);
            }}
            className={`p-3 border-t border-slate-200 transition-colors ${
              isDraggingOver ? 'bg-blue-50' : 'bg-slate-50'
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="audio/*"
              multiple
              className="hidden"
              onChange={(e) => void handleFiles(e.target.files)}
            />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="w-full py-2.5 px-3 border border-dashed border-slate-300 rounded-md bg-white hover:border-blue-400 text-xs text-slate-700 flex items-center justify-center gap-2 transition-colors"
            >
              <FolderOpen className="w-3.5 h-3.5 text-slate-500" />
              Drop private WAV/MP3/FLAC clips (100% local)
            </button>
            {dropError && (
              <p className="mt-1.5 text-[11px] text-rose-700">{dropError}</p>
            )}
          </div>
        </aside>

        {/* Main A/B Listening Stage & Blind Rubric */}
        <section className="space-y-4">
          {selectedClip && (
            <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
              {/* Clip Header & Telemetry */}
              <div className="flex flex-wrap items-start justify-between gap-4">
                <div>
                  <h1 className="text-lg font-semibold text-slate-900">
                    {selectedClip.title}
                  </h1>
                  <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-slate-500">
                    <span>{selectedClip.speechProfile}</span>
                    <span aria-hidden="true">·</span>
                    <span>{selectedClip.backgroundProfile}</span>
                    <span aria-hidden="true">·</span>
                    <span>{selectedClip.licenseNote}</span>
                  </div>
                </div>

                <div className="text-right font-mono tabular-nums text-xs text-slate-600">
                  <div>
                    Engine: <strong className="text-slate-900">{formatModelTitle(selectedModelId)}</strong>
                  </div>
                  <div className="text-[11px] text-slate-500 mt-0.5">
                    {blindMode
                      ? 'Runtime masked in blind mode'
                      : processingResult?.runtimeLabel
                      ? processingResult.runtimeLabel
                      : activeWeight.runtimeMode === 'native-libdf-wasm'
                      ? `DeepFilterNet3 libDF WASM (${activeWeight.fileName})`
                      : activeWeight.runtimeMode === 'native-onnx-wasm'
                      ? `ONNX WASM (${activeWeight.fileName})`
                      : activeWeight.runtimeMode === 'pure-causal-dsp'
                      ? 'Pure Causal M/S DSP (0.00 MB)'
                      : 'DSP Fallback (Weights Unloaded)'}
                  </div>
                </div>
              </div>

              {/* Dual-Trace Waveform */}
              {isProcessing ? (
                <div className="h-44 rounded-lg bg-slate-900 px-6 flex flex-col items-center justify-center gap-3 text-xs font-mono text-slate-200">
                  <div>{processingProgress?.text || 'Running local WASM inference...'}</div>
                  <div className="w-64 max-w-full h-1.5 rounded-full bg-slate-700 overflow-hidden">
                    <div
                      className="h-full bg-blue-500 transition-all duration-150"
                      style={{ width: `${Math.max(4, processingProgress?.pct ?? 8)}%` }}
                    />
                  </div>
                  <div className="text-[11px] text-slate-400">
                    100% local single-thread WASM · Cached immediately after first pass
                  </div>
                </div>
              ) : processingError ? (
                <div className="h-44 rounded-lg bg-rose-950/90 px-6 flex items-center justify-center text-xs font-mono text-rose-200">
                  {processingError}
                </div>
              ) : origBuffers && processingResult ? (
                <WaveformStage
                  origLeft={origBuffers.left}
                  procLeft={processingResult.left}
                  durationSec={origBuffers.left.length / origBuffers.sampleRate}
                  currentTimeSec={currentTimeSec}
                  activeChannel={activeChannel}
                  onSeek={handleSeek}
                />
              ) : (
                <div className="h-44 rounded-lg bg-slate-900 flex items-center justify-center text-xs font-mono text-slate-400">
                  Preparing 48 kHz stereo buffer...
                </div>
              )}

              {/* Transport & Seamless A/B Switcher */}
              <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={togglePlayPause}
                    disabled={isProcessing || !processingResult}
                    className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold rounded-md bg-blue-600 text-white hover:bg-blue-700 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
                  >
                    {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                    {isPlaying ? 'Pause' : 'Play'}
                  </button>

                  <button
                    type="button"
                    onClick={() => handleSeek(0)}
                    className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-md border border-slate-200 text-slate-700 hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0"
                  >
                    <RotateCcw className="w-3.5 h-3.5" />
                    Restart
                  </button>

                  <button
                    type="button"
                    onClick={() => setIsLooping((l) => !l)}
                    className={`inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-md border transition-colors whitespace-nowrap shrink-0 ${
                      isLooping
                        ? 'border-blue-200 bg-blue-50 text-blue-700'
                        : 'border-slate-200 text-slate-600 hover:bg-slate-50'
                    }`}
                  >
                    <Repeat className="w-3.5 h-3.5" />
                    Loop
                  </button>
                </div>

                {/* Instant Sample-Accurate A/B/Worklet Toggle */}
                <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
                  {(
                    [
                      ['original', '[1] Original Mix'],
                      ['processed', '[2] Filtered Output'],
                      ['worklet', '[3] Live AudioWorklet'],
                    ] as Array<['original' | 'processed' | 'worklet', string]>
                  ).map(([ch, label]) => (
                    <button
                      key={ch}
                      type="button"
                      onClick={() => setActiveChannel(ch)}
                      className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                        activeChannel === ch
                          ? 'bg-white text-slate-900 shadow-xs'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>

              {/* Gate 1 Spike Parameter Sweep & Anti-Confounding Controls */}
              <div className="space-y-2 pt-2 border-t border-slate-100 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex flex-wrap items-center gap-3">
                    <div className="flex items-center gap-1.5">
                      <span className="text-slate-500 font-medium">A/B Match:</span>
                      <button
                        type="button"
                        onClick={() => setLoudnessMatchAB((v) => !v)}
                        title="Matches [2] Filtered playback RMS to [1] Original so volume differences never confound blind Gate 1 scores."
                        className={`px-2.5 py-1 rounded border font-medium transition-colors whitespace-nowrap ${
                          loudnessMatchAB
                            ? 'border-emerald-200 bg-emerald-50 text-emerald-700'
                            : 'border-amber-200 bg-amber-50 text-amber-700'
                        }`}
                      >
                        {loudnessMatchAB
                          ? `Loudness-Matched (${(20 * Math.log10(loudnessMatchGain)).toFixed(1)} dB)`
                          : 'Unmatched (Raw Level)'}
                      </button>
                    </div>

                    <div className="flex items-center gap-1.5">
                      <span className="text-slate-500 font-medium">Auto-Level:</span>
                      <button
                        type="button"
                        onClick={() => setLevelerEnabled((v) => !v)}
                        title="Speech-gated adaptive leveler (+6 dB max). Keep OFF for baseline Gate 1 model scoring; toggle ON to score separately."
                        className={`px-2.5 py-1 rounded border font-medium transition-colors whitespace-nowrap ${
                          levelerEnabled
                            ? 'border-blue-200 bg-blue-50 text-blue-700'
                            : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50'
                        }`}
                      >
                        {levelerEnabled ? 'ON (+6 dB max)' : 'OFF (Baseline)'}
                      </button>
                    </div>

                    <div className="flex items-center gap-1.5">
                      <span className="text-slate-500 font-medium">Side-Cut:</span>
                      <button
                        type="button"
                        onClick={() => setSideCutEnabled((v) => !v)}
                        title="Causal 256-pt STFT stereo Side-Cut pre-stage. Turn OFF for stereo interviews or wide-room recordings."
                        className={`px-2.5 py-1 rounded border font-medium transition-colors whitespace-nowrap ${
                          sideCutEnabled
                            ? 'border-blue-200 bg-blue-50 text-blue-700'
                            : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50'
                        }`}
                      >
                        {sideCutEnabled ? 'ON (Stereo Music)' : 'OFF (Plain Mid)'}
                      </button>
                    </div>
                  </div>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex flex-wrap items-center gap-3">
                    <div className="flex items-center gap-1">
                      <span className="text-slate-500 font-medium mr-0.5">Atten. Sweep:</span>
                      {[18, 28, 40, 100].map((db) => (
                        <button
                          key={db}
                          type="button"
                          onClick={() => setAttenuationLimit(db)}
                          className={`px-2 py-1 rounded font-mono tabular-nums transition-colors whitespace-nowrap ${
                            attenuationLimit === db
                              ? 'bg-slate-900 text-white'
                              : 'bg-slate-100 text-slate-600 hover:text-slate-900'
                          }`}
                        >
                          {db} dB
                        </button>
                      ))}
                    </div>

                    <div className="flex items-center gap-1">
                      <span className="text-slate-500 font-medium mr-0.5">Post-Filter:</span>
                      {[0.0, 0.02, 0.05].map((beta) => (
                        <button
                          key={beta}
                          type="button"
                          onClick={() => setPostFilterBeta(beta)}
                          className={`px-2 py-1 rounded font-mono tabular-nums transition-colors whitespace-nowrap ${
                            Math.abs(postFilterBeta - beta) < 1e-6
                              ? 'bg-slate-900 text-white'
                              : 'bg-slate-100 text-slate-600 hover:text-slate-900'
                          }`}
                        >
                          {beta.toFixed(2)}
                        </button>
                      ))}
                    </div>

                    <div className="flex items-center gap-1">
                      <span className="text-slate-500 font-medium mr-0.5">Dry Blend:</span>
                      {[0, 10, 20].map((pct) => (
                        <button
                          key={pct}
                          type="button"
                          onClick={() => setDryBlendPct(pct)}
                          className={`px-2 py-1 rounded font-mono tabular-nums transition-colors whitespace-nowrap ${
                            dryBlendPct === pct
                              ? 'bg-slate-900 text-white'
                              : 'bg-slate-100 text-slate-600 hover:text-slate-900'
                          }`}
                        >
                          {pct}%
                        </button>
                      ))}
                    </div>
                  </div>

                  <span className="text-[11px] text-slate-400">
                    Gate 1: keep Auto-Level OFF for raw model scores; score ON as a separate variable
                  </span>
                </div>
              </div>

              {watchdogNotice && (
                <div className="px-3 py-2 rounded-md border border-amber-200 bg-amber-50 text-xs text-amber-800">
                  Watchdog Alert: {watchdogNotice}
                </div>
              )}

              {/* Real-time DSP / Neural Telemetry Strip */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-2 border-t border-slate-100 text-xs">
                <div>
                  <div className="text-slate-500">Frame Compute Time</div>
                  <div className="font-mono tabular-nums text-sm font-semibold text-slate-900 mt-0.5">
                    {processingResult ? `${processingResult.avgBlockMs.toFixed(2)} ms` : '—'}
                  </div>
                  <div className="text-[11px] font-mono text-slate-400">
                    {processingResult
                      ? `Hop budget: ${processingResult.frameBudgetMs.toFixed(2)} ms`
                      : 'Hop budget: —'}
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">Algorithmic Delay</div>
                  <div className="font-mono tabular-nums text-sm font-semibold text-slate-900 mt-0.5">
                    {processingResult ? `${processingResult.algorithmicLatencyMs.toFixed(1)} ms` : '—'}
                  </div>
                  <div className="text-[11px] font-mono text-slate-400">
                    Phase-aligned for A/B
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">RMS Level Delta</div>
                  <div className="font-mono tabular-nums text-sm font-semibold text-slate-900 mt-0.5">
                    {processingResult ? `${processingResult.rmsDeltaDb.toFixed(1)} dB` : '—'}
                  </div>
                  <div className="text-[11px] font-mono text-slate-400">
                    Processed vs input RMS
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">Worklet Thread Load</div>
                  <div className="font-mono tabular-nums text-sm font-semibold text-slate-900 mt-0.5">
                    {workletTelemetry ? `${workletTelemetry.avgBlockMs.toFixed(3)} ms` : 'Single-Thread Ready'}
                  </div>
                  <div className="text-[11px] font-mono text-slate-400">
                    No SharedArrayBuffer
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* Blind Scoring Rubric Panel */}
          {selectedClip && (
            <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold text-slate-900">
                    Gate 1 Blind Rubric · {selectedClip.category === 'clean' ? 'Clean Speech Control' : selectedClip.category === 'singing' ? 'Singing Boundary Observation' : 'Speech + Background Mix'}
                  </h2>
                  <p className="text-xs text-slate-500 mt-0.5">
                    Shortcuts: Space (Play/Pause) · 1/2/3 (Switch Original / Filtered / Worklet) · J/K (Next / Prev clip)
                  </p>
                </div>
                <span className="text-xs font-mono text-slate-500">
                  {activeListener === 'listener-1' ? 'Listener 1' : 'Listener 2'} · {formatModelTitle(selectedModelId)}
                </span>
              </div>

              {selectedClip.category !== 'clean' && selectedClip.category !== 'singing' && (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  <div className="space-y-2">
                    <label className="block text-xs font-medium text-slate-700">
                      1. Background music / noise reduced?
                    </label>
                    <div className="flex items-center gap-2">
                      {[
                        { val: true, label: '✓ Yes — Reduced' },
                        { val: false, label: '✕ No — Insufficient' },
                      ].map((opt) => (
                        <button
                          key={String(opt.val)}
                          type="button"
                          onClick={() => setDraftBgReduced(opt.val)}
                          className={`flex-1 py-2 px-3 text-xs font-medium rounded-md border transition-colors whitespace-nowrap ${
                            draftBgReduced === opt.val
                              ? opt.val
                                ? 'bg-emerald-50 border-emerald-300 text-emerald-800'
                                : 'bg-rose-50 border-rose-300 text-rose-800'
                              : 'border-slate-200 text-slate-700 hover:bg-slate-50'
                          }`}
                        >
                          {opt.label}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="space-y-2">
                    <label className="block text-xs font-medium text-slate-700">
                      2. Speech integrity (no robotic artifacts or dropouts)?
                    </label>
                    <div className="flex items-center gap-2">
                      {(
                        [
                          ['undamaged', '✓ Undamaged'],
                          ['minor-artifacts', '▲ Minor Artifacts'],
                          ['damaged', '✕ Damaged'],
                        ] as Array<[SpeechIntegrity, string]>
                      ).map(([val, label]) => (
                        <button
                          key={val}
                          type="button"
                          onClick={() => setDraftSpeech(val)}
                          className={`flex-1 py-2 px-2.5 text-xs font-medium rounded-md border transition-colors whitespace-nowrap ${
                            draftSpeech === val
                              ? val === 'undamaged'
                                ? 'bg-emerald-50 border-emerald-300 text-emerald-800'
                                : val === 'minor-artifacts'
                                ? 'bg-amber-50 border-amber-300 text-amber-800'
                                : 'bg-rose-50 border-rose-300 text-rose-800'
                              : 'border-slate-200 text-slate-700 hover:bg-slate-50'
                          }`}
                        >
                          {label}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              )}

              {selectedClip.category === 'clean' && (
                <div className="space-y-2">
                  <label className="block text-xs font-medium text-slate-700">
                    Clean Control Check: Is dry speech completely undamaged (no pumping, gating, or metallic shimmer)?
                  </label>
                  <div className="flex flex-wrap items-center gap-2 max-w-xl">
                    {(
                      [
                        ['undamaged', '✓ Undamaged (Gate 1 Pass)'],
                        ['minor-artifacts', '▲ Minor Artifacts (Fail)'],
                        ['damaged', '✕ Damaged (Fail)'],
                      ] as Array<[SpeechIntegrity, string]>
                    ).map(([val, label]) => (
                      <button
                        key={val}
                        type="button"
                        onClick={() => setDraftSpeech(val)}
                        className={`flex-1 py-2 px-3 text-xs font-medium rounded-md border transition-colors whitespace-nowrap ${
                          draftSpeech === val
                            ? val === 'undamaged'
                              ? 'bg-emerald-50 border-emerald-300 text-emerald-800'
                              : val === 'minor-artifacts'
                              ? 'bg-amber-50 border-amber-300 text-amber-800'
                              : 'bg-rose-50 border-rose-300 text-rose-800'
                            : 'border-slate-200 text-slate-700 hover:bg-slate-50'
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {selectedClip.category === 'singing' && (
                <div className="space-y-2">
                  <label className="block text-xs font-medium text-slate-700">
                    Singing Boundary Observation: Did background singing leak through, or was it reduced?
                  </label>
                  <div className="flex flex-wrap items-center gap-2 max-w-xl">
                    {(
                      [
                        ['bleed-observed', '▲ Bleed Observed (Leaked)'],
                        ['partial-bleed', '▲ Partial Bleed'],
                        ['singing-reduced', '✓ Singing Reduced'],
                      ] as Array<[SingingHandling, string]>
                    ).map(([val, label]) => (
                      <button
                        key={val}
                        type="button"
                        onClick={() => setDraftSinging(val)}
                        className={`flex-1 py-2 px-3 text-xs font-medium rounded-md border transition-colors whitespace-nowrap ${
                          draftSinging === val
                            ? val === 'singing-reduced'
                              ? 'bg-emerald-50 border-emerald-300 text-emerald-800'
                              : val === 'partial-bleed'
                              ? 'bg-amber-50 border-amber-300 text-amber-800'
                              : 'bg-rose-50 border-rose-300 text-rose-800'
                            : 'border-slate-200 text-slate-700 hover:bg-slate-50'
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              <div className="flex flex-col sm:flex-row sm:items-end gap-3 pt-1">
                <div className="flex-1">
                  <label className="block text-xs font-medium text-slate-600 mb-1">
                    Listener Observation Note (optional)
                  </label>
                  <input
                    type="text"
                    value={draftNotes}
                    onChange={(e) => setDraftNotes(e.target.value)}
                    placeholder="e.g. Slight plosive dulling at 1.8s or clean piano suppression..."
                    className="w-full px-3 py-2 text-xs rounded-md border border-slate-200 focus:outline-none focus:border-blue-500"
                  />
                </div>
                <button
                  type="button"
                  onClick={handleSaveAndAdvance}
                  disabled={!canSaveDraft}
                  className="inline-flex items-center justify-center gap-2 px-4 py-2 text-xs font-semibold rounded-md bg-slate-900 text-white hover:bg-slate-800 disabled:opacity-40 transition-colors whitespace-nowrap shrink-0"
                >
                  {savedToast ? <Check className="w-3.5 h-3.5" /> : <SkipForward className="w-3.5 h-3.5" />}
                  {savedToast ? 'Saved Score' : 'Save & Next Clip'}
                </button>
              </div>
            </div>
          )}

          {/* Subtle Audio Tip */}
          <div className="flex items-center gap-2 text-xs text-slate-500 px-1">
            <Volume2 className="w-3.5 h-3.5 shrink-0" />
            <span>
              All synthesis, STFT Mid/Side filtering, single-thread AudioWorklet execution, and private file decoding run 100% locally in your browser memory.
            </span>
          </div>
        </section>
      </div>
    </div>
  );
};
