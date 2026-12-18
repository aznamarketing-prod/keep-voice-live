import type { ClipCategory, TestClipSpec } from '../types';

export const CORPUS_SAMPLE_RATE = 48000;
const CLIP_DURATION_SEC = 3.6;

/** Deterministic PRNG (Mulberry32) */
function createRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

interface SpeechStyle {
  label: string;
  baseF0: number;
  syllableRateHz: number;
  formantShift: number;
  sibilanceGain: number;
}

const SPEECH_STYLES: SpeechStyle[] = [
  { label: 'Baritone Narrator (115 Hz)', baseF0: 115, syllableRateHz: 3.4, formantShift: 0.92, sibilanceGain: 0.22 },
  { label: 'Alto Conversational (185 Hz)', baseF0: 185, syllableRateHz: 4.1, formantShift: 1.05, sibilanceGain: 0.28 },
  { label: 'Soprano Presenter (228 Hz)', baseF0: 228, syllableRateHz: 4.4, formantShift: 1.14, sibilanceGain: 0.30 },
  { label: 'Tenor Podcast Host (142 Hz)', baseF0: 142, syllableRateHz: 3.8, formantShift: 0.98, sibilanceGain: 0.25 },
  { label: 'Mezzo Rapid Lecture (204 Hz)', baseF0: 204, syllableRateHz: 4.8, formantShift: 1.08, sibilanceGain: 0.27 },
];

type BackgroundKind =
  | 'piano-chords'
  | 'acoustic-guitar'
  | 'lofi-pad-bass'
  | 'strings-ambient'
  | 'cafe-babble-hiss'
  | 'street-traffic-rain'
  | 'office-hvac-keys'
  | 'rhodes-groove'
  | 'jazz-brushes-bass'
  | 'marimba-arpeggio';

const BACKGROUND_CATALOG: Array<{ kind: BackgroundKind; label: string }> = [
  { kind: 'piano-chords', label: 'Acoustic Piano Chords (Stereo)' },
  { kind: 'acoustic-guitar', label: 'Fingerpicked Acoustic Guitar' },
  { kind: 'lofi-pad-bass', label: 'Lo-Fi Warm Pad + Sub Bass' },
  { kind: 'strings-ambient', label: 'Chamber Strings Sustain' },
  { kind: 'cafe-babble-hiss', label: 'Café Chatter + Espresso Steam' },
  { kind: 'street-traffic-rain', label: 'Urban Street Traffic + Light Rain' },
  { kind: 'office-hvac-keys', label: 'Office HVAC Hum + Mechanical Keys' },
  { kind: 'rhodes-groove', label: 'Electric Rhodes Chord Progression' },
  { kind: 'jazz-brushes-bass', label: 'Jazz Snare Brushes + Upright Bass' },
  { kind: 'marimba-arpeggio', label: 'Stereo Marimba Arpeggio' },
];

const VOWEL_FORMANTS: Array<[number, number, number]> = [
  [730, 1090, 2440], // /a/
  [530, 1840, 2480], // /e/
  [270, 2290, 3010], // /i/
  [570, 840, 2410],  // /o/
  [300, 870, 2240],  // /u/
];

/** Second-order resonant biquad filter state */
function applyFormantStep(
  x: number,
  freq: number,
  bw: number,
  sr: number,
  state: Float64Array,
  offset: number
): number {
  const r = Math.exp((-Math.PI * bw) / sr);
  const w = (2 * Math.PI * freq) / sr;
  const a1 = -2 * r * Math.cos(w);
  const a2 = r * r;
  const b0 = 1 - r;
  const y = b0 * x - a1 * state[offset] - a2 * state[offset + 1];
  state[offset + 1] = state[offset];
  state[offset] = y;
  return y;
}

function synthesizeSpeechMono(
  numSamples: number,
  sr: number,
  style: SpeechStyle,
  seed: number,
  singingMode = false
): Float32Array {
  const rng = createRng(seed);
  const out = new Float32Array(numSamples);

  const syllableSamples = Math.floor(sr / (singingMode ? 1.4 : style.syllableRateHz));
  const fState = new Float64Array(6); // 3 formants x 2 delays
  let phase = 0;
  let lpNoise = 0;
  let hpNoisePrevX = 0;
  let hpNoisePrevY = 0;

  // Phrase pauses (e.g. pause around 1.4s-1.7s and 2.8s-3.05s)
  const pauseWindows = singingMode
    ? [[1.85, 2.02]]
    : [
        [1.15, 1.42],
        [2.45, 2.72],
      ];

  let currentVowel = Math.floor(rng() * VOWEL_FORMANTS.length);
  let nextVowel = (currentVowel + 1 + Math.floor(rng() * 3)) % VOWEL_FORMANTS.length;
  let syllableIdx = -1;
  let f1 = VOWEL_FORMANTS[currentVowel][0];
  let f2 = VOWEL_FORMANTS[currentVowel][1];
  let f3 = VOWEL_FORMANTS[currentVowel][2];

  // Melodic note ratios for singing mode
  const melodyRatios = [1.0, 1.122, 1.26, 1.335, 1.498, 1.335, 1.26, 1.122];

  for (let i = 0; i < numSamples; i++) {
    const t = i / sr;
    const sIdx = Math.floor(i / syllableSamples);
    if (sIdx !== syllableIdx) {
      syllableIdx = sIdx;
      currentVowel = nextVowel;
      nextVowel = Math.floor(rng() * VOWEL_FORMANTS.length);
    }

    const posInSyl = (i % syllableSamples) / syllableSamples;

    // Natural conversational pause gate
    let inPause = false;
    for (const [pStart, pEnd] of pauseWindows) {
      if (t >= pStart && t <= pEnd) {
        inPause = true;
        break;
      }
    }

    // Syllable amplitude envelope
    let env = 0;
    if (!inPause) {
      if (singingMode) {
        const atk = Math.min(1, posInSyl / 0.08);
        const rel = posInSyl > 0.86 ? Math.max(0, (1 - posInSyl) / 0.14) : 1;
        env = atk * rel;
      } else {
        // Speech syllable burst + inter-syllable dip
        const atk = Math.min(1, posInSyl / 0.09);
        const dec = posInSyl > 0.72 ? Math.max(0, (1 - posInSyl) / 0.28) : 1;
        env = atk * dec;
      }
    }

    // Pitch contour
    let f0 = style.baseF0;
    if (singingMode) {
      const noteRatio = melodyRatios[sIdx % melodyRatios.length];
      const vibrato = Math.sin(2 * Math.PI * 5.6 * t) * 0.022;
      f0 = style.baseF0 * 1.22 * noteRatio * (1 + vibrato);
    } else {
      const intonation = 1 + 0.12 * Math.sin(2 * Math.PI * 0.55 * t) - 0.08 * (t / CLIP_DURATION_SEC);
      const microJitter = (rng() - 0.5) * 0.006;
      f0 = style.baseF0 * intonation * (1 + microJitter);
    }

    // Glottal pulse train (rich harmonic buzz via soft sawtooth + spectral tilt)
    phase += f0 / sr;
    if (phase >= 1) phase -= 1;
    const glottal = (2 * phase - 1) * 0.65 + Math.sin(2 * Math.PI * phase) * 0.35;

    // Smooth formant transitions
    const target = VOWEL_FORMANTS[currentVowel];
    const blendTarget = VOWEL_FORMANTS[nextVowel];
    const morph = Math.min(1, Math.max(0, (posInSyl - 0.5) * 2));
    const tf1 = (target[0] * (1 - morph) + blendTarget[0] * morph) * style.formantShift;
    const tf2 = (target[1] * (1 - morph) + blendTarget[1] * morph) * style.formantShift;
    const tf3 = (target[2] * (1 - morph) + blendTarget[2] * morph) * style.formantShift;

    f1 += (tf1 - f1) * 0.0025;
    f2 += (tf2 - f2) * 0.0025;
    f3 += (tf3 - f3) * 0.0025;

    // Parallel/cascade formant shaping
    const y1 = applyFormantStep(glottal, f1, 75, sr, fState, 0);
    const y2 = applyFormantStep(glottal, f2, 110, sr, fState, 2);
    const y3 = applyFormantStep(glottal, f3, 160, sr, fState, 4);
    const voiced = (y1 * 0.58 + y2 * 0.32 + y3 * 0.14) * env;

    // Unvoiced consonant fricative burst (/s/, /t/) at syllable onset in speech mode
    const white = rng() * 2 - 1;
    hpNoisePrevY = 0.78 * (hpNoisePrevY + white - hpNoisePrevX);
    hpNoisePrevX = white;
    lpNoise = lpNoise * 0.5 + hpNoisePrevY * 0.5;

    const fricativeEnv =
      !singingMode && !inPause && posInSyl < 0.13 && sIdx % 2 === 0
        ? Math.sin((posInSyl / 0.13) * Math.PI) * style.sibilanceGain
        : 0;

    out[i] = voiced * 0.75 + lpNoise * fricativeEnv;
  }

  return normalizeRms(out, 0.16);
}

function synthesizeBackgroundStereo(
  numSamples: number,
  sr: number,
  kind: BackgroundKind,
  seed: number
): { left: Float32Array; right: Float32Array } {
  const rng = createRng(seed + 9173);
  const left = new Float32Array(numSamples);
  const right = new Float32Array(numSamples);

  const chordFreqs = [
    [220.0, 261.63, 329.63, 392.0], // Am7
    [174.61, 220.0, 261.63, 349.23], // Fmaj7
    [196.0, 246.94, 293.66, 392.0], // G6
    [164.81, 196.0, 246.94, 329.63], // Em7
  ];

  // Pink noise filter accumulators per channel
  let b0L = 0, b1L = 0, b2L = 0;
  let b0R = 0, b1R = 0, b2R = 0;

  for (let i = 0; i < numSamples; i++) {
    const t = i / sr;
    const chordIdx = Math.floor(t / 0.9) % chordFreqs.length;
    const localT = t % 0.9;
    const chord = chordFreqs[chordIdx];

    let sL = 0;
    let sR = 0;

    if (kind === 'piano-chords' || kind === 'rhodes-groove') {
      const decay = Math.exp(-localT * (kind === 'piano-chords' ? 2.6 : 1.7));
      const attack = Math.min(1, localT / 0.012);
      const env = attack * decay;
      chord.forEach((f, idx) => {
        const harmonic =
          Math.sin(2 * Math.PI * f * t) +
          (kind === 'piano-chords' ? 0.32 * Math.sin(2 * Math.PI * f * 2 * t) * Math.exp(-localT * 4) : 0.12 * Math.sin(2 * Math.PI * f * 3 * t));
        const pan = (idx / (chord.length - 1)) * 0.8 - 0.4; // spread stereo
        sL += harmonic * env * (0.5 - pan * 0.45);
        sR += harmonic * env * (0.5 + pan * 0.45);
      });
    } else if (kind === 'acoustic-guitar' || kind === 'marimba-arpeggio') {
      const stepDur = 0.225;
      const noteIdx = Math.floor(t / stepDur) % 4;
      const nt = t % stepDur;
      const f = chord[noteIdx] * (kind === 'marimba-arpeggio' ? 2 : 1);
      const env = Math.min(1, nt / 0.005) * Math.exp(-nt * (kind === 'marimba-arpeggio' ? 11 : 7));
      const tone =
        Math.sin(2 * Math.PI * f * t) +
        0.4 * Math.sin(2 * Math.PI * f * 2 * t) * Math.exp(-nt * 12) +
        0.18 * Math.sin(2 * Math.PI * f * 3 * t) * Math.exp(-nt * 16);
      const pan = noteIdx % 2 === 0 ? -0.55 : 0.55;
      sL = tone * env * (0.5 - pan * 0.45);
      sR = tone * env * (0.5 + pan * 0.45);
    } else if (kind === 'lofi-pad-bass' || kind === 'strings-ambient') {
      const bassF = chord[0] * 0.5;
      const bass = Math.sin(2 * Math.PI * bassF * t) * 0.42;
      let padL = 0;
      let padR = 0;
      chord.forEach((f, idx) => {
        const detune = idx % 2 === 0 ? 1.003 : 0.997;
        const v1 = Math.sin(2 * Math.PI * f * detune * t);
        const v2 = Math.sin(2 * Math.PI * f * (2 - detune) * t);
        padL += v1 * 0.24 + v2 * 0.08;
        padR += v2 * 0.24 + v1 * 0.08;
      });
      sL = bass * 0.4 + padL;
      sR = bass * 0.4 + padR;
    } else if (kind === 'jazz-brushes-bass') {
      const bassF = chord[Math.floor(t / 0.45) % 4] * 0.5;
      const beatT = t % 0.45;
      const bass = Math.sin(2 * Math.PI * bassF * t) * Math.exp(-beatT * 3.5) * 0.6;
      const brushEnv = 0.25 + 0.75 * Math.exp(-((t % 0.3) * 14));
      const nL = (rng() * 2 - 1) * brushEnv * 0.35;
      const nR = (rng() * 2 - 1) * brushEnv * 0.35;
      sL = bass + nL;
      sR = bass + nR;
    } else {
      // Ambient environmental noise (cafe, street, office HVAC)
      const wL = rng() * 2 - 1;
      const wR = rng() * 2 - 1;
      b0L = 0.997 * b0L + wL * 0.029;
      b1L = 0.985 * b1L + wL * 0.032;
      b2L = 0.950 * b2L + wL * 0.048;

      b0R = 0.997 * b0R + wR * 0.029;
      b1R = 0.985 * b1R + wR * 0.032;
      b2R = 0.950 * b2R + wR * 0.048;

      const pinkL = (b0L + b1L + b2L + wL * 0.08) * 1.4;
      const pinkR = (b0R + b1R + b2R + wR * 0.08) * 1.4;

      if (kind === 'office-hvac-keys') {
        const hum = Math.sin(2 * Math.PI * 120 * t) * 0.16 + Math.sin(2 * Math.PI * 60 * t) * 0.18;
        const keyClick = (i % 7900 < 90 ? (rng() * 2 - 1) * 0.45 : 0);
        sL = pinkL * 0.4 + hum + keyClick;
        sR = pinkR * 0.4 + hum + keyClick * 0.6;
      } else if (kind === 'cafe-babble-hiss') {
        const mod = 0.6 + 0.4 * Math.sin(2 * Math.PI * 2.1 * t) * Math.sin(2 * Math.PI * 0.7 * t);
        const babble = Math.sin(2 * Math.PI * 310 * t + Math.sin(2 * Math.PI * 3.4 * t)) * 0.14 * mod;
        sL = pinkL * (0.6 + 0.3 * mod) + babble;
        sR = pinkR * (0.6 + 0.3 * Math.cos(2 * Math.PI * 1.4 * t)) + babble * 0.7;
      } else {
        // street-traffic-rain
        const rumble = Math.sin(2 * Math.PI * 78 * t + 0.5 * Math.sin(2 * Math.PI * 0.4 * t)) * 0.28;
        sL = pinkL * 0.75 + rumble;
        sR = pinkR * 0.75 + rumble * 0.85;
      }
    }

    left[i] = sL;
    right[i] = sR;
  }

  return { left, right };
}

function computeRms(buf: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < buf.length; i++) sum += buf[i] * buf[i];
  return Math.sqrt(sum / Math.max(1, buf.length));
}

function normalizeRms(buf: Float32Array, targetRms: number): Float32Array {
  const rms = computeRms(buf);
  if (rms < 1e-8) return buf;
  const scale = targetRms / rms;
  const out = new Float32Array(buf.length);
  for (let i = 0; i < buf.length; i++) out[i] = buf[i] * scale;
  return out;
}

export function buildGate1CorpusSpecs(): TestClipSpec[] {
  const specs: TestClipSpec[] = [];
  const snrLevels: Array<0 | 3 | 6> = [0, 3, 6];

  // 30 speech + instrumental/noise mixes (10 at 0 dB, 10 at +3 dB, 10 at +6 dB)
  let index = 1;
  for (let snrIdx = 0; snrIdx < snrLevels.length; snrIdx++) {
    const snrDb = snrLevels[snrIdx];
    for (let j = 0; j < 10; j++) {
      const style = SPEECH_STYLES[(j + snrIdx) % SPEECH_STYLES.length];
      const bg = BACKGROUND_CATALOG[j % BACKGROUND_CATALOG.length];
      specs.push({
        id: `mix-${snrDb}db-${String(j + 1).padStart(2, '0')}`,
        index: index++,
        title: `Mix ${String(index - 1).padStart(2, '0')} · ${bg.label.split(' (')[0]} (${snrDb >= 0 ? `+${snrDb}` : snrDb} dB)`,
        category: 'mix',
        snrDb,
        speechProfile: style.label,
        backgroundProfile: bg.label,
        licenseNote: 'Procedural Formant + Oscillator Mix (Synthetic)',
        durationSec: CLIP_DURATION_SEC,
        seed: 1000 + snrIdx * 100 + j * 13,
      });
    }
  }

  // 10 clean speech controls
  for (let k = 0; k < 10; k++) {
    const style = SPEECH_STYLES[k % SPEECH_STYLES.length];
    specs.push({
      id: `clean-${String(k + 1).padStart(2, '0')}`,
      index: index++,
      title: `Clean Control ${String(k + 1).padStart(2, '0')} · ${style.label.split(' (')[0]}`,
      category: 'clean',
      snrDb: null,
      speechProfile: style.label,
      backgroundProfile: 'Zero Background (Dry Control)',
      licenseNote: 'Procedural Formant Control (Synthetic)',
      durationSec: CLIP_DURATION_SEC,
      seed: 4000 + k * 29,
    });
  }

  // 4 singing boundary clips
  const singingConfigs = [
    { style: SPEECH_STYLES[2], bg: 'A Cappella Vibrato Vocal (No Accompaniment)', bgKind: null },
    { style: SPEECH_STYLES[1], bg: 'Sustained Melodic Vocal + Piano Chords (+3 dB)', bgKind: 'piano-chords' as BackgroundKind },
    { style: SPEECH_STYLES[0], bg: 'Baritone Melody + Acoustic Guitar (+3 dB)', bgKind: 'acoustic-guitar' as BackgroundKind },
    { style: SPEECH_STYLES[4], bg: 'Expressive Soprano Hold + Strings Pad (+6 dB)', bgKind: 'strings-ambient' as BackgroundKind },
  ];

  singingConfigs.forEach((cfg, idx) => {
    specs.push({
      id: `singing-${String(idx + 1).padStart(2, '0')}`,
      index: index++,
      title: `Singing Boundary ${String(idx + 1).padStart(2, '0')} · ${cfg.bg.split(' (')[0]}`,
      category: 'singing',
      snrDb: idx === 0 ? null : idx === 3 ? 6 : 3,
      speechProfile: `${cfg.style.label} (Vibrato Singing)`,
      backgroundProfile: cfg.bg,
      licenseNote: 'Procedural Vibrato Boundary (Synthetic)',
      durationSec: CLIP_DURATION_SEC,
      seed: 7000 + idx * 41,
    });
  });

  return specs;
}

const bufferCache = new Map<string, { left: Float32Array; right: Float32Array; sampleRate: number }>();

export async function materializeClipBuffersAsync(clip: TestClipSpec): Promise<{
  left: Float32Array;
  right: Float32Array;
  sampleRate: number;
}> {
  return materializeClipBuffers(clip);
}

export function materializeClipBuffers(clip: TestClipSpec): {
  left: Float32Array;
  right: Float32Array;
  sampleRate: number;
} {
  if (clip.left && clip.right && clip.sampleRate) {
    return { left: clip.left, right: clip.right, sampleRate: clip.sampleRate };
  }
  const cached = bufferCache.get(clip.id);
  if (cached) return cached;

  const sr = CORPUS_SAMPLE_RATE;
  const numSamples = Math.floor(clip.durationSec * sr);

  if (clip.category === 'clean') {
    const idx = parseInt(clip.id.split('-')[1] || '1', 10) - 1;
    const style = SPEECH_STYLES[idx % SPEECH_STYLES.length];
    const mono = synthesizeSpeechMono(numSamples, sr, style, clip.seed, false);
    const result = { left: mono, right: new Float32Array(mono), sampleRate: sr };
    bufferCache.set(clip.id, result);
    return result;
  }

  if (clip.category === 'singing') {
    const idx = parseInt(clip.id.split('-')[1] || '1', 10) - 1;
    const styles = [SPEECH_STYLES[2], SPEECH_STYLES[1], SPEECH_STYLES[0], SPEECH_STYLES[4]];
    const bgKinds: Array<BackgroundKind | null> = [null, 'piano-chords', 'acoustic-guitar', 'strings-ambient'];
    const style = styles[idx % styles.length];
    const speechMono = synthesizeSpeechMono(numSamples, sr, style, clip.seed, true);
    const bgKind = bgKinds[idx % bgKinds.length];

    if (!bgKind) {
      const result = { left: speechMono, right: new Float32Array(speechMono), sampleRate: sr };
      bufferCache.set(clip.id, result);
      return result;
    }

    const bg = synthesizeBackgroundStereo(numSamples, sr, bgKind, clip.seed);
    const targetSnr = clip.snrDb ?? 3;
    const mixed = mixWithSnr(speechMono, bg.left, bg.right, targetSnr);
    const result = { ...mixed, sampleRate: sr };
    bufferCache.set(clip.id, result);
    return result;
  }

  // Mix clip
  const parts = clip.id.split('-');
  const clipNum = parseInt(parts[2] || '1', 10) - 1;
  const snrDb = clip.snrDb ?? 0;
  const snrOffset = snrDb === 0 ? 0 : snrDb === 3 ? 1 : 2;
  const style = SPEECH_STYLES[(clipNum + snrOffset) % SPEECH_STYLES.length];
  const bg = BACKGROUND_CATALOG[clipNum % BACKGROUND_CATALOG.length];

  const speechMono = synthesizeSpeechMono(numSamples, sr, style, clip.seed, false);
  const bgStereo = synthesizeBackgroundStereo(numSamples, sr, bg.kind, clip.seed);
  const mixed = mixWithSnr(speechMono, bgStereo.left, bgStereo.right, snrDb);
  const result = { ...mixed, sampleRate: sr };
  bufferCache.set(clip.id, result);
  return result;
}

function mixWithSnr(
  speechMono: Float32Array,
  bgL: Float32Array,
  bgR: Float32Array,
  snrDb: number
): { left: Float32Array; right: Float32Array } {
  const speechRms = computeRms(speechMono);
  const bgMono = new Float32Array(bgL.length);
  for (let i = 0; i < bgL.length; i++) {
    bgMono[i] = 0.5 * (bgL[i] + bgR[i]);
  }
  const bgRms = Math.max(1e-6, Math.sqrt(0.5 * (computeRms(bgL) ** 2 + computeRms(bgR) ** 2)));
  const desiredBgRms = speechRms / Math.pow(10, snrDb / 20);
  const bgGain = desiredBgRms / bgRms;

  const left = new Float32Array(speechMono.length);
  const right = new Float32Array(speechMono.length);
  let peak = 0;
  for (let i = 0; i < speechMono.length; i++) {
    const l = speechMono[i] + bgL[i] * bgGain;
    const r = speechMono[i] + bgR[i] * bgGain;
    left[i] = l;
    right[i] = r;
    const aL = Math.abs(l);
    const aR = Math.abs(r);
    if (aL > peak) peak = aL;
    if (aR > peak) peak = aR;
  }

  if (peak > 0.89) {
    const norm = 0.89 / peak;
    for (let i = 0; i < left.length; i++) {
      left[i] *= norm;
      right[i] *= norm;
    }
  }

  return { left, right };
}

function resampleLinear(input: Float32Array, fromRate: number, toRate: number): Float32Array {
  if (fromRate === toRate) return input;
  const ratio = fromRate / toRate;
  const outLen = Math.max(1, Math.floor(input.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const srcPos = i * ratio;
    const idx = Math.floor(srcPos);
    const frac = srcPos - idx;
    const s0 = input[Math.min(idx, input.length - 1)];
    const s1 = input[Math.min(idx + 1, input.length - 1)];
    out[i] = s0 + (s1 - s0) * frac;
  }
  return out;
}

function formatTimestamp(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${String(s).padStart(2, '0')}`;
}

/**
 * Decodes a user's local audio file 100% in browser memory (never uploaded or stored in git).
 * For files longer than 25 seconds, automatically slices 4 practical 12-second excerpts
 * so single-thread neural WASM models process each excerpt quickly for rapid A/B listening.
 */
export async function decodeLocalAudioFile(file: File, nextIndex: number): Promise<TestClipSpec[]> {
  const arrayBuffer = await file.arrayBuffer();
  const ctx = new AudioContext();
  try {
    const decoded = await ctx.decodeAudioData(arrayBuffer);
    const rawL = decoded.getChannelData(0);
    const rawR = decoded.numberOfChannels > 1 ? decoded.getChannelData(1) : rawL;
    const left = resampleLinear(rawL, decoded.sampleRate, CORPUS_SAMPLE_RATE);
    const right = resampleLinear(rawR, decoded.sampleRate, CORPUS_SAMPLE_RATE);
    const totalSec = left.length / CORPUS_SAMPLE_RATE;
    const baseName = file.name.replace(/\.[^.]+$/, '');

    if (totalSec <= 25) {
      return [
        {
          id: `private-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          index: nextIndex,
          title: file.name,
          category: 'private' as ClipCategory,
          snrDb: null,
          speechProfile: 'User Private Audio File',
          backgroundProfile: `${decoded.numberOfChannels}ch · ${decoded.sampleRate} Hz -> 48 kHz local decode`,
          licenseNote: 'Browser-Local Only (Never Uploaded)',
          durationSec: totalSec,
          seed: 0,
          isPrivate: true,
          left,
          right,
          sampleRate: CORPUS_SAMPLE_RATE,
        },
      ];
    }

    // Long file: slice 4 representative 12-second excerpts strictly in browser memory
    const excerptLenSec = 12;
    const windows: Array<{ label: string; startSec: number }> = [
      { label: 'Early Segment', startSec: Math.min(28, Math.max(0, totalSec * 0.12)) },
      { label: 'Mid Segment', startSec: Math.max(0, totalSec * 0.35) },
      { label: 'Late Segment', startSec: Math.max(0, totalSec * 0.65) },
      { label: 'Intro Segment', startSec: Math.min(2, Math.max(0, totalSec - excerptLenSec)) },
    ];

    return windows.map((w, idx) => {
      const startSec = Math.min(w.startSec, Math.max(0, totalSec - excerptLenSec));
      const endSec = Math.min(totalSec, startSec + excerptLenSec);
      const startSample = Math.floor(startSec * CORPUS_SAMPLE_RATE);
      const endSample = Math.floor(endSec * CORPUS_SAMPLE_RATE);
      const segL = left.slice(startSample, endSample);
      const segR = right.slice(startSample, endSample);

      return {
        id: `private-${Date.now()}-${idx}-${Math.random().toString(36).slice(2, 6)}`,
        index: nextIndex + idx,
        title: `${baseName} · ${w.label} (${formatTimestamp(startSec)}–${formatTimestamp(endSec)})`,
        category: 'private' as ClipCategory,
        snrDb: null,
        speechProfile: 'User Private Audio Excerpt',
        backgroundProfile: `${decoded.numberOfChannels}ch · ${decoded.sampleRate} Hz -> 48 kHz local decode`,
        licenseNote: 'Browser-Local Only (Never Uploaded)',
        durationSec: segL.length / CORPUS_SAMPLE_RATE,
        seed: 0,
        isPrivate: true,
        left: segL,
        right: segR,
        sampleRate: CORPUS_SAMPLE_RATE,
      };
    });
  } finally {
    await ctx.close();
  }
}
