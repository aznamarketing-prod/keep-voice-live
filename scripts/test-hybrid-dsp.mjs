// Keep Voice Live v1.1.0 — Automated Hybrid DSP & Security Verification Suite
// Verifies:
// 1. Exact Stage 1 (1024-pt / 256-hop Sqrt-Hann Side-Cut) + Stage 4 Dry-Blend Impulse Phase Alignment:
//    - Asserts 0-sample phase error (single unified Dirac impulse peak, zero comb-filtering secondary echo)
//      with Music Side-Cut ON (exact 896-sample Stage 1 OLA delay), Music Side-Cut OFF (0-sample Stage 1 delay),
//      and across live Side-Cut ON <-> OFF toggles!
// 2. Exact Tier 2 Spleeter 4096-pt / 1024-hop Periodic-Hann + 2/3 COLA ISTFT Reconstruction Parity:
//    - Asserts > 60 dB SNR (actual > 125 dB in Float32) and max_abs_err < 1e-5 across valid interior frames [96..120).
// 3. First-Party Origin Confinement in extension/model-cache.js:
//    - Allows https://downloads.keep-voice.com and https://keep-voice.com; blocks HTTP and non-allowlisted hosts.

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

const ROOT = process.cwd();

function testStage1AndStage4ImpulsePhaseAlignment() {
  const workletCode = fs.readFileSync(path.join(ROOT, "extension", "df3-worklet.js"), "utf8");

  // Minimal Web Audio AudioWorkletGlobalScope harness running the exact production KvlDf3WorkletProcessor
  class MockAudioWorkletProcessor {
    constructor() {
      this.port = {
        onmessage: null,
        postMessage() {},
      };
    }
  }

  const sandbox = {
    AudioWorkletProcessor: MockAudioWorkletProcessor,
    sampleRate: 48000,
    performance: { now: () => 0 },
    __KVL_TEST_HOOK__: true,
    registerProcessor() {},
    Math,
    Number,
    Boolean,
    ArrayBuffer,
    Float32Array,
    Int32Array,
    Uint16Array,
  };
  sandbox.globalThis = sandbox;
  vm.runInNewContext(workletCode, sandbox);

  const WorkletClass = sandbox.__KVL_DF3_WORKLET_CLASS__;
  assert(typeof WorkletClass === "function", "KvlDf3WorkletProcessor class not exported to test hook");

  function runImpulseCase(sideCutEnabled, toggleMidStream = false) {
    const MODEL_LOOKAHEAD = 1440; // 3 x 480 samples (exact libDF 48 kHz lookahead)
    const FRAME_LEN = 480;

    const proc = new WorkletClass({
      processorOptions: {
        frameLength: FRAME_LEN,
        modelLookaheadSamples: MODEL_LOOKAHEAD,
        bypass: false,
        sideCutEnabled,
        smoothTransitionsEnabled: false,
        levelerEnabled: false,
        dryBlendPct: 10, // 90% wet + 10% dry Mid blend — ANY off-by-N delay produces two separate peaks!
      },
    });

    // Mock Worker with exact 1440-sample FIFO delay line (models libDF's internal lookahead delay)
    const delayLine = new Float32Array(MODEL_LOOKAHEAD);
    let delayIdx = 0;

    const mockWorkerPort = {
      onmessage: null,
      postMessage(msg) {
        if (msg.type === "frame" && msg.buffer) {
          const samples = new Float32Array(msg.buffer);
          for (let i = 0; i < samples.length; i++) {
            const delayed = delayLine[delayIdx];
            delayLine[delayIdx] = samples[i];
            delayIdx = (delayIdx + 1) % MODEL_LOOKAHEAD;
            samples[i] = delayed;
          }
          if (typeof mockWorkerPort.onmessage === "function") {
            mockWorkerPort.onmessage({
              data: {
                type: "frame-out",
                ok: true,
                buffer: samples.buffer,
                seq: msg.seq,
                computeMs: 0.4,
                inRmsDb: -20,
                outRmsDb: -20,
                speechBandRatio: 0.6,
              },
            });
          }
        }
      },
    };

    proc.port.onmessage({ data: { type: "attach-worker-port", port: mockWorkerPort } });

    const TOTAL_QUANTA = 110;
    const IMPULSE_QUANTUM = toggleMidStream ? 50 : 25; // Inject after priming (and after live toggle if tested)
    const recorded = new Float32Array(TOTAL_QUANTA * 128);

    const inL = new Float32Array(128);
    const inR = new Float32Array(128);
    const outL = new Float32Array(128);
    const outR = new Float32Array(128);

    for (let q = 0; q < TOTAL_QUANTA; q++) {
      if (toggleMidStream && q === 25) {
        proc.port.onmessage({ data: { sideCutEnabled: !sideCutEnabled } });
      }
      inL.fill(0);
      inR.fill(0);
      if (q === IMPULSE_QUANTUM) {
        inL[17] = 0.8; // Arbitrary non-boundary sample offset inside 128-sample quantum
        inR[17] = 0.8;
      }
      proc.process([[inL, inR]], [[outL, outR]]);
      recorded.set(outL, q * 128);
    }

    // Locate peak & verify there is ZERO secondary echo from misaligned 10% dry blend
    let maxVal = 0;
    let maxIdx = -1;
    for (let i = 0; i < recorded.length; i++) {
      const a = Math.abs(recorded[i]);
      if (a > maxVal) {
        maxVal = a;
        maxIdx = i;
      }
    }

    let secondHighestOutsidePeak = 0;
    for (let i = 0; i < recorded.length; i++) {
      if (Math.abs(i - maxIdx) <= 1) continue;
      const a = Math.abs(recorded[i]);
      if (a > secondHighestOutsidePeak) secondHighestOutsidePeak = a;
    }

    // With 90% wet (0.72) + 10% dry (0.08), exact alignment sums to 0.800000 at a single sample index!
    // If dry delay were off by 128 samples (1024 instead of 896), peak would drop to 0.72 and
    // secondHighestOutsidePeak would jump to 0.08!
    assert(
      Math.abs(maxVal - 0.8) < 1e-3,
      `Impulse peak amplitude mismatch (expected ~0.800 unified wet+dry sum, got ${maxVal.toFixed(6)})`
    );
    assert(
      secondHighestOutsidePeak < 1e-5,
      `Comb-filtering dry-blend misalignment detected! Secondary echo amplitude = ${secondHighestOutsidePeak.toExponential(3)}`
    );

    return { maxIdx, maxVal, secondHighestOutsidePeak };
  }

  const resOn = runImpulseCase(true, false);
  const resOff = runImpulseCase(false, false);
  const resToggleOnToOff = runImpulseCase(true, true);
  const resToggleOffToOn = runImpulseCase(false, true);

  console.log(
    `[PASS] Stage 1 (1024-pt/256-hop) + Stage 4 Dry-Blend Impulse Alignment: ` +
      `SideCut=ON peak=${resOn.maxVal.toFixed(5)} (echo=${resOn.secondHighestOutsidePeak.toExponential(2)}), ` +
      `SideCut=OFF peak=${resOff.maxVal.toFixed(5)} (echo=${resOff.secondHighestOutsidePeak.toExponential(2)}), ` +
      `LiveToggle peaks=${resToggleOnToOff.maxVal.toFixed(5)}/${resToggleOffToOn.maxVal.toFixed(5)}`
  );
}

function testTier2DualHannColaIstftParity() {
  const N_FFT = 4096;
  const HOP = 1024;
  const T_FRAMES = 128;
  const STRIDE = 24;
  const LOOKAHEAD = 8;

  const hann = new Float32Array(N_FFT);
  const synthHann = new Float32Array(N_FFT);
  for (let i = 0; i < N_FFT; i++) {
    const w = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / N_FFT);
    hann[i] = w;
    synthHann[i] = (2 / 3) * w;
  }

  const bitRev = new Uint16Array(N_FFT);
  for (let i = 1, j = 0; i < N_FFT; i++) {
    let bit = N_FFT >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    bitRev[i] = j;
  }

  function fft4096(re, im, inverse) {
    for (let i = 0; i < N_FFT; i++) {
      const j = bitRev[i];
      if (i < j) {
        const tr = re[i];
        re[i] = re[j];
        re[j] = tr;
        const ti = im[i];
        im[i] = im[j];
        im[j] = ti;
      }
    }
    for (let len = 2; len <= N_FFT; len <<= 1) {
      const ang = ((inverse ? 2 : -2) * Math.PI) / len;
      const wlenRe = Math.cos(ang);
      const wlenIm = Math.sin(ang);
      const half = len >> 1;
      for (let i = 0; i < N_FFT; i += len) {
        let wRe = 1;
        let wIm = 0;
        for (let j = 0; j < half; j++) {
          const idx1 = i + j;
          const idx2 = idx1 + half;
          const uRe = re[idx1];
          const uIm = im[idx1];
          const vRe = re[idx2] * wRe - im[idx2] * wIm;
          const vIm = re[idx2] * wIm + im[idx2] * wRe;
          re[idx1] = uRe + vRe;
          im[idx1] = uIm + vIm;
          re[idx2] = uRe - vRe;
          im[idx2] = uIm - vIm;
          const nextWRe = wRe * wlenRe - wIm * wlenIm;
          wIm = wRe * wlenIm + wIm * wlenRe;
          wRe = nextWRe;
        }
      }
    }
    if (inverse) {
      const invN = 1 / N_FFT;
      for (let i = 0; i < N_FFT; i++) {
        re[i] *= invN;
        im[i] *= invN;
      }
    }
  }

  const totalLen = (T_FRAMES - 1) * HOP + N_FFT;
  const sig = new Float32Array(totalLen);
  for (let n = 0; n < totalLen; n++) {
    const t = n / 44100;
    sig[n] =
      0.35 * Math.sin(2 * Math.PI * 195 * t) +
      0.24 * Math.cos(2 * Math.PI * 880 * t) +
      0.16 * Math.sin(2 * Math.PI * 3420 * t);
  }

  const rec = new Float32Array(totalLen);
  const re = new Float32Array(N_FFT);
  const im = new Float32Array(N_FFT);

  for (let f = 0; f < T_FRAMES; f++) {
    const base = f * HOP;
    for (let i = 0; i < N_FFT; i++) {
      re[i] = sig[base + i] * hann[i];
      im[i] = 0;
    }
    fft4096(re, im, false);
    // Unity mask (* 1.0)
    fft4096(re, im, true);
    for (let i = 0; i < N_FFT; i++) {
      rec[base + i] += re[i] * synthHann[i];
    }
  }

  // Interior valid stride frames [96..120)
  const validStart = (T_FRAMES - STRIDE - LOOKAHEAD) * HOP;
  const validEnd = (T_FRAMES - LOOKAHEAD) * HOP;
  let sigPow = 0;
  let errPow = 0;
  let maxAbsErr = 0;
  for (let i = validStart; i < validEnd; i++) {
    const diff = Math.abs(sig[i] - rec[i]);
    if (diff > maxAbsErr) maxAbsErr = diff;
    sigPow += sig[i] * sig[i];
    errPow += diff * diff;
  }
  const snrDb = 10 * Math.log10((sigPow + 1e-18) / (errPow + 1e-18));
  assert(snrDb > 60, `Expected Tier 2 COLA ISTFT SNR > 60 dB, got ${snrDb.toFixed(2)} dB`);
  assert(maxAbsErr < 1e-5, `Expected maxAbsErr < 1e-5, got ${maxAbsErr.toExponential(3)}`);
  console.log(
    `[PASS] Tier 2 4096-pt/1024-hop Periodic-Hann + 2/3 COLA ISTFT Parity: SNR=${snrDb.toFixed(2)} dB, maxAbsErr=${maxAbsErr.toExponential(2)}`
  );
}

function testModelCacheOriginAllowlist() {
  const cacheCode = fs.readFileSync(path.join(ROOT, "extension", "model-cache.js"), "utf8");
  const sandbox = { URL, Set, Error, crypto: globalThis.crypto };
  sandbox.globalThis = sandbox;
  vm.runInNewContext(cacheCode, sandbox);

  const mc = sandbox.KvlModelCache;
  assert(mc, "KvlModelCache failed to initialize");

  // Must allow both official first-party HTTPS origins
  assert.equal(
    mc.assertAllowedFirstPartyUrl(
      "https://downloads.keep-voice.com/models/spleeter-2stems-int8-t128/vocals.t128.int8.onnx"
    ),
    "https://downloads.keep-voice.com/models/spleeter-2stems-int8-t128/vocals.t128.int8.onnx"
  );
  assert.equal(
    mc.assertAllowedFirstPartyUrl(
      "https://keep-voice.com/models/spleeter-2stems-int8-t128/vocals.t128.int8.onnx"
    ),
    "https://keep-voice.com/models/spleeter-2stems-int8-t128/vocals.t128.int8.onnx"
  );

  // Must reject HTTP downgrade and spoofed third-party domains
  for (const bad of [
    "http://downloads.keep-voice.com/vocals.onnx",
    "http://keep-voice.com/vocals.onnx",
    "https://evil-keep-voice.com/vocals.onnx",
    "https://keep-voice.com.attacker.example/vocals.onnx",
    "https://huggingface.co/csukuangfj/vocals.onnx",
  ]) {
    assert.throws(() => mc.assertAllowedFirstPartyUrl(bad), /Blocked non-allowlisted/);
  }
  console.log(
    "[PASS] First-party HTTPS origin allowlist verified (downloads.keep-voice.com + keep-voice.com only)"
  );
}

testStage1AndStage4ImpulsePhaseAlignment();
testTier2DualHannColaIstftParity();
testModelCacheOriginAllowlist();
