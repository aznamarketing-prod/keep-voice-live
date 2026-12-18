// Keep Voice Live — Single-Thread AudioWorkletProcessor (GPL-3.0-or-later)
// Zero SharedArrayBuffer / COOP / COEP complexity; causal 128-sample block DSP + silence watchdog.

class KvlSingleThreadProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.bypass = false;
    this.mode = 'causal-mid-side-dsp';
    this.sideKeep = 0.14;
    this.rmsNoiseFloor = 0.015;
    this.envelope = 0;
    this.silenceBlocks = 0;
    this.telemetryCounter = 0;
    this.totalBlockMs = 0;
    this.maxBlockMs = 0;

    // Two-pole bandpass coefficients for speech presence detector (300 - 3400 Hz @ 48kHz)
    this.bpX1 = 0;
    this.bpX2 = 0;
    this.bpY1 = 0;
    this.bpY2 = 0;

    this.port.onmessage = (event) => {
      const data = event.data || {};
      if (typeof data.bypass === 'boolean') {
        this.bypass = data.bypass;
      }
      if (typeof data.mode === 'string') {
        this.mode = data.mode;
        if (data.mode === 'deepfilternet3') this.sideKeep = 0.08;
        else if (data.mode === 'fastenhancer-l-48k') this.sideKeep = 0.10;
        else if (data.mode === 'gtcrn') this.sideKeep = 0.12;
        else this.sideKeep = 0.14;
      }
    };
  }

  process(inputs, outputs) {
    const tStart = typeof performance !== 'undefined' ? performance.now() : 0;
    const input = inputs[0];
    const output = outputs[0];
    if (!input || !output || input.length === 0) return true;

    const inL = input[0];
    const inR = input[1] || input[0];
    const outL = output[0];
    const outR = output[1] || output[0];
    if (!inL || !outL) return true;

    const len = inL.length;

    if (this.bypass) {
      for (let i = 0; i < len; i++) {
        outL[i] = inL[i];
        if (outR !== outL) outR[i] = inR[i];
      }
      return true;
    }

    let inEnergy = 0;
    let outEnergy = 0;

    // 1-pole speech-band detector & causal M/S attenuation
    for (let i = 0; i < len; i++) {
      const l = inL[i];
      const r = inR[i];
      inEnergy += l * l + r * r;

      const mid = 0.5 * (l + r);
      const side = 0.5 * (l - r);

      // Simple causal 2nd-order bandpass around 1.1 kHz for voice activity estimation
      const hp = mid - this.bpX1 * 0.85;
      this.bpX1 = mid;
      const bp = hp * 0.35 + this.bpY1 * 0.65;
      this.bpY1 = bp;

      const inst = Math.abs(bp);
      this.envelope = inst > this.envelope
        ? this.envelope * 0.85 + inst * 0.15
        : this.envelope * 0.995 + inst * 0.005;

      if (this.envelope < this.rmsNoiseFloor) {
        this.rmsNoiseFloor = this.rmsNoiseFloor * 0.95 + this.envelope * 0.05;
      } else {
        this.rmsNoiseFloor = this.rmsNoiseFloor * 0.9992 + this.envelope * 0.0008;
      }

      const snrRatio = this.envelope / (this.rmsNoiseFloor + 1e-5);
      const gateGain = Math.min(1.0, Math.max(0.18, (snrRatio - 0.9) * 0.65));

      const cleanMid = mid * gateGain;
      const cleanSide = side * this.sideKeep * gateGain;

      const yL = Math.max(-0.98, Math.min(0.98, cleanMid + cleanSide));
      const yR = Math.max(-0.98, Math.min(0.98, cleanMid - cleanSide));

      outL[i] = yL;
      if (outR !== outL) outR[i] = yR;
      outEnergy += yL * yL + yR * yR;
    }

    // Silence watchdog: detect input active while output near-zero
    if (inEnergy > 1e-5 && outEnergy < 1e-9) {
      this.silenceBlocks++;
      if (this.silenceBlocks >= 75) {
        // ~200 ms @ 48kHz / 128 samples -> fail-safe bypass
        this.bypass = true;
        this.port.postMessage({ type: 'watchdog-tripped', reason: '200ms silence with active input' });
      }
    } else {
      this.silenceBlocks = 0;
    }

    const elapsed = typeof performance !== 'undefined' ? performance.now() - tStart : 0;
    this.totalBlockMs += elapsed;
    if (elapsed > this.maxBlockMs) this.maxBlockMs = elapsed;
    this.telemetryCounter++;

    if (this.telemetryCounter >= 75) {
      this.port.postMessage({
        type: 'telemetry',
        avgBlockMs: this.totalBlockMs / this.telemetryCounter,
        maxBlockMs: this.maxBlockMs,
        bypass: this.bypass,
      });
      this.telemetryCounter = 0;
      this.totalBlockMs = 0;
      this.maxBlockMs = 0;
    }

    return true;
  }
}

registerProcessor('kvl-single-thread-processor', KvlSingleThreadProcessor);
