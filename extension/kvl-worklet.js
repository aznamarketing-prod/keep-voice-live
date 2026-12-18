// Keep Voice Live — Baseline Causal Stereo M/S DSP WorkletProcessor (GPL-3.0-or-later)
// Pure zero-weight baseline with NaN/Inf stall guard and separate DRM input-silence indicator.
"use strict";

class KvlSingleThreadProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = options?.processorOptions || {};
    this.bypass = Boolean(opts.bypass);
    this.sideKeep = 0.14;
    this.rmsNoiseFloor = 0.015;
    this.envelope = 0;
    this.silentInputQuanta = 0;
    this.drmSilentInput = false;
    this.telemetryCounter = 0;
    this.totalBlockMs = 0;
    this.bpX1 = 0;
    this.bpY1 = 0;

    this.port.onmessage = (event) => {
      const data = event.data || {};
      if (typeof data.bypass === "boolean") this.bypass = data.bypass;
    };
  }

  process(inputs, outputs) {
    const t0 = typeof performance !== "undefined" ? performance.now() : 0;
    const input = inputs[0];
    const output = outputs[0];
    if (!input || !output || input.length === 0) return true;

    const inL = input[0];
    const inR = input[1] || input[0];
    const outL = output[0];
    const outR = output[1] || output[0];
    if (!inL || !outL) return true;

    const len = inL.length;

    let inEnergy = 0;
    for (let i = 0; i < len; i++) {
      inEnergy += inL[i] * inL[i] + inR[i] * inR[i];
    }
    if (inEnergy < 1e-9) {
      this.silentInputQuanta++;
      if (this.silentInputQuanta >= 75) this.drmSilentInput = true;
    } else {
      this.silentInputQuanta = 0;
      this.drmSilentInput = false;
    }

    if (this.bypass) {
      outL.set(inL);
      if (outR !== outL) outR.set(inR);
      return true;
    }

    for (let i = 0; i < len; i++) {
      const l = inL[i];
      const r = inR[i];

      const mid = 0.5 * (l + r);
      const side = 0.5 * (l - r);

      const hp = mid - this.bpX1 * 0.85;
      this.bpX1 = mid;
      const bp = hp * 0.35 + this.bpY1 * 0.65;
      this.bpY1 = bp;

      const inst = Math.abs(bp);
      this.envelope =
        inst > this.envelope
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

      const yL = cleanMid + cleanSide;
      const yR = cleanMid - cleanSide;

      if (!Number.isFinite(yL) || !Number.isFinite(yR)) {
        this.bypass = true;
        this.port.postMessage({ type: "watchdog-tripped", reason: "Non-finite DSP sample detected" });
        outL.set(inL);
        if (outR !== outL) outR.set(inR);
        return true;
      }

      outL[i] = Math.max(-0.98, Math.min(0.98, yL));
      if (outR !== outL) outR[i] = Math.max(-0.98, Math.min(0.98, yR));
    }

    const elapsed = typeof performance !== "undefined" ? performance.now() - t0 : 0;
    this.totalBlockMs += elapsed;
    this.telemetryCounter++;

    if (this.telemetryCounter >= 75) {
      const avgBlockMs = this.totalBlockMs / this.telemetryCounter;
      this.port.postMessage({
        type: "telemetry",
        avgFrameMs: avgBlockMs,
        estimatedDeltaMs: (len / sampleRate) * 1000 + avgBlockMs,
        underrunCount: 0,
        drmSilentInput: this.drmSilentInput,
        runtimeLabel: "Causal Stereo M/S DSP (0.00 MB)",
      });
      this.telemetryCounter = 0;
      this.totalBlockMs = 0;
    }

    return true;
  }
}

registerProcessor("kvl-single-thread-processor", KvlSingleThreadProcessor);
