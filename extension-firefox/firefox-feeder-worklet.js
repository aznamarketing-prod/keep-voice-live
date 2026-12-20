// Keep Voice Live — Firefox IPC Stereo Jitter-Buffer Feeder Worklet (GPL-3.0-or-later)
// Receives 512-sample interleaved stereo Int16 PCM chunks forwarded from the active tab bridge
// and feeds a steady 48 kHz stereo stream into df3-worklet.js inside the moz-extension:// AudioContext.
"use strict";

(() => {
  const RING_SIZE = 8192; // ~170 ms stereo ring @ 48 kHz
  const TARGET_PREBUFFER = 1024; // ~21.3 ms initial IPC jitter absorption
  const MAX_QUEUED = 3072; // ~64 ms ceiling before smooth backlog trim
  const TRIM_XFADE = 64; // 1.3 ms raised-cosine crossfade during backlog trim
  const INT16_INV = 1 / 32768;

  const COS_RAMP = new Float32Array(TRIM_XFADE);
  for (let i = 0; i < TRIM_XFADE; i++) {
    COS_RAMP[i] = 0.5 * (1.0 - Math.cos((Math.PI * (i + 1)) / TRIM_XFADE));
  }

  class KvlFirefoxFeederProcessor extends AudioWorkletProcessor {
    constructor() {
      super();
      this.ringL = new Float32Array(RING_SIZE);
      this.ringR = new Float32Array(RING_SIZE);
      this.writeIdx = 0;
      this.readIdx = 0;
      this.primed = false;
      this.lastL = 0;
      this.lastR = 0;

      this.trimActive = false;
      this.trimIdx = TRIM_XFADE;
      this.trimOldL = new Float32Array(TRIM_XFADE);
      this.trimOldR = new Float32Array(TRIM_XFADE);

      this.chunksReceived = 0;
      this.underrunCount = 0;
      this.trimCount = 0;
      this.telemetryQuanta = 0;

      this.port.onmessage = (event) => {
        const msg = event.data;
        if (!msg) return;
        if (msg.type === "reset") {
          this.writeIdx = 0;
          this.readIdx = 0;
          this.primed = false;
          this.lastL = 0;
          this.lastR = 0;
          this.trimActive = false;
          return;
        }
        if (msg.type === "pcm" && msg.buffer) {
          this.pushInterleavedInt16(new Int16Array(msg.buffer));
        }
      };
    }

    available() {
      return (this.writeIdx - this.readIdx + RING_SIZE) % RING_SIZE;
    }

    pushInterleavedInt16(interleaved) {
      const frames = interleaved.length >> 1;
      if (frames <= 0) return;

      // Guard against overwriting unread samples if background paused briefly
      const freeSpace = RING_SIZE - 1 - this.available();
      if (frames > freeSpace) {
        const drop = frames - freeSpace;
        this.readIdx = (this.readIdx + drop) % RING_SIZE;
        this.trimCount++;
      }

      let w = this.writeIdx;
      for (let i = 0; i < frames; i++) {
        this.ringL[w] = interleaved[i * 2] * INT16_INV;
        this.ringR[w] = interleaved[i * 2 + 1] * INT16_INV;
        w = (w + 1) % RING_SIZE;
      }
      this.writeIdx = w;
      this.chunksReceived++;
    }

    startTrim(dropSamples) {
      if (this.available() < dropSamples + TRIM_XFADE) return;
      let p = this.readIdx;
      for (let i = 0; i < TRIM_XFADE; i++) {
        this.trimOldL[i] = this.ringL[p];
        this.trimOldR[i] = this.ringR[p];
        p = (p + 1) % RING_SIZE;
      }
      this.readIdx = (this.readIdx + dropSamples) % RING_SIZE;
      this.trimActive = true;
      this.trimIdx = 0;
      this.trimCount++;
    }

    process(_inputs, outputs) {
      const output = outputs[0];
      if (!output || output.length === 0) return true;
      const outL = output[0];
      const outR = output[1] || output[0];
      const len = outL.length;

      let avail = this.available();

      if (!this.primed) {
        if (avail >= TARGET_PREBUFFER) {
          this.primed = true;
        } else {
          for (let i = 0; i < len; i++) {
            this.lastL *= 0.94;
            this.lastR *= 0.94;
            outL[i] = this.lastL;
            if (outR !== outL) outR[i] = this.lastR;
          }
          return true;
        }
      }

      if (!this.trimActive && avail > MAX_QUEUED) {
        this.startTrim(avail - TARGET_PREBUFFER);
        avail = this.available();
      }

      if (avail >= len) {
        let r = this.readIdx;
        for (let i = 0; i < len; i++) {
          let l = this.ringL[r];
          let rv = this.ringR[r];
          r = (r + 1) % RING_SIZE;

          if (this.trimActive) {
            const w = COS_RAMP[this.trimIdx];
            l = this.trimOldL[this.trimIdx] * (1.0 - w) + l * w;
            rv = this.trimOldR[this.trimIdx] * (1.0 - w) + rv * w;
            this.trimIdx++;
            if (this.trimIdx >= TRIM_XFADE) this.trimActive = false;
          }

          this.lastL = l;
          this.lastR = rv;
          outL[i] = l;
          if (outR !== outL) outR[i] = rv;
        }
        this.readIdx = r;
      } else {
        this.underrunCount++;
        for (let i = 0; i < len; i++) {
          this.lastL *= 0.94;
          this.lastR *= 0.94;
          outL[i] = this.lastL;
          if (outR !== outL) outR[i] = this.lastR;
        }
      }

      this.telemetryQuanta++;
      if (this.telemetryQuanta >= 187) {
        // ~0.5 s @ 48 kHz
        this.port.postMessage({
          type: "feeder-stats",
          chunksReceived: this.chunksReceived,
          underrunCount: this.underrunCount,
          trimCount: this.trimCount,
          queuedSamples: this.available(),
        });
        this.telemetryQuanta = 0;
      }

      return true;
    }
  }

  registerProcessor("kvl-firefox-feeder", KvlFirefoxFeederProcessor);
})();
