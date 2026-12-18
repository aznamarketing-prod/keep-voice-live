// Keep Voice Live — Real DeepFilterNet3 Single-Thread AudioWorkletProcessor
// Derived from @lofcz/deepfilternet-web (MIT OR Apache-2.0) + Keep Voice Live stereo Mid mix,
// true stereo A/B bypass, 200 ms silence watchdog, and latency telemetry (GPL-3.0-or-later).
"use strict";
(() => {
  var DFState = class {
    __destroy_into_raw() {
      const ptr = this.__wbg_ptr;
      this.__wbg_ptr = 0;
      DFStateFinalization.unregister(this);
      return ptr;
    }
    free() {
      const ptr = this.__destroy_into_raw();
      wasm.__wbg_dfstate_free(ptr, 0);
    }
  };
  if (Symbol.dispose) DFState.prototype[Symbol.dispose] = DFState.prototype.free;

  function df_create_default(atten_lim) {
    const ret = wasm.df_create_default(atten_lim);
    return ret >>> 0;
  }
  function df_get_frame_length(st) {
    const ret = wasm.df_get_frame_length(st);
    return ret >>> 0;
  }
  function df_process_frame(st, input) {
    const ptr0 = passArrayF32ToWasm0(input, wasm.__wbindgen_malloc_command_export);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.df_process_frame(st, ptr0, len0);
    return ret;
  }
  function df_set_atten_lim(st, lim_db) {
    wasm.df_set_atten_lim(st, lim_db);
  }
  function __wbg_get_imports() {
    const import0 = {
      __proto__: null,
      __wbg___wbindgen_throw_6b64449b9b9ed33c: function (arg0, arg1) {
        throw new Error(getStringFromWasm0(arg0, arg1));
      },
      __wbg_getRandomValues_cc7f052a444bb2ce: function () {
        return handleError(function (arg0, arg1) {
          globalThis.crypto.getRandomValues(getArrayU8FromWasm0(arg0, arg1));
        }, arguments);
      },
      __wbg_new_from_slice_b6858b485924da4e: function (arg0, arg1) {
        return new Float32Array(getArrayF32FromWasm0(arg0, arg1));
      },
      __wbindgen_init_externref_table: function () {
        const table = wasm.__wbindgen_externrefs;
        const offset = table.grow(4);
        table.set(0, void 0);
        table.set(offset + 0, void 0);
        table.set(offset + 1, null);
        table.set(offset + 2, true);
        table.set(offset + 3, false);
      },
    };
    return {
      __proto__: null,
      "./df_bg.js": import0,
    };
  }

  var DFStateFinalization =
    typeof FinalizationRegistry === "undefined"
      ? { register: () => {}, unregister: () => {} }
      : new FinalizationRegistry((ptr) => wasm.__wbg_dfstate_free(ptr >>> 0, 1));

  function addToExternrefTable0(obj) {
    const idx = wasm.__externref_table_alloc_command_export();
    wasm.__wbindgen_externrefs.set(idx, obj);
    return idx;
  }
  function getArrayF32FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getFloat32ArrayMemory0().subarray(ptr / 4, ptr / 4 + len);
  }
  function getArrayU8FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getUint8ArrayMemory0().subarray(ptr / 1, ptr / 1 + len);
  }

  var cachedFloat32ArrayMemory0 = null;
  function getFloat32ArrayMemory0() {
    if (cachedFloat32ArrayMemory0 === null || cachedFloat32ArrayMemory0.byteLength === 0) {
      cachedFloat32ArrayMemory0 = new Float32Array(wasm.memory.buffer);
    }
    return cachedFloat32ArrayMemory0;
  }

  var cachedUint8ArrayMemory0 = null;
  function getUint8ArrayMemory0() {
    if (cachedUint8ArrayMemory0 === null || cachedUint8ArrayMemory0.byteLength === 0) {
      cachedUint8ArrayMemory0 = new Uint8Array(wasm.memory.buffer);
    }
    return cachedUint8ArrayMemory0;
  }

  function handleError(f, args) {
    try {
      return f.apply(this, args);
    } catch (e) {
      const idx = addToExternrefTable0(e);
      wasm.__wbindgen_exn_store_command_export(idx);
    }
  }

  function passArrayF32ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 4, 4) >>> 0;
    getFloat32ArrayMemory0().set(arg, ptr / 4);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
  }

  var cachedTextDecoder = new TextDecoder("utf-8", { ignoreBOM: true, fatal: true });
  cachedTextDecoder.decode();
  var MAX_SAFARI_DECODE_BYTES = 2146435072;
  var numBytesDecoded = 0;
  function decodeText(ptr, len) {
    numBytesDecoded += len;
    if (numBytesDecoded >= MAX_SAFARI_DECODE_BYTES) {
      cachedTextDecoder = new TextDecoder("utf-8", { ignoreBOM: true, fatal: true });
      cachedTextDecoder.decode();
      numBytesDecoded = len;
    }
    return cachedTextDecoder.decode(getUint8ArrayMemory0().subarray(ptr, ptr + len));
  }
  function getStringFromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return decodeText(ptr, len);
  }

  var WASM_VECTOR_LEN = 0;
  var wasm;
  function __wbg_finalize_init(instance) {
    wasm = instance.exports;
    cachedFloat32ArrayMemory0 = null;
    cachedUint8ArrayMemory0 = null;
    wasm.__wbindgen_start();
    return wasm;
  }
  function initSync(module) {
    if (wasm !== void 0) return wasm;
    const imports = __wbg_get_imports();
    if (!(module instanceof WebAssembly.Module)) {
      module = new WebAssembly.Module(module);
    }
    const instance = new WebAssembly.Instance(module, imports);
    return __wbg_finalize_init(instance);
  }

  var WORKLET_QUANTUM = 128;

  class KvlDeepFilterProcessor extends AudioWorkletProcessor {
    constructor(options) {
      super();
      this.handle = 0;
      this.frameLength = 480;
      this.inputRing = new Float32Array(0);
      this.outputRing = new Float32Array(0);
      this.tempFrame = new Float32Array(0);
      this.writeIn = 0;
      this.readIn = 0;
      this.writeOut = 0;
      this.readOut = 0;
      this.ready = false;
      this.bypass = Boolean(options?.processorOptions?.bypass);
      this.silenceBlocks = 0;
      this.frameComputeTotalMs = 0;
      this.frameComputeCount = 0;
      this.telemetryQuanta = 0;

      const opts = options?.processorOptions || {};
      try {
        initSync(opts.wasmModule);
        this.handle = df_create_default(opts.attenuationLimit ?? 100);
        this.frameLength = df_get_frame_length(this.handle);
        const ringSize = this.frameLength * 4;
        this.inputRing = new Float32Array(ringSize);
        this.outputRing = new Float32Array(ringSize);
        this.tempFrame = new Float32Array(this.frameLength);
        this.ready = true;
        this.port.postMessage({ type: "ready", frameLength: this.frameLength });
      } catch (err) {
        this.ready = false;
        this.port.postMessage({
          type: "wasm-error",
          error: err instanceof Error ? err.message : "DeepFilterNet3 WASM init failed",
        });
      }

      this.port.onmessage = (event) => {
        const data = event.data || {};
        if (typeof data.bypass === "boolean") {
          this.bypass = data.bypass;
          if (!this.bypass) this.silenceBlocks = 0;
        }
        if (typeof data.attenuationLimit === "number" && this.ready) {
          df_set_atten_lim(this.handle, data.attenuationLimit);
        }
      };
    }

    available(write, read) {
      const len = this.inputRing.length;
      return (write - read + len) % len;
    }

    process(inputs, outputs) {
      const input = inputs[0];
      const output = outputs[0];
      if (!input || !output || input.length === 0) return true;

      const inL = input[0];
      const inR = input[1] || input[0];
      const outL = output[0];
      const outR = output[1] || output[0];
      if (!inL || !outL) return true;

      const len = inL.length;

      // True stereo passthrough when bypassed or before WASM init completes
      if (!this.ready || this.bypass) {
        outL.set(inL);
        if (outR !== outL) outR.set(inR);
        return true;
      }

      const ring = this.inputRing.length;
      let inEnergy = 0;
      for (let i = 0; i < len; i++) {
        const l = inL[i];
        const r = inR[i];
        inEnergy += l * l + r * r;
        // Mid extraction cancels wide-panned stereo accompaniment before DeepFilterNet3
        this.inputRing[this.writeIn] = 0.5 * (l + r);
        this.writeIn = (this.writeIn + 1) % ring;
      }

      while (this.available(this.writeIn, this.readIn) >= this.frameLength) {
        for (let i = 0; i < this.frameLength; i++) {
          this.tempFrame[i] = this.inputRing[this.readIn];
          this.readIn = (this.readIn + 1) % ring;
        }
        const t0 = typeof performance !== "undefined" ? performance.now() : 0;
        const processed = df_process_frame(this.handle, this.tempFrame);
        const dt = typeof performance !== "undefined" ? performance.now() - t0 : 0;
        this.frameComputeTotalMs += dt;
        this.frameComputeCount++;

        for (let i = 0; i < processed.length; i++) {
          const s = processed[i];
          this.outputRing[this.writeOut] = Number.isFinite(s)
            ? Math.max(-0.98, Math.min(0.98, s))
            : 0;
          this.writeOut = (this.writeOut + 1) % ring;
        }
      }

      let outEnergy = 0;
      if (this.available(this.writeOut, this.readOut) >= WORKLET_QUANTUM) {
        let pos = this.readOut;
        for (let i = 0; i < len; i++) {
          const y = this.outputRing[pos];
          outL[i] = y;
          if (outR !== outL) outR[i] = y;
          outEnergy += y * y;
          pos = (pos + 1) % ring;
        }
        this.readOut = (this.readOut + len) % ring;
      } else {
        outL.fill(0);
        if (outR !== outL) outR.fill(0);
      }

      // 200 ms silence watchdog (~75 blocks @ 128 samples / 48 kHz)
      if (inEnergy > 1e-5 && outEnergy < 1e-9) {
        this.silenceBlocks++;
        if (this.silenceBlocks >= 75) {
          this.bypass = true;
          this.port.postMessage({
            type: "watchdog-tripped",
            reason: "200ms silence detected in DeepFilterNet3 output",
          });
        }
      } else {
        this.silenceBlocks = 0;
      }

      this.telemetryQuanta++;
      if (this.telemetryQuanta >= 75 && this.frameComputeCount > 0) {
        const avgFrameMs = this.frameComputeTotalMs / this.frameComputeCount;
        // 480-sample ring buffering + 3-frame (30 ms) DeepFilterNet3 algorithmic latency + compute
        const estimatedDeltaMs = 30.0 + (this.frameLength / 48000) * 1000 + avgFrameMs;
        this.port.postMessage({
          type: "telemetry",
          avgBlockMs: avgFrameMs,
          deltaMs: estimatedDeltaMs,
          runtimeLabel: "DeepFilterNet3 WASM (48 kHz)",
        });
        this.frameComputeTotalMs = 0;
        this.frameComputeCount = 0;
        this.telemetryQuanta = 0;
      }

      return true;
    }
  }

  registerProcessor("kvl-df3-processor", KvlDeepFilterProcessor);
})();
