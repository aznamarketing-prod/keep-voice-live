// Keep Voice Live — Dedicated Single-Thread DeepFilterNet3 Web Worker
// Runs compiled libDF WASM SIMD off the Web Audio render thread via MessageChannel
// using pooled transferable Float32Array buffers (zero SharedArrayBuffer, zero per-frame ArrayBuffer churn).
// Derived libDF wasm-bindgen glue from @lofcz/deepfilternet-web (MIT OR Apache-2.0) + Keep Voice Live (GPL-3.0-or-later).
"use strict";

(() => {
  let wasm;
  let WASM_VECTOR_LEN = 0;
  let cachedFloat32ArrayMemory0 = null;
  let cachedUint8ArrayMemory0 = null;
  let cachedTextDecoder = new TextDecoder("utf-8", { ignoreBOM: true, fatal: true });
  cachedTextDecoder.decode();
  let numBytesDecoded = 0;
  const MAX_SAFARI_DECODE_BYTES = 2146435072;

  function getFloat32ArrayMemory0() {
    if (cachedFloat32ArrayMemory0 === null || cachedFloat32ArrayMemory0.byteLength === 0) {
      cachedFloat32ArrayMemory0 = new Float32Array(wasm.memory.buffer);
    }
    return cachedFloat32ArrayMemory0;
  }

  function getUint8ArrayMemory0() {
    if (cachedUint8ArrayMemory0 === null || cachedUint8ArrayMemory0.byteLength === 0) {
      cachedUint8ArrayMemory0 = new Uint8Array(wasm.memory.buffer);
    }
    return cachedUint8ArrayMemory0;
  }

  function getArrayF32FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getFloat32ArrayMemory0().subarray(ptr / 4, ptr / 4 + len);
  }

  function getArrayU8FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getUint8ArrayMemory0().subarray(ptr / 1, ptr / 1 + len);
  }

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

  function addToExternrefTable0(obj) {
    const idx = wasm.__externref_table_alloc_command_export();
    wasm.__wbindgen_externrefs.set(idx, obj);
    return idx;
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

  // Reusable destination view for zero-allocation copy out of wasm linear memory
  let activeOutputTarget = null;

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
        const src = getArrayF32FromWasm0(arg0, arg1);
        if (activeOutputTarget && activeOutputTarget.length === src.length) {
          activeOutputTarget.set(src);
          return activeOutputTarget;
        }
        return new Float32Array(src);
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

  function initSync(module) {
    if (wasm !== void 0) return wasm;
    const imports = __wbg_get_imports();
    if (!(module instanceof WebAssembly.Module)) {
      module = new WebAssembly.Module(module);
    }
    const instance = new WebAssembly.Instance(module, imports);
    wasm = instance.exports;
    cachedFloat32ArrayMemory0 = null;
    cachedUint8ArrayMemory0 = null;
    wasm.__wbindgen_start();
    return wasm;
  }

  let dfHandle = 0;
  let frameLength = 480;
  let workletPort = null;

  function cleanupDf() {
    if (dfHandle && wasm && typeof wasm.df_free === "function") {
      try {
        wasm.df_free(dfHandle);
      } catch {
        // Ignore teardown errors
      }
    }
    dfHandle = 0;
  }

  function handleWorkletMessage(event) {
    const data = event.data;
    if (!data || data.type !== "frame") return;

    const frame = new Float32Array(data.buffer);
    if (!dfHandle || frame.length !== frameLength) {
      // Return pooled buffer immediately even if not ready
      workletPort.postMessage(
        { type: "frame-out", buffer: frame.buffer, seq: data.seq, computeMs: 0, ok: false },
        [frame.buffer]
      );
      return;
    }

    const t0 = performance.now();
    try {
      const ptr0 = passArrayF32ToWasm0(frame, wasm.__wbindgen_malloc_command_export);
      // Copy output directly into the pooled incoming Float32Array (zero heap allocation)
      activeOutputTarget = frame;
      wasm.df_process_frame(dfHandle, ptr0, WASM_VECTOR_LEN);
      activeOutputTarget = null;
      const computeMs = performance.now() - t0;

      workletPort.postMessage(
        { type: "frame-out", buffer: frame.buffer, seq: data.seq, computeMs, ok: true },
        [frame.buffer]
      );
    } catch (err) {
      activeOutputTarget = null;
      workletPort.postMessage(
        {
          type: "worker-error",
          buffer: frame.buffer,
          seq: data.seq,
          error: err instanceof Error ? err.message : "DeepFilterNet3 process_frame error",
        },
        [frame.buffer]
      );
    }
  }

  self.onmessage = (event) => {
    const msg = event.data || {};
    if (msg.type === "init") {
      try {
        cleanupDf();
        initSync(msg.wasmModule);
        const atten = typeof msg.attenuationLimit === "number" ? msg.attenuationLimit : 28;
        const beta = typeof msg.postFilterBeta === "number" ? msg.postFilterBeta : 0.02;
        dfHandle = wasm.df_create_default(atten) >>> 0;
        frameLength = wasm.df_get_frame_length(dfHandle) >>> 0;
        if (typeof wasm.df_set_post_filter_beta === "function") {
          wasm.df_set_post_filter_beta(dfHandle, beta);
        }
        workletPort = msg.port;
        workletPort.onmessage = handleWorkletMessage;
        self.postMessage({ type: "ready", frameLength });
      } catch (err) {
        self.postMessage({
          type: "init-error",
          error: err instanceof Error ? err.message : "DeepFilterNet3 Worker init failed",
        });
      }
    } else if (msg.type === "config") {
      if (dfHandle && wasm) {
        if (typeof msg.attenuationLimit === "number" && typeof wasm.df_set_atten_lim === "function") {
          wasm.df_set_atten_lim(dfHandle, msg.attenuationLimit);
        }
        if (typeof msg.postFilterBeta === "number" && typeof wasm.df_set_post_filter_beta === "function") {
          wasm.df_set_post_filter_beta(dfHandle, msg.postFilterBeta);
        }
      }
    } else if (msg.type === "destroy") {
      if (workletPort) {
        workletPort.onmessage = null;
        try {
          workletPort.close();
        } catch {
          // ignore
        }
        workletPort = null;
      }
      cleanupDf();
    }
  };
})();
