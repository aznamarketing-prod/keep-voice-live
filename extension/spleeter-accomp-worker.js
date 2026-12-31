// Keep Voice Live v1.2.0 — Tier 2 Dedicated Accompaniment Stem ONNX Worker (Core B)
// GPL-3.0-or-later · Single-Threaded WASM SIMD · Zero SharedArrayBuffer · Zero Dynamic .mjs Fetch
//
// Runs the reshaped T = 64 FP16-weight accompaniment U-Net (`accompaniment.t64.fp16.onnx`) in parallel
// with `spleeter-worker.js` (Core A vocals U-Net) over a direct MessageChannel port (`coordPort`),
// cutting dual-stem wall-clock inference latency in half on multi-core CPUs without SharedArrayBuffer
// or COOP/COEP headers.

import * as ort from "./ort/ort.wasm.bundle.min.mjs";

const UNET_BINS = 1024;

let accompanimentSession = null;
let accompInName = "x";
let accompOutName = "y";
let coordPort = null;

async function cleanupSession() {
  if (coordPort) {
    coordPort.onmessage = null;
    try {
      coordPort.close();
    } catch {
      // ignore
    }
    coordPort = null;
  }
  if (accompanimentSession) {
    try {
      await accompanimentSession.release();
    } catch {
      // ignore
    }
    accompanimentSession = null;
  }
}

async function handleCoordMessage(event) {
  const data = event.data || {};
  if (!coordPort) return;

  if (data.type === "probe") {
    const tFrames = data.timeFrames || 64;
    try {
      if (!accompanimentSession) {
        throw new Error("Accompaniment ONNX session not initialized");
      }
      const dummy = new Float32Array(2 * tFrames * UNET_BINS);
      const tns = new ort.Tensor("float32", dummy, [2, 1, tFrames, UNET_BINS]);
      await accompanimentSession.run({ [accompInName]: tns });
      coordPort.postMessage({
        type: "probe-res",
        id: data.id,
        ok: true,
        timeFrames: tFrames,
      });
    } catch (err) {
      coordPort.postMessage({
        type: "probe-res",
        id: data.id,
        ok: false,
        error: err instanceof Error ? err.message : "Accompaniment tensor probe failed",
      });
    }
    return;
  }

  if (data.type === "run") {
    const { id, magBuffer, outBuffer, timeFrames } = data;
    const expectedLen = 2 * timeFrames * UNET_BINS;
    try {
      if (!accompanimentSession) {
        throw new Error("Accompaniment ONNX session not initialized");
      }
      const t0 = performance.now();
      const magView = new Float32Array(magBuffer);
      const inTensor = new ort.Tensor("float32", magView, [2, 1, timeFrames, UNET_BINS]);
      const resA = await accompanimentSession.run({ [accompInName]: inTensor });
      const yA = resA[accompOutName].data;

      const targetBuf =
        outBuffer instanceof ArrayBuffer && outBuffer.byteLength === expectedLen * 4
          ? outBuffer
          : new ArrayBuffer(expectedLen * 4);
      new Float32Array(targetBuf).set(yA);
      const computeMs = performance.now() - t0;

      coordPort.postMessage(
        {
          type: "run-res",
          id,
          ok: true,
          magBuffer,
          outBuffer: targetBuf,
          computeMs,
        },
        [magBuffer, targetBuf]
      );
    } catch (err) {
      const transfers = [];
      if (magBuffer instanceof ArrayBuffer && magBuffer.byteLength > 0) transfers.push(magBuffer);
      if (outBuffer instanceof ArrayBuffer && outBuffer.byteLength > 0) transfers.push(outBuffer);
      coordPort.postMessage(
        {
          type: "run-res",
          id,
          ok: false,
          magBuffer,
          outBuffer,
          error: err instanceof Error ? err.message : "Accompaniment ONNX inference failed",
        },
        transfers
      );
    }
  }
}

self.onmessage = (event) => {
  const msg = event.data || {};
  if (msg.type === "init") {
    void (async () => {
      try {
        await cleanupSession();

        ort.env.wasm.numThreads = 1;
        ort.env.wasm.proxy = false;
        ort.env.wasm.simd = true;
        if (msg.wasmBinary instanceof ArrayBuffer) {
          ort.env.wasm.wasmBinary = msg.wasmBinary;
        }

        const sessOpts = {
          executionProviders: ["wasm"],
          graphOptimizationLevel: "all",
        };

        accompanimentSession = await ort.InferenceSession.create(
          new Uint8Array(msg.accompanimentBytes),
          sessOpts
        );
        accompInName = accompanimentSession.inputNames[0] || "x";
        accompOutName = accompanimentSession.outputNames[0] || "y";

        if (msg.coordPort) {
          coordPort = msg.coordPort;
          coordPort.onmessage = (ev) => {
            void handleCoordMessage(ev);
          };
        }

        self.postMessage({ type: "ready" });
      } catch (err) {
        await cleanupSession();
        self.postMessage({
          type: "init-error",
          error:
            err instanceof Error
              ? err.message
              : "Failed to initialize Accompaniment Spleeter Worker",
        });
      }
    })();
  } else if (msg.type === "destroy") {
    void cleanupSession();
  }
};
