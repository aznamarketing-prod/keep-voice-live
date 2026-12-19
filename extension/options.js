// Keep Voice Live — Local Model Weight Loader Tab (GPL-3.0-or-later)
// Validates custom FastEnhancer-L 48k .onnx weights inside fastenhancer-worker.js before saving to IndexedDB.
"use strict";

const statusBox = document.getElementById("statusBox");
const fileInput = document.getElementById("fileInput");
const chooseBtn = document.getElementById("chooseBtn");
const resetBtn = document.getElementById("resetBtn");
const okBox = document.getElementById("okBox");
const errBox = document.getElementById("errBox");

async function sha256Hex(buffer) {
  const hashBuf = await crypto.subtle.digest("SHA-256", buffer);
  const bytes = new Uint8Array(hashBuf);
  return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

function validateFastEnhancerWithWorker(modelBytesCopy) {
  return new Promise((resolve, reject) => {
    const channel = new MessageChannel();
    const worker = new Worker(chrome.runtime.getURL("fastenhancer-worker.js"));
    const timer = setTimeout(() => {
      try {
        worker.terminate();
      } catch {
        // ignore
      }
      reject(new Error("Validation timed out loading ONNX model in Worker."));
    }, 15000);

    worker.onmessage = (ev) => {
      const msg = ev.data || {};
      if (msg.type === "ready") {
        clearTimeout(timer);
        try {
          worker.postMessage({ type: "destroy" });
          worker.terminate();
        } catch {
          // ignore
        }
        resolve({
          frameLength: msg.frameLength || 200,
          lookaheadSamples: msg.lookaheadSamples || 824,
        });
      } else if (msg.type === "init-error") {
        clearTimeout(timer);
        try {
          worker.terminate();
        } catch {
          // ignore
        }
        reject(new Error(msg.error || "Invalid FastEnhancer-L 48k ONNX graph."));
      }
    };

    worker.onerror = (e) => {
      clearTimeout(timer);
      try {
        worker.terminate();
      } catch {
        // ignore
      }
      reject(new Error(e.message || "Worker script error during validation."));
    };

    worker.postMessage(
      {
        type: "init",
        modelBytes: modelBytesCopy,
        ortJsUrl: chrome.runtime.getURL("ort/ort.wasm.min.js"),
        ortMjsUrl: chrome.runtime.getURL("ort/ort-wasm-simd-threaded.mjs"),
        ortWasmUrl: chrome.runtime.getURL("ort/ort-wasm-simd-threaded.wasm"),
        port: channel.port2,
      },
      [channel.port2, modelBytesCopy]
    );
  });
}

async function refreshStatus() {
  const custom = await globalThis.KvlModelStore.loadFastEnhancerWeights();
  if (custom && custom.fileName) {
    const mb = (custom.byteSize / (1024 * 1024)).toFixed(2);
    const shortHash = custom.sha256Hex ? custom.sha256Hex.slice(0, 12) : "—";
    statusBox.textContent = `Armed: Custom IndexedDB · ${custom.fileName} (${mb} MB · sha256:${shortHash})`;
    resetBtn.disabled = false;
  } else {
    statusBox.textContent = "Armed: Bundled models/fastenhancer_l_48k.onnx (MIT baseline)";
    resetBtn.disabled = true;
  }
}

chooseBtn.addEventListener("click", () => {
  fileInput.value = "";
  fileInput.click();
});

fileInput.addEventListener("change", async () => {
  const file = fileInput.files && fileInput.files[0];
  if (!file) return;

  okBox.textContent = "";
  errBox.textContent = "";
  chooseBtn.disabled = true;
  resetBtn.disabled = true;

  try {
    const rawBuffer = await file.arrayBuffer();
    const digest = await sha256Hex(rawBuffer);
    statusBox.textContent = `Validating ${file.name} in ONNX Worker...`;

    const info = await validateFastEnhancerWithWorker(rawBuffer.slice(0));
    await globalThis.KvlModelStore.saveFastEnhancerWeights(file.name, rawBuffer, digest);

    await chrome.runtime.sendMessage({
      type: "RELOAD_MODEL_WEIGHTS",
      customFastEnhancerMeta: {
        fileName: file.name,
        byteSize: rawBuffer.byteLength,
        sha256Short: digest.slice(0, 12),
      },
    });

    okBox.textContent = `Saved ${file.name} (${info.frameLength}-sample hop, ${info.lookaheadSamples}-sample lookahead). Active FastEnhancer-L 48k tabs reloaded.`;
    await refreshStatus();
  } catch (err) {
    errBox.textContent = err instanceof Error ? err.message : "Failed to load .onnx weights.";
    await refreshStatus();
  } finally {
    chooseBtn.disabled = false;
  }
});

resetBtn.addEventListener("click", async () => {
  okBox.textContent = "";
  errBox.textContent = "";
  await globalThis.KvlModelStore.clearFastEnhancerWeights();
  await chrome.runtime.sendMessage({
    type: "RELOAD_MODEL_WEIGHTS",
    customFastEnhancerMeta: null,
  });
  okBox.textContent = "Reset to bundled models/fastenhancer_l_48k.onnx.";
  await refreshStatus();
});

void refreshStatus();
