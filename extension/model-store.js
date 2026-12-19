// Keep Voice Live — Local IndexedDB Model Store (GPL-3.0-or-later)
// Stores custom FastEnhancer-L 48k .onnx weights (e.g. keep_voice_fastenhancer_l_48k_music_v1.onnx)
// 100% locally in the extension origin without hitting chrome.storage.local's 10 MB quota.
"use strict";

(() => {
  const DB_NAME = "kvl-models-db";
  const DB_VERSION = 1;
  const STORE_NAME = "onnxWeights";
  const FASTENHANCER_KEY = "fastenhancer-l-48k";

  function openDb() {
    return new Promise((resolve, reject) => {
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_NAME)) {
          db.createObjectStore(STORE_NAME, { keyPath: "id" });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error || new Error("Failed to open IndexedDB"));
    });
  }

  async function saveFastEnhancerWeights(fileName, bytesBuffer, sha256Hex) {
    const db = await openDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, "readwrite");
      const store = tx.objectStore(STORE_NAME);
      const record = {
        id: FASTENHANCER_KEY,
        fileName,
        byteSize: bytesBuffer.byteLength,
        sha256Hex: sha256Hex || null,
        bytes: bytesBuffer,
        updatedAt: Date.now(),
      };
      store.put(record);
      tx.oncomplete = () => {
        db.close();
        resolve({
          fileName: record.fileName,
          byteSize: record.byteSize,
          sha256Hex: record.sha256Hex,
          updatedAt: record.updatedAt,
        });
      };
      tx.onerror = () => {
        db.close();
        reject(tx.error || new Error("Failed to save .onnx weights"));
      };
    });
  }

  async function loadFastEnhancerWeights() {
    const db = await openDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, "readonly");
      const store = tx.objectStore(STORE_NAME);
      const req = store.get(FASTENHANCER_KEY);
      req.onsuccess = () => {
        db.close();
        resolve(req.result || null);
      };
      req.onerror = () => {
        db.close();
        reject(req.error || new Error("Failed to read .onnx weights"));
      };
    });
  }

  async function clearFastEnhancerWeights() {
    const db = await openDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, "readwrite");
      const store = tx.objectStore(STORE_NAME);
      store.delete(FASTENHANCER_KEY);
      tx.oncomplete = () => {
        db.close();
        resolve();
      };
      tx.onerror = () => {
        db.close();
        reject(tx.error || new Error("Failed to clear .onnx weights"));
      };
    });
  }

  globalThis.KvlModelStore = {
    FASTENHANCER_KEY,
    saveFastEnhancerWeights,
    loadFastEnhancerWeights,
    clearFastEnhancerWeights,
  };
})();
