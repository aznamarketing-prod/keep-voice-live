// Keep Voice Live v1.2.0 — First-Party IndexedDB ONNX Model Cache & SHA-256 Integrity Verifier
// GPL-3.0-or-later · Zero <all_urls> / Zero host_permissions · Zero cookies or user identifiers
//
// Security & Privacy Invariants:
// 1. Strict HTTPS origin allowlist: fetches ONLY from first-party domains
//    `https://downloads.keep-voice.com` and `https://keep-voice.com` (both request & final redirect URL).
// 2. Cryptographic integrity: every model binary is verified with Web Crypto `subtle.digest("SHA-256")`
//    both BEFORE writing to IndexedDB and ON LOAD from IndexedDB before passing bytes to ONNX Runtime.
// 3. Graceful fallback: if R2 weights have not been published yet or the device is offline on first use,
//    returns a clean structured status so Tier 1 (Retuned DeepFilterNet3) continues uninterrupted.
"use strict";

(() => {
  const DB_NAME = "kvl-models-v1";
  const DB_VERSION = 1;
  const STORE_NAME = "onnx-weights";

  // Strictly confined first-party HTTPS hostnames (Cloudflare R2 subdomain + primary website origin)
  const ALLOWED_MODEL_HOSTS = new Set(["downloads.keep-voice.com", "keep-voice.com"]);

  // Pinned SHA-256 digests for T=64 FP16-weight-compressed Dual-Stem Spleeter models (~19.5 MB x 2).
  // Automatically populated by `python3 scripts/prepare-spleeter-models.py`.
  const EXPECTED_VOCALS_T64_FP16_SHA256 =
    "c5a5d3051fec1c748d109e3bffe7ae2b2cf00cab634cd433f0557099511800dd";
  const EXPECTED_ACCOMPANIMENT_T64_FP16_SHA256 =
    "115d38988ba90dfe88d7a3de3ae3fdeec6078ebcbb2d394299b074a38a874762";

  const SPLEETER_DUAL_FP16_MANIFEST = {
    version: "spleeter-2stems-fp16-t64-v1",
    timeFrames: 64,
    tierAStrideFrames: 3,
    tierALookaheadFrames: 3,
    tierBStrideFrames: 6,
    tierBLookaheadFrames: 4,
    fallbackTimeFrames: 128,
    fallbackStrideFrames: 12,
    fallbackLookaheadFrames: 4,
    stems: {
      vocals: {
        id: "spleeter-2stems-fp16-t64-vocals-v1",
        label: "Spleeter Vocals (FP16, T=64)",
        sha256: EXPECTED_VOCALS_T64_FP16_SHA256,
        approxBytes: 19694190,
        urls: [
          "https://downloads.keep-voice.com/models/spleeter-2stems-fp16-t64/vocals.t64.fp16.onnx",
          "https://keep-voice.com/models/spleeter-2stems-fp16-t64/vocals.t64.fp16.onnx",
        ],
      },
      accompaniment: {
        id: "spleeter-2stems-fp16-t64-accompaniment-v1",
        label: "Spleeter Accompaniment (FP16, T=64)",
        sha256: EXPECTED_ACCOMPANIMENT_T64_FP16_SHA256,
        approxBytes: 19694197,
        urls: [
          "https://downloads.keep-voice.com/models/spleeter-2stems-fp16-t64/accompaniment.t64.fp16.onnx",
          "https://keep-voice.com/models/spleeter-2stems-fp16-t64/accompaniment.t64.fp16.onnx",
        ],
      },
    },
  };

  const HEX64_RE = /^[0-9a-f]{64}$/;

  function isValidPinnedSha256(hash) {
    return typeof hash === "string" && HEX64_RE.test(hash);
  }

  function assertAllowedFirstPartyUrl(rawUrl) {
    let parsed;
    try {
      parsed = new URL(rawUrl);
    } catch {
      throw new Error("Invalid model URL.");
    }
    if (parsed.protocol !== "https:" || !ALLOWED_MODEL_HOSTS.has(parsed.hostname)) {
      throw new Error(`Blocked non-allowlisted model origin: ${parsed.origin}`);
    }
    return parsed.href;
  }

  async function computeSha256Hex(arrayBuffer) {
    const digest = await globalThis.crypto.subtle.digest("SHA-256", arrayBuffer);
    const bytes = new Uint8Array(digest);
    let hex = "";
    for (let i = 0; i < bytes.length; i++) {
      hex += bytes[i].toString(16).padStart(2, "0");
    }
    return hex;
  }

  function openModelDb() {
    return new Promise((resolve, reject) => {
      if (typeof indexedDB === "undefined") {
        reject(new Error("IndexedDB is unavailable in this extension context."));
        return;
      }
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_NAME)) {
          db.createObjectStore(STORE_NAME, { keyPath: "id" });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error || new Error("Failed to open IndexedDB model cache."));
    });
  }

  async function readCachedRecord(db, id) {
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, "readonly");
      const store = tx.objectStore(STORE_NAME);
      const req = store.get(id);
      req.onsuccess = () => resolve(req.result || null);
      req.onerror = () => reject(req.error || new Error("Failed reading cached model."));
    });
  }

  async function writeCachedRecord(db, record) {
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, "readwrite");
      const store = tx.objectStore(STORE_NAME);
      store.put(record);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error || new Error("Failed storing cached model in IndexedDB."));
    });
  }

  async function deleteCachedRecord(db, id) {
    return new Promise((resolve) => {
      try {
        const tx = db.transaction(STORE_NAME, "readwrite");
        tx.objectStore(STORE_NAME).delete(id);
        tx.oncomplete = () => resolve();
        tx.onerror = () => resolve();
      } catch {
        resolve();
      }
    });
  }

  async function fetchFromAllowedUrlsWithProgress(stemSpec, onStemBytes) {
    let lastErr = null;
    for (const candidateUrl of stemSpec.urls) {
      const safeUrl = assertAllowedFirstPartyUrl(candidateUrl);
      try {
        const resp = await fetch(safeUrl, {
          method: "GET",
          credentials: "omit",
          mode: "cors",
          cache: "default",
        });
        if (!resp.ok) {
          lastErr = new Error(`HTTP ${resp.status} from ${new URL(safeUrl).hostname}`);
          continue;
        }
        // Verify post-redirect response URL remains strictly on allowlisted first-party origin
        if (resp.url) {
          assertAllowedFirstPartyUrl(resp.url);
        }

        const totalHeader = Number(resp.headers.get("content-length")) || stemSpec.approxBytes;
        if (!resp.body || typeof resp.body.getReader !== "function") {
          const buf = await resp.arrayBuffer();
          onStemBytes(buf.byteLength, Math.max(buf.byteLength, totalHeader));
          return buf;
        }

        const reader = resp.body.getReader();
        const chunks = [];
        let received = 0;
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          if (value && value.byteLength > 0) {
            chunks.push(value);
            received += value.byteLength;
            onStemBytes(received, Math.max(received, totalHeader));
          }
        }

        const merged = new Uint8Array(received);
        let offset = 0;
        for (const c of chunks) {
          merged.set(c, offset);
          offset += c.byteLength;
        }
        return merged.buffer;
      } catch (err) {
        lastErr = err instanceof Error ? err : new Error("Network error fetching music model");
      }
    }
    throw lastErr || new Error("Music model endpoint unreachable");
  }

  let activeLoadPromise = null;

  async function ensureSpleeterModelsLoaded(onProgress) {
    const vocalsSpec = SPLEETER_DUAL_FP16_MANIFEST.stems.vocals;
    const accompSpec = SPLEETER_DUAL_FP16_MANIFEST.stems.accompaniment;

    // Guard gracefully if maintainer has not run scripts/prepare-spleeter-models.py & uploaded to R2 yet
    if (!isValidPinnedSha256(vocalsSpec.sha256) || !isValidPinnedSha256(accompSpec.sha256)) {
      return {
        ok: false,
        reason: "pending-r2-setup",
        userMessage: "Music model not published on server yet — filtering with Zero-Lag mode.",
      };
    }

    if (activeLoadPromise) {
      return activeLoadPromise;
    }

    activeLoadPromise = (async () => {
      let db = null;
      try {
        db = await openModelDb();
      } catch {
        db = null;
      }

      try {
        const stemEntries = [
          ["vocals", vocalsSpec],
          ["accompaniment", accompSpec],
        ];
        const loadedBuffers = {};
        const progressByStem = {
          vocals: { loaded: 0, total: vocalsSpec.approxBytes },
          accompaniment: { loaded: 0, total: accompSpec.approxBytes },
        };

        const emitProgress = (stateLabel) => {
          if (typeof onProgress !== "function") return;
          const loaded = progressByStem.vocals.loaded + progressByStem.accompaniment.loaded;
          const total = Math.max(
            1,
            progressByStem.vocals.total + progressByStem.accompaniment.total
          );
          const pct = Math.max(0, Math.min(100, Math.round((loaded / total) * 100)));
          onProgress({ state: stateLabel, pct });
        };

        // 1. Check IndexedDB cache first and cryptographically re-verify stored bytes
        const toDownload = [];
        for (const [key, spec] of stemEntries) {
          let cacheHit = false;
          if (db) {
            try {
              const rec = await readCachedRecord(db, spec.id);
              if (rec && rec.bytes instanceof ArrayBuffer && rec.sha256 === spec.sha256) {
                const actualHash = await computeSha256Hex(rec.bytes);
                if (actualHash === spec.sha256) {
                  loadedBuffers[key] = rec.bytes;
                  progressByStem[key].loaded = rec.bytes.byteLength;
                  progressByStem[key].total = rec.bytes.byteLength;
                  cacheHit = true;
                } else {
                  await deleteCachedRecord(db, spec.id);
                }
              }
            } catch {
              // Proceed to fresh download
            }
          }
          if (!cacheHit) {
            toDownload.push([key, spec]);
          }
        }

        // 2. Download any uncached stem from allowlisted first-party R2 URLs & verify SHA-256
        if (toDownload.length > 0) {
          emitProgress("downloading");
          for (const [key, spec] of toDownload) {
            const buf = await fetchFromAllowedUrlsWithProgress(spec, (loaded, total) => {
              progressByStem[key].loaded = loaded;
              progressByStem[key].total = total;
              emitProgress("downloading");
            });

            emitProgress("verifying");
            const digestHex = await computeSha256Hex(buf);
            if (digestHex !== spec.sha256) {
              throw new Error(
                `SHA-256 integrity mismatch for ${spec.label} (expected ${spec.sha256.slice(0, 12)}…, got ${digestHex.slice(0, 12)}…).`
              );
            }

            if (db) {
              try {
                await writeCachedRecord(db, {
                  id: spec.id,
                  sha256: digestHex,
                  timeFrames: SPLEETER_DUAL_FP16_MANIFEST.timeFrames,
                  byteLength: buf.byteLength,
                  cachedAt: Date.now(),
                  bytes: buf,
                });
              } catch {
                // Non-fatal if disk quota is low; keep verified bytes in memory for current session
              }
            }
            loadedBuffers[key] = buf;
          }
        }

        emitProgress("ready");
        return {
          ok: true,
          vocalsBytes: loadedBuffers.vocals,
          accompanimentBytes: loadedBuffers.accompaniment,
          timeFrames: SPLEETER_DUAL_FP16_MANIFEST.timeFrames,
          tierAStrideFrames: SPLEETER_DUAL_FP16_MANIFEST.tierAStrideFrames,
          tierALookaheadFrames: SPLEETER_DUAL_FP16_MANIFEST.tierALookaheadFrames,
          tierBStrideFrames: SPLEETER_DUAL_FP16_MANIFEST.tierBStrideFrames,
          tierBLookaheadFrames: SPLEETER_DUAL_FP16_MANIFEST.tierBLookaheadFrames,
        };
      } catch (err) {
        return {
          ok: false,
          reason: "download-or-verify-failed",
          userMessage:
            "Music model unavailable offline — filtering seamlessly with Zero-Lag mode.",
          detail: err instanceof Error ? err.message : "Failed to load ONNX weights",
        };
      } finally {
        if (db) {
          try {
            db.close();
          } catch {
            // ignore
          }
        }
        activeLoadPromise = null;
      }
    })();

    return activeLoadPromise;
  }

  globalThis.KvlModelCache = {
    SPLEETER_DUAL_FP16_MANIFEST,
    SPLEETER_DUAL_INT8_MANIFEST: SPLEETER_DUAL_FP16_MANIFEST,
    ALLOWED_MODEL_HOSTS,
    assertAllowedFirstPartyUrl,
    computeSha256Hex,
    ensureSpleeterModelsLoaded,
  };
})();
