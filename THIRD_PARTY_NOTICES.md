# Third-Party Notices & GPLv3 Corresponding Source Provenance

Keep Voice Live is licensed under the **GNU General Public License v3.0 or later** (`LICENSE`).
Under GPLv3 Section 6, this document records the upstream source repositories, versions, licenses, reproducible build recipes, and SHA-256 checksums for all pre-compiled WASM and ONNX binary artifacts used by Keep Voice Live.

> **Gate 4 Status (Open for v1):** This file documents **code and model-weight license/build provenance**. While DeepFilterNet3, ONNX Runtime Web, and Deezer Spleeter 2-Stems code and checkpoints are published under **MIT / Apache-2.0**, the DeepFilterNet3 paper notes oversampling of PTDB-TUG (which historically carried non-commercial wording). Upstream training-dataset provenance review (**Gate 4**) remains transparently documented as open for this free, open-source v1 release, with full commercial-grade dataset provenance targeted for v2.

---

## Bundled in the MV3 Extension Packages (Chrome Web Store, Microsoft Edge Add-ons, Firefox 140+ AMO)

### 1. DeepFilterNet3 WebAssembly Binary (`models/df_bg.wasm`)
- **Upstream Source:** `https://github.com/Rikorose/DeepFilterNet` (Rust `libDF`) and browser SIMD fork `https://github.com/lofcz/DeepFilterNet` (`packages/web`)
- **NPM Package & Version:** `@lofcz/deepfilternet-web@0.1.0`
- **License:** Dual-licensed under **MIT OR Apache-2.0**
- **SHA-256 (`df_bg.wasm`):** `596034b83a03b546f33daa14b791bcdb59655cb3a07053ac39ddb0ba42c52fa4`
- **Corresponding Source Build Recipe:**
  ```bash
  git clone https://github.com/lofcz/DeepFilterNet.git
  cd DeepFilterNet
  RUSTFLAGS='-C target-feature=+simd128 --cfg getrandom_backend="wasm_js"' \
    wasm-pack build libDF --target web --release -- --features wasm --no-default-features
  ```
- **CI Sync Script:** `scripts/sync-wasm.mjs` copies `node_modules/@lofcz/deepfilternet-web/dist/df_bg.wasm` deterministically and `.github/workflows/build-extension.yml` + `scripts/build-firefox-amo.mjs` verify its SHA-256 hash prior to packaging.

### 2. ONNX Runtime Web — Slim CPU WASM SIMD Bundle (`ort/ort.wasm.bundle.min.mjs`, `ort/ort-wasm-simd-threaded.wasm`)
- **Upstream Source:** `https://github.com/microsoft/onnxruntime` (`js/web`)
- **NPM Package & Version:** `onnxruntime-web@1.31.1`
- **License:** **MIT License**
- **SHA-256 (`ort.wasm.bundle.min.mjs`):** `51bd7168175767324ab0acfcfc4ca94a096a3826e3ebac9ccc4f195eb865f8dd`
- **SHA-256 (`ort-wasm-simd-threaded.wasm`):** `4b884c203b0fa48d057be3332c65513ff85aa3c5bddd6946acc0fab7ecda001d`
- **Corresponding Source Build Recipe:** Official CPU-only WebAssembly SIMD release binaries built from `microsoft/onnxruntime` (`./build.sh --config Release --build_wasm --enable_wasm_simd --enable_wasm_threads`). Executed strictly single-threaded (`ort.env.wasm.numThreads = 1`, `ort.env.wasm.proxy = false`, preloaded via `ort.env.wasm.wasmBinary`) with zero `SharedArrayBuffer` and zero dynamic `.mjs` fetch.

---

## On-Demand First-Party Cached Tier 2 Model (NOT Bundled in Store Extension ZIPs)

### 3. Deezer Spleeter 2-Stems (`T = 64` Dual-Stem FP16 ONNX: `vocals.t64.fp16.onnx`, `accompaniment.t64.fp16.onnx`)
- **Upstream Model Source:** `https://github.com/deezer/spleeter` (2stems U-Net checkpoint, **MIT License**)
- **Upstream ONNX Conversion:** `https://github.com/k2-fsa/sherpa-onnx` (`releases/tag/source-separation-models`, `scripts/spleeter`, **Apache-2.0 / MIT**)
- **License:** **MIT License**
- **Reproducible `T = 64` Graph Reshape & FP16 Weight Compression Recipe:**
  ```bash
  python3 -m pip install onnx onnxruntime numpy
  python3 scripts/prepare-spleeter-models.py
  ```
- **Delivery & Verification:** Downloaded only upon explicit user opt-in to **Heavy Music** mode strictly from `https://downloads.keep-voice.com` / `https://keep-voice.com`, cryptographically verified via Web Crypto `SHA-256` against pinned digests in `extension/model-cache.js`, and cached locally in browser `IndexedDB` (`kvl-models-v1`).

---

## Repository Gate 1 Web Harness Only (NOT Bundled in Store Extension ZIPs)

### 4. FastEnhancer-L 48k ONNX Weights (`public/models/fastenhancer_l_48k.onnx`)
- **Upstream Source:** `https://github.com/aask1357/fastenhancer` (`onnx-48khz-v1/fastenhancer_l.onnx`, **MIT License**)
- **SHA-256 (`fastenhancer_l_48k.onnx`):** `d7138309ec98266c668b2f86658fcc8f4e82ded67cd7fc8d6598534104b4bf89`

### 5. GTCRN ONNX Weights (`public/models/gtcrn_simple.onnx`)
- **Upstream Source:** `https://github.com/Xiaobin-Rong/gtcrn` (mirrored via `k2-fsa/sherpa-onnx` `speech-enhancement-models/gtcrn_simple.onnx`, **MIT License**)
- **SHA-256 (`gtcrn_simple.onnx`):** `e77603ac0c23dac3227dd2d7135b3a585cbee2679048aecfa886657d3ae1b534`

### 6. Additional Web Harness ORT Files (`public/ort/ort.wasm.min.js`, `public/ort/ort-wasm-simd-threaded.mjs`)
- **NPM Package & Version:** `onnxruntime-web@1.31.1` (**MIT License**)
- **SHA-256 (`ort.wasm.min.js`):** `b8a78c408c40da65fdc8ba0846f7b2948e92a4c6d6b23cc8e4165e428ad95443`
- **SHA-256 (`ort-wasm-simd-threaded.mjs`):** `30ed0b5cd1182ede931fea448afb567d4dc705ec957af09f108a2be5f770dac3`
