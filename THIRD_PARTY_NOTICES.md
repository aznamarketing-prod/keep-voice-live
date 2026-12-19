# Third-Party Notices & GPLv3 Corresponding Source Provenance

Keep Voice Live is licensed under the **GNU General Public License v3.0 or later** (`LICENSE`).
Under GPLv3 Section 6, this document records the upstream source repositories, versions, licenses, reproducible build recipes, and SHA-256 checksums for all pre-compiled WASM and ONNX binary artifacts bundled during CI packaging.

> **Gate 4 Status (Open):** This file documents **code and model-weight license/build provenance only**. Upstream training-dataset provenance and licensing review (**Gate 4**) remains **open** and is NOT cleared by this 2-week spike.

---

## 1. DeepFilterNet3 WebAssembly Binary (`models/df_bg.wasm`)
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
- **CI Sync Script:** `scripts/sync-wasm.mjs` copies `node_modules/@lofcz/deepfilternet-web/dist/df_bg.wasm` deterministically and `.github/workflows/build-extension.yml` verifies its SHA-256 hash prior to packaging.

---

## 2. FastEnhancer-L 48k ONNX Weights (`models/fastenhancer_l_48k.onnx`)
- **Upstream Source:** `https://github.com/aask1357/fastenhancer`
- **Release Artifact:** `onnx-48khz-v1/fastenhancer_l.onnx`
- **License:** **MIT License**
- **SHA-256 (`fastenhancer_l_48k.onnx`):** `d7138309ec98266c668b2f86658fcc8f4e82ded67cd7fc8d6598534104b4bf89`

---

## 3. GTCRN ONNX Weights (`models/gtcrn_simple.onnx`)
- **Upstream Source:** `https://github.com/Xiaobin-Rong/gtcrn` (streaming ONNX export mirrored via `https://github.com/k2-fsa/sherpa-onnx` release `speech-enhancement-models/gtcrn_simple.onnx`)
- **License:** **MIT License**
- **SHA-256 (`gtcrn_simple.onnx`):** `e77603ac0c23dac3227dd2d7135b3a585cbee2679048aecfa886657d3ae1b534`

---

## 4. ONNX Runtime Web (`ort/ort.wasm.min.js`, `ort/ort-wasm-simd-threaded.{wasm,mjs}`)
- **Upstream Source:** `https://github.com/microsoft/onnxruntime`
- **NPM Package & Version:** `onnxruntime-web@1.31.1`
- **License:** **MIT License**
- **SHA-256 (`ort.wasm.min.js`):** `b8a78c408c40da65fdc8ba0846f7b2948e92a4c6d6b23cc8e4165e428ad95443`
- **SHA-256 (`ort-wasm-simd-threaded.wasm`):** `4b884c203b0fa48d057be3332c65513ff85aa3c5bddd6946acc0fab7ecda001d`
- **SHA-256 (`ort-wasm-simd-threaded.mjs`):** `30ed0b5cd1182ede931fea448afb567d4dc705ec957af09f108a2be5f770dac3`
- **Corresponding Source Build Recipe:** Official release binaries built from `microsoft/onnxruntime` (`js/web`) with Emscripten WASM SIMD enabled (`./build.sh --config Release --build_wasm --enable_wasm_simd --enable_wasm_threads`). Executed strictly single-threaded (`ort.env.wasm.numThreads = 1`) with zero `SharedArrayBuffer`.
