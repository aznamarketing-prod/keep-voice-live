# Keep Voice Live (v1.2.0)

100% local, zero-cloud speech enhancement and background music separation browser extension (`GPL-3.0-or-later`). Uses a Two-Tier Hybrid WebAssembly Engine completely inside local browser memory:

1. **Tier 1 — Zero-Lag Voice (`< 40 ms` Live Mode):** Retuned DeepFilterNet3 (`48 kHz` single-threaded WebAssembly SIMD Worker, `20 dB` ceiling, `10%` `896`-sample phase-aligned dry Mid blend) paired with a `1024`-pt / `256`-hop Sqrt-Hann Causal Stereo Side-Cut pre-stage and loud-music speech-gated leveler.
2. **Tier 2 — Low-Latency Heavy Music (`~270–415 ms` Audio / `~0–16 ms` Opt-In A/V Lip-Sync):** Parallel 2-Worker Dual-Stem FP16 Deezer Spleeter 2-Stems (`T = 64` U-Net window, adaptive Tier A `3`-hop stride + `3`-hop lookahead or Tier B `6`-hop stride + `4`-hop lookahead, power-2 Wiener ratio mask with `1`-hop boundary crossfade + gated `> 11 kHz` vocal air restoration) cascaded into a synchronous Stereo `11 dB` DeepFilterNet3 post-polish stage, plus an opt-in WebGL2 HTML5 `<video>` lip-sync delay ring (`performance.now()` wall-clock synced across `0.5x–2.0x` playback speeds). Models are cached locally in `IndexedDB` on user opt-in from `https://downloads.keep-voice.com` / `https://keep-voice.com` and verified via Web Crypto SHA-256.

---

## Source Code Transparency (For Mozilla AMO & Store Reviewers)

- **All first-party extension files are unminified, unbundled, non-transpiled source files:**
  - Firefox target (`extension-firefox/`): `manifest.json`, `background.js`, `content-bridge.js`, `firefox-feeder-worklet.js`, `options.html`
  - Shared extension UI, model cache, video lip-sync bridge & Web Audio processors (`extension/`): `popup.html`, `popup.js`, `model-cache.js`, `video-sync-bridge.js`, `df3-worklet.js`, `kvl-worklet.js`, `df3-worker.js`, `spleeter-worker.js`, `spleeter-accomp-worker.js`, `icons/*`
- **Why third-party compiled/generated WebAssembly artifacts are declared:**
  1. `models/df_bg.wasm` (and `wasm-bindgen` glue in `df3-worker.js` / `spleeter-worker.js`): Unmodified upstream **DeepFilterNet3** Rust `libDF` WebAssembly SIMD binary from `@lofcz/deepfilternet-web@0.1.0` (`MIT OR Apache-2.0`).
     - Expected SHA-256: `596034b83a03b546f33daa14b791bcdb59655cb3a07053ac39ddb0ba42c52fa4`
  2. `ort/ort.wasm.bundle.min.mjs` and `ort/ort-wasm-simd-threaded.wasm`: Unmodified upstream **ONNX Runtime Web** slim CPU-only WebAssembly SIMD runtime from `onnxruntime-web@1.21.0` (`https://github.com/microsoft/onnxruntime`, `MIT License`).
     - Expected SHA-256 (`ort.wasm.bundle.min.mjs`): `51bd7168175767324ab0acfcfc4ca94a096a3826e3ebac9ccc4f195eb865f8dd`
     - Expected SHA-256 (`ort-wasm-simd-threaded.wasm`): `4b884c203b0fa48d057be3332c65513ff85aa3c5bddd6946acc0fab7ecda001d`

---

## Build Environment & Required Tools

- **Operating System:** Ubuntu 24.04 LTS (x86_64) or macOS / Windows WSL2
- **Required Runtime & Package Manager:**
  - **Node.js `22.x`** (tested on `22.24.0` / CI `node-version: "22"`)
  - **npm `10.x`** (bundled with Node.js 22)
- **Installing Node.js 22 on Ubuntu / Debian:**
  ```bash
  curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash -
  sudo apt-get install -y nodejs
  node -v   # v22.x
  npm -v    # 10.x
  ```

---

## Step-by-Step Build Instructions (Exact Firefox Add-on Output)

From the root of the source code directory:

1. **Install npm dependencies** (fetches `@lofcz/deepfilternet-web@0.1.0` and `onnxruntime-web`):
   ```bash
   npm install --no-audit --no-fund
   ```

2. **Run DSP phase-alignment & Firefox AMO reproducible build** (validates JS syntax, validates `extension-firefox/manifest.json`, verifies SHA-256 checksums of `df_bg.wasm` and `onnxruntime-web`, and assembles `dist-extension-firefox/`):
   ```bash
   node scripts/test-hybrid-dsp.mjs
   npm run build:firefox
   ```
   *(Equivalently: `node scripts/build-firefox-amo.mjs`)*

3. **Result:**
   The exact packaged add-on files are generated in `dist-extension-firefox/` (with `manifest.json` at the folder root). Optionally run `npx --yes web-ext lint --source-dir dist-extension-firefox` to verify zero errors.

---

## Preparing & Publishing Optional Tier 2 (`T = 64` FP16 Spleeter) Weights to Cloudflare R2

To generate the `T = 64` reshaped Dual-Stem FP16 Spleeter ONNX models (`vocals.t64.fp16.onnx` and `accompaniment.t64.fp16.onnx`, `~19.5 MB × 2`), verify Tier A (`S=3, L=3`) and Tier B (`S=6, L=4`) SIR parity (`>= 20 dB`), and automatically stamp their SHA-256 digests into `extension/model-cache.js`:

```bash
python3 -m pip install --upgrade onnx onnxruntime numpy
python3 scripts/prepare-spleeter-models.py
```

Then follow the printed `wrangler r2 object put` commands to upload both files to `downloads.keep-voice.com` / `keep-voice.com` under `/models/spleeter-2stems-fp16-t64/`.

---

## Multi-Browser Distribution

See [`DISTRIBUTION.md`](./DISTRIBUTION.md) for Chrome Web Store, Microsoft Edge Add-ons, Opera Add-ons, and Firefox AMO submission steps.