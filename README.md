# Keep Voice Live

100% local, zero-cloud speech enhancement browser extension (GPL-3.0-or-later). Uses DeepFilterNet3 (`48 kHz` WebAssembly SIMD Worker) plus an optional causal stereo Mid/Side pre-stage to reduce background music and noise in real time inside browser memory.

---

## Source Code Transparency (For Mozilla AMO & Store Reviewers)

- **All first-party extension files are unminified, unbundled, non-transpiled source files:**
  - Firefox target (`extension-firefox/`): `manifest.json`, `background.js`, `content-bridge.js`, `firefox-feeder-worklet.js`, `options.html`
  - Shared extension UI & Web Audio processors (`extension/`): `popup.html`, `popup.js`, `df3-worklet.js`, `kvl-worklet.js`, `df3-worker.js`, `icons/*`
- **Why compiled/generated artifacts are declared:**
  - `models/df_bg.wasm` (and the `wasm-bindgen` bindings inside `df3-worker.js`) is the unmodified upstream **DeepFilterNet3** Rust `libDF` WebAssembly SIMD binary from npm package `@lofcz/deepfilternet-web@0.1.0` (upstream `https://github.com/lofcz/DeepFilterNet`, fork of `https://github.com/Rikorose/DeepFilterNet`, dual-licensed `MIT OR Apache-2.0`).
  - Expected SHA-256 of `models/df_bg.wasm`: `596034b83a03b546f33daa14b791bcdb59655cb3a07053ac39ddb0ba42c52fa4`.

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
- **Optional (only if rebuilding `df_bg.wasm` from Rust source instead of using `@lofcz/deepfilternet-web@0.1.0`):**
  - **Rust toolchain `1.84+`** (`curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh`) with `rustup target add wasm32-unknown-unknown`
  - **`wasm-pack 0.13+`** (`cargo install wasm-pack`)
  - Build command (documented in `THIRD_PARTY_NOTICES.md`):
    ```bash
    git clone https://github.com/lofcz/DeepFilterNet.git
    cd DeepFilterNet
    RUSTFLAGS='-C target-feature=+simd128 --cfg getrandom_backend="wasm_js"' \
      wasm-pack build libDF --target web --release -- --features wasm --no-default-features
    ```

---

## Step-by-Step Build Instructions (Exact Firefox Add-on Output)

From the root of the source code directory:

1. **Install npm dependencies** (fetches `@lofcz/deepfilternet-web@0.1.0` containing `df_bg.wasm`):
   ```bash
   npm install --no-audit --no-fund
   ```

2. **Run the Firefox build script** (validates JS syntax, validates `extension-firefox/manifest.json`, verifies the SHA-256 checksum of `df_bg.wasm`, and assembles `dist-extension-firefox/`):
   ```bash
   npm run build:firefox
   ```
   *(Equivalently: `node scripts/build-firefox-amo.mjs`)*

3. **Result:**
   The exact packaged add-on files are generated in `dist-extension-firefox/` (with `manifest.json` at the folder root). Optionally run `npx --yes web-ext lint --source-dir dist-extension-firefox` to verify zero errors.

---

## Multi-Browser Distribution

See [`DISTRIBUTION.md`](./DISTRIBUTION.md) for Chrome Web Store, Microsoft Edge Add-ons, Opera Add-ons, and Firefox AMO submission steps.