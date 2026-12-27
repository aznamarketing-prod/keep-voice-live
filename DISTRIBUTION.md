# Keep Voice Live — Multi-Browser Distribution Guide

This guide explains how each downloadable GitHub Actions artifact maps to desktop browsers and extension stores, which builds are ready to submit immediately (**Phase 1**), and how to validate the **Phase 2** Firefox 140+ spike before uploading to Mozilla Add-ons (AMO).

---

## 1. Browser & Store Reuse Matrix

| Browser / Store | GitHub Actions Artifact | Store Fee | Status | How Users Install |
| --- | --- | --- | --- | --- |
| **Google Chrome** (Chrome Web Store) | `keep-voice-live-chrome-web-store` | $5 one-time | **Phase 1 — Ready Now** | Chrome Web Store |
| **Brave, Vivaldi, Arc** | *(Reuses Chrome Web Store listing automatically)* | $0 | **Phase 1 — Ready Now** | Users install directly from your Chrome Web Store link — no separate upload needed |
| **Microsoft Edge** (Edge Add-ons Store) | `keep-voice-live-edge-addons` | $0 | **Phase 1 — Ready Now** | Microsoft Partner Center (Edge Add-ons) |
| **Opera** (Opera Add-ons) | `keep-voice-live-chrome-web-store` *(same Chromium MV3 ZIP)* | $0 | **Phase 1 — After Quick Smoke Test** | Verify `tabCapture` + `offscreen` manually in desktop Opera before submitting |
| **Mozilla Firefox 140+ Desktop** (AMO) | `keep-voice-live-firefox-amo` | $0 | **Phase 2 — Hold for 1-Day Test Gate** | Load temporarily via `about:debugging` first; upload to AMO only after passing Section 4 |

> **All store ZIPs have `manifest.json` directly at the ZIP root** (no outer wrapper folder). Download the artifact from GitHub Actions → **Build MV3 Extension Artifact** → **Artifacts** and upload it directly.

---

## 2. Phase 1 — Microsoft Edge Add-ons Submission ($0 Fee)

`keep-voice-live-edge-addons` is byte-identical to the clean Chromium MV3 build (permissions locked to `activeTab`, `tabCapture`, `offscreen`, `storage`; zero `"key"` field; zero ONNX/ORT), and CI automatically verifies **Microsoft Edge Add-ons Developer Policy 1.1.2** (zero references to Chrome, Chromium, Firefox, or other browsers inside the extension UI).

### Edge Partner Center Checklist
1. Open [Microsoft Partner Center — Microsoft Edge program](https://partner.microsoft.com/en-us/dashboard/microsoftedge/overview) ($0 developer registration).
2. Upload **`keep-voice-live-edge-addons.zip`** from GitHub Actions.
3. Reuse the exact visual assets from **`keep-voice-live-store-assets.zip`**:
   - Store icon (`128×128`), Screenshots (`1280×800`, 24-bit opaque PNG), Promo tile (`440×280`).
4. **Important (Policy 1.1.2):** Do **not** mention "Chrome", "Chromium", or `chrome://` anywhere in your Edge store listing text, screenshots, or support notes. Use the Edge-clean copy below.

### Ready-to-Paste Microsoft Edge Store Listing Copy
- **Short description:**
  > 100% local, zero-cloud noise and background music reduction for clearer speech in any browser tab.
- **Full description:**
  > Keep Voice Live reduces background music, crowd noise, and room hum in real time so spoken voices are easier to hear in any Microsoft Edge tab—lectures, podcasts, interviews, livestreams, and online videos.
  >
  > **100% Local & Privacy-First**
  > - Runs completely inside your browser using a bundled DeepFilterNet3 WebAssembly engine.
  > - Zero cloud servers, zero accounts, zero analytics, and zero audio recording.
  > - Requests only minimal permissions (`activeTab`, `tabCapture`, `offscreen`, `storage`) and activates strictly when you click **Turn ON** or press `Alt+Shift+V` (`Option+Shift+V` on macOS).
  >
  > **Simple Controls**
  > - **Turn ON / Turn OFF:** Start or stop local voice filtering on the active tab in one click.
  > - **Bypass Toggle:** Instantly A/B compare original audio vs. filtered speech.
  > - **Music Side-Cut:** Extra reduction for wide stereo background music (toggle off for stereo interviews).
  > - **Fullscreen Shortcut (`Alt+Shift+V`):** Toggle filtering without leaving fullscreen video.
  >
  > Open-source under GPL-3.0-or-later (`https://github.com/aznamarketing-prod/keep-voice-live`).
- **Privacy Policy URL:** `https://keep-voice.com/privacy`
- **Support Contact:** `support@keep-voice.com`
- **Certification Notes (for Edge reviewers):**
  > Keep Voice Live processes active-tab audio strictly locally via `tabCapture` + an `offscreen` document (`USER_MEDIA` and `WORKERS` reasons) running a bundled DeepFilterNet3 WebAssembly worker (`models/df_bg.wasm`). No network requests are made and no user data is collected. To test: open any YouTube or speech+music video tab in Microsoft Edge, click the Keep Voice Live toolbar icon, and click "Turn ON".

---

## 3. Phase 1 — Opera Add-ons Gate (Quick Manual Smoke Test)

Before submitting `keep-voice-live-chrome-web-store.zip` to [Opera Add-ons](https://addons.opera.com/):
1. Install desktop Opera, open `opera://extensions`, enable **Developer mode**, and load the unpacked `keep-voice-live-chrome-web-store` folder.
2. Open a YouTube video with speech + background music and click **Turn ON**.
3. Verify:
   - Audio is filtered cleanly with zero silence or crash in Opera's offscreen document.
   - **Bypass** toggles smoothly between original and filtered audio.
   - **Turn OFF** cleanly restores native tab audio and closes the offscreen document.
   - `Alt+Shift+V` works without conflicting with Opera sidebar shortcuts.

---

## 4. Phase 2 — Firefox 140+ Spike: Mandatory 1-Day Test Gate (Hold Before AMO Upload)

Because Firefox does not support `tabCapture` or `offscreen`, the isolated `extension-firefox/` target uses a click-invoked active-tab bridge (`activeTab` + `scripting`, zero `host_permissions`) streaming `512`-sample stereo Int16 PCM over `browser.runtime.Port` to a Firefox MV3 background event page running DeepFilterNet3 WASM inside `moz-extension://`.

**Do not submit `keep-voice-live-firefox-amo.zip` to Mozilla Add-ons (AMO) until it passes these 4 empirical checks in Desktop Firefox 140+:**

1. **Load Unpacked in Firefox 140+:**
   - Download and unzip `keep-voice-live-firefox-amo.zip` from GitHub Actions.
   - Open `about:debugging#/runtime/this-firefox` → **Load Temporary Add-on…** → select `manifest.json`.
   - Click **Inspect** on Keep Voice Live to watch `[KeepVoiceLive Firefox Spike]` console logs.
2. **YouTube Lip-Sync & Audio Stability (10-Minute Continuous Play):**
   - Play a talking-head YouTube video with background music and click **Turn ON**.
   - **Pass criterion:** Lip-sync stays natural (no obvious audio lag), zero crackling/dropouts, and `feederUnderruns` stays near `0` across 10 minutes.
3. **MV3 Event-Page Sleep Recovery (60-Second Pause Test):**
   - While filtering is ON, pause the YouTube video for **60 seconds** (allowing Firefox's MV3 event page to suspend after ~30–40 s).
   - Press Play again.
   - **Pass criterion:** Original audio plays immediately with **zero silence gap** while the background event page wakes, then smoothly transitions back to filtered speech within ~1 second (`reconnectCount` increments cleanly).
4. **Edge-Case Safety Checks:**
   - **Multi-player page:** Open a page with 2+ `<video>`/`<audio>` elements → verify the teal Point-and-Pick overlay appears, clicking a player hooks it, and `Esc` cancels cleanly.
   - **Cross-origin non-CORS `<audio>`/`<video>`:** Verify Keep Voice Live aborts **before** hooking and shows a friendly notice while leaving original audio completely untouched.
   - **Embedded third-party `<iframe>` player:** Verify the popup shows *"Embedded third-party players can't be captured on this page — open the video in its own tab."*

---

## 5. Mozilla Add-ons (AMO) Submission Checklist (After Gate Passes)

Once the 1-day test gate passes in Firefox 140+:
1. Upload **`keep-voice-live-firefox-amo.zip`** to [addons.mozilla.org/developers](https://addons.mozilla.org/en-US/developers/).
2. **Built-in Manifest Declarations (already verified by CI & `web-ext lint`):**
   - `browser_specific_settings.gecko.id`: `keep-voice-live@keep-voice.com`
   - `strict_min_version`: `"140.0"` (desktop-only; `gecko_android` omitted)
   - `data_collection_permissions`: `{ "required": ["none"] }`
   - Permissions: `activeTab`, `scripting`, `storage` (zero `host_permissions`)
3. **AMO Reviewer Notes & Binary WASM Provenance:**
   - Because the bundle includes a compiled WebAssembly binary (`models/df_bg.wasm`), answer **"Yes"** if AMO asks whether any files are compiled/generated, and provide the exact upstream provenance & reproducible build details:
     - All JavaScript files (`background.js`, `content-bridge.js`, `popup.js`, `df3-worker.js`, `df3-worklet.js`, `firefox-feeder-worklet.js`, `kvl-worklet.js`) are unminified, human-readable source files directly in the repository (`https://github.com/aznamarketing-prod/keep-voice-live`).
     - `models/df_bg.wasm` is the unmodified upstream DeepFilterNet3 Rust/WASM build (`@lofcz/deepfilternet-web@0.1.0`, upstream `Rikorose/DeepFilterNet`, dual-licensed `MIT OR Apache-2.0`, SHA-256 `596034b83a03b546f33daa14b791bcdb59655cb3a07053ac39ddb0ba42c52fa4`, synced via `scripts/sync-wasm.mjs` and documented in `THIRD_PARTY_NOTICES.md`).
   - Attach the repository source archive (from GitHub Releases or `git archive`) if requested by AMO review.
4. **Support & Privacy Fields:**
   - Privacy Policy: `https://keep-voice.com/privacy`
   - Support Email: `support@keep-voice.com`
   - License: `GNU General Public License v3.0 or later (GPL-3.0-or-later)`
