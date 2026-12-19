// Keep Voice Live — MV3 Popup Controller (GPL-3.0-or-later)
// Receives live telemetry over a runtime.Port only while open (zero background storage.local churn).
"use strict";

const toggleBtn = document.getElementById("toggleBtn");
const bypassBtn = document.getElementById("bypassBtn");
const restoreBtn = document.getElementById("restoreBtn");
const resetDefaultsBtn = document.getElementById("resetDefaultsBtn");
const modelSelect = document.getElementById("modelSelect");
const fastEnhancerPanel = document.getElementById("fastEnhancerPanel");
const feWeightBadge = document.getElementById("feWeightBadge");
const feWeightInfo = document.getElementById("feWeightInfo");
const openWeightsBtn = document.getElementById("openWeightsBtn");
const neuralControls = document.getElementById("neuralControls");
const dfOnlyControls = document.getElementById("dfOnlyControls");
const attenSlider = document.getElementById("attenSlider");
const attenVal = document.getElementById("attenVal");
const betaSlider = document.getElementById("betaSlider");
const betaVal = document.getElementById("betaVal");
const dryBlendSlider = document.getElementById("dryBlendSlider");
const dryBlendVal = document.getElementById("dryBlendVal");
const smoothTransitionsToggle = document.getElementById("smoothTransitionsToggle");
const levelerToggle = document.getElementById("levelerToggle");
const sideCutToggle = document.getElementById("sideCutToggle");
const presetButtons = Array.from(document.querySelectorAll("button.preset"));
const metricsBox = document.getElementById("metricsBox");
const errBox = document.getElementById("errBox");

let latestState = {
  active: false,
  bypass: false,
  tabId: null,
  capturedTabTitle: "",
  currentActiveTabId: null,
  currentActiveTabTitle: "",
  currentActiveTabAudible: false,
  model: "deepfilternet3",
  sideCutEnabled: true,
  smoothTransitionsEnabled: true,
  attenuationLimit: 32,
  postFilterBeta: 0.015,
  levelerEnabled: true,
  dryBlendPct: 0,
  customFastEnhancerMeta: null,
  runtimeLabel: "Idle",
  frameLength: 480,
  sampleRate: null,
  sampleRateMismatch: false,
  avgFrameMs: 0,
  estimatedDeltaMs: 0,
  arrivalP50Ms: 0,
  arrivalP99Ms: 0,
  arrivalMaxMs: 0,
  targetBufferFrames: 2,
  underrunCount: 0,
  levelerPhase: "off",
  levelerRefDb: null,
  levelerGainDb: 0,
  workerStallTripped: false,
  watchdogReason: null,
  drmSilentInput: false,
  streamTrackState: "unknown",
  lastError: null,
};

function normalizeModelId(model) {
  if (model === "causal-mid-side-dsp") return "causal-mid-side-dsp";
  if (model === "fastenhancer-l-48k") return "fastenhancer-l-48k";
  return "deepfilternet3";
}

function formatSignedDb(val) {
  const n = Number(val) || 0;
  return `${n >= 0 ? "+" : ""}${n.toFixed(1)} dB`;
}

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function renderState(state) {
  latestState = { ...latestState, ...state };
  const s = latestState;

  const normalizedModel = normalizeModelId(s.model);
  modelSelect.value = normalizedModel;
  neuralControls.style.display = normalizedModel === "causal-mid-side-dsp" ? "none" : "block";
  dfOnlyControls.style.display = normalizedModel === "deepfilternet3" ? "block" : "none";
  fastEnhancerPanel.style.display = normalizedModel === "fastenhancer-l-48k" ? "block" : "none";

  const customMeta = s.customFastEnhancerMeta;
  if (customMeta && customMeta.fileName) {
    const mb = ((customMeta.byteSize || 0) / (1024 * 1024)).toFixed(2);
    feWeightBadge.textContent = `Custom (${mb} MB)`;
    feWeightInfo.textContent = `Armed: ${customMeta.fileName} (saved locally in IndexedDB).`;
    openWeightsBtn.textContent = "Change / Reset .onnx in Tab";
  } else {
    feWeightBadge.textContent = "Bundled MIT";
    feWeightInfo.textContent =
      "Using bundled MIT baseline. Load your DnR-v3 music-removal .onnx once in a tab to persist locally.";
    openWeightsBtn.textContent = "Load Custom .onnx in Tab";
  }

  const atten = typeof s.attenuationLimit === "number" ? s.attenuationLimit : 32;
  const beta = typeof s.postFilterBeta === "number" ? s.postFilterBeta : 0.015;
  const dryBlend = typeof s.dryBlendPct === "number" ? s.dryBlendPct : 0;
  attenSlider.value = String(atten);
  attenVal.textContent = `${atten} dB`;
  betaSlider.value = String(beta);
  betaVal.textContent = beta.toFixed(3).replace(/0$/, "");
  dryBlendSlider.value = String(dryBlend);
  dryBlendVal.textContent = `${dryBlend}%`;
  smoothTransitionsToggle.checked = s.smoothTransitionsEnabled !== false;
  levelerToggle.checked = s.levelerEnabled !== false;
  sideCutToggle.checked = s.sideCutEnabled !== false;

  presetButtons.forEach((btn) => {
    const val = Number(btn.getAttribute("data-atten"));
    btn.classList.toggle("selected", val === atten);
  });

  const tabMismatch =
    s.active &&
    typeof s.tabId === "number" &&
    typeof s.currentActiveTabId === "number" &&
    s.tabId !== s.currentActiveTabId;

  if (!s.active) {
    toggleBtn.textContent = "Turn ON";
    toggleBtn.disabled = false;
  } else if (tabMismatch) {
    toggleBtn.textContent = "Capture This Tab";
    toggleBtn.disabled = false;
  } else if (s.drmSilentInput || s.streamTrackState === "ended" || s.streamTrackState === "muted") {
    toggleBtn.textContent = "Recapture Tab";
    toggleBtn.disabled = false;
  } else {
    toggleBtn.textContent = "Processing Active";
    toggleBtn.disabled = true;
  }

  restoreBtn.disabled = !s.active;
  bypassBtn.disabled = !s.active;
  bypassBtn.textContent = s.bypass ? "A/B Bypass: ON" : "A/B Bypass: OFF";
  bypassBtn.className = s.bypass ? "active-bypass" : "";

  const srText = !s.active
    ? "—"
    : s.sampleRate
    ? s.sampleRateMismatch
      ? `<span class="warn">${s.sampleRate} Hz (Non-48 kHz!)</span>`
      : `${s.sampleRate} Hz (Native 48k OK)`
    : "Checking...";

  const delayText =
    s.active && s.estimatedDeltaMs > 0
      ? `~${s.estimatedDeltaMs.toFixed(1)} ms (est. — clap &lt;100 ms)`
      : "—";

  const gapText =
    s.active && s.arrivalMaxMs > 0
      ? `${s.arrivalP50Ms.toFixed(1)} / ${s.arrivalP99Ms.toFixed(1)} / ${s.arrivalMaxMs.toFixed(1)} ms`
      : s.active
      ? "Measuring..."
      : "—";

  const frameLen = s.frameLength || (normalizedModel === "fastenhancer-l-48k" ? 200 : 480);
  const frameBudgetMs = (frameLen / 48000) * 1000;
  const bufFrames = s.targetBufferFrames || (frameLen === 200 ? 5 : 2);
  const bufMs = (bufFrames * frameBudgetMs).toFixed(1);
  const frameTimingText =
    s.avgFrameMs > 0 ? `${s.avgFrameMs.toFixed(2)}/${frameBudgetMs.toFixed(2)} ms` : "—";
  const bufferText = s.active
    ? `${bufFrames}f (${bufMs} ms) · Frame ${frameTimingText} · Underruns: ${s.underrunCount || 0}`
    : "—";

  let levelerText = "—";
  if (s.active) {
    if (s.levelerEnabled === false || s.levelerPhase === "off") {
      levelerText = "OFF (0.0 dB)";
    } else if (s.levelerPhase === "learning") {
      levelerText =
        typeof s.levelerRefDb === "number"
          ? `Learning... (~${s.levelerRefDb.toFixed(0)} dBFS · ${formatSignedDb(s.levelerGainDb)})`
          : "Learning voice (~2.5s)...";
    } else if (s.levelerPhase === "relearning") {
      levelerText = `Re-learning... (${typeof s.levelerRefDb === "number" ? s.levelerRefDb.toFixed(0) : "—"} dBFS · ${formatSignedDb(s.levelerGainDb)})`;
    } else {
      levelerText = `Active (Ref ${typeof s.levelerRefDb === "number" ? s.levelerRefDb.toFixed(0) : "—"} dBFS · ${formatSignedDb(s.levelerGainDb)})`;
    }
  }

  const watchdogText = s.workerStallTripped
    ? `<span class="warn">Tripped (${s.watchdogReason || "stall"})</span>`
    : s.active
    ? "Armed (Worker stall / NaN)"
    : "Ready";

  let inputText = "—";
  if (s.active) {
    if (tabMismatch) {
      inputText = '<span class="warn">Other Tab Captured — click Capture This Tab</span>';
    } else if (s.streamTrackState === "ended" || s.streamTrackState === "muted") {
      inputText = `<span class="warn">Stream ${s.streamTrackState} — click Recapture Tab</span>`;
    } else if (s.drmSilentInput) {
      inputText = '<span class="warn">Silent Input (Paused / DRM / No Audio)</span>';
    } else {
      inputText = "Active PCM";
    }
  }

  const tabText = !s.active
    ? "—"
    : tabMismatch
    ? `<span class="warn">${escapeHtml((s.capturedTabTitle || `Tab #${s.tabId}`).slice(0, 32))} (Not this tab!)</span>`
    : escapeHtml((s.capturedTabTitle || `Tab #${s.tabId}`).slice(0, 36));

  metricsBox.innerHTML =
    `State: ${s.active ? (s.bypass ? "Bypassed (Raw Stereo)" : "Filtering Active") : "Idle"}<br />` +
    `Captured Tab: ${tabText}<br />` +
    `Runtime: ${s.active ? s.runtimeLabel : "—"}<br />` +
    `Sample Rate: ${srText}<br />` +
    `Est. Delay: ${delayText}<br />` +
    `Arrival p50/p99/max: ${gapText}<br />` +
    `Buffer / Underruns: ${bufferText}<br />` +
    `Leveler: ${levelerText}<br />` +
    `Stall Watchdog: ${watchdogText}<br />` +
    `Input Signal: ${inputText}`;

  errBox.textContent = s.lastError || "";
}

// Open live telemetry port only while popup is visible
const port = chrome.runtime.connect({ name: "telemetry" });
port.onMessage.addListener((msg) => {
  if (msg && msg.type === "state" && msg.state) {
    renderState(msg.state);
  }
});

openWeightsBtn.addEventListener("click", () => {
  chrome.runtime.openOptionsPage();
});

toggleBtn.addEventListener("click", () => {
  void chrome.runtime.sendMessage({ type: "TOGGLE_ON" });
});

restoreBtn.addEventListener("click", () => {
  void chrome.runtime.sendMessage({ type: "RESTORE_ORIGINAL" });
});

resetDefaultsBtn.addEventListener("click", () => {
  void chrome.runtime.sendMessage({ type: "RESET_SMOOTH_DEFAULTS" });
});

bypassBtn.addEventListener("click", () => {
  void chrome.runtime.sendMessage({ type: "SET_BYPASS", bypass: !latestState.bypass });
});

modelSelect.addEventListener("change", () => {
  void chrome.runtime.sendMessage({ type: "SET_MODEL", model: modelSelect.value });
});

presetButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    const val = Number(btn.getAttribute("data-atten"));
    attenVal.textContent = `${val} dB`;
    attenSlider.value = String(val);
    void chrome.runtime.sendMessage({ type: "SET_CONFIG", attenuationLimit: val });
  });
});

attenSlider.addEventListener("input", () => {
  const val = Number(attenSlider.value);
  attenVal.textContent = `${val} dB`;
  void chrome.runtime.sendMessage({ type: "SET_CONFIG", attenuationLimit: val });
});

betaSlider.addEventListener("input", () => {
  const val = Number(betaSlider.value);
  betaVal.textContent = val.toFixed(3).replace(/0$/, "");
  void chrome.runtime.sendMessage({ type: "SET_CONFIG", postFilterBeta: val });
});

dryBlendSlider.addEventListener("input", () => {
  const val = Number(dryBlendSlider.value);
  dryBlendVal.textContent = `${val}%`;
  void chrome.runtime.sendMessage({ type: "SET_CONFIG", dryBlendPct: val });
});

smoothTransitionsToggle.addEventListener("change", () => {
  void chrome.runtime.sendMessage({
    type: "SET_CONFIG",
    smoothTransitionsEnabled: smoothTransitionsToggle.checked,
  });
});

levelerToggle.addEventListener("change", () => {
  void chrome.runtime.sendMessage({
    type: "SET_CONFIG",
    levelerEnabled: levelerToggle.checked,
  });
});

sideCutToggle.addEventListener("change", () => {
  void chrome.runtime.sendMessage({
    type: "SET_CONFIG",
    sideCutEnabled: sideCutToggle.checked,
  });
});

renderState(latestState);
