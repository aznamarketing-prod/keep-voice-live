// Keep Voice Live — Minimal MV3 Popup Controller (GPL-3.0-or-later)
// Runs the standard DeepFilterNet3 preset (45 dB, beta 0.005, 0% dry, steady leveler) in background.
"use strict";

const statusBadge = document.getElementById("statusBadge");
const statusCard = document.getElementById("statusCard");
const statusLabel = document.getElementById("statusLabel");
const tabName = document.getElementById("tabName");
const noticeBox = document.getElementById("noticeBox");
const primaryBtn = document.getElementById("primaryBtn");
const offBtn = document.getElementById("offBtn");
const bypassRow = document.getElementById("bypassRow");
const bypassBtn = document.getElementById("bypassBtn");
const sideCutToggle = document.getElementById("sideCutToggle");
const errBox = document.getElementById("errBox");

let latestState = {
  active: false,
  bypass: false,
  tabId: null,
  capturedTabTitle: "",
  currentActiveTabId: null,
  sideCutEnabled: true,
  workerStallTripped: false,
  watchdogReason: null,
  drmSilentInput: false,
  streamTrackState: "unknown",
  lastError: null,
};

function truncateCodePoints(str, maxLen) {
  const chars = Array.from(String(str || ""));
  if (chars.length <= maxLen) return chars.join("");
  return `${chars.slice(0, maxLen).join("")}…`;
}

function renderState(state) {
  latestState = { ...latestState, ...state };
  const s = latestState;

  sideCutToggle.checked = s.sideCutEnabled !== false;

  const tabMismatch =
    s.active &&
    typeof s.tabId === "number" &&
    typeof s.currentActiveTabId === "number" &&
    s.tabId !== s.currentActiveTabId;

  const streamNeedsRecapture =
    s.active &&
    (s.drmSilentInput || s.streamTrackState === "ended" || s.streamTrackState === "muted");

  if (!s.active) {
    statusBadge.textContent = "OFF";
    statusBadge.className = "badge";
    statusCard.style.display = "none";
    primaryBtn.style.display = "block";
    primaryBtn.textContent = "Turn ON";
    primaryBtn.disabled = false;
    offBtn.style.display = "none";
    bypassRow.style.display = "none";
  } else {
    statusBadge.textContent = s.bypass ? "BYPASSED" : "ON";
    statusBadge.className = s.bypass ? "badge bypass" : "badge on";
    statusCard.style.display = "block";
    statusLabel.textContent = s.bypass ? "Bypassed (original audio) on:" : "Filtering voice on:";
    tabName.textContent = truncateCodePoints(s.capturedTabTitle || `Tab #${s.tabId}`, 38);

    if (tabMismatch) {
      noticeBox.textContent = "You are viewing a different tab.";
      noticeBox.style.display = "block";
      primaryBtn.style.display = "block";
      primaryBtn.textContent = "Switch to This Tab";
      primaryBtn.disabled = false;
    } else if (streamNeedsRecapture) {
      noticeBox.textContent =
        s.streamTrackState === "ended" || s.streamTrackState === "muted"
          ? "Audio stream stopped — click Recapture."
          : "No tab audio detected (paused or DRM-protected).";
      noticeBox.style.display = "block";
      primaryBtn.style.display = "block";
      primaryBtn.textContent = "Recapture Tab";
      primaryBtn.disabled = false;
    } else if (s.workerStallTripped) {
      noticeBox.textContent = `Bypassed safely: ${s.watchdogReason || "processing stall"}`;
      noticeBox.style.display = "block";
      primaryBtn.style.display = "block";
      primaryBtn.textContent = "Restart Filter";
      primaryBtn.disabled = false;
    } else {
      noticeBox.style.display = "none";
      primaryBtn.style.display = "none";
    }

    offBtn.style.display = "block";
    bypassRow.style.display = "flex";
    bypassBtn.textContent = s.bypass ? "Bypass: ON (Original)" : "Bypass: OFF (Filtered)";
    bypassBtn.className = s.bypass ? "active-bypass" : "";
  }

  errBox.textContent = s.lastError || "";
}

const port = chrome.runtime.connect({ name: "telemetry" });
port.onMessage.addListener((msg) => {
  if (msg && msg.type === "state" && msg.state) {
    renderState(msg.state);
  }
});

primaryBtn.addEventListener("click", () => {
  void chrome.runtime.sendMessage({ type: "TOGGLE_ON" });
});

offBtn.addEventListener("click", () => {
  void chrome.runtime.sendMessage({ type: "RESTORE_ORIGINAL" });
});

bypassBtn.addEventListener("click", () => {
  void chrome.runtime.sendMessage({ type: "SET_BYPASS", bypass: !latestState.bypass });
});

sideCutToggle.addEventListener("change", () => {
  void chrome.runtime.sendMessage({
    type: "SET_CONFIG",
    sideCutEnabled: sideCutToggle.checked,
  });
});

renderState(latestState);
