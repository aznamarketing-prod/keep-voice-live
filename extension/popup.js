// Keep Voice Live v1.2.0 — Minimal MV3 Popup Controller (GPL-3.0-or-later)
// Shared across desktop MV3 extension builds with strict browser-neutral UI copy.
"use strict";

const extApi = typeof browser !== "undefined" ? browser : chrome;

const statusBadge = document.getElementById("statusBadge");
const statusCard = document.getElementById("statusCard");
const statusLabel = document.getElementById("statusLabel");
const tabName = document.getElementById("tabName");
const noticeBox = document.getElementById("noticeBox");
const primaryBtn = document.getElementById("primaryBtn");
const offBtn = document.getElementById("offBtn");
const bypassRow = document.getElementById("bypassRow");
const bypassBtn = document.getElementById("bypassBtn");
const modeLiveBtn = document.getElementById("modeLiveBtn");
const modeMusicBtn = document.getElementById("modeMusicBtn");
const modeLatencyMeta = document.getElementById("modeLatencyMeta");
const modeHint = document.getElementById("modeHint");
const videoSyncCard = document.getElementById("videoSyncCard");
const videoSyncToggle = document.getElementById("videoSyncToggle");
const videoSyncHint = document.getElementById("videoSyncHint");
const sideCutCard = document.getElementById("sideCutCard");
const sideCutToggle = document.getElementById("sideCutToggle");
const sideCutHint = document.getElementById("sideCutHint");
const errBox = document.getElementById("errBox");

let latestState = {
  active: false,
  pickerActive: false,
  bypass: false,
  tabId: null,
  capturedTabTitle: "",
  currentActiveTabId: null,
  sideCutEnabled: true,
  processingMode: "live",
  videoSyncEnabled: false,
  activeTier: "tier1-df3",
  modelCacheState: "idle",
  modelDownloadPct: 0,
  spleeterBackend: null,
  df3PolishActive: false,
  measuredAudioDelayMs: 0,
  estimatedDeltaMs: 0,
  videoSyncState: "off",
  workerStallTripped: false,
  watchdogReason: null,
  drmSilentInput: false,
  streamTrackState: "unknown",
  noticeText: null,
  lastError: null,
};

function truncateCodePoints(str, maxLen) {
  const chars = Array.from(String(str || ""));
  if (chars.length <= maxLen) return chars.join("");
  return `${chars.slice(0, maxLen).join("")}…`;
}

function describeVideoSyncHint(s, tier2Active) {
  if (!s.videoSyncEnabled) {
    return "Delays HTML5 video frames locally to match Heavy Music vocal timing.";
  }
  if (!tier2Active) {
    return "Enabled · activates automatically when Heavy Music separation starts on a video.";
  }
  switch (s.videoSyncState) {
    case "syncing": {
      const ms = Math.round(s.measuredAudioDelayMs || s.estimatedDeltaMs || 285);
      return `Active · delaying video by ${ms} ms for lip-sync.`;
    }
    case "no-video":
      return "Audio-only tab — video frame delay not needed.";
    case "bypassed-drm":
      return "DRM-protected video stream — video frame delay bypassed automatically.";
    case "bypassed-live":
      return "Live stream element — video frame delay bypassed.";
    case "bypassed-cors":
      return "Cross-origin video surface — video frame delay bypassed safely.";
    case "bypassed-pip":
      return "Picture-in-Picture or direct video fullscreen — frame delay paused.";
    case "bypassed-context-lost":
      return "Graphics context unavailable — showing native video frame.";
    case "permission-needed":
      return "Toggle off and back on to grant optional tab video sync access.";
    default:
      return "Preparing local HTML5 video lip-sync buffer…";
  }
}

function renderModeControls(s) {
  const isMusicMode = s.processingMode === "music";
  const tier2Active = s.active && s.activeTier === "tier2-spleeter" && !s.bypass;

  modeLiveBtn.classList.toggle("active", !isMusicMode);
  modeLiveBtn.setAttribute("aria-pressed", String(!isMusicMode));
  modeMusicBtn.classList.toggle("active", isMusicMode);
  modeMusicBtn.setAttribute("aria-pressed", String(isMusicMode));

  if (!isMusicMode) {
    modeLatencyMeta.textContent = "<40 ms";
    modeHint.textContent =
      "Instant natural voice clarity for live streams, calls, and everyday videos.";
  } else if (s.modelCacheState === "downloading") {
    modeLatencyMeta.textContent = `${s.modelDownloadPct || 0}%`;
    modeHint.textContent = `Caching local music model (${s.modelDownloadPct || 0}%) · Zero-Lag active meanwhile.`;
  } else if (s.modelCacheState === "verifying") {
    modeLatencyMeta.textContent = "SHA-256";
    modeHint.textContent = "Verifying local music model checksum before switching…";
  } else if (tier2Active) {
    const delaySec = ((s.measuredAudioDelayMs || s.estimatedDeltaMs || 295) / 1000).toFixed(2);
    modeLatencyMeta.textContent =
      s.videoSyncEnabled && s.videoSyncState === "syncing"
        ? "Lip-Synced · Stereo"
        : `Stereo · ~${delaySec}s`;
    modeHint.textContent = s.df3PolishActive
      ? "Dual-stem T=64 separator + DeepFilterNet3 residual polish active (true stereo)."
      : "Dual-stem T=64 neural music separator active (true stereo vocals, zero dry bleed).";
  } else {
    modeLatencyMeta.textContent = "~0.28–0.41s";
    modeHint.textContent =
      "Low-latency dual-stem neural music removal (~39 MB one-time local cache).";
  }

  if (videoSyncCard && videoSyncToggle && videoSyncHint) {
    videoSyncCard.style.display = isMusicMode ? "flex" : "none";
    videoSyncToggle.checked = Boolean(s.videoSyncEnabled);
    videoSyncHint.textContent = describeVideoSyncHint(s, tier2Active);
  }

  sideCutToggle.checked = s.sideCutEnabled !== false;
  sideCutCard.classList.toggle("superseded", tier2Active);
  sideCutHint.textContent = tier2Active
    ? "Superseded while Heavy Music stereo separator is active."
    : "Extra 1024-pt stereo reduction for wide background music. Turn off for stereo interviews.";
}

function renderState(state) {
  latestState = { ...latestState, ...state };
  const s = latestState;

  renderModeControls(s);

  const tabMismatch =
    s.active &&
    typeof s.tabId === "number" &&
    typeof s.currentActiveTabId === "number" &&
    s.tabId !== s.currentActiveTabId;

  const streamNeedsRecapture =
    s.active &&
    (s.drmSilentInput || s.streamTrackState === "ended" || s.streamTrackState === "muted");

  if (!s.active) {
    statusBadge.textContent = s.pickerActive ? "PICKING" : "OFF";
    statusBadge.className = s.pickerActive ? "badge bypass" : "badge";

    if (s.pickerActive) {
      statusCard.style.display = "block";
      statusLabel.textContent = "Select a player in this tab:";
      tabName.textContent = truncateCodePoints(s.capturedTabTitle || "Active Tab", 38);
      noticeBox.textContent = "Click any highlighted video or audio player (Esc to cancel).";
      noticeBox.style.display = "block";
      primaryBtn.style.display = "none";
      offBtn.style.display = "block";
      offBtn.textContent = "Cancel";
    } else if (s.noticeText) {
      statusCard.style.display = "block";
      statusLabel.textContent = "Tab note:";
      tabName.textContent = truncateCodePoints(s.capturedTabTitle || "Active Tab", 38);
      noticeBox.textContent = s.noticeText;
      noticeBox.style.display = "block";
      primaryBtn.style.display = "block";
      primaryBtn.textContent = "Turn ON";
      primaryBtn.disabled = false;
      offBtn.style.display = "none";
    } else {
      statusCard.style.display = "none";
      primaryBtn.style.display = "block";
      primaryBtn.textContent = "Turn ON";
      primaryBtn.disabled = false;
      offBtn.style.display = "none";
    }
    bypassRow.style.display = "none";
  } else {
    statusBadge.textContent = s.bypass
      ? "BYPASSED"
      : s.activeTier === "tier2-spleeter"
      ? "ON · MUSIC"
      : "ON";
    statusBadge.className = s.bypass ? "badge bypass" : "badge on";
    statusCard.style.display = "block";
    statusLabel.textContent = s.bypass
      ? "Bypassed (original audio) on:"
      : s.activeTier === "tier2-spleeter"
      ? "Separating vocals from music on:"
      : "Filtering voice on:";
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
    } else if (s.noticeText) {
      noticeBox.textContent = s.noticeText;
      noticeBox.style.display = "block";
      primaryBtn.style.display = "none";
    } else {
      noticeBox.style.display = "none";
      primaryBtn.style.display = "none";
    }

    offBtn.style.display = "block";
    offBtn.textContent = "Turn OFF";
    bypassRow.style.display = "flex";
    bypassBtn.textContent = s.bypass ? "Bypass: ON (Original)" : "Bypass: OFF (Filtered)";
    bypassBtn.className = s.bypass ? "active-bypass" : "";
  }

  errBox.textContent = s.lastError || "";
}

const port = extApi.runtime.connect({ name: "telemetry" });
port.onMessage.addListener((msg) => {
  if (msg && msg.type === "state" && msg.state) {
    renderState(msg.state);
  }
});

primaryBtn.addEventListener("click", () => {
  void extApi.runtime.sendMessage({ type: "TOGGLE_ON" });
});

offBtn.addEventListener("click", () => {
  void extApi.runtime.sendMessage({ type: "RESTORE_ORIGINAL" });
});

bypassBtn.addEventListener("click", () => {
  void extApi.runtime.sendMessage({ type: "SET_BYPASS", bypass: !latestState.bypass });
});

modeLiveBtn.addEventListener("click", () => {
  if (latestState.processingMode === "live") return;
  void extApi.runtime.sendMessage({
    type: "SET_CONFIG",
    processingMode: "live",
  });
});

modeMusicBtn.addEventListener("click", () => {
  if (latestState.processingMode === "music") return;
  void extApi.runtime.sendMessage({
    type: "SET_CONFIG",
    processingMode: "music",
  });
});

if (videoSyncToggle) {
  videoSyncToggle.addEventListener("change", () => {
    const wantSync = videoSyncToggle.checked;
    if (!wantSync) {
      void extApi.runtime.sendMessage({
        type: "SET_CONFIG",
        videoSyncEnabled: false,
      });
      return;
    }

    // Request optional `scripting` permission synchronously inside the click/change user gesture
    const permRequest =
      extApi.permissions && typeof extApi.permissions.request === "function"
        ? extApi.permissions.request({ permissions: ["scripting"] })
        : Promise.resolve(true);

    void permRequest
      .catch(() =>
        extApi.permissions && typeof extApi.permissions.contains === "function"
          ? extApi.permissions.contains({ permissions: ["scripting"] })
          : false
      )
      .then((granted) => {
        if (!granted) {
          videoSyncToggle.checked = false;
          if (videoSyncHint) {
            videoSyncHint.textContent =
              "Optional video sync permission was declined — audio separation remains active.";
          }
          return;
        }
        void extApi.runtime.sendMessage({
          type: "SET_CONFIG",
          videoSyncEnabled: true,
        });
      });
  });
}

sideCutToggle.addEventListener("change", () => {
  void extApi.runtime.sendMessage({
    type: "SET_CONFIG",
    sideCutEnabled: sideCutToggle.checked,
  });
});

renderState(latestState);
