// Keep Voice Live — MV3 Popup Controller (GPL-3.0-or-later)
// Receives live telemetry over a runtime.Port only while open (zero background storage.local churn).

const toggleBtn = document.getElementById('toggleBtn');
const bypassBtn = document.getElementById('bypassBtn');
const restoreBtn = document.getElementById('restoreBtn');
const modelSelect = document.getElementById('modelSelect');
const dfControls = document.getElementById('dfControls');
const attenSlider = document.getElementById('attenSlider');
const attenVal = document.getElementById('attenVal');
const betaSlider = document.getElementById('betaSlider');
const betaVal = document.getElementById('betaVal');
const sideCutToggle = document.getElementById('sideCutToggle');
const presetButtons = Array.from(document.querySelectorAll('button.preset'));
const metricsBox = document.getElementById('metricsBox');
const errBox = document.getElementById('errBox');

let latestState = {
  active: false,
  bypass: false,
  model: 'deepfilternet3',
  sideCutEnabled: true,
  attenuationLimit: 28,
  postFilterBeta: 0.02,
  runtimeLabel: 'Idle',
  sampleRate: null,
  sampleRateMismatch: false,
  avgFrameMs: 0,
  estimatedDeltaMs: 0,
  underrunCount: 0,
  workerStallTripped: false,
  watchdogReason: null,
  drmSilentInput: false,
  lastError: null,
};

function renderState(state) {
  latestState = { ...latestState, ...state };
  const s = latestState;

  const normalizedModel =
    s.model === 'causal-mid-side-dsp' ? 'causal-mid-side-dsp' : 'deepfilternet3';
  modelSelect.value = normalizedModel;
  dfControls.style.display = normalizedModel === 'deepfilternet3' ? 'block' : 'none';

  const atten = typeof s.attenuationLimit === 'number' ? s.attenuationLimit : 28;
  const beta = typeof s.postFilterBeta === 'number' ? s.postFilterBeta : 0.02;
  attenSlider.value = String(atten);
  attenVal.textContent = `${atten} dB`;
  betaSlider.value = String(beta);
  betaVal.textContent = beta.toFixed(3).replace(/0$/, '');
  sideCutToggle.checked = s.sideCutEnabled !== false;

  presetButtons.forEach((btn) => {
    const val = Number(btn.getAttribute('data-atten'));
    btn.classList.toggle('selected', val === atten);
  });

  toggleBtn.textContent = s.active ? 'Processing Active' : 'Turn ON';
  toggleBtn.disabled = s.active;
  restoreBtn.disabled = !s.active;
  bypassBtn.disabled = !s.active;
  bypassBtn.textContent = s.bypass ? 'A/B Bypass: ON' : 'A/B Bypass: OFF';
  bypassBtn.className = s.bypass ? 'active-bypass' : '';

  const srText = !s.active
    ? '—'
    : s.sampleRate
    ? s.sampleRateMismatch
      ? `<span class="warn">${s.sampleRate} Hz (Non-48 kHz!)</span>`
      : `${s.sampleRate} Hz (Native 48k OK)`
    : 'Checking...';

  const delayText =
    s.active && s.estimatedDeltaMs > 0
      ? `~${s.estimatedDeltaMs.toFixed(1)} ms (est. — clap test)`
      : '—';

  const frameText =
    s.active && s.avgFrameMs > 0
      ? `${s.avgFrameMs.toFixed(2)} ms · Underruns: ${s.underrunCount || 0}`
      : s.active
      ? `Waiting · Underruns: ${s.underrunCount || 0}`
      : '—';

  const watchdogText = s.workerStallTripped
    ? `<span class="warn">Tripped (${s.watchdogReason || 'stall'})</span>`
    : s.active
    ? 'Armed (Worker stall / NaN)'
    : 'Ready';

  const inputText = !s.active
    ? '—'
    : s.drmSilentInput
    ? '<span class="warn">Silent Input (Paused / Possible DRM)</span>'
    : 'Active PCM';

  metricsBox.innerHTML =
    `State: ${s.active ? (s.bypass ? 'Bypassed (Raw Stereo)' : 'Filtering Active') : 'Idle'}<br />` +
    `Runtime: ${s.active ? s.runtimeLabel : '—'}<br />` +
    `Sample Rate: ${srText}<br />` +
    `Est. Pipeline Delay: ${delayText}<br />` +
    `Worker Frame / Underruns: ${frameText}<br />` +
    `Stall Watchdog: ${watchdogText}<br />` +
    `Input Signal: ${inputText}`;

  errBox.textContent = s.lastError || '';
}

// Open live telemetry port only while popup is visible
const port = chrome.runtime.connect({ name: 'telemetry' });
port.onMessage.addListener((msg) => {
  if (msg && msg.type === 'state' && msg.state) {
    renderState(msg.state);
  }
});

toggleBtn.addEventListener('click', () => {
  void chrome.runtime.sendMessage({ type: 'TOGGLE_ON' });
});

restoreBtn.addEventListener('click', () => {
  void chrome.runtime.sendMessage({ type: 'RESTORE_ORIGINAL' });
});

bypassBtn.addEventListener('click', () => {
  void chrome.runtime.sendMessage({ type: 'SET_BYPASS', bypass: !latestState.bypass });
});

modelSelect.addEventListener('change', () => {
  void chrome.runtime.sendMessage({ type: 'SET_MODEL', model: modelSelect.value });
});

presetButtons.forEach((btn) => {
  btn.addEventListener('click', () => {
    const val = Number(btn.getAttribute('data-atten'));
    attenVal.textContent = `${val} dB`;
    attenSlider.value = String(val);
    void chrome.runtime.sendMessage({ type: 'SET_CONFIG', attenuationLimit: val });
  });
});

attenSlider.addEventListener('input', () => {
  const val = Number(attenSlider.value);
  attenVal.textContent = `${val} dB`;
  void chrome.runtime.sendMessage({ type: 'SET_CONFIG', attenuationLimit: val });
});

betaSlider.addEventListener('input', () => {
  const val = Number(betaSlider.value);
  betaVal.textContent = val.toFixed(3).replace(/0$/, '');
  void chrome.runtime.sendMessage({ type: 'SET_CONFIG', postFilterBeta: val });
});

sideCutToggle.addEventListener('change', () => {
  void chrome.runtime.sendMessage({
    type: 'SET_CONFIG',
    sideCutEnabled: sideCutToggle.checked,
  });
});

renderState(latestState);
