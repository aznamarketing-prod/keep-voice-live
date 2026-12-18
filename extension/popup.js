// Keep Voice Live — MV3 Popup Controller (GPL-3.0-or-later)

const toggleBtn = document.getElementById('toggleBtn');
const bypassBtn = document.getElementById('bypassBtn');
const restoreBtn = document.getElementById('restoreBtn');
const modelSelect = document.getElementById('modelSelect');
const metricsBox = document.getElementById('metricsBox');
const errBox = document.getElementById('errBox');

async function renderState() {
  const state = await chrome.storage.local.get({
    active: false,
    bypass: false,
    model: 'deepfilternet3',
    runtimeLabel: 'Idle',
    avgBlockMs: 0,
    deltaMs: 0,
    watchdogTripped: false,
    lastError: null,
  });

  const normalizedModel =
    state.model === 'causal-mid-side-dsp' ? 'causal-mid-side-dsp' : 'deepfilternet3';
  modelSelect.value = normalizedModel;
  toggleBtn.textContent = state.active ? 'Processing Active' : 'Turn ON';
  toggleBtn.disabled = state.active;
  restoreBtn.disabled = !state.active;
  bypassBtn.disabled = !state.active;
  bypassBtn.textContent = state.bypass ? 'A/B Bypass: ON' : 'A/B Bypass: OFF';
  bypassBtn.className = state.bypass ? 'active-bypass' : '';

  const deltaText = state.active && state.deltaMs > 0 ? `${state.deltaMs.toFixed(1)} ms` : '—';
  const blockText = state.active && state.avgBlockMs > 0 ? `${state.avgBlockMs.toFixed(2)} ms` : '—';
  const watchdogText = state.watchdogTripped
    ? 'Tripped (failed safe to bypass)'
    : state.active
    ? 'Armed (200 ms guard)'
    : 'Ready';

  metricsBox.innerHTML =
    `State: ${state.active ? (state.bypass ? 'Bypassed (Raw Stereo)' : 'Filtering Active') : 'Idle'}<br />` +
    `Runtime: ${state.active ? state.runtimeLabel : '—'}<br />` +
    `Bypass vs Filtered Delta: ${deltaText} (frame: ${blockText})<br />` +
    `Silence Watchdog: ${watchdogText}`;

  errBox.textContent = state.lastError || '';
}

toggleBtn.addEventListener('click', async () => {
  await chrome.runtime.sendMessage({ type: 'TOGGLE_ON' });
  await renderState();
});

restoreBtn.addEventListener('click', async () => {
  await chrome.runtime.sendMessage({ type: 'RESTORE_ORIGINAL' });
  await renderState();
});

bypassBtn.addEventListener('click', async () => {
  const cur = await chrome.storage.local.get({ bypass: false });
  await chrome.runtime.sendMessage({ type: 'SET_BYPASS', bypass: !cur.bypass });
  await renderState();
});

modelSelect.addEventListener('change', async () => {
  await chrome.runtime.sendMessage({ type: 'SET_MODEL', model: modelSelect.value });
  await renderState();
});

chrome.storage.onChanged.addListener(() => {
  void renderState();
});

void renderState();
