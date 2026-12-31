import crypto from 'node:crypto';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

const EXPECTED_DF3_SHA256 =
  '596034b83a03b546f33daa14b791bcdb59655cb3a07053ac39ddb0ba42c52fa4';
const EXPECTED_ORT_BUNDLE_MJS_SHA256 =
  '51bd7168175767324ab0acfcfc4ca94a096a3826e3ebac9ccc4f195eb865f8dd';
const EXPECTED_ORT_WASM_SHA256 =
  '4b884c203b0fa48d057be3332c65513ff85aa3c5bddd6946acc0fab7ecda001d';

const ROOT = process.cwd();
const OUT_DIR = path.join(ROOT, 'dist-extension-firefox');

function assert(condition, message) {
  if (!condition) {
    throw new Error(message);
  }
}

function sha256File(filePath) {
  return crypto.createHash('sha256').update(fs.readFileSync(filePath)).digest('hex');
}

function copyDir(src, dst) {
  fs.mkdirSync(dst, { recursive: true });
  for (const entry of fs.readdirSync(src, { withFileTypes: true })) {
    const srcPath = path.join(src, entry.name);
    const dstPath = path.join(dst, entry.name);
    if (entry.isDirectory()) {
      copyDir(srcPath, dstPath);
    } else {
      fs.copyFileSync(srcPath, dstPath);
    }
  }
}

function resolveInstalledOrPublic(npmRel, publicRel, label) {
  const npmPath = path.join(ROOT, npmRel);
  const pubPath = path.join(ROOT, publicRel);
  const resolved = fs.existsSync(npmPath) ? npmPath : pubPath;
  assert(fs.existsSync(resolved), `${label} not found. Run "npm install" first.`);
  return resolved;
}

// 1. Validate unminified Firefox & shared JS files (classic + module scripts)
const jsFiles = [
  ...fs
    .readdirSync(path.join(ROOT, 'extension-firefox'))
    .filter((f) => f.endsWith('.js'))
    .map((f) => path.join(ROOT, 'extension-firefox', f)),
  path.join(ROOT, 'extension', 'popup.js'),
  path.join(ROOT, 'extension', 'model-cache.js'),
  path.join(ROOT, 'extension', 'df3-worker.js'),
  path.join(ROOT, 'extension', 'df3-worklet.js'),
  path.join(ROOT, 'extension', 'kvl-worklet.js'),
  path.join(ROOT, 'extension', 'spleeter-worker.js'),
  path.join(ROOT, 'extension', 'spleeter-accomp-worker.js'),
  path.join(ROOT, 'extension', 'video-sync-bridge.js'),
];

for (const file of jsFiles) {
  execFileSync(process.execPath, ['--check', file], { stdio: 'inherit' });
}

// 2. Validate Firefox 140+ MV3 manifest constraints
const manifestPath = path.join(ROOT, 'extension-firefox', 'manifest.json');
const m = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));

assert(m.manifest_version === 3, 'Firefox target must use manifest_version 3');
const allowedPermissions = new Set(['activeTab', 'scripting', 'storage']);
for (const p of m.permissions || []) {
  assert(allowedPermissions.has(p), `Forbidden Firefox permission: ${p}`);
}
assert(!m.host_permissions || m.host_permissions.length === 0, 'host_permissions must not be present');
assert(
  m.background &&
    Array.isArray(m.background.scripts) &&
    m.background.scripts.includes('model-cache.js') &&
    m.background.scripts.includes('background.js') &&
    m.background.persistent !== true &&
    !m.background.service_worker,
  'Firefox MV3 must use non-persistent background.scripts event page with model-cache.js + background.js'
);

const gecko = m.browser_specific_settings?.gecko;
assert(gecko?.id === 'keep-voice-live@keep-voice.com', 'Invalid gecko.id');
assert(gecko?.strict_min_version === '140.0', 'strict_min_version must be 140.0');
const dcp = gecko?.data_collection_permissions?.required;
assert(
  Array.isArray(dcp) && dcp.length === 1 && dcp[0] === 'none',
  'gecko.data_collection_permissions.required must be ["none"]'
);
assert(!m.browser_specific_settings?.gecko_android, 'gecko_android must be omitted');
assert(
  (m.content_security_policy?.extension_pages || '').includes('wasm-unsafe-eval'),
  'extension_pages CSP must include wasm-unsafe-eval'
);

// 3. Locate DeepFilterNet3 WASM + slim CPU ORT WASM runtime and verify exact SHA-256 digests
const wasmSrc = resolveInstalledOrPublic(
  'node_modules/@lofcz/deepfilternet-web/dist/df_bg.wasm',
  'public/models/df_bg.wasm',
  'DeepFilterNet3 df_bg.wasm'
);
const ortBundleSrc = resolveInstalledOrPublic(
  'node_modules/onnxruntime-web/dist/ort.wasm.bundle.min.mjs',
  'public/ort/ort.wasm.bundle.min.mjs',
  'ONNX Runtime slim CPU bundle ort.wasm.bundle.min.mjs'
);
const ortWasmSrc = resolveInstalledOrPublic(
  'node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm',
  'public/ort/ort-wasm-simd-threaded.wasm',
  'ONNX Runtime CPU SIMD binary ort-wasm-simd-threaded.wasm'
);

const wasmHash = sha256File(wasmSrc);
assert(
  wasmHash === EXPECTED_DF3_SHA256,
  `df_bg.wasm SHA-256 mismatch: expected ${EXPECTED_DF3_SHA256}, got ${wasmHash}`
);

const ortBundleHash = sha256File(ortBundleSrc);
assert(
  ortBundleHash === EXPECTED_ORT_BUNDLE_MJS_SHA256,
  `ort.wasm.bundle.min.mjs SHA-256 mismatch: expected ${EXPECTED_ORT_BUNDLE_MJS_SHA256}, got ${ortBundleHash}`
);

const ortWasmHash = sha256File(ortWasmSrc);
assert(
  ortWasmHash === EXPECTED_ORT_WASM_SHA256,
  `ort-wasm-simd-threaded.wasm SHA-256 mismatch: expected ${EXPECTED_ORT_WASM_SHA256}, got ${ortWasmHash}`
);

// 4. Assemble reproducible dist-extension-firefox/ output (zero .onnx weight files bundled)
fs.rmSync(OUT_DIR, { recursive: true, force: true });
fs.mkdirSync(path.join(OUT_DIR, 'models'), { recursive: true });
fs.mkdirSync(path.join(OUT_DIR, 'ort'), { recursive: true });
fs.mkdirSync(path.join(OUT_DIR, 'icons'), { recursive: true });

copyDir(path.join(ROOT, 'extension-firefox'), OUT_DIR);
copyDir(path.join(ROOT, 'extension', 'icons'), path.join(OUT_DIR, 'icons'));

for (const sharedFile of [
  'popup.html',
  'popup.js',
  'model-cache.js',
  'df3-worker.js',
  'df3-worklet.js',
  'kvl-worklet.js',
  'spleeter-worker.js',
  'spleeter-accomp-worker.js',
  'video-sync-bridge.js',
]) {
  fs.copyFileSync(
    path.join(ROOT, 'extension', sharedFile),
    path.join(OUT_DIR, sharedFile)
  );
}

fs.copyFileSync(path.join(ROOT, 'LICENSE'), path.join(OUT_DIR, 'LICENSE'));
fs.copyFileSync(
  path.join(ROOT, 'THIRD_PARTY_NOTICES.md'),
  path.join(OUT_DIR, 'THIRD_PARTY_NOTICES.md')
);
fs.copyFileSync(wasmSrc, path.join(OUT_DIR, 'models', 'df_bg.wasm'));
fs.copyFileSync(ortBundleSrc, path.join(OUT_DIR, 'ort', 'ort.wasm.bundle.min.mjs'));
fs.copyFileSync(ortWasmSrc, path.join(OUT_DIR, 'ort', 'ort-wasm-simd-threaded.wasm'));

console.log(
  `Built Firefox 140+ MV3 v1.2.0 extension in dist-extension-firefox/ (df_bg=${wasmHash.slice(0, 12)}…, ort=${ortWasmHash.slice(0, 12)}…)`
);
