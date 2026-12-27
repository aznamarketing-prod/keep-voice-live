import fs from 'node:fs';
import path from 'node:path';

const copies = [
  {
    src: 'node_modules/@lofcz/deepfilternet-web/dist/df_bg.wasm',
    dst: 'public/models/df_bg.wasm',
    label: 'DeepFilterNet3 WASM (libDF + weights)',
  },
  {
    src: 'node_modules/onnxruntime-web/dist/ort.wasm.min.js',
    dst: 'public/ort/ort.wasm.min.js',
    label: 'ONNX Runtime WASM JS bundle',
  },
  {
    src: 'node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.mjs',
    dst: 'public/ort/ort-wasm-simd-threaded.mjs',
    label: 'ONNX Runtime WASM loader',
  },
  {
    src: 'node_modules/onnxruntime-web/dist/ort.wasm.bundle.min.mjs',
    dst: 'public/ort/ort.wasm.bundle.min.mjs',
    label: 'ONNX Runtime slim CPU WASM ESM bundle (zero dynamic mjs import)',
  },
  {
    src: 'node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm',
    dst: 'public/ort/ort-wasm-simd-threaded.wasm',
    label: 'ONNX Runtime WASM binary',
  },
];

for (const item of copies) {
  if (!fs.existsSync(item.src)) {
    throw new Error(`Missing installed package asset: ${item.src}`);
  }
  fs.mkdirSync(path.dirname(item.dst), { recursive: true });
  const srcStat = fs.statSync(item.src);
  const needsCopy =
    !fs.existsSync(item.dst) || fs.statSync(item.dst).size !== srcStat.size;
  if (needsCopy) {
    fs.copyFileSync(item.src, item.dst);
    console.log(
      `Synced ${item.label} -> ${item.dst} (${(srcStat.size / 1024 / 1024).toFixed(2)} MB)`
    );
  }
}
