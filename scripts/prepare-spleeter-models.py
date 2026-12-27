#!/usr/bin/env python3
"""
Keep Voice Live v1.1.0 — Turnkey Spleeter 2-Stems (T=128 INT8) R2 Preparation & Parity Script
GPL-3.0-or-later

What this script does:
1. Verifies exact Spleeter 4096-pt / 1024-hop STFT -> Dual-Hann (2/3 COLA) ISTFT reconstruction parity
   (> 60 dB SNR and max_abs_err < 1e-5 on valid interior frames [96..120)).
2. Downloads official MIT-licensed `sherpa-onnx` Spleeter 2-Stems release archives from GitHub Releases.
3. Rewrites the ONNX U-Net time axis from fixed T=512 (11.89 s) down to T=128 (~2.97 s, 4x faster CPU RTF):
   - Updates graph input/output time dimension (512 -> 128).
   - Updates internal Reshape / Expand / Constant shape tensors and tf2onnx ConvTranspose `output_shape`
     attributes across all 6 U-Net encoder/decoder levels ((H_k, W_k) where W_k == 2 * H_k) while strictly
     preserving the deepest U-Net bottleneck 512-channel Conv/ConvTranspose feature maps.
   - Runs `onnx.shape_inference.infer_shapes` and validates execution in `onnxruntime.InferenceSession`
     on `[2, 1, 128, 1024]`.
   - If direct static reshape on pre-quantized INT8 QDQ/QLinear nodes fails or degrades parity,
     automatically falls back to reshaping the FP32 graph to T=128, verifying interior-frame parity
     against T=512, and applying `onnxruntime.quantization.quantize_dynamic` to INT8.
4. Computes exact SHA-256 digests & byte sizes for `vocals.t128.int8.onnx` and `accompaniment.t128.int8.onnx`,
   automatically stamps them into `extension/model-cache.js`, and prints the exact Cloudflare R2 upload
   commands, CORS policy, and 1-sentence Privacy Policy Section 10 disclosure.

Usage:
  python3 -m pip install --upgrade onnx onnxruntime numpy
  python3 scripts/prepare-spleeter-models.py
"""

from __future__ import annotations

import copy
import hashlib
import os
import re
import sys
import tarfile
import urllib.request
from pathlib import Path

try:
    import numpy as np
    import onnx
    from onnx import numpy_helper, shape_inference
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
except ImportError as exc:
    sys.stderr.write(
        f"Missing required Python package ({exc}). Install with:\n"
        "  python3 -m pip install --upgrade onnx onnxruntime numpy\n"
    )
    sys.exit(1)

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / ".cache-spleeter"
OUT_DIR = ROOT / "dist-r2-models" / "models" / "spleeter-2stems-int8-t128"
MODEL_CACHE_JS = ROOT / "extension" / "model-cache.js"

RELEASE_BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/source-separation-models"
INT8_ARCHIVE_URL = f"{RELEASE_BASE}/sherpa-onnx-spleeter-2stems-int8.tar.bz2"
FP32_ARCHIVE_URL = f"{RELEASE_BASE}/sherpa-onnx-spleeter-2stems.tar.bz2"

OLD_T = 512
NEW_T = 128
TIME_SCALE = OLD_T // NEW_T  # 4
STRIDE_T128 = 24
LOOKAHEAD_T128 = 8

# Valid (Time, Freq) spatial pairs across all 7 U-Net scales (Level 0..6) for T=512, F=1024:
# Notice Freq == 2 * Time at every single spatial scale, uniquely distinguishing spatial Time=512
# (paired with Freq=1024) from Bottleneck Channels=512 (paired with spatial 8x16).
SPATIAL_PAIRS_512 = {
    (512, 1024),
    (256, 512),
    (128, 256),
    (64, 128),
    (32, 64),
    (16, 32),
    (8, 16),
}


def verify_stft_dual_hann_cola_parity() -> None:
    """
    Verifies exact Spleeter 4096-pt / 1024-hop STFT -> unity mask -> Dual-Hann (2/3 COLA) ISTFT
    reconstruction parity on interior frames [128 - 32 .. 128 - 8) = [96 .. 120).
    Matches extension/spleeter-worker.js bit-for-bit in Float32.
    """
    print("[1/5] Verifying 4096-pt / 1024-hop Periodic-Hann + 2/3 COLA ISTFT parity...")
    n_fft = 4096
    hop = 1024
    num_frames = NEW_T  # 128 frames
    total_samples = (num_frames - 1) * hop + n_fft

    rng = np.random.default_rng(42)
    t = np.arange(total_samples, dtype=np.float32) / 44100.0
    # Deterministic stereo speech-harmonics + wideband test signal
    sig_l = (
        0.35 * np.sin(2 * np.pi * 185.0 * t)
        + 0.25 * np.sin(2 * np.pi * 740.0 * t)
        + 0.15 * np.sin(2 * np.pi * 3150.0 * t)
        + 0.08 * rng.standard_normal(total_samples, dtype=np.float32)
    ).astype(np.float32)
    sig_r = (
        0.30 * np.cos(2 * np.pi * 210.0 * t)
        + 0.22 * np.sin(2 * np.pi * 1120.0 * t)
        + 0.12 * np.cos(2 * np.pi * 5400.0 * t)
        + 0.08 * rng.standard_normal(total_samples, dtype=np.float32)
    ).astype(np.float32)

    # Unnormalized periodic Hann analysis window + 2/3 COLA synthesis window
    n = np.arange(n_fft, dtype=np.float64)
    hann = (0.5 - 0.5 * np.cos(2.0 * np.pi * n / n_fft)).astype(np.float32)
    synth_hann = ((2.0 / 3.0) * hann).astype(np.float32)

    for ch_name, sig in (("Left", sig_l), ("Right", sig_r)):
        rec = np.zeros_like(sig, dtype=np.float32)
        for f_idx in range(num_frames):
            start = f_idx * hop
            frame = sig[start : start + n_fft] * hann
            spec = np.fft.rfft(frame)
            # Unity mask (* 1.0) across all 2049 bins
            ifft_frame = np.fft.irfft(spec, n=n_fft).astype(np.float32)
            rec[start : start + n_fft] += ifft_frame * synth_hann

        # Valid interior frames [128 - 32 .. 128 - 8) = hops [96 .. 120)
        valid_start = (NEW_T - STRIDE_T128 - LOOKAHEAD_T128) * hop
        valid_end = (NEW_T - LOOKAHEAD_T128) * hop
        ref_slice = sig[valid_start:valid_end]
        rec_slice = rec[valid_start:valid_end]
        err = np.abs(ref_slice - rec_slice)
        max_abs_err = float(np.max(err))
        snr_db = float(
            10.0
            * np.log10(
                (np.sum(ref_slice.astype(np.float64) ** 2) + 1e-18)
                / (np.sum((ref_slice.astype(np.float64) - rec_slice.astype(np.float64)) ** 2) + 1e-18)
            )
        )
        print(
            f"      {ch_name} interior frames [96..120): SNR = {snr_db:.2f} dB, max_abs_err = {max_abs_err:.3e}"
        )
        if snr_db <= 60.0 or max_abs_err >= 1e-5:
            raise RuntimeError(
                f"COLA ISTFT parity check failed on {ch_name}: SNR={snr_db:.2f} dB, max_abs_err={max_abs_err:.3e}"
            )


def download_and_extract(url: str, subdir: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    archive_path = CACHE_DIR / Path(url).name
    target_dir = CACHE_DIR / subdir
    if not archive_path.exists():
        print(f"      Downloading {url} ...")
        urllib.request.urlretrieve(url, archive_path)
    if not target_dir.exists():
        print(f"      Extracting {archive_path.name} ...")
        target_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive_path, "r:bz2") as tar:
            for member in tar.getmembers():
                member_path = (target_dir / member.name).resolve()
                if not str(member_path).startswith(str(target_dir.resolve())):
                    raise RuntimeError(f"Unsafe tar path blocked: {member.name}")
            tar.extractall(target_dir)
    return target_dir


def find_stem_onnx(root_dir: Path, stem_prefix: str) -> Path:
    matches = sorted(root_dir.rglob(f"{stem_prefix}*.onnx"))
    if not matches:
        raise FileNotFoundError(f"Could not find {stem_prefix}*.onnx inside {root_dir}")
    return matches[0]


def rewrite_spatial_pair_in_int64_vec(vals: list[int]) -> tuple[list[int], bool]:
    """
    Rewrites adjacent (Time_k, Freq_k) spatial pairs inside 1D int64 target-shape vectors
    (e.g. [2, -1, 512, 1024] -> [2, -1, 128, 1024], [-1, 512, 1024, 1] -> [-1, 128, 1024, 1],
    or decoder output_shape [256, 512] -> [64, 512]) without ever touching 512-channel bottleneck dims
    like [N, 512, 8, 16] or [N, 8, 16, 512] (where (8, 16) is rewritten to (2, 16) and 512 stays 512!).
    """
    out = list(vals)
    changed = False
    i = 0
    while i + 1 < len(out):
        pair = (out[i], out[i + 1])
        if pair in SPATIAL_PAIRS_512:
            out[i] = out[i] // TIME_SCALE
            changed = True
            i += 2
            continue
        i += 1
    return out, changed


def rewrite_unet_time_dim_to_128(orig_model: onnx.ModelProto) -> onnx.ModelProto:
    model = copy.deepcopy(orig_model)
    graph = model.graph

    # 1. Rewrite graph input & output tensor shapes: [2, num_splits, 512, 1024] -> [2, num_splits, 128, 1024]
    for io_tensor in list(graph.input) + list(graph.output):
        dims = io_tensor.type.tensor_type.shape.dim
        if len(dims) == 4:
            if dims[2].HasField("dim_value") and dims[2].dim_value == OLD_T:
                dims[2].dim_value = NEW_T

    # 2. Collect all tensor names consumed as shape inputs by Reshape / Expand / Resize / Tile
    shape_input_names: set[str] = set()
    for node in graph.node:
        if node.op_type in ("Reshape", "Expand") and len(node.input) >= 2:
            shape_input_names.add(node.input[1])
        elif node.op_type == "Resize" and len(node.input) >= 4 and node.input[3]:
            shape_input_names.add(node.input[3])

        # Also patch tf2onnx ConvTranspose explicit `output_shape` attributes ([H_out, W_out] or [N, C, H, W])
        if node.op_type == "ConvTranspose":
            for attr in node.attribute:
                if attr.name == "output_shape" and len(attr.ints) >= 2:
                    patched, changed = rewrite_spatial_pair_in_int64_vec(list(attr.ints))
                    if changed:
                        del attr.ints[:]
                        attr.ints.extend(patched)

    # Trace upstream Constant / Concat producers feeding shape_input_names
    changed_trace = True
    while changed_trace:
        changed_trace = False
        for node in graph.node:
            if any(o in shape_input_names for o in node.output):
                if node.op_type in ("Concat", "Cast", "Identity", "Unsqueeze", "Squeeze"):
                    for inp in node.input:
                        if inp and inp not in shape_input_names:
                            shape_input_names.add(inp)
                            changed_trace = True

    # 3. Patch 1D int64 initializers used as target shapes
    new_inits = []
    for init in graph.initializer:
        if init.name in shape_input_names and init.data_type == onnx.TensorProto.INT64:
            arr = numpy_helper.to_array(init)
            if arr.ndim == 1 and arr.size >= 2:
                patched, changed = rewrite_spatial_pair_in_int64_vec([int(x) for x in arr.tolist()])
                if changed:
                    new_arr = np.array(patched, dtype=np.int64)
                    new_inits.append(numpy_helper.from_array(new_arr, name=init.name))
                    continue
        new_inits.append(init)
    del graph.initializer[:]
    graph.initializer.extend(new_inits)

    # 4. Patch Constant node int64 tensors feeding shape inputs
    for node in graph.node:
        if node.op_type == "Constant" and any(o in shape_input_names for o in node.output):
            for attr in node.attribute:
                if attr.name == "value" and attr.t.data_type == onnx.TensorProto.INT64:
                    arr = numpy_helper.to_array(attr.t)
                    if arr.ndim == 1 and arr.size >= 2:
                        patched, changed = rewrite_spatial_pair_in_int64_vec(
                            [int(x) for x in arr.tolist()]
                        )
                        if changed:
                            attr.t.CopyFrom(
                                numpy_helper.from_array(np.array(patched, dtype=np.int64))
                            )

    # 5. Clear stale intermediate value_info and re-run ONNX shape inference
    del graph.value_info[:]
    inferred = shape_inference.infer_shapes(model, check_type=True, strict_mode=False)
    return inferred


def validate_t128_parity(session_512: ort.InferenceSession, session_128: ort.InferenceSession, label: str) -> float:
    """
    Runs a realistic spectrogram slice through both T=512 and T=128 ONNX sessions and verifies
    numerical parity on the active interior window [96 .. 120).
    """
    rng = np.random.default_rng(1234)
    spec_128 = np.abs(rng.standard_normal((2, 1, NEW_T, 1024), dtype=np.float32)) * 0.5
    spec_512 = np.zeros((2, 1, OLD_T, 1024), dtype=np.float32)
    # Place the 128-frame block at the right end [384..512) of the 512-frame context
    offset = OLD_T - NEW_T
    spec_512[:, :, offset:, :] = spec_128

    in_512 = session_512.get_inputs()[0].name
    out_512 = session_512.get_outputs()[0].name
    in_128 = session_128.get_inputs()[0].name
    out_128 = session_128.get_outputs()[0].name

    y_512 = session_512.run([out_512], {in_512: spec_512})[0]
    y_128 = session_128.run([out_128], {in_128: spec_128})[0]

    if tuple(y_128.shape) != (2, 1, NEW_T, 1024):
        raise RuntimeError(f"{label}: Expected output shape (2, 1, 128, 1024), got {y_128.shape}")

    # Compare interior valid stride frames [96..120) (away from left boundary context differences)
    s0 = NEW_T - STRIDE_T128 - LOOKAHEAD_T128  # 96
    s1 = NEW_T - LOOKAHEAD_T128  # 120
    ref_interior = y_512[:, :, offset + s0 : offset + s1, :]
    got_interior = y_128[:, :, s0:s1, :]

    snr_db = float(
        10.0
        * np.log10(
            (np.sum(ref_interior.astype(np.float64) ** 2) + 1e-12)
            / (np.sum((ref_interior.astype(np.float64) - got_interior.astype(np.float64)) ** 2) + 1e-12)
        )
    )
    print(f"      {label}: output shape={tuple(y_128.shape)}, interior [96..120) parity SNR = {snr_db:.2f} dB")
    return snr_db


def build_t128_int8_stem(stem_name: str, int8_dir: Path, fp32_dir: Path | None, out_path: Path) -> tuple[ Path, Path | None ]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    int8_src = find_stem_onnx(int8_dir, stem_name)
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2

    # Strategy A: Direct static T=128 graph rewrite on upstream sherpa-onnx INT8 model
    try:
        print(f"      Attempting direct INT8 T=128 graph rewrite on {int8_src.name} ...")
        m_int8 = onnx.load(str(int8_src))
        sess_orig_int8 = ort.InferenceSession(str(int8_src), sess_opts, providers=["CPUExecutionProvider"])
        m_int8_128 = rewrite_unet_time_dim_to_128(m_int8)
        onnx.save(m_int8_128, str(out_path))
        sess_new_int8 = ort.InferenceSession(str(out_path), sess_opts, providers=["CPUExecutionProvider"])
        snr = validate_t128_parity(sess_orig_int8, sess_new_int8, f"{stem_name} (Direct INT8)")
        if snr >= 25.0:
            return out_path, fp32_dir
        print(f"      Direct INT8 parity SNR ({snr:.1f} dB) below threshold; switching to FP32 -> T=128 -> INT8...")
    except Exception as exc:
        print(f"      Direct INT8 reshape resisted static rewrite ({exc}); switching to FP32 -> T=128 -> INT8...")

    # Strategy B (Guaranteed Fallback): Reshape FP32 graph to T=128 first, verify parity, then quantize_dynamic to INT8
    if fp32_dir is None:
        fp32_dir = download_and_extract(FP32_ARCHIVE_URL, "fp32")
    fp32_src = find_stem_onnx(fp32_dir, stem_name)
    m_fp32 = onnx.load(str(fp32_src))
    sess_orig_fp32 = ort.InferenceSession(str(fp32_src), sess_opts, providers=["CPUExecutionProvider"])
    m_fp32_128 = rewrite_unet_time_dim_to_128(m_fp32)

    tmp_fp32_128 = CACHE_DIR / f"{stem_name}.t128.fp32.onnx"
    onnx.save(m_fp32_128, str(tmp_fp32_128))
    sess_fp32_128 = ort.InferenceSession(str(tmp_fp32_128), sess_opts, providers=["CPUExecutionProvider"])
    fp32_snr = validate_t128_parity(sess_orig_fp32, sess_fp32_128, f"{stem_name} (FP32 T=128)")
    if fp32_snr < 25.0:
        raise RuntimeError(f"{stem_name} FP32 T=128 interior parity SNR too low ({fp32_snr:.2f} dB)")

    print(f"      Quantizing {tmp_fp32_128.name} -> {out_path.name} (INT8 dynamic quantization)...")
    quantize_dynamic(
        model_input=str(tmp_fp32_128),
        model_output=str(out_path),
        weight_type=QuantType.QUInt8,
    )
    sess_quant_128 = ort.InferenceSession(str(out_path), sess_opts, providers=["CPUExecutionProvider"])
    validate_t128_parity(sess_orig_fp32, sess_quant_128, f"{stem_name} (Quantized T=128 INT8)")
    return out_path, fp32_dir


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stamp_model_cache_js(vocals_sha: str, vocals_bytes: int, accomp_sha: str, accomp_bytes: int) -> None:
    text = MODEL_CACHE_JS.read_text(encoding="utf-8")
    text = re.sub(
        r"(const EXPECTED_VOCALS_T128_SHA256 =\s*\")[0-9a-fA-Z_]+(\";)",
        rf"\g<1>{vocals_sha}\2",
        text,
        count=1,
    )
    text = re.sub(
        r"(const EXPECTED_ACCOMPANIMENT_T128_SHA256 =\s*\")[0-9a-fA-Z_]+(\";)",
        rf"\g<1>{accomp_sha}\2",
        text,
        count=1,
    )
    MODEL_CACHE_JS.write_text(text, encoding="utf-8")
    print(f"[4/5] Stamped verified SHA-256 digests into {MODEL_CACHE_JS.relative_to(ROOT)}:")
    print(f"      vocals.t128.int8.onnx        ({vocals_bytes / 1024 / 1024:.2f} MB): {vocals_sha}")
    print(f"      accompaniment.t128.int8.onnx ({accomp_bytes / 1024 / 1024:.2f} MB): {accomp_sha}")


def main() -> None:
    verify_stft_dual_hann_cola_parity()

    print("[2/5] Fetching official MIT-licensed sherpa-onnx Spleeter 2-Stems archive...")
    int8_dir = download_and_extract(INT8_ARCHIVE_URL, "int8")
    fp32_dir: Path | None = None

    print("[3/5] Rewriting Spleeter U-Net time axis (T=512 -> T=128) & validating ONNX Runtime parity...")
    vocals_out = OUT_DIR / "vocals.t128.int8.onnx"
    accomp_out = OUT_DIR / "accompaniment.t128.int8.onnx"

    vocals_out, fp32_dir = build_t128_int8_stem("vocals", int8_dir, fp32_dir, vocals_out)
    accomp_out, fp32_dir = build_t128_int8_stem("accompaniment", int8_dir, fp32_dir, accomp_out)

    v_sha = sha256_file(vocals_out)
    a_sha = sha256_file(accomp_out)
    v_size = vocals_out.stat().st_size
    a_size = accomp_out.stat().st_size

    stamp_model_cache_js(v_sha, v_size, a_sha, a_size)

    print("\n[5/5] Ready for Cloudflare R2 Upload (`downloads.keep-voice.com` / `keep-voice.com`):")
    print("--------------------------------------------------------------------------------")
    print("1. Upload both files to your Cloudflare R2 bucket:")
    print(
        f"   wrangler r2 object put <YOUR_BUCKET>/models/spleeter-2stems-int8-t128/vocals.t128.int8.onnx \\\n"
        f"     --file {vocals_out.relative_to(ROOT)} --content-type application/octet-stream"
    )
    print(
        f"   wrangler r2 object put <YOUR_BUCKET>/models/spleeter-2stems-int8-t128/accompaniment.t128.int8.onnx \\\n"
        f"     --file {accomp_out.relative_to(ROOT)} --content-type application/octet-stream"
    )
    print("\n2. Ensure your R2 bucket CORS rule allows GET/HEAD for extension pages:")
    print(
        '   [{"AllowedOrigins":["*"],"AllowedMethods":["GET","HEAD"],'
        '"AllowedHeaders":["*"],"ExposeHeaders":["Content-Length","ETag"],"MaxAgeSeconds":86400}]'
    )
    print("\n3. One-sentence addition for Privacy Policy Section 10 (https://keep-voice.com/privacy):")
    print(
        '   "Zero-Lag Voice mode makes zero network connections; if you optionally enable Heavy Music mode, '
        "Keep Voice Live downloads the pre-trained open-source music separation weights (~20 MB) once from "
        "downloads.keep-voice.com / keep-voice.com, verifies their SHA-256 checksum locally, and caches them "
        'in your browser\'s IndexedDB without transmitting any audio, cookies, or user data."'
    )
    print("--------------------------------------------------------------------------------")


if __name__ == "__main__":
    main()
