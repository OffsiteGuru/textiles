#!/usr/bin/env python3
"""Static + native GPU (loom-test) verification for Quat3rnion/nemochonk per-request LoRA adapter.

Usage:
  # Fast offline checks (no GPU, no weights):
  python3 tools/test-nemochonk-adapter.py --static-only

  # Full native gfx1151 GPU kernel tests via loom-test (uses synthetic random U3/M3):
  LOOM_BIN=/srv/loom-trial/venv/bin python3 tools/test-nemochonk-adapter.py --device amdgpu
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = REPO_ROOT / "programs/Quat3rnion/nemochonk"
NUM_SITES = 72
HIDDEN = 3072
RANK = 3
ADAPTER_FLAG_MASK = 983040   # 0x000F0000 (bits 16..19)
ADAPTER_CARRY_MASK = 983072  # 32 | 0x000F0000


def find_kernel_text(llm_lines: List[str], name: str) -> str:
    hdr = f'kernel.def export("{name}")'
    start = next((i for i, l in enumerate(llm_lines) if hdr in l), None)
    assert start is not None, f"Kernel not found: {name}"
    depth = 0
    saw = False
    for j in range(start, len(llm_lines)):
        depth += llm_lines[j].count("{") - llm_lines[j].count("}")
        if "{" in llm_lines[j]:
            saw = True
        if saw and depth == 0:
            if "} launch(" in llm_lines[j]:
                saw = False
                continue
            return "\n".join(llm_lines[start : j + 1])
    raise RuntimeError(f"Unclosed kernel: {name}")


def run_static_checks(pkg_dir: Path) -> None:
    print("=== [1/4] Checking model.json adapter declaration ===")
    card = json.loads((pkg_dir / "model.json").read_text())
    chat = card["variants"]["native"]["services"]["chat"]
    assert chat.get("x-adapters") == ["ablit"], f"Unexpected x-adapters: {chat.get('x-adapters')}"
    mfiles = {f["path"]: f for f in chat["parameters"]["model"]["files"]}
    assert "parameter/ablit_r3.safetensors" in mfiles, "Missing ablit_r3.safetensors in model.json"
    assert mfiles["parameter/ablit_r3.safetensors"]["format"] == "safetensors"
    print("  model.json OK (x-adapters=['ablit'], parameter/ablit_r3.safetensors registered)")

    print("=== [2/4] Checking control.loom contract & flag bit layout ===")
    ctl = (pkg_dir / "program/control.loom").read_text()
    assert "func.def @m_request_adapter(%request: buffer) -> (i32)" in ctl
    assert 'global.rodata.def @m_adapter_key = bytes("61646170746572")' in ctl  # "adapter"
    assert "%k_high = scalar.constant 16777215 : i64" in ctl
    assert "%ablit_tk_mask = scalar.constant 251658240 : i32" in ctl
    assert f"%c32_i32 = scalar.constant {ADAPTER_CARRY_MASK} : i32" in ctl
    assert "scf.select %cb_ad_on, %bos_ablit, %bos_stock : buffer" in ctl
    print("  control.loom OK (adapter JSON parse, top_k bits 24..27 -> packet[6] bits 16..19, carry 983072)")

    print("=== [3/4] Checking llm.loom 5 flag builders, 38 kernels, and 13x72=936 launches ===")
    llm = (pkg_dir / "program/llm.loom").read_text()
    for fk in ("qt_ablit_flags_8", "qt_ablit_flags_4096", "qt_ablit_flags_c8", "qt_ablit_flags_c16", "qt_ablit_flags_c32"):
        assert f'kernel.def export("{fk}")' in llm, f"Missing flag builder {fk}"
    total_calls = llm.count("%ablit_u3, %ablit_m3, %ablit_s")
    assert total_calls == 13 * NUM_SITES, f"Expected {13 * NUM_SITES} adapter launches, got {total_calls}"
    for s in range(NUM_SITES):
        cnt = len(re.findall(rf"%ablit_u3, %ablit_m3, %ablit_s{s}\b", llm))
        assert cnt == 13, f"Site {s}: expected 13 launches, found {cnt}"
    assert llm.count('command.parameter %weights, "ablit.u3" : view<2654208xi8>') == 3
    assert llm.count('command.parameter %weights, "ablit.m3" : view<2592xi8>') == 3
    print("  llm.loom OK (5 flag builders, 936/936 launches across all 13 paths)")

    print("=== [4/4] Checking dflash integration.patch zero-fuzz apply ===")
    if shutil.which("patch") is None:
        print("  skipped (no `patch` binary in PATH)")
    else:
        r = subprocess.run(
            ["patch", "-p1", "--dry-run", "--fuzz=0", "-i", str(pkg_dir / "variants/dflash/integration.patch")],
            cwd=pkg_dir,
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0, f"integration.patch failed:\n{r.stdout}\n{r.stderr}"
        print("  integration.patch --fuzz=0 OK")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _bf16_round(x: np.ndarray) -> np.ndarray:
    u = x.astype(np.float32).view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    bf = (u + rounding_bias) & np.uint32(0xFFFF0000)
    return bf.view(np.float32)


def _to_bf16_u16(x: np.ndarray) -> np.ndarray:
    return (_bf16_round(x).view(np.uint32) >> np.uint32(16)).astype(np.uint16)


def _tensor_type(arr: np.ndarray) -> str:
    n = int(arr.size)
    if arr.dtype == np.int32:
        return f"tensor<{n}xi32>"
    if arr.dtype == np.float32:
        return f"tensor<{n}xf32>"
    if arr.dtype == np.uint16:
        return f"tensor<{n}xi16>"
    if arr.dtype == np.int16:
        return f"tensor<{n}xi16>"
    raise ValueError(f"Unsupported dtype: {arr.dtype}")


def _save_npy_compat(path: Path, arr: np.ndarray) -> None:
    flat = np.ascontiguousarray(arr).reshape(-1)
    if flat.dtype == np.uint16:
        flat = flat.view(np.int16)
    np.save(path, flat)


def _run_case(
    loom_test: str,
    device: str,
    kernels_src: str,
    case_name: str,
    inputs: Dict[str, np.ndarray],
    outputs: Dict[str, Tuple[Tuple[int, ...], np.dtype]],
    launch_lines: List[str],
) -> Dict[str, np.ndarray]:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        body = []
        for name, arr in inputs.items():
            _save_npy_compat(tmp / f"in_{name}.npy", arr)
            tt = _tensor_type(arr)
            body.append(f'  %{name} = check.file.read.npy path("in_{name}.npy") : {tt}')
        for name, (shape, dtype) in outputs.items():
            n = int(np.prod(shape))
            if dtype == np.int32:
                tt, zero = f"tensor<{n}xi32>", "0"
            elif dtype == np.float32:
                tt, zero = f"tensor<{n}xf32>", "0.0"
            elif dtype == np.uint16:
                tt, zero = f"tensor<{n}xi16>", "0"
            else:
                raise ValueError(dtype)
            body.append(f"  %{name} = check.generate.fill value({zero}) : {tt}")
        body.extend("  " + ln for ln in launch_lines)
        for name, (shape, dtype) in outputs.items():
            n = int(np.prod(shape))
            tt = f"tensor<{n}xi32>" if dtype == np.int32 else (f"tensor<{n}xf32>" if dtype == np.float32 else f"tensor<{n}xi16>")
            body.append(f'  check.file.write.npy value(%{name}) path("out_{name}.npy") mode(always) : {tt}')
        body.append("  check.return")
        loom_src = kernels_src + f"\n\ncheck.case public @{case_name} {{\n" + "\n".join(body) + "\n}\n"
        loom_file = tmp / f"{case_name}.loom"
        loom_file.write_text(loom_src, encoding="utf-8")
        r = subprocess.run(
            [loom_test, f"--device={device}", f"--file-output-root={tmp}", str(loom_file)],
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            raise RuntimeError(f"loom-test {case_name} failed (rc={r.returncode}):\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
        res = {}
        for name, (shape, dtype) in outputs.items():
            arr = np.load(tmp / f"out_{name}.npy")
            if dtype == np.uint16:
                arr = arr.view(np.uint16)
            res[name] = arr.reshape(shape).copy()
        return res


def run_gpu_tests(pkg_dir: Path, device: str) -> None:
    loom_bin = os.environ.get("LOOM_BIN", "/srv/loom-trial/venv/bin")
    loom_test = str(Path(loom_bin) / "loom-test")
    assert Path(loom_test).is_file(), f"loom-test not found at {loom_test}"
    llm_lines = (pkg_dir / "program/llm.loom").read_text().splitlines()

    # --- Test 1: Flag builders with DFlash bit 6 + penalty bit 5 + credit bits 8..15 + adapter bits 16..19 ---
    print(f"=== [GPU 1/3] Testing flag builders on {device} (bit 6 / credit collision immunity) ===")
    meta = np.zeros(4 + 16 * 9, dtype=np.int32)
    meta[0] = 3
    meta[4 + 0 * 9 + 0], meta[4 + 0 * 9 + 4], meta[4 + 0 * 9 + 6] = 2, 0, (1 | 4 | 32 | 64 | (7 << 8))
    meta[4 + 1 * 9 + 0], meta[4 + 1 * 9 + 4], meta[4 + 1 * 9 + 6] = 3, 2, (1 | 64 | (1 << 16))
    meta[4 + 2 * 9 + 0], meta[4 + 2 * 9 + 4], meta[4 + 2 * 9 + 6] = 2, 5, 1
    raw16 = np.full(16, -1, dtype=np.int32)
    raw16[:7] = np.array([0, 2, 1, 4, 5, 3, 6], dtype=np.int32)

    fk8 = find_kernel_text(llm_lines, "qt_ablit_flags_8")
    fkc16 = find_kernel_text(llm_lines, "qt_ablit_flags_c16")
    out = _run_case(
        loom_test, device, fk8 + "\n\n" + fkc16, "test_flags",
        inputs={"meta": meta, "raw16": raw16},
        outputs={"out8": ((8,), np.int32), "out16": ((16,), np.int32)},
        launch_lines=[
            "kernel.launch @qt_ablit_flags_8(%meta, %out8) : (tensor<148xi32>, tensor<8xi32>)",
            "kernel.launch @qt_ablit_flags_c16(%meta, %raw16, %out16) : (tensor<148xi32>, tensor<16xi32>, tensor<16xi32>)",
        ],
    )
    exp8 = np.array([0, 0, 1, 1, 1, 0, 0, 0], dtype=np.int32)
    exp16 = np.array([0, 1, 0, 1, 0, 1, 0] + [0] * 9, dtype=np.int32)
    assert np.array_equal(out["out8"], exp8), f"flags_8 mismatch: {out['out8']} vs {exp8}"
    assert np.array_equal(out["out16"], exp16), f"flags_c16 mismatch: {out['out16']} vs {exp16}"
    print("  qt_ablit_flags_8 & qt_ablit_flags_c16 EXACT match (zero DFlash bit-6 / credit interference)")

    # --- Test 2: Mixed-batch v16c_res_write_add (row 0 = base, row 1 = ablit) ---
    print(f"=== [GPU 2/3] Testing mixed-batch v16c_res_write_add on {device} ===")
    rng = np.random.default_rng(1234)
    u3 = np.zeros((NUM_SITES, RANK, HIDDEN), dtype=np.float32)
    m3 = np.zeros((NUM_SITES, RANK, RANK), dtype=np.float32)
    for s in (5, 6):
        Q, _ = np.linalg.qr(rng.standard_normal((HIDDEN, RANK)))
        u3[s] = Q.T.astype(np.float32)
        m3[s] = (0.3 * rng.standard_normal((RANK, RANK))).astype(np.float32)

    h_in = rng.standard_normal((16, 3, HIDDEN)).astype(np.float32) * 0.5
    x1 = rng.standard_normal((16, HIDDEN)).astype(np.float32) * 0.5
    x2 = rng.standard_normal((16, HIDDEN)).astype(np.float32) * 0.5
    wl = _to_bf16_u16(np.array([0.2, -0.3, 0.5], dtype=np.float32))
    dl = _to_bf16_u16(np.array([-0.1, 0.4, -0.2], dtype=np.float32))
    rl = _to_bf16_u16(np.array([0.1, 0.2, 0.3], dtype=np.float32))
    nw = _to_bf16_u16(np.ones(HIDDEN, dtype=np.float32))
    pm = np.zeros(32, dtype=np.int32)
    pm[0] = 2
    tok_mix = np.zeros(16, dtype=np.int32)
    tok_mix[1] = 1

    kv16 = find_kernel_text(llm_lines, "v16c_res_write_add")
    v16_launches = [
        "%site = check.literal value(6) : index",
        "kernel.launch @v16c_res_write_add(%h_out, %x1, %x2, %wl, %dl, %rl, %nw, %y_out, %pm, %tok, %u3, %m3, %site) : "
        "(tensor<147456xf32>, tensor<49152xf32>, tensor<49152xf32>, tensor<3xi16>, tensor<3xi16>, tensor<3xi16>, "
        "tensor<3072xi16>, tensor<49152xf32>, tensor<32xi32>, tensor<16xi32>, tensor<663552xf32>, tensor<648xf32>, index)",
    ]
    # Note: v16c_res_write_add updates %h_out in place, so pass h_in as %h_out via read.npy and write it back!
    def run_v16(tok_arr: np.ndarray, name: str) -> Tuple[np.ndarray, np.ndarray]:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ins = {"h_out": h_in, "x1": x1, "x2": x2, "wl": wl, "dl": dl, "rl": rl, "nw": nw, "pm": pm, "tok": tok_arr, "u3": u3, "m3": m3}
            body = []
            for k, arr in ins.items():
                _save_npy_compat(tmp / f"in_{k}.npy", arr)
                body.append(f'  %{k} = check.file.read.npy path("in_{k}.npy") : {_tensor_type(arr)}')
            body.append("  %y_out = check.generate.fill value(0.0) : tensor<49152xf32>")
            body.extend("  " + ln for ln in v16_launches)
            body.append('  check.file.write.npy value(%h_out) path("out_h.npy") mode(always) : tensor<147456xf32>')
            body.append('  check.file.write.npy value(%y_out) path("out_y.npy") mode(always) : tensor<49152xf32>')
            body.append("  check.return")
            lf = tmp / f"{name}.loom"
            lf.write_text(kv16 + f"\n\ncheck.case public @{name} {{\n" + "\n".join(body) + "\n}\n", encoding="utf-8")
            r = subprocess.run([loom_test, f"--device={device}", f"--file-output-root={tmp}", str(lf)], capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"loom-test {name} failed:\n{r.stdout}\n{r.stderr}")
            return np.load(tmp / "out_h.npy").reshape(16, 3, HIDDEN).copy(), np.load(tmp / "out_y.npy").reshape(16, HIDDEN).copy()

    h_mix, y_mix = run_v16(tok_mix, "test_v16_mix")
    h_base, y_base = run_v16(np.zeros(16, dtype=np.int32), "test_v16_base")

    wl_f = (wl.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    dl_f = (dl.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    gain = 2.0 * _sigmoid(wl_f)
    keep = 1.0 - 0.1 * _sigmoid(-dl_f)
    d0_ref = (x1[0] + x2[0]).astype(np.float64)
    h0_ref = h_in[0].astype(np.float64) * keep[:, None] + d0_ref[None, :] * gain[:, None]
    d1_raw = (x1[1] + x2[1]).astype(np.float64)
    U6, M6 = u3[6].astype(np.float64), m3[6].astype(np.float64)
    d1_ref = d1_raw + (M6 @ (U6 @ d1_raw)) @ U6
    h1_ref = h_in[1].astype(np.float64) * keep[:, None] + d1_ref[None, :] * gain[:, None]
    err0 = float(np.max(np.abs(h_mix[0] - h0_ref)))
    err1 = float(np.max(np.abs(h_mix[1] - h1_ref)))
    assert np.array_equal(h_mix[0], h_base[0]), "Mixed-batch row 0 was NOT bit-exact with base!"
    assert np.array_equal(y_mix[0], y_base[0]), "Mixed-batch row 0 y_out was NOT bit-exact with base!"
    assert err0 < 1e-5 and err1 < 1e-4, f"v16c error too high: err0={err0}, err1={err1}"
    diff_rows = float(np.linalg.norm(h_mix[1] - h_base[1]))
    assert diff_rows > 0.1, f"Adapter row 1 barely changed residual: diff_rows={diff_rows}"
    print(f"  v16c_res_write_add OK: row0=0-ULP bit-exact (err={err0:.2e}), row1_err={err1:.2e}, delta_norm={diff_rows:.3f}")

    # --- Test 3: Fused dual-sublayer prefill kernel opt_pp_res_write_add_pack_only_bf16 (sites 5 & 6) ---
    print(f"=== [GPU 3/3] Testing fused dual-sublayer opt_pp_res_write_add_pack_only_bf16 on {device} ===")
    kopt = find_kernel_text(llm_lines, "opt_pp_res_write_add_pack_only_bf16")
    h_pp = np.zeros((4096, 3, HIDDEN), dtype=np.float32)
    h_pp[:2] = h_in[:2]
    old_x = np.zeros((4096, HIDDEN), dtype=np.float32)
    old_x[:2] = rng.standard_normal((2, HIDDEN)).astype(np.float32) * 0.5
    xb = np.zeros((4096, HIDDEN), dtype=np.uint16)
    yb = np.zeros((4096, HIDDEN), dtype=np.uint16)
    xb[:2] = _to_bf16_u16(x1[:2])
    yb[:2] = _to_bf16_u16(x2[:2])
    old_wl = _to_bf16_u16(np.array([0.3, -0.2, 0.1], dtype=np.float32))
    old_dl = _to_bf16_u16(np.array([0.1, -0.3, 0.2], dtype=np.float32))
    pp_meta = np.array([1, 0, 0, 0, 2, 0], dtype=np.int32)
    pp_tok = np.zeros(4096, dtype=np.int32)
    pp_tok[1] = 1
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        ins = {
            "h_out": h_pp, "xb": xb, "yb": yb, "wl": wl, "dl": dl, "rl": rl, "nw": nw,
            "meta": pp_meta, "old_x": old_x, "old_w": old_wl, "old_d": old_dl,
            "tok": pp_tok, "u3": u3, "m3": m3,
        }
        body = []
        for k, arr in ins.items():
            _save_npy_compat(tmp / f"in_{k}.npy", arr)
            body.append(f'  %{k} = check.file.read.npy path("in_{k}.npy") : {_tensor_type(arr)}')
        body.append("  %pack_out = check.generate.fill value(0) : tensor<12582912xi16>")
        body.append("  %site = check.literal value(6) : index")
        body.append(
            "  kernel.launch @opt_pp_res_write_add_pack_only_bf16("
            "%h_out, %xb, %yb, %wl, %dl, %rl, %nw, %pack_out, %meta, %old_x, %old_w, %old_d, %tok, %u3, %m3, %site) : "
            "(tensor<37748736xf32>, tensor<12582912xi16>, tensor<12582912xi16>, tensor<3xi16>, tensor<3xi16>, tensor<3xi16>, "
            "tensor<3072xi16>, tensor<12582912xi16>, tensor<6xi32>, tensor<12582912xf32>, tensor<3xi16>, tensor<3xi16>, "
            "tensor<4096xi32>, tensor<663552xf32>, tensor<648xf32>, index)"
        )
        body.append('  check.file.write.npy value(%h_out) path("out_h.npy") mode(always) : tensor<37748736xf32>')
        body.append("  check.return")
        lf = tmp / "test_opt_pp.loom"
        lf.write_text(kopt + "\n\ncheck.case public @test_opt_pp {\n" + "\n".join(body) + "\n}\n", encoding="utf-8")
        r = subprocess.run([loom_test, f"--device={device}", f"--file-output-root={tmp}", str(lf)], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"loom-test test_opt_pp failed:\n{r.stdout}\n{r.stderr}")
        h_pp_out = np.load(tmp / "out_h.npy").reshape(4096, 3, HIDDEN).copy()

    owl_f = (old_wl.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    odl_f = (old_dl.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    ogain = 2.0 * _sigmoid(owl_f)
    okeep = 1.0 - 0.1 * _sigmoid(-odl_f)
    U5, M5 = u3[5].astype(np.float64), m3[5].astype(np.float64)
    rd1 = old_x[1].astype(np.float64)
    rd1_ab = rd1 + (M5 @ (U5 @ rd1)) @ U5
    d1_pp_raw = _bf16_round(_bf16_round(x1[1]) + _bf16_round(x2[1])).astype(np.float64)
    d1_pp_ab = d1_pp_raw + (M6 @ (U6 @ d1_pp_raw)) @ U6
    h1_mid = h_in[1].astype(np.float64) * okeep[:, None] + rd1_ab[None, :] * ogain[:, None]
    h1_pp_ref = h1_mid * keep[:, None] + d1_pp_ab[None, :] * gain[:, None]
    pp_err1 = float(np.max(np.abs(h_pp_out[1] - h1_pp_ref)))
    assert pp_err1 < 1e-4, f"opt_pp dual-sublayer error too high: {pp_err1}"
    d0_pp_raw = _bf16_round(_bf16_round(x1[0]) + _bf16_round(x2[0])).astype(np.float64)
    h0_mid = h_in[0].astype(np.float64) * okeep[:, None] + old_x[0].astype(np.float64)[None, :] * ogain[:, None]
    h0_pp_ref = h0_mid * keep[:, None] + d0_pp_raw[None, :] * gain[:, None]
    pp_err0 = float(np.max(np.abs(h_pp_out[0] - h0_pp_ref)))
    assert pp_err0 < 1e-5, f"opt_pp row 0 error too high: {pp_err0}"
    print(f"  opt_pp_res_write_add_pack_only_bf16 OK: row0_err={pp_err0:.2e}, row1_dual_site(5+6)_err={pp_err1:.2e}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pkg-dir", type=Path, default=PKG_DIR)
    ap.add_argument("--static-only", action="store_true")
    ap.add_argument("--device", default="amdgpu")
    args = ap.parse_args()
    run_static_checks(args.pkg_dir)
    if not args.static_only:
        run_gpu_tests(args.pkg_dir, args.device)
    print("\nALL ADAPTER TESTS PASSED!")


if __name__ == "__main__":
    main()
