#!/usr/bin/env python3
"""Standalone verification & GPU parity test for Wave 15E v16c / p8 / warm_c32 WMMA kernels.

Checks:
  1. Static graph, wiring, SSA, and clean-room invariants on
     programs/Quat3rnion/nemochonk/program/llm.loom (always run; no GPU required).
  2. GPU parity via `loom-test --device=amdgpu --target=amdgpu:gfx1151`
     (respects `LOOM_BIN`) comparing:
       a) @v16c_pre_512_768_round_wmma vs @v16c_pre_512_768_round across
          nlive = 0, 1, 8, 13, 16 (router f32 + latent bf16-rounded f32 + dead-row preservation)
       b) @v16c_fuse_dsa_index_wmma vs @v16c_fuse_dsa_index across
          nlive = 0, 1, 8, 13, 16 (all 6 outputs: Q, K, V, ix0, ix1, ix2 + dead-row preservation)
       c) @warm_q4_linear_3072x6144_c32_wmma vs @warm_q4_linear_3072x6144_c32
          across nlive = 0, 1, 14, 16, 32 (plus dead-row preservation)
       d) @v8_q4_linear_3072x6144_wmma vs @v8_q4_linear_3072x6144

Usage:
  python3 tools/test-wave15e-wmma.py --static-only
  python3 tools/test-wave15e-wmma.py --device amdgpu
  LOOM_BIN=/path/to/loom/bin python3 tools/test-wave15e-wmma.py --device amdgpu
"""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import numpy as np


LLM_PATH = Path(__file__).resolve().parents[1] / "programs/Quat3rnion/nemochonk/program/llm.loom"

# Buffer sizes in i32 words (4 bytes each)
# v16c (M=16, K=3072)
N_V16_IN = 16 * 3072            # 196,608 B (f32)
N_V16_PM = 32                   # 128 B (i32)

# pre_512_768_round
N_RT_W = 884736 // 4            # 512 x 3072 AQ4 split-plane
N_DN_W = 1327104 // 4           # 768 x 3072 AQ4 split-plane
N_RT_OUT = 16 * 512             # 32,768 B (f32)
N_DN_OUT = 16 * 768             # 49,152 B (f32)

# fuse_dsa_index
N_P0_W = 7077888 // 4           # 4096 x 3072 AQ4 split-plane
N_P1_W = 442368 // 4            # 256 x 3072 AQ4 split-plane
N_P2_W = 442368 // 4            # 256 x 3072 AQ4 split-plane
N_IX0_W = 3145728 // 4          # 512 x 3072 BF16
N_IX1_W = 786432 // 4           # 128 x 3072 BF16
N_IX2_W = 24576 // 4            # 4 x 3072 BF16
N_P0_OUT = 16 * 4096            # 262,144 B (f32)
N_P1_OUT = 16 * 256             # 16,384 B (f32)
N_P2_OUT = 16 * 256             # 16,384 B (f32)
N_IX0_OUT = 16 * 512            # 32,768 B (f32)
N_IX1_OUT = 16 * 128            # 8,192 B (f32)
N_IX2_OUT = 16 * 4              # 256 B (f32)

# warm_c32 / p8 (3072 x 6144 AQ4 row-interleaved)
N_Q4_6144_W = 10616832 // 4     # 10,616,832 B
N_WARM_X = 32 * 6144            # 786,432 B (f32)
N_WARM_Y = 32 * 3072            # 393,216 B (f32)
N_WARM_PM = 4                   # 16 B (i32)
N_V8_X = 8 * 6144               # 196,608 B (f32)
N_V8_Y = 8 * 3072               # 98,304 B (f32)


def _extract_kernel(src: str, symbol: str) -> str:
    m = re.search(rf'^kernel\.def\b[^\n]*export\("{re.escape(symbol)}"\)', src, re.M)
    if not m:
        raise ValueError(f"Missing kernel @{symbol}")
    start = m.start()
    launch_pos = src.index("} launch(", start)
    end = src.index("\n}", launch_pos) + 2
    return src[start:end]


def _verify_kernel_ssa(name: str, text: str) -> None:
    """Verify SSA def-before-use and balanced scopes on a kernel."""
    launch_idx = text.index("} launch(")
    for section_name, section in (("config", text[: launch_idx + 1]), ("body", text[launch_idx + 2 :])):
        scopes: list[set[str]] = [set()]
        lines = section.splitlines()
        for lineno, raw in enumerate(lines, 1):
            line = raw.strip()
            if not line or line.startswith("//") or line.startswith("kernel.def"):
                continue
            if line.startswith("launch("):
                for m in re.finditer(r"(%[A-Za-z0-9_]+)\s*:", line):
                    scopes[-1].add(m.group(1))
                continue
            if line == "} else {":
                scopes.pop()
                scopes.append(set())
                continue
            if line == "}":
                assert len(scopes) > 1 or lineno == len(lines), f"{name}:{section_name}:{lineno}: unexpected }}"
                scopes.pop()
                continue

            lhs_defs: list[str] = []
            rhs = line
            if " = " in line:
                lhs, rhs = line.split(" = ", 1)
                lhs_defs = re.findall(r"%[A-Za-z0-9_]+", lhs)

            loop_defs: list[str] = []
            if rhs.startswith("scf.for "):
                m = re.match(r"scf\.for (%[A-Za-z0-9_]+) = \[([^\]]+)\](?:\(([^)]*)\))?", rhs)
                assert m, f"{name}:{section_name}:{lineno}: bad scf.for: {line}"
                loop_defs.append(m.group(1))
                rhs_uses = re.findall(r"%[A-Za-z0-9_]+", m.group(2))
                if m.group(3):
                    for part in m.group(3).split(","):
                        pm = re.match(r"\s*(%[A-Za-z0-9_]+)\s*=\s*(%[A-Za-z0-9_]+)\s*:", part)
                        assert pm, f"{name}:{section_name}:{lineno}: bad iter_arg: {part}"
                        loop_defs.append(pm.group(1))
                        rhs_uses.append(pm.group(2))
            else:
                rhs_uses = re.findall(r"%[A-Za-z0-9_]+", rhs)

            visible = set().union(*scopes)
            for u in rhs_uses:
                assert u in visible, f"{name}:{section_name}:{lineno}: undefined SSA {u}"
            for d in lhs_defs:
                assert d not in visible, f"{name}:{section_name}:{lineno}: duplicate SSA {d}"
                scopes[-1].add(d)
            if line.endswith("{"):
                scopes.append(set(loop_defs))
        assert len(scopes) == 0, f"{name}:{section_name}: unclosed scopes ({len(scopes)})"


def check_graph(src: str) -> None:
    """Verify static wiring of Wave 15E kernels and clean-room invariants."""
    required_wmma = (
        "v16c_pre_512_768_round_wmma",
        "v16c_fuse_dsa_index_wmma",
        "warm_q4_linear_3072x6144_c32_wmma",
        "v8_q4_linear_3072x6144_wmma",
    )
    required_baselines = (
        "v16c_pre_512_768_round",
        "v16c_fuse_dsa_index",
        "warm_q4_linear_3072x6144_c32",
        "v8_q4_linear_3072x6144",
    )
    for sym in required_wmma + required_baselines:
        k = _extract_kernel(src, sym)
        assert "kernel.assert" not in k, f"{sym} contains forbidden kernel.assert"
        assert "hs_" not in k and "nullsprung" not in k.lower(), f"{sym} contains forbidden symbol"

    for sym in required_wmma:
        k = _extract_kernel(src, sym)
        assert "vector.mma " in k, f"{sym} missing vector.mma"
        _verify_kernel_ssa(sym, k)

    k_pre = _extract_kernel(src, "v16c_pre_512_768_round_wmma")
    assert "%groups = index.constant 40 : index" in k_pre
    assert "%threads = index.constant 128 : index" in k_pre
    assert "scalar.fptrunc" in k_pre and "to bf16" in k_pre

    k_dsa = _extract_kernel(src, "v16c_fuse_dsa_index_wmma")
    assert "%groups = index.constant 165 : index" in k_dsa
    assert "%threads = index.constant 128 : index" in k_dsa
    assert "vector<16xf16>" in k_dsa and "vector<16xbf16>" in k_dsa
    assert "0.04419417382415922" in k_dsa

    # Ensure v16_moe_w1_hot_wmma was NOT added (ablation proved @v16_moe_w1 is faster at C=8)
    assert "v16_moe_w1_hot_wmma" not in src, "v16_moe_w1_hot_wmma must not be present"
    assert "v16_moe_w1_cold" not in src, "v16_moe_w1_cold must not be present"

    # Verify all 28 v16c MoE layers launch @v16c_pre_512_768_round_wmma
    assert len(re.findall(r"kernel\.launch @v16c_pre_512_768_round_wmma\(", src)) == 28
    assert len(re.findall(r"kernel\.launch @v16c_pre_512_768_round\(", src)) == 0

    # Verify all 8 v16c DSA layers (plus 1 reused in p16 MTP propose) launch @v16c_fuse_dsa_index_wmma
    lv_sec = src[src.index("command.def public @llm_verify()"):src.index("command.def public @llm_mtp_propose()")]
    assert len(re.findall(r"kernel\.launch @v16c_fuse_dsa_index_wmma\(", lv_sec)) == 8
    assert len(re.findall(r"kernel\.launch @v16c_fuse_dsa_index_wmma\(", src)) >= 8
    assert len(re.findall(r"kernel\.launch @v16c_fuse_dsa_index\(", src)) == 0

    # Verify warm_c32 and p8 wiring
    assert len(re.findall(r"kernel\.launch @warm_q4_linear_3072x6144_c32_wmma\(", src)) == 1
    assert len(re.findall(r"kernel\.launch @warm_q4_linear_3072x6144_c32\(", src)) == 0
    assert len(re.findall(r"kernel\.launch @v8_q4_linear_3072x6144_wmma\(", src)) == 1
    assert len(re.findall(r"kernel\.launch @v8_q4_linear_3072x6144\(", src)) == 0

    # Verify p8 MoE uses @v16_moe_route_dedup + @v16_moe_w1[%p8_plan_cnt] + concurrent W2 cold/hot
    p8_pat = re.compile(
        r"  kernel\.launch @v16_moe_route_dedup\(%p8_d26, %mtp14, %p8_row, %p8_d28, %p8_plan, %p8_plan_cold, %p8_plan_hot, %p8_plan_cnt\)\n?"
    )
    assert p8_pat.search(src), "p8 missing @v16_moe_route_dedup wiring"
    assert "kernel.launch @v16_moe_w1[%p8_plan_cnt](%p8_d30, %mtp5, %mtp6, %p8_plan, %p8_d31)" in src
    assert "kernel.launch @v16_moe_w2_cold[%p8_plan_cnt](%p8_d31, %mtp7, %mtp8, %p8_plan_cold, %p8_d32)" in src
    assert "kernel.launch @v16_moe_w2_hot_wmma[%p8_plan_cnt](%p8_d31, %mtp7, %mtp8, %p8_plan_hot, %p8_d32)" in src
    k_prep8 = _extract_kernel(src, "mtp_prep_8")
    assert "view<16xi32>" in k_prep8 and "range(%kp_hi_r, 8, 15)" in k_prep8

    print(
        "STATIC CHECK PASS: 28 v16c pre_512_768_round_wmma + 8 v16c fuse_dsa_index_wmma "
        "+ warm_c32 WMMA + p8 WMMA/MoE W2 wired cleanly"
    )


def _synth_aq4_split_3072(n_rows: int, rng: np.random.Generator) -> np.ndarray:
    """Synthesize N x 3072 split-plane AQ4_0 weight: [N*1536 nibble B || N*192 f16 scale B]."""
    nibbles = rng.integers(0, 256, size=(n_rows, 1536), dtype=np.uint8)
    scales = rng.uniform(0.01, 0.06, size=(n_rows, 96)).astype("<f2").view(np.uint8)
    raw = np.concatenate([nibbles.ravel(), scales.ravel()])
    assert raw.size == n_rows * 1728
    return raw.view("<i4")


def _synth_aq4_row_3072x6144(rng: np.random.Generator) -> np.ndarray:
    """Synthesize 3072 x 6144 row-interleaved AQ4_0 weight: per row [3072 nibble B | 384 f16 scale B]."""
    raw = np.zeros((3072, 3456), dtype=np.uint8)
    raw[:, :3072] = rng.integers(0, 256, size=(3072, 3072), dtype=np.uint8)
    raw[:, 3072:] = rng.uniform(0.01, 0.06, size=(3072, 192)).astype("<f2").view(np.uint8)
    return raw.ravel().view("<i4")


def _synth_bf16(n_rows: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Synthesize N x K BF16 weight packed as i32."""
    vals = rng.normal(0.0, 0.15, size=(n_rows, k)).astype("<f4")
    u16 = (vals.view("<u4") >> np.uint32(16)).astype("<u2")
    return u16.ravel().view("<i4")


def _bf16_round_f32(arr: np.ndarray) -> np.ndarray:
    """Round f32 array to bf16-representable f32 values."""
    u = arr.astype("<f4").view("<u4")
    u = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return u.view("<f4")


def build_loom_test_ir(
    src: str,
    v16_nlives: list[int],
    warm_nlives: list[int],
    tmp: Path,
    rng: np.random.Generator,
) -> str:
    parts: list[str] = []
    for sym in (
        "v16c_pre_512_768_round",
        "v16c_pre_512_768_round_wmma",
        "v16c_fuse_dsa_index",
        "v16c_fuse_dsa_index_wmma",
        "warm_q4_linear_3072x6144_c32",
        "warm_q4_linear_3072x6144_c32_wmma",
        "v8_q4_linear_3072x6144",
        "v8_q4_linear_3072x6144_wmma",
    ):
        parts.append(_extract_kernel(src, sym))

    sentinel_f32_i32 = int(np.float32(-999.0).view("<i4"))

    # Synthesize weights once
    np.save(tmp / "rt_w.npy", _synth_aq4_split_3072(512, rng))
    np.save(tmp / "dn_w.npy", _synth_aq4_split_3072(768, rng))
    np.save(tmp / "p0_w.npy", _synth_aq4_split_3072(4096, rng))
    np.save(tmp / "p1_w.npy", _synth_aq4_split_3072(256, rng))
    np.save(tmp / "p2_w.npy", _synth_aq4_split_3072(256, rng))
    np.save(tmp / "ix0_w.npy", _synth_bf16(512, 3072, rng))
    np.save(tmp / "ix1_w.npy", _synth_bf16(128, 3072, rng))
    np.save(tmp / "ix2_w.npy", _synth_bf16(4, 3072, rng))
    np.save(tmp / "q4_6144_w.npy", _synth_aq4_row_3072x6144(rng))

    # Synthesize inputs
    v16_in = _bf16_round_f32(rng.normal(0.0, 0.5, size=(16, 3072)).astype("<f4"))
    v16_qnorm = rng.normal(0.0, 0.5, size=(16, 3072)).astype("<f4")
    np.save(tmp / "v16_in.npy", v16_in.ravel().view("<i4"))
    np.save(tmp / "v16_qnorm.npy", v16_qnorm.ravel().view("<i4"))

    # --- Suite 1: v16c_pre_512_768_round_wmma vs v16c_pre_512_768_round ---
    for nl in v16_nlives:
        cname = f"pre_nlive_{nl}"
        pm = np.zeros(N_V16_PM, dtype="<i4")
        pm[0] = nl
        np.save(tmp / f"{cname}_pm.npy", pm)
        parts.append(f"check.case public @case_{cname} {{")
        parts.append(f'  %x = check.file.read.npy path("{tmp / "v16_in.npy"}") : tensor<{N_V16_IN}xi32>')
        parts.append(f'  %rt_w = check.file.read.npy path("{tmp / "rt_w.npy"}") : tensor<{N_RT_W}xi32>')
        parts.append(f'  %dn_w = check.file.read.npy path("{tmp / "dn_w.npy"}") : tensor<{N_DN_W}xi32>')
        parts.append(f'  %pm = check.file.read.npy path("{tmp / (cname + "_pm.npy")}") : tensor<{N_V16_PM}xi32>')
        parts.append(f"  %rt_ref = check.generate.fill value({sentinel_f32_i32}) : tensor<{N_RT_OUT}xi32>")
        parts.append(f"  %dn_ref = check.generate.fill value({sentinel_f32_i32}) : tensor<{N_DN_OUT}xi32>")
        parts.append(f"  %rt_new = check.generate.fill value({sentinel_f32_i32}) : tensor<{N_RT_OUT}xi32>")
        parts.append(f"  %dn_new = check.generate.fill value({sentinel_f32_i32}) : tensor<{N_DN_OUT}xi32>")
        parts.append(
            f"  kernel.launch @v16c_pre_512_768_round(%x, %rt_w, %rt_ref, %dn_w, %dn_ref, %pm) : "
            f"(tensor<{N_V16_IN}xi32>, tensor<{N_RT_W}xi32>, tensor<{N_RT_OUT}xi32>, "
            f"tensor<{N_DN_W}xi32>, tensor<{N_DN_OUT}xi32>, tensor<{N_V16_PM}xi32>)"
        )
        parts.append(
            f"  kernel.launch @v16c_pre_512_768_round_wmma(%x, %rt_w, %rt_new, %dn_w, %dn_new, %pm) : "
            f"(tensor<{N_V16_IN}xi32>, tensor<{N_RT_W}xi32>, tensor<{N_RT_OUT}xi32>, "
            f"tensor<{N_DN_W}xi32>, tensor<{N_DN_OUT}xi32>, tensor<{N_V16_PM}xi32>)"
        )
        for name, n in (("rt_ref", N_RT_OUT), ("dn_ref", N_DN_OUT), ("rt_new", N_RT_OUT), ("dn_new", N_DN_OUT)):
            parts.append(f'  check.file.write.npy value(%{name}) path("{cname}_{name}.npy") mode(always) : tensor<{n}xi32>')
        parts.append("  check.return")
        parts.append("}")

    # --- Suite 2: v16c_fuse_dsa_index_wmma vs v16c_fuse_dsa_index ---
    for nl in v16_nlives:
        cname = f"dsa_nlive_{nl}"
        pm = np.zeros(N_V16_PM, dtype="<i4")
        pm[0] = nl
        np.save(tmp / f"{cname}_pm.npy", pm)
        parts.append(f"check.case public @case_{cname} {{")
        parts.append(f'  %x = check.file.read.npy path("{tmp / "v16_in.npy"}") : tensor<{N_V16_IN}xi32>')
        parts.append(f'  %qn = check.file.read.npy path("{tmp / "v16_qnorm.npy"}") : tensor<{N_V16_IN}xi32>')
        parts.append(f'  %p0_w = check.file.read.npy path("{tmp / "p0_w.npy"}") : tensor<{N_P0_W}xi32>')
        parts.append(f'  %p1_w = check.file.read.npy path("{tmp / "p1_w.npy"}") : tensor<{N_P1_W}xi32>')
        parts.append(f'  %p2_w = check.file.read.npy path("{tmp / "p2_w.npy"}") : tensor<{N_P2_W}xi32>')
        parts.append(f'  %ix0_w = check.file.read.npy path("{tmp / "ix0_w.npy"}") : tensor<{N_IX0_W}xi32>')
        parts.append(f'  %ix1_w = check.file.read.npy path("{tmp / "ix1_w.npy"}") : tensor<{N_IX1_W}xi32>')
        parts.append(f'  %ix2_w = check.file.read.npy path("{tmp / "ix2_w.npy"}") : tensor<{N_IX2_W}xi32>')
        parts.append(f'  %pm = check.file.read.npy path("{tmp / (cname + "_pm.npy")}") : tensor<{N_V16_PM}xi32>')
        outs = (
            ("p0", N_P0_OUT),
            ("p1", N_P1_OUT),
            ("p2", N_P2_OUT),
            ("ix0", N_IX0_OUT),
            ("ix1", N_IX1_OUT),
            ("ix2", N_IX2_OUT),
        )
        for tag, n in outs:
            parts.append(f"  %{tag}_ref = check.generate.fill value({sentinel_f32_i32}) : tensor<{n}xi32>")
            parts.append(f"  %{tag}_new = check.generate.fill value({sentinel_f32_i32}) : tensor<{n}xi32>")
        dsa_sig = (
            f"(tensor<{N_V16_IN}xi32>, tensor<{N_P0_W}xi32>, tensor<{N_P0_OUT}xi32>, "
            f"tensor<{N_P1_W}xi32>, tensor<{N_P1_OUT}xi32>, tensor<{N_P2_W}xi32>, tensor<{N_P2_OUT}xi32>, "
            f"tensor<{N_V16_IN}xi32>, tensor<{N_IX0_W}xi32>, tensor<{N_IX0_OUT}xi32>, "
            f"tensor<{N_IX1_W}xi32>, tensor<{N_IX1_OUT}xi32>, tensor<{N_IX2_W}xi32>, tensor<{N_IX2_OUT}xi32>, "
            f"tensor<{N_V16_PM}xi32>)"
        )
        parts.append(
            f"  kernel.launch @v16c_fuse_dsa_index(%x, %p0_w, %p0_ref, %p1_w, %p1_ref, %p2_w, %p2_ref, "
            f"%qn, %ix0_w, %ix0_ref, %ix1_w, %ix1_ref, %ix2_w, %ix2_ref, %pm) : {dsa_sig}"
        )
        parts.append(
            f"  kernel.launch @v16c_fuse_dsa_index_wmma(%x, %p0_w, %p0_new, %p1_w, %p1_new, %p2_w, %p2_new, "
            f"%qn, %ix0_w, %ix0_new, %ix1_w, %ix1_new, %ix2_w, %ix2_new, %pm) : {dsa_sig}"
        )
        for tag, n in outs:
            parts.append(f'  check.file.write.npy value(%{tag}_ref) path("{cname}_{tag}_ref.npy") mode(always) : tensor<{n}xi32>')
            parts.append(f'  check.file.write.npy value(%{tag}_new) path("{cname}_{tag}_new.npy") mode(always) : tensor<{n}xi32>')
        parts.append("  check.return")
        parts.append("}")

    # --- Suite 3: warm_q4_linear_3072x6144_c32_wmma vs baseline ---
    warm_x = rng.normal(0.0, 0.5, size=(32, 6144)).astype("<f4")
    np.save(tmp / "warm_x.npy", warm_x.ravel().view("<i4"))
    for nl in warm_nlives:
        cname = f"warm_nlive_{nl}"
        pm = np.array([nl, 0, 0, 0], dtype="<i4")
        np.save(tmp / f"{cname}_pm.npy", pm)
        parts.append(f"check.case public @case_{cname} {{")
        parts.append(f'  %x = check.file.read.npy path("{tmp / "warm_x.npy"}") : tensor<{N_WARM_X}xi32>')
        parts.append(f'  %w = check.file.read.npy path("{tmp / "q4_6144_w.npy"}") : tensor<{N_Q4_6144_W}xi32>')
        parts.append(f'  %pm = check.file.read.npy path("{tmp / (cname + "_pm.npy")}") : tensor<{N_WARM_PM}xi32>')
        parts.append(f"  %y_ref = check.generate.fill value({sentinel_f32_i32}) : tensor<{N_WARM_Y}xi32>")
        parts.append(f"  %y_new = check.generate.fill value({sentinel_f32_i32}) : tensor<{N_WARM_Y}xi32>")
        parts.append(
            f"  kernel.launch @warm_q4_linear_3072x6144_c32(%x, %w, %pm, %y_ref) : "
            f"(tensor<{N_WARM_X}xi32>, tensor<{N_Q4_6144_W}xi32>, tensor<{N_WARM_PM}xi32>, tensor<{N_WARM_Y}xi32>)"
        )
        parts.append(
            f"  kernel.launch @warm_q4_linear_3072x6144_c32_wmma(%x, %w, %pm, %y_new) : "
            f"(tensor<{N_WARM_X}xi32>, tensor<{N_Q4_6144_W}xi32>, tensor<{N_WARM_PM}xi32>, tensor<{N_WARM_Y}xi32>)"
        )
        parts.append(f'  check.file.write.npy value(%y_ref) path("{cname}_y_ref.npy") mode(always) : tensor<{N_WARM_Y}xi32>')
        parts.append(f'  check.file.write.npy value(%y_new) path("{cname}_y_new.npy") mode(always) : tensor<{N_WARM_Y}xi32>')
        parts.append("  check.return")
        parts.append("}")

    # --- Suite 4: v8_q4_linear_3072x6144_wmma vs baseline ---
    v8_x = rng.normal(0.0, 0.5, size=(8, 6144)).astype("<f4")
    np.save(tmp / "v8_x.npy", v8_x.ravel().view("<i4"))
    parts.append("check.case public @case_v8_q4_linear_3072x6144 {")
    parts.append(f'  %x = check.file.read.npy path("{tmp / "v8_x.npy"}") : tensor<{N_V8_X}xi32>')
    parts.append(f'  %w = check.file.read.npy path("{tmp / "q4_6144_w.npy"}") : tensor<{N_Q4_6144_W}xi32>')
    parts.append(f"  %y_ref = check.generate.fill value({sentinel_f32_i32}) : tensor<{N_V8_Y}xi32>")
    parts.append(f"  %y_new = check.generate.fill value({sentinel_f32_i32}) : tensor<{N_V8_Y}xi32>")
    parts.append(
        f"  kernel.launch @v8_q4_linear_3072x6144(%x, %w, %y_ref) : "
        f"(tensor<{N_V8_X}xi32>, tensor<{N_Q4_6144_W}xi32>, tensor<{N_V8_Y}xi32>)"
    )
    parts.append(
        f"  kernel.launch @v8_q4_linear_3072x6144_wmma(%x, %w, %y_new) : "
        f"(tensor<{N_V8_X}xi32>, tensor<{N_Q4_6144_W}xi32>, tensor<{N_V8_Y}xi32>)"
    )
    parts.append(f'  check.file.write.npy value(%y_ref) path("v8_y_ref.npy") mode(always) : tensor<{N_V8_Y}xi32>')
    parts.append(f'  check.file.write.npy value(%y_new) path("v8_y_new.npy") mode(always) : tensor<{N_V8_Y}xi32>')
    parts.append("  check.return")
    parts.append("}")

    return "\n\n".join(parts) + "\n"


def _check_tensor_pair(
    label: str,
    ref: np.ndarray,
    new: np.ndarray,
    nlive: int,
    rtol: float,
    atol: float,
    check_bf16_round: bool = False,
) -> str | None:
    if nlive < new.shape[0]:
        if not np.all(new[nlive:] == -999.0):
            return f"{label}: dead rows [{nlive}..{new.shape[0] - 1}] were overwritten!"
    if nlive == 0:
        return None
    live_ref = ref[:nlive]
    live_new = new[:nlive]
    if not np.all(np.isfinite(live_new)):
        return f"{label}: non-finite output"
    if check_bf16_round:
        low16 = live_new.view("<u4") & np.uint32(0xFFFF)
        if not np.all(low16 == 0):
            return f"{label}: output is not bf16-rounded!"
    diff = np.abs(live_new - live_ref)
    mabs = float(np.max(diff))
    mag = max(float(np.max(np.abs(live_ref))), 1.0)
    mrel = mabs / mag
    ok = np.allclose(live_new, live_ref, rtol=rtol, atol=atol)
    status = "PASS" if ok else "FAIL"
    print(f"{status} {label:32s}: nlive={nlive:2d} | max_abs={mabs:.3e} max_rel={mrel:.2e} (mag={mag:.4g})", flush=True)
    if not ok:
        idx = np.unravel_index(int(np.argmax(diff)), diff.shape)
        return f"{label}: mismatch at {idx} ref={live_ref[idx]:.6g} new={live_new[idx]:.6g} abs={mabs:.4g}"
    return None


def verify_pre_case(nl: int, tmp: Path) -> list[str]:
    cname = f"pre_nlive_{nl}"
    errs: list[str] = []
    rt_ref = np.load(tmp / f"{cname}_rt_ref.npy").view("<f4").reshape(16, 512)
    rt_new = np.load(tmp / f"{cname}_rt_new.npy").view("<f4").reshape(16, 512)
    dn_ref = np.load(tmp / f"{cname}_dn_ref.npy").view("<f4").reshape(16, 768)
    dn_new = np.load(tmp / f"{cname}_dn_new.npy").view("<f4").reshape(16, 768)
    e1 = _check_tensor_pair(f"{cname}:rt(512)", rt_ref, rt_new, nl, rtol=3e-3, atol=3e-3)
    e2 = _check_tensor_pair(f"{cname}:dn(768,bf16)", dn_ref, dn_new, nl, rtol=1e-2, atol=1e-2, check_bf16_round=True)
    if nl == 0 and e1 is None and e2 is None:
        print(f"PASS {cname:32s}: 0-token guard OK (rt & dn sentinels untouched)", flush=True)
    for e in (e1, e2):
        if e:
            errs.append(e)
    return errs


def verify_dsa_case(nl: int, tmp: Path) -> list[str]:
    cname = f"dsa_nlive_{nl}"
    errs: list[str] = []
    specs = (
        ("p0", 4096, 3e-3, 3e-3),
        ("p1", 256, 3e-3, 3e-3),
        ("p2", 256, 3e-3, 3e-3),
        ("ix0", 512, 1.5e-2, 4e-2),
        ("ix1", 128, 3e-3, 3e-3),
        ("ix2", 4, 3e-3, 3e-3),
    )
    for tag, cols, rtol, atol in specs:
        ref = np.load(tmp / f"{cname}_{tag}_ref.npy").view("<f4").reshape(16, cols)
        new = np.load(tmp / f"{cname}_{tag}_new.npy").view("<f4").reshape(16, cols)
        e = _check_tensor_pair(f"{cname}:{tag}({cols})", ref, new, nl, rtol=rtol, atol=atol)
        if e:
            errs.append(e)
    if nl == 0 and not errs:
        print(f"PASS {cname:32s}: 0-token guard OK (all 6 sentinels untouched)", flush=True)
    return errs


def verify_warm_case(nl: int, tmp: Path) -> str | None:
    cname = f"warm_nlive_{nl}"
    y_ref = np.load(tmp / f"{cname}_y_ref.npy").view("<f4").reshape(32, 3072)
    y_new = np.load(tmp / f"{cname}_y_new.npy").view("<f4").reshape(32, 3072)
    err = _check_tensor_pair(cname, y_ref, y_new, nl, rtol=3e-3, atol=1.5e-2)
    if nl == 0 and err is None:
        print(f"PASS {cname:32s}: 0-token guard OK (sentinel untouched)", flush=True)
    return err


def verify_v8_case(tmp: Path) -> str | None:
    y_ref = np.load(tmp / "v8_y_ref.npy").view("<f4").reshape(8, 3072)
    y_new = np.load(tmp / "v8_y_new.npy").view("<f4").reshape(8, 3072)
    return _check_tensor_pair("v8_q4_linear_3072x6144", y_ref, y_new, 8, rtol=3e-3, atol=1.5e-2)


def find_loom_test() -> str | None:
    if "LOOM_BIN" in os.environ:
        return str(Path(os.environ["LOOM_BIN"]) / "loom-test")
    return shutil.which("loom-test")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=LLM_PATH)
    parser.add_argument("--device", default="amdgpu", help="loom-test --device value (default: amdgpu)")
    parser.add_argument("--target", default="amdgpu:gfx1151", help="loom-test --target value (default: amdgpu:gfx1151)")
    parser.add_argument("--static-only", action="store_true", help="Only run static IR/graph checks")
    args = parser.parse_args()

    src = args.source.read_text()
    check_graph(src)
    if args.static_only:
        return

    exe = find_loom_test()
    if not exe:
        print("SKIP GPU parity: loom-test not found in PATH or LOOM_BIN (static checks passed)")
        return

    rng = np.random.default_rng(2026122616)
    v16_nlives = [0, 1, 8, 13, 16]
    warm_nlives = [0, 1, 14, 16, 32]
    with tempfile.TemporaryDirectory(prefix="wave15e_wmma_") as root:
        tmp = Path(root)
        ir = build_loom_test_ir(src, v16_nlives, warm_nlives, tmp, rng)
        cmd = [
            exe,
            "-",
            f"--device={args.device}",
            f"--target={args.target}",
            f"--file-output-root={tmp}",
        ]
        res = subprocess.run(cmd, input=ir, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode != 0:
            raise RuntimeError(
                f"loom-test failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout[-3000:]}\nSTDERR:\n{res.stderr[-3000:]}"
            )
        summary = json.loads(res.stdout)
        assert summary.get("failed_sample_count", 0) == 0, f"loom-test reported failures: {summary}"

        errors: list[str] = []
        for nl in v16_nlives:
            errors.extend(verify_pre_case(nl, tmp))
        for nl in v16_nlives:
            errors.extend(verify_dsa_case(nl, tmp))
        for nl in warm_nlives:
            err = verify_warm_case(nl, tmp)
            if err:
                errors.append(err)
        err = verify_v8_case(tmp)
        if err:
            errors.append(err)
        if errors:
            raise AssertionError("Wave 15E parity failures:\n" + "\n".join(errors))

    total = 2 * len(v16_nlives) + len(warm_nlives) + 1
    print(f"ALL {total} WAVE 15E GPU PARITY CASES PASSED!", flush=True)


if __name__ == "__main__":
    main()
