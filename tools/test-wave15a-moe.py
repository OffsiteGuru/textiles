#!/usr/bin/env python3
"""Standalone verification & GPU parity test for Wave 15A v16c MoE optimizations.

Checks:
  1. Static graph & IR checks on programs/Quat3rnion/nemochonk/program/llm.loom
     (always run; no GPU required).
  2. GPU parity via `loom-test --device=amdgpu --target=amdgpu:gfx1151`
     (respects `LOOM_BIN`) comparing:
       - Candidate: @v16_moe_route_dedup + @v16_moe_w2_cold + @v16_moe_w2_hot_wmma
       - Baseline:  @v16_moe_route + @v16_moe_dedup + @v16_moe_w2
     across:
       - exact cnt = 1, 2, 3 (n_hot = 0)
       - exact cnt = 4, 5, 8, 12, 16 (n_cold = 0)
       - mixed cold + hot batches (realistic sparse activations + zero k_blks)
       - partial live batches (dead tokens with row_of_tok < 0)
       - all-zero activations & split-K half-zero activations (sentinel overwrite check)
       - all-dead batch (n_uniq = n_cold = n_hot = 0)
       - random logits + ties (exact routing & coefficient parity)

Usage:
  python3 tools/test-wave15a-moe.py
  python3 tools/test-wave15a-moe.py --device amdgpu
  LOOM_BIN=/path/to/loom/bin python3 tools/test-wave15a-moe.py --device amdgpu [--parameter /path/to/weights]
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
N_LOGITS = 16 * 512           # 32,768 B
N_BIASES = 512                # 2,048 B
N_ROW = 16                    # 64 B
N_IDS = 16 * 10               # 640 B
N_COEFF = 16 * 10             # 640 B
N_PLAN_ALL = 160 * 18         # 11,520 B
N_PLAN_COLD = 160 * 8         # 5,120 B
N_PLAN_HOT = 40 * 18          # 2,880 B
N_PLAN_CNT = 4                # 16 B
N_X = 16 * 10 * 4096 // 2     # 1,310,720 B (bf16 packed as i32)
N_W2 = 805306368 // 4         # 805,306,368 B (512 x 128 x 32 x 24 x 4 i32)
N_S2 = 50331648 // 4          # 50,331,648 B (512 x 128 x 768 u8)
N_Y = 16 * 2 * 10 * 768       # 983,040 B (f32)


def _extract_func(src: str, symbol: str) -> str:
    m = re.search(rf"^(?:low\.)?func\.def\b[^\n]*@{re.escape(symbol)}\(", src, re.M)
    if not m:
        raise ValueError(f"Missing func @{symbol}")
    start = m.start()
    end = src.index("\n}", start) + 2
    return src[start:end]


def _extract_kernel(src: str, symbol: str) -> str:
    m = re.search(rf'^kernel\.def\b[^\n]*export\("{re.escape(symbol)}"\)', src, re.M)
    if not m:
        raise ValueError(f"Missing kernel @{symbol}")
    start = m.start()
    launch_pos = src.index("} launch(", start)
    end = src.index("\n}", launch_pos) + 2
    return src[start:end]


def check_graph(src: str) -> None:
    """Verify static wiring of all 28 v16c MoE layers and clean-room invariants."""
    for sym in (
        "v16_moe_route_dedup",
        "v16_moe_w1",
        "v16_moe_w2_cold",
        "v16_moe_w2_hot_wmma",
        "v16_moe_route",
        "v16_moe_dedup",
        "v16_moe_w2",
    ):
        k = _extract_kernel(src, sym)
        assert "kernel.assert" not in k, f"{sym} contains forbidden kernel.assert"
        assert "hs_" not in k and "nullsprung" not in k.lower(), f"{sym} contains forbidden symbol"

    for c in (1, 2, 3):
        fn = _extract_func(src, f"qt_km_dec_blk_cons4_c{c}_nx3")
        assert "kernel.assert" not in fn

    # Verify indirect launch config on v16_moe_w1, v16_moe_w2_cold, v16_moe_w2_hot_wmma
    assert re.search(r'export\("v16_moe_w1"\) @v16_moe_w1\(%lc_cnt: buffer\)', src)
    assert re.search(r'export\("v16_moe_w2_cold"\) @v16_moe_w2_cold\(%lc_cnt: buffer\)', src)
    assert re.search(r'export\("v16_moe_w2_hot_wmma"\) @v16_moe_w2_hot_wmma\(%lc_cnt: buffer\)', src)

    # Verify all 28 v16c MoE layers use the fused Wave 15A pipeline
    pat = re.compile(
        r"  kernel\.launch @v16_moe_route_dedup\((%v16_t\d+), (%w\d+), %v16_row, (%v16_t\d+), %v16_plan, %v16_plan_cold, %v16_plan_hot, %v16_plan_cnt\) : \(buffer, view<2048xi8>, buffer, buffer, buffer, buffer, buffer, buffer\)\n"
        r"  kernel\.launch @v16_moe_w1\[%v16_plan_cnt\]\((%v16_t\d+), (%w\d+), (%w\d+), %v16_plan, (%v16_t\d+)\) : \[buffer\]\(buffer, view<805306368xi8>, view<50333696xi8>, buffer, buffer\)\n"
        r"  command\.concurrent \{\n"
        r"  kernel\.launch @v16_moe_w2_cold\[%v16_plan_cnt\]\(\7, (%w\d+), (%w\d+), %v16_plan_cold, (%v16_t\d+)\) : \[buffer\]\(buffer, view<805306368xi8>, view<50331648xi8>, buffer, buffer\)\n"
        r"  kernel\.launch @v16_moe_w2_hot_wmma\[%v16_plan_cnt\]\(\7, \8, \9, %v16_plan_hot, \10\) : \[buffer\]\(buffer, view<805306368xi8>, view<50331648xi8>, buffer, buffer\)\n"
        r"  \}\n"
        r"  kernel\.launch @v16c_moe_mix_norm_round\(\10, \3, (%w\d+), (%v16_t\d+), %v16_pm\)"
    )
    matches = list(pat.finditer(src))
    assert len(matches) == 28, f"Expected 28 Wave 15A v16c MoE layers, found {len(matches)}"
    assert len(re.findall(r"kernel\.launch @v16_moe_route\(", src)) == 0
    assert len(re.findall(r"kernel\.launch @v16_moe_dedup\(", src)) == 0
    assert len(re.findall(r"kernel\.launch @v16_moe_w2\(", src)) == 0
    print("STATIC CHECK PASS: 28 v16c MoE layers wired cleanly with Wave 15A kernels")


def _load_or_synth_weights(param_dir: Path | None, tmp: Path, rng: np.random.Generator) -> None:
    """Prepare w2.npy (768 MiB) and s2.npy (48 MiB) from checkpoint or synthetic data."""
    if param_dir is not None:
        for path in sorted(param_dir.glob("layers_*.safetensors")):
            with path.open("rb") as f:
                length = int.from_bytes(f.read(8), "little")
                header = json.loads(f.read(length))
            prefix = "layers.5.experts.ALL.w2.weight"
            if prefix not in header:
                continue
            for name, key in (("w2", prefix), ("s2", prefix + "_scale")):
                lo, hi = header[key]["data_offsets"]
                data = np.memmap(path, mode="r", dtype="<i4", offset=8 + length + lo, shape=((hi - lo) // 4,))
                np.save(tmp / f"{name}.npy", data)
            print(f"Loaded real layer-5 W2 weights from {path.name}", flush=True)
            return
        raise ValueError(f"Missing layers.5.experts.ALL.w2.weight in {param_dir}")

    # Fast deterministic synthetic weights: tile 8 random experts across 512 so generation takes <0.3s
    # while still exercising varied expert indices, nibbles, signs, and E8M0 exponents.
    w2_unit = rng.integers(0, 2**32, size=(8, 128 * 32 * 24 * 4), dtype=np.uint32).view("<i4")
    w2 = np.tile(w2_unit, (64, 1)).ravel()
    assert w2.size == N_W2
    np.save(tmp / "w2.npy", w2)

    s2_u8_unit = rng.integers(118, 134, size=(8, 128 * 768), dtype=np.uint8)
    s2 = np.tile(s2_u8_unit, (64, 1)).ravel().view("<i4")
    assert s2.size == N_S2
    np.save(tmp / "s2.npy", s2)


def _make_logits_for_targets(targets: list[list[int] | None], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct (logits, biases, row_of_tok) that deterministically route each live token to targets[t]."""
    assert len(targets) == 16
    biases = rng.uniform(-0.02, 0.02, size=512).astype("<f4")
    logits = np.full((16, 512), -8.0, dtype="<f4")
    rows = np.full(16, -1, dtype="<i4")
    for t, exps in enumerate(targets):
        if exps is None:
            continue
        assert len(exps) == 10 and len(set(exps)) == 10
        rows[t] = t
        for slot, e in enumerate(exps):
            logits[t, e] = np.float32(3.0 + 0.4 * (9 - slot))
    return logits, biases, rows


def _make_sparse_bf16_x(rng: np.random.Generator, sparsity: float = 0.78, zero_kblks: list[int] | None = None) -> np.ndarray:
    """Create (16, 10, 128, 32) bf16 activation tensor packed as i32."""
    vals = rng.normal(0.0, 0.5, size=(16, 10, 128, 32)).astype("<f4")
    mask = rng.random(size=vals.shape) < sparsity
    vals[mask] = 0.0
    if zero_kblks:
        vals[:, :, zero_kblks, :] = 0.0
    bf16_u16 = (vals.view("<u4") >> 16).astype("<u2")
    return bf16_u16.view("<i4").ravel()


def _assign_exact_multiplicities(mults: list[tuple[int, int]]) -> list[list[int]]:
    """Assign 16 tokens x 10 slots so expert e gets exact multiplicity c (sum(c) == 160)."""
    assert sum(c for _, c in mults) == 160
    tok_lists: list[list[int]] = [[] for _ in range(16)]
    cursor = 0
    for exp_id, cnt in sorted(mults, key=lambda x: -x[1]):
        assert 1 <= cnt <= 16
        # Pick the `cnt` tokens with fewest assigned experts so far (guarantees distinct experts per token)
        order = sorted(range(16), key=lambda t: (len(tok_lists[t]), (t + cursor) % 16))
        for t in order[:cnt]:
            tok_lists[t].append(exp_id)
        cursor += 1
    assert all(len(lst) == 10 and len(set(lst)) == 10 for lst in tok_lists)
    return tok_lists


def build_test_cases(rng: np.random.Generator) -> list[dict]:
    cases = []

    # 1. Cold only: exact cnt = 1, 2, 3 (n_hot == 0)
    # 20*3 + 30*2 + 40*1 = 60 + 60 + 40 = 160
    cold_mults = (
        [(10 + i, 3) for i in range(20)]
        + [(100 + i, 2) for i in range(30)]
        + [(250 + i, 1) for i in range(40)]
    )
    l1, b1, r1 = _make_logits_for_targets(_assign_exact_multiplicities(cold_mults), rng)
    x1 = _make_sparse_bf16_x(rng, sparsity=0.80, zero_kblks=[0, 17, 63, 64, 99, 127])
    cases.append(dict(name="cold_only_1_2_3", logits=l1, biases=b1, rows=r1, x=x1, expect_cold_only=True))

    # 2. Hot only: exact cnt = 4, 5, 8, 12, 16 (n_cold == 0)
    # 2*16 + 2*12 + 4*8 + 4*5 + 13*4 = 32 + 24 + 32 + 20 + 52 = 160
    hot_mults = (
        [(5, 16), (500, 16)]
        + [(12, 12), (412, 12)]
        + [(20 + i, 8) for i in range(4)]
        + [(80 + i, 5) for i in range(4)]
        + [(150 + i, 4) for i in range(13)]
    )
    l2, b2, r2 = _make_logits_for_targets(_assign_exact_multiplicities(hot_mults), rng)
    x2 = _make_sparse_bf16_x(rng, sparsity=0.75, zero_kblks=[1, 2, 3, 62, 63, 64, 65, 126])
    cases.append(dict(name="hot_only_4_5_8_12_16", logits=l2, biases=b2, rows=r2, x=x2, expect_hot_only=True))

    # 3. Mixed cold + hot covering ALL cnt in {1, 2, 3, 4, 5, 8, 12, 16}
    # 1*16 + 1*12 + 2*8 + 2*5 + 5*4 (=74 hot) + 12*3 + 15*2 + 20*1 (=86 cold) -> 160
    mixed_mults = (
        [(3, 16), (7, 12), (19, 8), (23, 8), (31, 5), (37, 5)]
        + [(50 + i, 4) for i in range(5)]
        + [(120 + i, 3) for i in range(12)]
        + [(200 + i, 2) for i in range(15)]
        + [(350 + i, 1) for i in range(20)]
    )
    l3, b3, r3 = _make_logits_for_targets(_assign_exact_multiplicities(mixed_mults), rng)
    x3 = _make_sparse_bf16_x(rng, sparsity=0.78, zero_kblks=[0, 5, 31, 64, 67, 127])
    cases.append(dict(name="mixed_cold_hot_all_cnts", logits=l3, biases=b3, rows=r3, x=x3))

    # 4. Partial batch with dead tokens (11 live tokens, 5 dead tokens including non-trailing)
    live_indices = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 14]
    targets4: list[list[int] | None] = [None] * 16
    for idx, t in enumerate(live_indices):
        # First 4 experts shared by many live tokens (hot), rest cold
        targets4[t] = [11, 22, 33, 44, 100 + (idx % 4), 200 + (idx // 2), 300 + idx, 320 + idx, 340 + idx, 360 + idx]
    l4, b4, r4 = _make_logits_for_targets(targets4, rng)
    x4 = _make_sparse_bf16_x(rng, sparsity=0.80)
    cases.append(dict(name="partial_batch_dead_tokens", logits=l4, biases=b4, rows=r4, x=x4))

    # 5. All-zero activations (both cold & hot experts must overwrite sentinel with exact 0.0)
    x5 = np.zeros(N_X, dtype="<i4")
    cases.append(dict(name="all_zero_activations", logits=l3, biases=b3, rows=r3, x=x5, expect_all_zero=True))

    # 6. Split-K half-zero activations (k_blk 0..63 all zero, k_blk 64..127 non-zero)
    x6 = _make_sparse_bf16_x(rng, sparsity=0.75, zero_kblks=list(range(0, 64)))
    cases.append(dict(name="half_zero_splitk", logits=l3, biases=b3, rows=r3, x=x6, expect_lo_half_zero=True))

    # 7. All-dead tokens (n_uniq = n_cold = n_hot = 0)
    l7 = rng.normal(size=(16, 512)).astype("<f4")
    b7 = rng.normal(size=512).astype("<f4")
    r7 = np.full(16, -1, dtype="<i4")
    x7 = np.zeros(N_X, dtype="<i4")
    cases.append(dict(name="all_dead_zero_grid", logits=l7, biases=b7, rows=r7, x=x7, expect_all_dead=True))

    # 8. Random logits + deliberate ties for routing & tie-break parity
    l8 = rng.normal(0.0, 1.5, size=(16, 512)).astype("<f4")
    b8 = rng.normal(0.0, 0.2, size=512).astype("<f4")
    # Inject exact ties on token 0
    l8[0, 10:20] = 2.0
    b8[10:20] = 0.0
    r8 = np.arange(16, dtype="<i4")
    x8 = _make_sparse_bf16_x(rng, sparsity=0.82)
    cases.append(dict(name="random_logits_with_ties", logits=l8, biases=b8, rows=r8, x=x8))

    return cases


def _specialize_for_loom_test(body: str, nx: int, ny: int, nt: int) -> str:
    """Strip (%lc_cnt: buffer) launch-config arg for loom-test check.case.

    loom-test cannot bind a buffer launch-geometry argument; llm.loom retains
    the real AQL indirect (%lc_cnt: buffer) config for runtime execution. Both
    v16_moe_w2_cold (e32 >= 0) and v16_moe_w2_hot_wmma (e32 >= 0 && cnt32 > 0)
    guard inactive workgroups in their kernel bodies via the -1/0 sentinels
    written by @v16_moe_route_dedup.
    """
    assert "(%lc_cnt: buffer) {" in body, "Expected indirect (%lc_cnt: buffer) header"
    sig, rest = body.split("(%lc_cnt: buffer) {", 1)
    _, launch_body = rest.split("} launch(", 1)
    header = (
        f"{sig}() {{\n"
        f"  %nx = index.constant {nx} : index\n"
        f"  %ny = index.constant {ny} : index\n"
        f"  %nt = index.constant {nt} : index\n"
        f"  %c1_cfg = index.constant 1 : index\n"
        f"  kernel.launch.config workgroups(%nx, %ny, %c1_cfg) workgroup_size(%nt, %c1_cfg, %c1_cfg) : index\n"
        f"}} launch("
    )
    return header + launch_body


def build_loom_test_ir(src: str, cases: list[dict], tmp: Path) -> str:
    """Assemble standalone MLIR module with baseline + Wave 15A kernels and all check.cases."""
    parts = []
    # Targets
    for tgt in ("qt_km_pf_w32", "qt_km_dec_w32"):
        m = re.search(rf"^amdgpu\.target<[^>]+> @{tgt} \{{[^\n]*\}}", src, re.M)
        if not m:
            raise ValueError(f"Missing target @{tgt}")
        parts.append(m.group(0))

    # Helper functions
    for fn in (
        "qt_pf_bf16_lut_low",
        "qt_pf_deq8_bf16_low",
        "qt_pf_nib_merge_low",
        "qt_pf_perm_lo2_hi2_low",
        "qt_pf_perm_eo_low",
        "qt_pf_perm_ilv_low",
        "qt_pf_km_transpose_and_decode_w32",
        "qt_km_deq4_vperm",
        "qt_km_dec_ctz32",
        "qt_km_dec_deq4_f32",
        "qt_km_dec_e8m0_i32",
        "qt_km_dec_ld_q_nx3",
        "qt_km_dec_blk_cons_c1_nx3",
        "qt_km_dec_blk_cons_c2_nx3",
        "qt_km_dec_blk_cons_c3_nx3",
        "qt_km_dec_blk_cons_c4_nx3",
        "qt_km_dec_blk_cons4_c1_nx3",
        "qt_km_dec_blk_cons4_c2_nx3",
        "qt_km_dec_blk_cons4_c3_nx3",
    ):
        parts.append(_extract_func(src, fn))

    # Baseline + Candidate kernels (specialize indirect launch configs for loom-test)
    for k in (
        "v16_moe_route",
        "v16_moe_dedup",
        "v16_moe_w2",
        "v16_moe_route_dedup",
    ):
        parts.append(_extract_kernel(src, k))
    parts.append(_specialize_for_loom_test(_extract_kernel(src, "v16_moe_w2_cold"), nx=6, ny=160, nt=128))
    parts.append(_specialize_for_loom_test(_extract_kernel(src, "v16_moe_w2_hot_wmma"), nx=12, ny=40, nt=128))

    sentinel_i32 = int(np.float32(-999.0).view("<i4"))

    for c in cases:
        cname = c["name"]
        np.save(tmp / f"{cname}_logits.npy", c["logits"].ravel().view("<i4"))
        np.save(tmp / f"{cname}_biases.npy", c["biases"].ravel().view("<i4"))
        np.save(tmp / f"{cname}_rows.npy", c["rows"].ravel().astype("<i4"))
        np.save(tmp / f"{cname}_x.npy", c["x"].ravel().astype("<i4"))

        parts.append(f"check.case public @case_{cname} {{")
        parts.append(f'  %logits = check.file.read.npy path("{tmp / (cname + "_logits.npy")}") : tensor<{N_LOGITS}xi32>')
        parts.append(f'  %biases = check.file.read.npy path("{tmp / (cname + "_biases.npy")}") : tensor<{N_BIASES}xi32>')
        parts.append(f'  %rows = check.file.read.npy path("{tmp / (cname + "_rows.npy")}") : tensor<{N_ROW}xi32>')
        parts.append(f'  %x = check.file.read.npy path("{tmp / (cname + "_x.npy")}") : tensor<{N_X}xi32>')
        parts.append(f'  %w2 = check.file.read.npy path("{tmp / "w2.npy"}") : tensor<{N_W2}xi32>')
        parts.append(f'  %s2 = check.file.read.npy path("{tmp / "s2.npy"}") : tensor<{N_S2}xi32>')
        # Baseline buffers
        parts.append(f"  %ids_ref = check.generate.fill value(-1) : tensor<{N_IDS}xi32>")
        parts.append(f"  %coeff_ref = check.generate.fill value({sentinel_i32}) : tensor<{N_COEFF}xi32>")
        parts.append(f"  %plan_ref = check.generate.fill value(-1) : tensor<{N_PLAN_ALL}xi32>")
        parts.append(f"  %y_ref = check.generate.fill value({sentinel_i32}) : tensor<{N_Y}xi32>")
        # Candidate buffers
        parts.append(f"  %coeff_new = check.generate.fill value({sentinel_i32}) : tensor<{N_COEFF}xi32>")
        parts.append(f"  %plan_all = check.generate.fill value(-1) : tensor<{N_PLAN_ALL}xi32>")
        parts.append(f"  %plan_cold = check.generate.fill value(-1) : tensor<{N_PLAN_COLD}xi32>")
        parts.append(f"  %plan_hot = check.generate.fill value(-1) : tensor<{N_PLAN_HOT}xi32>")
        parts.append(f"  %plan_cnt = check.generate.fill value(-1) : tensor<{N_PLAN_CNT}xi32>")
        parts.append(f"  %y_new = check.generate.fill value({sentinel_i32}) : tensor<{N_Y}xi32>")

        # Run baseline
        parts.append(
            f"  kernel.launch @v16_moe_route(%logits, %biases, %rows, %ids_ref, %coeff_ref) : "
            f"(tensor<{N_LOGITS}xi32>, tensor<{N_BIASES}xi32>, tensor<{N_ROW}xi32>, tensor<{N_IDS}xi32>, tensor<{N_COEFF}xi32>)"
        )
        parts.append(
            f"  kernel.launch @v16_moe_dedup(%ids_ref, %plan_ref) : "
            f"(tensor<{N_IDS}xi32>, tensor<{N_PLAN_ALL}xi32>)"
        )
        parts.append(
            f"  kernel.launch @v16_moe_w2(%x, %w2, %s2, %plan_ref, %y_ref) : "
            f"(tensor<{N_X}xi32>, tensor<{N_W2}xi32>, tensor<{N_S2}xi32>, tensor<{N_PLAN_ALL}xi32>, tensor<{N_Y}xi32>)"
        )

        # Run candidate
        parts.append(
            f"  kernel.launch @v16_moe_route_dedup(%logits, %biases, %rows, %coeff_new, %plan_all, %plan_cold, %plan_hot, %plan_cnt) : "
            f"(tensor<{N_LOGITS}xi32>, tensor<{N_BIASES}xi32>, tensor<{N_ROW}xi32>, tensor<{N_COEFF}xi32>, "
            f"tensor<{N_PLAN_ALL}xi32>, tensor<{N_PLAN_COLD}xi32>, tensor<{N_PLAN_HOT}xi32>, tensor<{N_PLAN_CNT}xi32>)"
        )
        parts.append(
            f"  kernel.launch @v16_moe_w2_cold(%x, %w2, %s2, %plan_cold, %y_new) : "
            f"(tensor<{N_X}xi32>, tensor<{N_W2}xi32>, tensor<{N_S2}xi32>, tensor<{N_PLAN_COLD}xi32>, tensor<{N_Y}xi32>)"
        )
        parts.append(
            f"  kernel.launch @v16_moe_w2_hot_wmma(%x, %w2, %s2, %plan_hot, %y_new) : "
            f"(tensor<{N_X}xi32>, tensor<{N_W2}xi32>, tensor<{N_S2}xi32>, tensor<{N_PLAN_HOT}xi32>, tensor<{N_Y}xi32>)"
        )

        # Write outputs for Python verification
        for name, n in (
            ("coeff_ref", N_COEFF),
            ("coeff_new", N_COEFF),
            ("plan_ref", N_PLAN_ALL),
            ("plan_all", N_PLAN_ALL),
            ("plan_cold", N_PLAN_COLD),
            ("plan_hot", N_PLAN_HOT),
            ("plan_cnt", N_PLAN_CNT),
            ("y_ref", N_Y),
            ("y_new", N_Y),
        ):
            parts.append(f'  check.file.write.npy value(%{name}) path("{cname}_{name}.npy") mode(always) : tensor<{n}xi32>')
        parts.append("  check.return")
        parts.append("}")

    return "\n\n".join(parts) + "\n"


def _parse_plan(plan: np.ndarray, cols: int) -> dict[int, list[tuple[int, int]]]:
    mat = plan.reshape(-1, cols)
    out: dict[int, list[tuple[int, int]]] = {}
    for row in mat:
        e, cnt = int(row[0]), int(row[1])
        if e < 0:
            assert cnt == 0, f"Invalid sentinel row: e={e}, cnt={cnt}"
            continue
        assert 0 <= e < 512 and 1 <= cnt <= 16, f"Out-of-range plan entry: e={e}, cnt={cnt}"
        assert e not in out, f"Duplicate expert {e} in plan"
        pairs = [(int(pk) >> 4, int(pk) & 15) for pk in row[2 : 2 + cnt]]
        out[e] = pairs
    return out


def verify_case_outputs(c: dict, tmp: Path) -> str | None:
    cname = c["name"]
    coeff_ref = np.load(tmp / f"{cname}_coeff_ref.npy")
    coeff_new = np.load(tmp / f"{cname}_coeff_new.npy")
    plan_ref = np.load(tmp / f"{cname}_plan_ref.npy")
    plan_all = np.load(tmp / f"{cname}_plan_all.npy")
    plan_cold = np.load(tmp / f"{cname}_plan_cold.npy")
    plan_hot = np.load(tmp / f"{cname}_plan_hot.npy")
    plan_cnt = np.load(tmp / f"{cname}_plan_cnt.npy")
    y_ref = np.load(tmp / f"{cname}_y_ref.npy").view("<f4").reshape(16, 2, 10, 768)
    y_new = np.load(tmp / f"{cname}_y_new.npy").view("<f4").reshape(16, 2, 10, 768)

    # 1. Bit-exact coefficient parity
    np.testing.assert_array_equal(coeff_ref, coeff_new, err_msg=f"{cname}: coeff mismatch")

    # 2. Plan & count parity
    ref_map = _parse_plan(plan_ref, 18)
    all_map = _parse_plan(plan_all, 18)
    cold_map = _parse_plan(plan_cold, 8)
    hot_map = _parse_plan(plan_hot, 18)

    n_uniq, n_cold, n_hot, pad = [int(v) for v in plan_cnt]
    assert pad == 0, f"{cname}: plan_cnt[3]={pad}"
    assert n_uniq == len(ref_map) == len(all_map), f"{cname}: n_uniq mismatch ({n_uniq} vs {len(ref_map)})"
    assert n_cold == len(cold_map) and n_hot == len(hot_map), f"{cname}: cold/hot count mismatch"
    assert n_cold + n_hot == n_uniq, f"{cname}: n_cold + n_hot != n_uniq"
    assert all_map == ref_map, f"{cname}: plan_all != plan_ref"
    assert set(cold_map).isdisjoint(set(hot_map)), f"{cname}: overlapping cold/hot experts"
    assert {**cold_map, **hot_map} == ref_map, f"{cname}: cold U hot != ref"
    assert all(1 <= len(v) <= 3 for v in cold_map.values()), f"{cname}: non-cold expert in plan_cold"
    assert all(4 <= len(v) <= 16 for v in hot_map.values()), f"{cname}: non-hot expert in plan_hot"

    if c.get("expect_cold_only"):
        assert n_hot == 0 and n_cold > 0, f"{cname}: expected n_hot=0, got cold={n_cold}, hot={n_hot}"
    if c.get("expect_hot_only"):
        assert n_cold == 0 and n_hot > 0, f"{cname}: expected n_cold=0, got cold={n_cold}, hot={n_hot}"
    if c.get("expect_all_dead"):
        assert (n_uniq, n_cold, n_hot) == (0, 0, 0), f"{cname}: expected all zeros, got {plan_cnt}"
        # Sentinel must remain untouched when 0 active experts
        assert np.all(y_new == -999.0), f"{cname}: all-dead modified y_new"
        print(f"PASS {cname:28s}: n_uniq=0 n_cold=0 n_hot=0 (0-WG guard OK)", flush=True)
        return None

    # 3. Measure W2 split-K sums across cold and hot experts separately, then assert
    cold_stats = dict(max_abs=0.0, max_rel=0.0, ref=0.0, new=0.0, e=-1, cnt=0, t=-1, s=-1, max_mag=0.0)
    hot_stats = dict(max_abs=0.0, max_rel=0.0, ref=0.0, new=0.0, e=-1, cnt=0, t=-1, s=-1, max_mag=0.0)
    err = None

    for is_hot, emap, st in ((False, cold_map, cold_stats), (True, hot_map, hot_stats)):
        for e, pairs in emap.items():
            for t, s in pairs:
                ref_sum = y_ref[t, 0, s] + y_ref[t, 1, s]
                new_sum = y_new[t, 0, s] + y_new[t, 1, s]
                assert np.all(np.isfinite(new_sum)), f"{cname}: non-finite output on e={e} (t={t}, s={s})"
                assert not np.any(y_new[t, :, s] == -999.0), f"{cname}: untouched sentinel on e={e} (t={t}, s={s})"
                if c.get("expect_all_zero"):
                    np.testing.assert_array_equal(y_new[t, :, s], 0.0, err_msg=f"{cname}: expected exact 0.0 on e={e}")
                if c.get("expect_lo_half_zero"):
                    np.testing.assert_array_equal(y_new[t, 0, s], 0.0, err_msg=f"{cname}: expected exact 0.0 on lo half e={e}")
                diff = np.abs(new_sum - ref_sum)
                idx = int(np.argmax(diff))
                mabs = float(diff[idx])
                mag = float(np.max(np.abs(ref_sum)))
                if mag > st["max_mag"]:
                    st["max_mag"] = mag
                denom = max(mag, 1.0)
                mrel = mabs / denom
                if mabs > st["max_abs"]:
                    st.update(max_abs=mabs, max_rel=mrel, ref=float(ref_sum[idx]), new=float(new_sum[idx]),
                              e=e, cnt=len(pairs), t=t, s=s)
                # Cold path is FP32 FMA (differs only by 4-wave vs 16-wave reduction order: ~1-2 ULPs of row scale)
                # Hot path is BF16xBF16->F32 WMMA (exact MXFP4->BF16 decode, differs only by tree accumulation order)
                rtol, atol = (2e-3, 1e-3) if is_hot else (1e-4, 5e-4)
                if not np.allclose(new_sum, ref_sum, rtol=rtol, atol=atol) and err is None:
                    kind = "hot" if is_hot else "cold"
                    err = (
                        f"{cname}: {kind} mismatch e={e} cnt={len(pairs)} (t={t}, s={s}) "
                        f"max_abs={mabs:.6g} ref={float(ref_sum[idx]):.6g} new={float(new_sum[idx]):.6g} "
                        f"row_max_mag={mag:.6g}"
                    )

    status = "FAIL" if err else "PASS"
    print(
        f"{status} {cname:28s}: n_uniq={n_uniq:3d} (cold={n_cold:2d}, hot={n_hot:2d}) | "
        f"cold: max_abs={cold_stats['max_abs']:.3e} rel={cold_stats['max_rel']:.2e} "
        f"(ref={cold_stats['ref']:.4g}, new={cold_stats['new']:.4g}, mag={cold_stats['max_mag']:.4g}) | "
        f"hot: max_abs={hot_stats['max_abs']:.3e} rel={hot_stats['max_rel']:.2e} "
        f"(ref={hot_stats['ref']:.4g}, new={hot_stats['new']:.4g}, mag={hot_stats['max_mag']:.4g})",
        flush=True,
    )
    return err


def find_loom_test() -> str | None:
    if "LOOM_BIN" in os.environ:
        cand = Path(os.environ["LOOM_BIN"]) / "loom-test"
        return str(cand)
    return shutil.which("loom-test")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=LLM_PATH)
    parser.add_argument("--device", default="amdgpu", help="loom-test --device value (default: amdgpu)")
    parser.add_argument("--target", default="amdgpu:gfx1151", help="loom-test --target value (default: amdgpu:gfx1151)")
    parser.add_argument("--parameter", type=Path, default=None, help="Optional prepared weights dir for real layer-5 W2")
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

    rng = np.random.default_rng(20261226)
    cases = build_test_cases(rng)
    with tempfile.TemporaryDirectory(prefix="wave15a_moe_") as root:
        tmp = Path(root)
        _load_or_synth_weights(args.parameter, tmp, rng)
        ir = build_loom_test_ir(src, cases, tmp)
        cmd = [
            exe,
            "-",
            f"--device={args.device}",
            f"--target={args.target}",
            f"--file-output-root={tmp}",
        ]
        res = subprocess.run(cmd, input=ir, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode != 0:
            raise RuntimeError(f"loom-test failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout[-3000:]}\nSTDERR:\n{res.stderr[-3000:]}")
        summary = json.loads(res.stdout)
        assert summary.get("failed_sample_count", 0) == 0, f"loom-test reported failures: {summary}"
        errors = [err for c in cases if (err := verify_case_outputs(c, tmp)) is not None]
        if errors:
            raise AssertionError("Wave 15A parity failures:\n" + "\n".join(errors))
    print(f"ALL {len(cases)} WAVE 15A GPU PARITY CASES PASSED!", flush=True)


if __name__ == "__main__":
    main()
