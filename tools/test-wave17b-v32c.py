#!/usr/bin/env python3
"""Standalone verification & GPU parity test for Wave 17B (16-slot v32c + p16).

Checks:
  1. Static graph, wiring, LDS, SSA, and clean-room invariants on
     programs/Quat3rnion/nemochonk/program/{prepare,control,llm}.loom
     (always run; zero git / GPU dependency).
  2. GPU parity via `loom-test --device=amdgpu --target=amdgpu:gfx1151`
     (respects `LOOM_BIN`, zero git dependency) across nlive = 0, 1, 16, 17, 32:
       a) v32c core WMMA linears vs 2-pass v16c baselines:
          - @v32c_q4_linear_3072x1536_wmma
          - @v32c_q4_linear_3072x768_wmma
          - @v32c_pre_512_768_round_wmma
          - @v32c_fuse_dsa_index_wmma (all 6 outputs: Q, K, V, ix0, ix1, ix2)
          - @v32c_fuse_gdp_tiny_wmma (all 6 outputs: Q, K, V, gate, decay, beta)
       b) 2-M-tile LM head @v32_q4_linear_262144x3072 vs 2-pass @v16_q4_linear_262144x3072
       c) MoE pipeline (@v32_moe_route_dedup + @v32_moe_w1 + @v32_moe_w2_cold +
          @v32_moe_w2_hot_wmma) vs 2-pass v16_moe_* covering cold (cnt=1..3),
          1-M-tile hot (cnt=4..16), AND 2-M-tile hot (cnt=17..32)
       d) @v32c_gdp_fused (16 spans / physical rows 0..15) vs 2-pass @v16c_gdp_fused
       e) Full @dsa32c_* chain (proj_qnorm, proj_knorm, append, score, select_k,
          scores, softmax, value, merge; physical rows 0..15) vs 2-pass @dsa16c_*

Usage:
  python3 tools/test-wave17b-v32c.py --static-only
  python3 tools/test-wave17b-v32c.py --device amdgpu
  LOOM_BIN=/path/to/loom/bin python3 tools/test-wave17b-v32c.py --device amdgpu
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


PROG_DIR = Path(__file__).resolve().parents[1] / "programs/Quat3rnion/nemochonk/program"
LLM_PATH = PROG_DIR / "llm.loom"
PREPARE_PATH = PROG_DIR / "prepare.loom"
CONTROL_PATH = PROG_DIR / "control.loom"

NLIVES = (0, 1, 16, 17, 32)
SENTINEL_F32 = np.float32(-999.0)
SENTINEL_I32 = int(SENTINEL_F32.view("<i4"))

# Buffer sizes in i32 words (4 bytes each)
N_V32_PM = 64                   # 256 B
N_V16_PM = 32                   # 128 B
N_V32_IN_3072 = 32 * 3072       # 393,216 B
N_V16_IN_3072 = 16 * 3072       # 196,608 B
N_V32_IN_1536 = 32 * 1536
N_V16_IN_1536 = 16 * 1536
N_V32_IN_768 = 32 * 768
N_V16_IN_768 = 16 * 768

# AQ4 split-plane weights (bytes // 4)
N_W_3072x1536 = 2654208 // 4
N_W_3072x768 = 1327104 // 4
N_W_512x3072 = 884736 // 4
N_W_768x3072 = 1327104 // 4
N_W_4096x3072 = 7077888 // 4
N_W_256x3072 = 442368 // 4
N_W_3072x3072 = 5308416 // 4
N_W_9216x3072 = 15925248 // 4
N_W_4608x3072 = 7962624 // 4
N_W_1536x3072 = 2654208 // 4
N_W_T0_24x3072 = 41472 // 4     # 24 * 96 * 18 B (q4_0)
N_W_T1_72x3072 = 124416 // 4    # 72 * 96 * 18 B (q4_0)
N_W_IX0 = 3145728 // 4          # 512 x 3072 BF16
N_W_IX1 = 786432 // 4           # 128 x 3072 BF16
N_W_IX2 = 24576 // 4            # 4 x 3072 BF16
N_W_HEAD = 452984832 // 4       # 262144 x 3072 AQ4_0 (402653184 nibbles + 50331648 scales)

# MoE buffers (bytes // 4)
N_MOE_W1 = 805306368 // 4
N_MOE_S1 = 50333696 // 4
N_MOE_W2 = 805306368 // 4
N_MOE_S2 = 50331648 // 4
N_MOE_LOGITS_32 = 32 * 512
N_MOE_LOGITS_16 = 16 * 512
N_MOE_BIASES = 512
N_MOE_IN_32 = 32 * 768
N_MOE_IN_16 = 16 * 768
N_MOE_MID_32 = 32 * 10 * 4096 // 2
N_MOE_MID_16 = 16 * 10 * 4096 // 2
N_MOE_OUT_32 = 32 * 2 * 10 * 768
N_MOE_OUT_16 = 16 * 2 * 10 * 768
N_PLAN_ALL_32 = 320 * 34
N_PLAN_COLD_32 = 320 * 8
N_PLAN_HOT_32 = 80 * 34
N_PLAN_ALL_16 = 160 * 18
N_PLAN_COLD_16 = 160 * 8
N_PLAN_HOT_16 = 40 * 18
N_PLAN_CNT = 4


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


def _verify_kernel_ssa(name: str, text: str) -> None:
    """Verify SSA def-before-use and balanced scopes on a kernel."""
    launch_idx = text.index("} launch(")
    for section_name, section in (("config", text[: launch_idx + 1]), ("body", text[launch_idx + 2 :])):
        scopes: list[set[str]] = [set()]
        lines = section.splitlines()
        for lineno, raw in enumerate(lines, 1):
            line = raw.split("//", 1)[0].strip()
            if not line:
                continue
            if line.startswith(("kernel.def", "launch(")):
                for m in re.finditer(r"(%[A-Za-z0-9_]+)\s*:", line):
                    scopes[-1].add(m.group(1))
                continue
            if line == "} else {":
                scopes.pop()
                scopes.append(set())
                continue
            if re.match(r"^\}\s*do\s*\(", line):
                scopes.pop()
                m_d = re.match(r"^\}\s*do\s*\(([^)]*)\)\s*\{$", line)
                do_defs = set(re.findall(r"(%[A-Za-z0-9_]+)\s*:", m_d.group(1))) if m_d else set()
                scopes.append(do_defs)
                continue
            if line == "}":
                assert len(scopes) > 1 or lineno == len(lines), f"{name}:{section_name}:{lineno}: unexpected }}"
                scopes.pop()
                continue

            lhs_defs: list[str] = []
            rhs = line
            if line.startswith("%") and " = scf.while" in line:
                lhs, rhs = line.split(" = scf.while", 1)
                lhs_defs = re.findall(r"%[A-Za-z0-9_]+", lhs)
                rhs = "scf.while" + rhs
            elif line.startswith("%") and " = " in line:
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
            elif re.match(r"^scf\.while\s*\(", rhs):
                m_w = re.match(r"^scf\.while\s*\(([^)]*)\)", rhs)
                rhs_uses = []
                if m_w:
                    for part in m_w.group(1).split(","):
                        pm = re.match(r"\s*(%[A-Za-z0-9_]+)\s*=\s*(%[A-Za-z0-9_]+)\s*:", part)
                        if pm:
                            loop_defs.append(pm.group(1))
                            rhs_uses.append(pm.group(2))
            else:
                rhs_uses = re.findall(r"%[A-Za-z0-9_]+", rhs)

            visible = set().union(*scopes)
            for u in rhs_uses:
                assert u in visible, f"{name}:{section_name}:{lineno}: undefined SSA {u}"
            for d in lhs_defs:
                assert d not in scopes[-1], f"{name}:{section_name}:{lineno}: duplicate SSA {d}"
                scopes[-1].add(d)
            if line.endswith("{"):
                scopes.append(set(loop_defs))
        assert len(scopes) == 0, f"{name}:{section_name}: unclosed scopes ({len(scopes)})"


def check_static(llm_src: str, prep_src: str, ctrl_src: str) -> None:
    """Verify static 16-slot wiring, LDS bounds, SSA, and clean-room invariants."""
    # 1. prepare.loom
    assert "%max_rows = scalar.constant 16 : i64" in prep_src, "prepare.loom must allow 16 rows"
    assert "%v32_at = index.constant 1676 : offset" in prep_src, "prepare.loom must record v32c stage at 1676"
    assert "%c128_sh = scalar.constant 128 : i64" in prep_src, "prepare.loom missing 128-token shape check"

    # 2. control.loom
    assert "%v32_at_e = index.constant 1676 : offset" in ctrl_src, "control.loom missing v32c stage read"
    assert "%mx_c32 = scalar.constant 32 : i32" in ctrl_src, "control.loom missing mx_lim=32"
    assert "%gt8_sp_e = scalar.cmpi sgt, %span_count, %c8_sp_e : i32" in ctrl_src
    assert "%is_128_w = scalar.cmpi eq, %sk_w, %c3_sk_w : i32" in ctrl_src

    # 3. Clean-room invariants across entire llm.loom (symbols & code lines)
    assert "kernel.assert" not in llm_src, "llm.loom contains forbidden kernel.assert"
    assert not re.search(r"@[^\s(]*nullsprung", llm_src, re.I), "llm.loom contains forbidden nullsprung symbol"
    assert not re.search(r"\bhs_[a-zA-Z0-9_]+\b", llm_src), "llm.loom contains forbidden hs_* symbol"

    # 4. All new v32c & p16 kernels exist, pass SSA, and obey LDS <= 20,480 B / no vector.interleave
    v32c_wmma_kernels = (
        "v32c_fuse_gdp_tiny_wmma",
        "v32c_q4_linear_3072x1536_wmma",
        "v32c_q4_linear_12288x3072_act_wmma",
        "v32c_q4_linear_3072x12288_round_wmma",
        "v32c_q4_linear_3072x4096_wmma",
        "v32c_pre_sh_act_wmma",
        "v32c_q4_linear_3072x768_wmma",
        "v32c_pre_512_768_round_wmma",
        "v32c_fuse_dsa_index_wmma",
        "v32_q4_linear_262144x3072",
    )
    p16_wmma_kernels = (
        "v16c_q4_linear_3072x6144_wmma",
        "v16c_bf16_512x3072_wmma",
        "v16c_q4_linear_768x3072_round_wmma",
    )
    v32c_other_kernels = (
        "map_tokens_c32",
        "v32c_nemo_embed",
        "v32c_step_readnorm",
        "v32c_res_write",
        "v32c_res_write_round",
        "v32c_res_write_add",
        "v32c_res_dual_snap",
        "v32c_res_dual_add_snap",
        "v32c_spec_export",
        "v32c_moe_mix_norm_round",
        "v32c_gdp_fused",
        "spec_commit_replay_c32",
        "dsa32c_proj_knorm",
        "dsa32c_append",
        "dsa32c_proj_qnorm",
        "dsa32c_select_k",
        "dsa32c_scores",
        "dsa32c_softmax",
        "dsa32c_value",
        "dsa32c_merge",
        "dsa32c_score",
        "v32_moe_route_dedup",
        "v32_moe_w1",
        "v32_moe_w2_cold",
        "v32_moe_w2_hot_wmma",
        "nemo_verify_rows_c32",
        "g_spec_accept_c32",
        "ctx_verify_c32",
    )
    p16_other_kernels = (
        "ngram_propose_16",
        "mtp_prep_16",
        "mtp_norm_3072_16_g",
        "mtp_norm_round_3072_16_g",
        "mtp_norm2_concat_3072_16_g",
        "mtp_add_norm_round_3072_16_g",
        "mtp_add2_norm_3072_16_g",
        "dsa16p_carry_proj_knorm",
        "dsa16p_carry_append",
        "dsa16p_carry_score",
        "dsa16p_carry_scores",
        "dsa16p_carry_value",
        "q1k_shortlist_16",
        "q1k_rescore_16",
        "q1k_pick_16",
        "ctx_advance_16",
    )

    for sym in v32c_wmma_kernels + p16_wmma_kernels:
        k = _extract_kernel(llm_src, sym)
        assert "vector.mma " in k, f"{sym} missing vector.mma"
        assert "vector.interleave" not in k, f"{sym} uses forbidden vector.interleave"
        for lsz in re.findall(r"%lds_sz = index\.constant (\d+) : offset", k):
            assert int(lsz) <= 20480, f"{sym} LDS {lsz} > 20,480 B"
        _verify_kernel_ssa(sym, k)

    for sym in v32c_other_kernels + p16_other_kernels:
        k = _extract_kernel(llm_src, sym)
        _verify_kernel_ssa(sym, k)

    # 5. Verify 16-slot row bounds in recurrent_base / kv_map
    rb = _extract_func(llm_src, "recurrent_base")
    km = _extract_func(llm_src, "kv_map")
    assert "view<16x5xi64>" in rb and "range(%row, 0, 15)" in rb
    assert "view<16x5xi64>" in km and "range(%row, 0, 15)" in km

    # 6. Verify all 80 layers + sampler wired cleanly in @llm_verify v32c branch
    lv_start = llm_src.index("command.def public @llm_verify()")
    lv_end = llm_src.index("command.def public @llm_mtp_propose()", lv_start)
    lv = llm_src[lv_start:lv_end]
    v32_b = lv.index("%v32_raw_b = index.constant 128 : offset")
    v32_e = lv.index("%vpf_meta_b = index.constant 1024 : offset", v32_b)
    v32_sec = lv[v32_b:v32_e]

    expected_counts = {
        "map_tokens_c32": 1,
        "v32c_nemo_embed": 1,
        "v32c_fuse_gdp_tiny_wmma": 32,
        "v32c_gdp_fused": 32,
        "v32c_q4_linear_3072x1536_wmma": 32,
        "dsa32c_proj_qnorm": 8,
        "v32c_fuse_dsa_index_wmma": 8,
        "dsa32c_proj_knorm": 8,
        "dsa32c_score": 8,
        "dsa32c_select_k": 8,
        "dsa32c_append": 8,
        "dsa32c_scores": 8,
        "dsa32c_softmax": 8,
        "dsa32c_value": 8,
        "dsa32c_merge": 8,
        "v32c_q4_linear_3072x4096_wmma": 36,  # 8 DSA o_proj + 28 shared-expert w2
        "v32c_q4_linear_12288x3072_act_wmma": 4,
        "v32c_q4_linear_3072x12288_round_wmma": 4,
        "v32c_pre_sh_act_wmma": 28,
        "v32c_pre_512_768_round_wmma": 28,
        "v32_moe_route_dedup": 28,
        "v32_moe_w1": 28,
        "v32_moe_w2_cold": 28,
        "v32_moe_w2_hot_wmma": 28,
        "v32c_moe_mix_norm_round": 28,
        "v32c_q4_linear_3072x768_wmma": 28,
        "v32_q4_linear_262144x3072": 1,
        "nemo_verify_rows_c32": 1,
        "v32c_spec_export": 1,
        "nemo_row_maxima": 1,
        "nemo_select": 1,
        "g_spec_accept_c32": 1,
        "spec_commit_replay_c32": 1,
        "ctx_verify_c32": 1,
    }
    for kname, want in expected_counts.items():
        got = len(re.findall(rf"kernel\.launch @{kname}\b", v32_sec))
        assert got == want, f"v32c: @{kname} launched {got} times, expected {want}"

    leaks = [
        x for x in set(re.findall(r"kernel\.launch @([A-Za-z0-9_]+)", v32_sec))
        if any(b in x for b in ("v16", "v8c", "c16", "dsa16", "_c8"))
    ]
    assert not leaks, f"v32c branch leaks non-32c kernels: {leaks}"

    # Verify exact halogen-sampler @nemo_select launch pattern in v32c
    assert (
        "kernel.launch @nemo_select[%v32_draws](%v32_draws, %v32_rows_meta, %v32_part, %v32_log, %v32_preds)"
        in v32_sec
    )

    # 7. Verify p16 branch in @llm_mtp_propose
    lp_start = lv_end
    lp_end = llm_src.index("command.def public @llm_mtp_warm()", lp_start)
    lp = llm_src[lp_start:lp_end]
    p16_sec = lp[lp.index("kernel.launch @ngram_propose_16(") :]
    for req in (
        "ngram_propose_16",
        "mtp_prep_16",
        "v16c_q4_linear_3072x6144_wmma",
        "dsa16c_proj_qnorm",
        "v16c_fuse_dsa_index_wmma",
        "dsa16p_carry_proj_knorm",
        "dsa16p_carry_score",
        "dsa16c_select_k",
        "dsa16p_carry_append",
        "dsa16p_carry_scores",
        "dsa16c_softmax",
        "dsa16p_carry_value",
        "dsa16c_merge",
        "v16c_q4_linear_3072x4096_wmma",
        "v16c_pre_sh_act_wmma",
        "v16c_bf16_512x3072_wmma",
        "v16_moe_route_dedup",
        "v16c_q4_linear_768x3072_round_wmma",
        "v16_moe_w1",
        "v16_moe_w2_cold",
        "v16_moe_w2_hot_wmma",
        "v16c_moe_mix_norm_round",
        "v16c_q4_linear_3072x768_wmma",
        "q1k_shortlist_16",
        "q1k_rescore_16",
        "q1k_pick_16",
    ):
        assert re.search(rf"kernel\.launch @{req}\b", p16_sec), f"p16 missing @{req}"

    print(
        "STATIC CHECK PASS: 16-slot prepare/control + all 80 v32c layers "
        "(32 GDP + 8 DSA + 4 FFN + 28 MoE + 2-M-tile LM head + sampler) + p16 wired cleanly"
    )


def _loom_test_bin() -> str:
    if "LOOM_BIN" in os.environ:
        cand = Path(os.environ["LOOM_BIN"]) / "loom-test"
        if cand.is_file():
            return str(cand)
    found = shutil.which("loom-test")
    if not found:
        raise SystemExit("ERROR: loom-test not found (set LOOM_BIN or pass --static-only)")
    return found


def _run_loom_test(loom_bin: str, device: str, ir_text: str, tmp: Path, tag: str) -> None:
    ir_path = tmp / f"{tag}.loom"
    ir_path.write_text(ir_text)
    cmd = [loom_bin, str(ir_path), "--target=amdgpu:gfx1151", f"--device={device}", f"--file-output-root={tmp}"]
    res = subprocess.run(cmd, cwd=tmp, text=True, capture_output=True)
    if res.returncode != 0:
        raise SystemExit(f"FAIL loom-test ({tag}) rc={res.returncode}:\n{res.stdout[-2500:]}\n{res.stderr[-1500:]}")
    if res.stdout.strip().startswith("{"):
        report = json.loads(res.stdout)
        for s in report.get("samples", []):
            if not s.get("passed"):
                raise SystemExit(f"FAIL loom-test sample in {tag}: {s}")


def _synth_aq4_split(n_rows: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Synthesize N x K split-plane AQ4_0 weight: [N*(K/2) nibble B || N*(K/32)*2 f16 scale B]."""
    nibbles = rng.integers(0, 256, size=(n_rows, k // 2), dtype=np.uint8)
    scales = rng.uniform(0.01, 0.05, size=(n_rows, k // 32)).astype("<f2").view(np.uint8)
    raw = np.concatenate([nibbles.ravel(), scales.ravel()])
    return raw.view("<i4")


def _synth_q4_0(n_rows: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Synthesize N x K Q4_0 interleaved weight (18 B per 32-element block: 2B f16 scale + 16B nibbles)."""
    n_blk = k // 32
    raw = np.zeros((n_rows, n_blk, 18), dtype=np.uint8)
    raw[:, :, :2] = rng.uniform(0.01, 0.05, size=(n_rows, n_blk, 1)).astype("<f2").view(np.uint8)
    raw[:, :, 2:] = rng.integers(0, 256, size=(n_rows, n_blk, 16), dtype=np.uint8)
    return raw.ravel().view("<i4")


def _synth_bf16(n_rows: int, k: int, rng: np.random.Generator) -> np.ndarray:
    vals = rng.normal(0.0, 0.15, size=(n_rows, k)).astype("<f4")
    u16 = (vals.view("<u4") >> np.uint32(16)).astype("<u2")
    return u16.ravel().view("<i4")


def _bf16_round_f32(arr: np.ndarray) -> np.ndarray:
    u = arr.astype("<f4").view("<u4")
    u = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return u.view("<f4")


def _specialize_indirect(body: str, nx: int, ny: int, nt: int) -> str:
    assert "(%lc_cnt: buffer) {" in body
    sig, rest = body.split("(%lc_cnt: buffer) {", 1)
    _, launch_body = rest.split("} launch(", 1)
    return (
        f"{sig}() {{\n"
        f"  %nx = index.constant {nx} : index\n"
        f"  %ny = index.constant {ny} : index\n"
        f"  %nt = index.constant {nt} : index\n"
        f"  %c1_cfg = index.constant 1 : index\n"
        f"  kernel.launch.config workgroups(%nx, %ny, %c1_cfg) workgroup_size(%nt, %c1_cfg, %c1_cfg) : index\n"
        f"}} launch({launch_body}"
    )


def _check_2pass_parity(
    label: str,
    got32: np.ndarray,
    ref_lo: np.ndarray,
    ref_hi: np.ndarray,
    nlive: int,
    *,
    atol: float = 5e-3,
    rtol: float = 2e-3,
) -> None:
    """Verify got32[0:nlive] matches [ref_lo; ref_hi][0:nlive] and got32[nlive:] retains sentinel."""
    ref32 = np.concatenate([ref_lo, ref_hi], axis=0)
    if nlive > 0:
        a = got32[:nlive]
        b = ref32[:nlive]
        diff = np.abs(a - b)
        max_abs = float(diff.max())
        ok = np.allclose(a, b, atol=atol, rtol=rtol)
        assert ok, f"{label} (nlive={nlive}): max_abs={max_abs:.6g} exceeded atol={atol}, rtol={rtol}"
    if nlive < 32:
        dead = got32[nlive:]
        assert np.all(dead == SENTINEL_F32), f"{label} (nlive={nlive}): dead rows corrupted!"


def run_suite_linears(loom_bin: str, device: str, src: str, tmp: Path, rng: np.random.Generator) -> None:
    """Suite 1: Core v32c WMMA linears vs 2-pass v16c across nlive = 0, 1, 16, 17, 32."""
    parts = []
    for sym in (
        "v16c_q4_linear_3072x1536_wmma", "v32c_q4_linear_3072x1536_wmma",
        "v16c_q4_linear_3072x768_wmma", "v32c_q4_linear_3072x768_wmma",
        "v16c_pre_512_768_round_wmma", "v32c_pre_512_768_round_wmma",
        "v16c_fuse_dsa_index_wmma", "v32c_fuse_dsa_index_wmma",
        "v16c_fuse_gdp_tiny_wmma", "v32c_fuse_gdp_tiny_wmma",
    ):
        parts.append(_extract_kernel(src, sym))

    x3072 = _bf16_round_f32(rng.normal(0.0, 0.4, size=(32, 3072)).astype("<f4"))
    qnorm3072 = rng.normal(0.0, 0.4, size=(32, 3072)).astype("<f4")
    x1536 = _bf16_round_f32(rng.normal(0.0, 0.4, size=(32, 1536)).astype("<f4"))
    x768 = _bf16_round_f32(rng.normal(0.0, 0.4, size=(32, 768)).astype("<f4"))

    np.save(tmp / "x3072.npy", x3072.ravel().view("<i4"))
    np.save(tmp / "x3072_lo.npy", x3072[:16].ravel().view("<i4"))
    np.save(tmp / "x3072_hi.npy", x3072[16:].ravel().view("<i4"))
    np.save(tmp / "qn3072.npy", qnorm3072.ravel().view("<i4"))
    np.save(tmp / "qn3072_lo.npy", qnorm3072[:16].ravel().view("<i4"))
    np.save(tmp / "qn3072_hi.npy", qnorm3072[16:].ravel().view("<i4"))
    np.save(tmp / "x1536.npy", x1536.ravel().view("<i4"))
    np.save(tmp / "x1536_lo.npy", x1536[:16].ravel().view("<i4"))
    np.save(tmp / "x1536_hi.npy", x1536[16:].ravel().view("<i4"))
    np.save(tmp / "x768.npy", x768.ravel().view("<i4"))
    np.save(tmp / "x768_lo.npy", x768[:16].ravel().view("<i4"))
    np.save(tmp / "x768_hi.npy", x768[16:].ravel().view("<i4"))

    np.save(tmp / "w_3072x1536.npy", _synth_aq4_split(3072, 1536, rng))
    np.save(tmp / "w_3072x768.npy", _synth_aq4_split(3072, 768, rng))
    np.save(tmp / "w_512x3072.npy", _synth_aq4_split(512, 3072, rng))
    np.save(tmp / "w_768x3072.npy", _synth_aq4_split(768, 3072, rng))
    np.save(tmp / "w_4096x3072.npy", _synth_aq4_split(4096, 3072, rng))
    np.save(tmp / "w_256a.npy", _synth_aq4_split(256, 3072, rng))
    np.save(tmp / "w_256b.npy", _synth_aq4_split(256, 3072, rng))
    np.save(tmp / "w_ix0.npy", _synth_bf16(512, 3072, rng))
    np.save(tmp / "w_ix1.npy", _synth_bf16(128, 3072, rng))
    np.save(tmp / "w_ix2.npy", _synth_bf16(4, 3072, rng))
    np.save(tmp / "w_3072x3072.npy", _synth_aq4_split(3072, 3072, rng))
    np.save(tmp / "w_9216x3072.npy", _synth_aq4_split(9216, 3072, rng))
    np.save(tmp / "w_4608x3072.npy", _synth_aq4_split(4608, 3072, rng))
    np.save(tmp / "w_1536x3072.npy", _synth_aq4_split(1536, 3072, rng))
    np.save(tmp / "w_t0.npy", _synth_q4_0(24, 3072, rng))
    np.save(tmp / "w_t1.npy", _synth_q4_0(72, 3072, rng))

    for nl in NLIVES:
        nl_lo = min(nl, 16)
        nl_hi = max(nl - 16, 0)
        pm32 = np.zeros(N_V32_PM, dtype="<i4"); pm32[0] = nl
        pm16_lo = np.zeros(N_V16_PM, dtype="<i4"); pm16_lo[0] = nl_lo
        pm16_hi = np.zeros(N_V16_PM, dtype="<i4"); pm16_hi[0] = nl_hi
        np.save(tmp / f"lin_pm32_{nl}.npy", pm32)
        np.save(tmp / f"lin_pm16lo_{nl}.npy", pm16_lo)
        np.save(tmp / f"lin_pm16hi_{nl}.npy", pm16_hi)

        parts.append(f"check.case public @case_lin_{nl} {{")
        parts.append(f'  %pm32 = check.file.read.npy path("{tmp / f"lin_pm32_{nl}.npy"}") : tensor<{N_V32_PM}xi32>')
        parts.append(f'  %pmlo = check.file.read.npy path("{tmp / f"lin_pm16lo_{nl}.npy"}") : tensor<{N_V16_PM}xi32>')
        parts.append(f'  %pmhi = check.file.read.npy path("{tmp / f"lin_pm16hi_{nl}.npy"}") : tensor<{N_V16_PM}xi32>')

        # 1a. 3072x1536 & 3072x768
        for tag, n32_in, n16_in, nw, f16, f32, xin in (
            ("l1536", N_V32_IN_1536, N_V16_IN_1536, N_W_3072x1536, "v16c_q4_linear_3072x1536_wmma", "v32c_q4_linear_3072x1536_wmma", "x1536"),
            ("l768", N_V32_IN_768, N_V16_IN_768, N_W_3072x768, "v16c_q4_linear_3072x768_wmma", "v32c_q4_linear_3072x768_wmma", "x768"),
        ):
            wfile = "w_3072x1536.npy" if tag == "l1536" else "w_3072x768.npy"
            parts.append(f'  %{tag}_x = check.file.read.npy path("{tmp / f"{xin}.npy"}") : tensor<{n32_in}xi32>')
            parts.append(f'  %{tag}_xlo = check.file.read.npy path("{tmp / f"{xin}_lo.npy"}") : tensor<{n16_in}xi32>')
            parts.append(f'  %{tag}_xhi = check.file.read.npy path("{tmp / f"{xin}_hi.npy"}") : tensor<{n16_in}xi32>')
            parts.append(f'  %{tag}_w = check.file.read.npy path("{tmp / wfile}") : tensor<{nw}xi32>')
            parts.append(f"  %{tag}_y32 = check.generate.fill value({SENTINEL_I32}) : tensor<{N_V32_IN_3072}xi32>")
            parts.append(f"  %{tag}_ylo = check.generate.fill value({SENTINEL_I32}) : tensor<{N_V16_IN_3072}xi32>")
            parts.append(f"  %{tag}_yhi = check.generate.fill value({SENTINEL_I32}) : tensor<{N_V16_IN_3072}xi32>")
            parts.append(f"  kernel.launch @{f32}(%{tag}_x, %{tag}_w, %pm32, %{tag}_y32) : (tensor<{n32_in}xi32>, tensor<{nw}xi32>, tensor<{N_V32_PM}xi32>, tensor<{N_V32_IN_3072}xi32>)")
            parts.append(f"  kernel.launch @{f16}(%{tag}_xlo, %{tag}_w, %pmlo, %{tag}_ylo) : (tensor<{n16_in}xi32>, tensor<{nw}xi32>, tensor<{N_V16_PM}xi32>, tensor<{N_V16_IN_3072}xi32>)")
            parts.append(f"  kernel.launch @{f16}(%{tag}_xhi, %{tag}_w, %pmhi, %{tag}_yhi) : (tensor<{n16_in}xi32>, tensor<{nw}xi32>, tensor<{N_V16_PM}xi32>, tensor<{N_V16_IN_3072}xi32>)")
            parts.append(f'  check.file.write.npy value(%{tag}_y32) path("lin_{nl}_{tag}_32.npy") mode(always) : tensor<{N_V32_IN_3072}xi32>')
            parts.append(f'  check.file.write.npy value(%{tag}_ylo) path("lin_{nl}_{tag}_lo.npy") mode(always) : tensor<{N_V16_IN_3072}xi32>')
            parts.append(f'  check.file.write.npy value(%{tag}_yhi) path("lin_{nl}_{tag}_hi.npy") mode(always) : tensor<{N_V16_IN_3072}xi32>')

        # 1b. pre_512_768_round_wmma
        parts.append(f'  %x3 = check.file.read.npy path("{tmp / "x3072.npy"}") : tensor<{N_V32_IN_3072}xi32>')
        parts.append(f'  %x3lo = check.file.read.npy path("{tmp / "x3072_lo.npy"}") : tensor<{N_V16_IN_3072}xi32>')
        parts.append(f'  %x3hi = check.file.read.npy path("{tmp / "x3072_hi.npy"}") : tensor<{N_V16_IN_3072}xi32>')
        parts.append(f'  %wrt = check.file.read.npy path("{tmp / "w_512x3072.npy"}") : tensor<{N_W_512x3072}xi32>')
        parts.append(f'  %wdn = check.file.read.npy path("{tmp / "w_768x3072.npy"}") : tensor<{N_W_768x3072}xi32>')
        for sfx, m in (("32", 32), ("lo", 16), ("hi", 16)):
            parts.append(f"  %rt_{sfx} = check.generate.fill value({SENTINEL_I32}) : tensor<{m*512}xi32>")
            parts.append(f"  %dn_{sfx} = check.generate.fill value({SENTINEL_I32}) : tensor<{m*768}xi32>")
        parts.append(f"  kernel.launch @v32c_pre_512_768_round_wmma(%x3, %wrt, %rt_32, %wdn, %dn_32, %pm32) : (tensor<{N_V32_IN_3072}xi32>, tensor<{N_W_512x3072}xi32>, tensor<{32*512}xi32>, tensor<{N_W_768x3072}xi32>, tensor<{32*768}xi32>, tensor<{N_V32_PM}xi32>)")
        parts.append(f"  kernel.launch @v16c_pre_512_768_round_wmma(%x3lo, %wrt, %rt_lo, %wdn, %dn_lo, %pmlo) : (tensor<{N_V16_IN_3072}xi32>, tensor<{N_W_512x3072}xi32>, tensor<{16*512}xi32>, tensor<{N_W_768x3072}xi32>, tensor<{16*768}xi32>, tensor<{N_V16_PM}xi32>)")
        parts.append(f"  kernel.launch @v16c_pre_512_768_round_wmma(%x3hi, %wrt, %rt_hi, %wdn, %dn_hi, %pmhi) : (tensor<{N_V16_IN_3072}xi32>, tensor<{N_W_512x3072}xi32>, tensor<{16*512}xi32>, tensor<{N_W_768x3072}xi32>, tensor<{16*768}xi32>, tensor<{N_V16_PM}xi32>)")
        for sfx, m in (("32", 32), ("lo", 16), ("hi", 16)):
            parts.append(f'  check.file.write.npy value(%rt_{sfx}) path("lin_{nl}_rt_{sfx}.npy") mode(always) : tensor<{m*512}xi32>')
            parts.append(f'  check.file.write.npy value(%dn_{sfx}) path("lin_{nl}_dn_{sfx}.npy") mode(always) : tensor<{m*768}xi32>')

        # 1c. fuse_dsa_index_wmma
        parts.append(f'  %qn = check.file.read.npy path("{tmp / "qn3072.npy"}") : tensor<{N_V32_IN_3072}xi32>')
        parts.append(f'  %qnlo = check.file.read.npy path("{tmp / "qn3072_lo.npy"}") : tensor<{N_V16_IN_3072}xi32>')
        parts.append(f'  %qnhi = check.file.read.npy path("{tmp / "qn3072_hi.npy"}") : tensor<{N_V16_IN_3072}xi32>')
        parts.append(f'  %dp0w = check.file.read.npy path("{tmp / "w_4096x3072.npy"}") : tensor<{N_W_4096x3072}xi32>')
        parts.append(f'  %dp1w = check.file.read.npy path("{tmp / "w_256a.npy"}") : tensor<{N_W_256x3072}xi32>')
        parts.append(f'  %dp2w = check.file.read.npy path("{tmp / "w_256b.npy"}") : tensor<{N_W_256x3072}xi32>')
        parts.append(f'  %ix0w = check.file.read.npy path("{tmp / "w_ix0.npy"}") : tensor<{N_W_IX0}xi32>')
        parts.append(f'  %ix1w = check.file.read.npy path("{tmp / "w_ix1.npy"}") : tensor<{N_W_IX1}xi32>')
        parts.append(f'  %ix2w = check.file.read.npy path("{tmp / "w_ix2.npy"}") : tensor<{N_W_IX2}xi32>')
        dsa_cols = (("dp0", 4096), ("dp1", 256), ("dp2", 256), ("ix0", 512), ("ix1", 128), ("ix2", 4))
        for sfx, m in (("32", 32), ("lo", 16), ("hi", 16)):
            for nm, c in dsa_cols:
                parts.append(f"  %{nm}_{sfx} = check.generate.fill value({SENTINEL_I32}) : tensor<{m*c}xi32>")
        for fn, m, xv, qv, pmv, sfx, npm in (
            ("v32c_fuse_dsa_index_wmma", 32, "%x3", "%qn", "%pm32", "32", N_V32_PM),
            ("v16c_fuse_dsa_index_wmma", 16, "%x3lo", "%qnlo", "%pmlo", "lo", N_V16_PM),
            ("v16c_fuse_dsa_index_wmma", 16, "%x3hi", "%qnhi", "%pmhi", "hi", N_V16_PM),
        ):
            parts.append(
                f"  kernel.launch @{fn}({xv}, %dp0w, %dp0_{sfx}, %dp1w, %dp1_{sfx}, %dp2w, %dp2_{sfx}, "
                f"{qv}, %ix0w, %ix0_{sfx}, %ix1w, %ix1_{sfx}, %ix2w, %ix2_{sfx}, {pmv}) : ("
                f"tensor<{m*3072}xi32>, tensor<{N_W_4096x3072}xi32>, tensor<{m*4096}xi32>, "
                f"tensor<{N_W_256x3072}xi32>, tensor<{m*256}xi32>, tensor<{N_W_256x3072}xi32>, tensor<{m*256}xi32>, "
                f"tensor<{m*3072}xi32>, tensor<{N_W_IX0}xi32>, tensor<{m*512}xi32>, "
                f"tensor<{N_W_IX1}xi32>, tensor<{m*128}xi32>, tensor<{N_W_IX2}xi32>, tensor<{m*4}xi32>, "
                f"tensor<{npm}xi32>)"
            )
            for nm, c in dsa_cols:
                parts.append(f'  check.file.write.npy value(%{nm}_{sfx}) path("lin_{nl}_{nm}_{sfx}.npy") mode(always) : tensor<{m*c}xi32>')

        # 1d. fuse_gdp_tiny_wmma
        parts.append(f'  %gp0w = check.file.read.npy path("{tmp / "w_3072x3072.npy"}") : tensor<{N_W_3072x3072}xi32>')
        parts.append(f'  %gp1w = check.file.read.npy path("{tmp / "w_9216x3072.npy"}") : tensor<{N_W_9216x3072}xi32>')
        parts.append(f'  %gp2w = check.file.read.npy path("{tmp / "w_4608x3072.npy"}") : tensor<{N_W_4608x3072}xi32>')
        parts.append(f'  %gp3w = check.file.read.npy path("{tmp / "w_1536x3072.npy"}") : tensor<{N_W_1536x3072}xi32>')
        parts.append(f'  %gt0w = check.file.read.npy path("{tmp / "w_t0.npy"}") : tensor<{N_W_T0_24x3072}xi32>')
        parts.append(f'  %gt1w = check.file.read.npy path("{tmp / "w_t1.npy"}") : tensor<{N_W_T1_72x3072}xi32>')
        gdp_cols = (("gp0", 3072), ("gp1", 9216), ("gp2", 4608), ("gp3", 1536), ("gt0", 24), ("gt1", 72))
        for sfx, m in (("32", 32), ("lo", 16), ("hi", 16)):
            for nm, c in gdp_cols:
                parts.append(f"  %{nm}_{sfx} = check.generate.fill value({SENTINEL_I32}) : tensor<{m*c}xi32>")
        for fn, m, xv, pmv, sfx, npm in (
            ("v32c_fuse_gdp_tiny_wmma", 32, "%x3", "%pm32", "32", N_V32_PM),
            ("v16c_fuse_gdp_tiny_wmma", 16, "%x3lo", "%pmlo", "lo", N_V16_PM),
            ("v16c_fuse_gdp_tiny_wmma", 16, "%x3hi", "%pmhi", "hi", N_V16_PM),
        ):
            parts.append(
                f"  kernel.launch @{fn}({xv}, %gp0w, %gp0_{sfx}, %gp1w, %gp1_{sfx}, %gp2w, %gp2_{sfx}, "
                f"%gp3w, %gp3_{sfx}, %gt0w, %gt0_{sfx}, %gt1w, %gt1_{sfx}, {pmv}) : ("
                f"tensor<{m*3072}xi32>, tensor<{N_W_3072x3072}xi32>, tensor<{m*3072}xi32>, "
                f"tensor<{N_W_9216x3072}xi32>, tensor<{m*9216}xi32>, tensor<{N_W_4608x3072}xi32>, tensor<{m*4608}xi32>, "
                f"tensor<{N_W_1536x3072}xi32>, tensor<{m*1536}xi32>, tensor<{N_W_T0_24x3072}xi32>, tensor<{m*24}xi32>, "
                f"tensor<{N_W_T1_72x3072}xi32>, tensor<{m*72}xi32>, tensor<{npm}xi32>)"
            )
            for nm, c in gdp_cols:
                parts.append(f'  check.file.write.npy value(%{nm}_{sfx}) path("lin_{nl}_{nm}_{sfx}.npy") mode(always) : tensor<{m*c}xi32>')

        parts.append("  check.return")
        parts.append("}")

    _run_loom_test(loom_bin, device, "\n".join(parts) + "\n", tmp, "suite_linears")

    all_checks = (
        [("l1536", 3072, 5e-3), ("l768", 3072, 5e-3), ("rt", 512, 5e-3), ("dn", 768, 5e-3)]
        + [(nm, c, 2e-2 if nm.startswith("ix") else 5e-3) for nm, c in dsa_cols]
        + [(nm, c, 5e-3) for nm, c in gdp_cols]
    )
    for nl in NLIVES:
        for nm, c, tol in all_checks:
            g32 = np.load(tmp / f"lin_{nl}_{nm}_32.npy").view("<f4").reshape(32, c)
            rlo = np.load(tmp / f"lin_{nl}_{nm}_lo.npy").view("<f4").reshape(16, c)
            rhi = np.load(tmp / f"lin_{nl}_{nm}_hi.npy").view("<f4").reshape(16, c)
            _check_2pass_parity(f"linear/{nm}", g32, rlo, rhi, nl, atol=tol)
    print(f"GPU SUITE 1 PASS: all v32c WMMA linears (14 outputs) matched 2-pass v16c across nlive={list(NLIVES)}")


def run_suite_lmhead(loom_bin: str, device: str, src: str, tmp: Path, rng: np.random.Generator) -> None:
    """Suite 2: 2-M-tile LM head @v32_q4_linear_262144x3072 vs 2-pass @v16_q4_linear_262144x3072."""
    parts = [
        _extract_kernel(src, "v16_q4_linear_262144x3072"),
        _extract_kernel(src, "v32_q4_linear_262144x3072"),
    ]
    # Fast tiled 262,144 x 3,072 AQ4_0 weights (64 unique rows tiled x 4096 -> <0.1s)
    nib_unit = rng.integers(0, 256, size=(64, 1536), dtype=np.uint8)
    sc_unit = rng.uniform(0.01, 0.05, size=(64, 96)).astype("<f2").view(np.uint8)
    w_head = np.concatenate([
        np.tile(nib_unit, (4096, 1)).ravel(),
        np.tile(sc_unit, (4096, 1)).ravel(),
    ]).view("<i4")
    assert w_head.size == N_W_HEAD
    np.save(tmp / "w_head.npy", w_head)

    xh = _bf16_round_f32(rng.normal(0.0, 0.4, size=(32, 3072)).astype("<f4"))
    np.save(tmp / "xh.npy", xh.ravel().view("<i4"))
    np.save(tmp / "xh_lo.npy", xh[:16].ravel().view("<i4"))
    np.save(tmp / "xh_hi.npy", xh[16:].ravel().view("<i4"))

    for nl in NLIVES:
        pm32 = np.zeros(N_V32_PM, dtype="<i4"); pm32[0] = nl
        np.save(tmp / f"hd_pm32_{nl}.npy", pm32)
        parts.append(f"check.case public @case_hd_{nl} {{")
        parts.append(f'  %w = check.file.read.npy path("{tmp / "w_head.npy"}") : tensor<{N_W_HEAD}xi32>')
        parts.append(f'  %x = check.file.read.npy path("{tmp / "xh.npy"}") : tensor<{N_V32_IN_3072}xi32>')
        parts.append(f'  %pm = check.file.read.npy path("{tmp / f"hd_pm32_{nl}.npy"}") : tensor<{N_V32_PM}xi32>')
        parts.append(f"  %y32 = check.generate.fill value({SENTINEL_I32}) : tensor<{32*262144}xi32>")
        parts.append(f"  kernel.launch @v32_q4_linear_262144x3072(%x, %w, %pm, %y32) : (tensor<{N_V32_IN_3072}xi32>, tensor<{N_W_HEAD}xi32>, tensor<{N_V32_PM}xi32>, tensor<{32*262144}xi32>)")
        parts.append(f'  check.file.write.npy value(%y32) path("hd_{nl}_32.npy") mode(always) : tensor<{32*262144}xi32>')
        if nl == 32:
            parts.append(f'  %xlo = check.file.read.npy path("{tmp / "xh_lo.npy"}") : tensor<{N_V16_IN_3072}xi32>')
            parts.append(f'  %xhi = check.file.read.npy path("{tmp / "xh_hi.npy"}") : tensor<{N_V16_IN_3072}xi32>')
            parts.append(f"  %ylo = check.generate.fill value({SENTINEL_I32}) : tensor<{16*262144}xi32>")
            parts.append(f"  %yhi = check.generate.fill value({SENTINEL_I32}) : tensor<{16*262144}xi32>")
            parts.append(f"  kernel.launch @v16_q4_linear_262144x3072(%xlo, %w, %ylo) : (tensor<{N_V16_IN_3072}xi32>, tensor<{N_W_HEAD}xi32>, tensor<{16*262144}xi32>)")
            parts.append(f"  kernel.launch @v16_q4_linear_262144x3072(%xhi, %w, %yhi) : (tensor<{N_V16_IN_3072}xi32>, tensor<{N_W_HEAD}xi32>, tensor<{16*262144}xi32>)")
            parts.append(f'  check.file.write.npy value(%ylo) path("hd_ref_lo.npy") mode(always) : tensor<{16*262144}xi32>')
            parts.append(f'  check.file.write.npy value(%yhi) path("hd_ref_hi.npy") mode(always) : tensor<{16*262144}xi32>')
        parts.append("  check.return")
        parts.append("}")

    _run_loom_test(loom_bin, device, "\n".join(parts) + "\n", tmp, "suite_lmhead")
    rlo = np.load(tmp / "hd_ref_lo.npy").view("<f4").reshape(16, 262144)
    rhi = np.load(tmp / "hd_ref_hi.npy").view("<f4").reshape(16, 262144)
    for nl in NLIVES:
        g32 = np.load(tmp / f"hd_{nl}_32.npy").view("<f4").reshape(32, 262144)
        _check_2pass_parity("lmhead_262144x3072", g32, rlo, rhi, nl, atol=5e-3)
    print(f"GPU SUITE 2 PASS: 2-M-tile LM head @v32_q4_linear_262144x3072 matched 2-pass v16 across nlive={list(NLIVES)}")


def run_suite_moe(loom_bin: str, device: str, src: str, tmp: Path, rng: np.random.Generator) -> None:
    """Suite 3: v32_moe_{route_dedup,w1,w2_cold,w2_hot_wmma} vs 2-pass v16_moe_* across nlive=0,1,16,17,32."""
    parts = []
    for tgt in ("qt_km_pf_w32", "qt_km_dec_w32"):
        m = re.search(rf"^amdgpu\.target<[^>]+> @{tgt} \{{[^\n]*\}}", src, re.M)
        assert m, f"Missing target @{tgt}"
        parts.append(m.group(0))
    for fn in (
        "qt_pf_bf16_lut_low", "qt_pf_deq8_bf16_low", "qt_pf_nib_merge_low",
        "qt_pf_perm_lo2_hi2_low", "qt_pf_perm_eo_low", "qt_pf_perm_ilv_low",
        "qt_pf_km_transpose_and_decode_w32",
        "qt_km_deq4_vperm", "qt_w1_deq4_vperm_ilv", "qt_km_dec_ctz32", "qt_km_dec_deq4_f32", "qt_km_dec_e8m0_i32",
        "qt_km_dec_ld_q_nx3",
        "qt_km_dec_blk_cons4_c1_nx3", "qt_km_dec_blk_cons4_c2_nx3", "qt_km_dec_blk_cons4_c3_nx3",
    ):
        parts.append(_extract_func(src, fn))

    parts.append(_extract_kernel(src, "v16_moe_route_dedup"))
    parts.append(_specialize_indirect(_extract_kernel(src, "v16_moe_w1"), 64, 160, 64))
    parts.append(_specialize_indirect(_extract_kernel(src, "v16_moe_w2_cold"), 6, 160, 128))
    parts.append(_specialize_indirect(_extract_kernel(src, "v16_moe_w2_hot_wmma"), 12, 40, 128))
    parts.append(_extract_kernel(src, "v32_moe_route_dedup"))
    parts.append(_specialize_indirect(_extract_kernel(src, "v32_moe_w1"), 64, 320, 64))
    parts.append(_specialize_indirect(_extract_kernel(src, "v32_moe_w2_cold"), 6, 320, 128))
    parts.append(_specialize_indirect(_extract_kernel(src, "v32_moe_w2_hot_wmma"), 12, 80, 128))

    # Tiled synthetic MXFP4 W1 & W2 + E8M0 scales (fast generation, valid exponents 118..126)
    w_unit = rng.integers(0, 2**32, size=(8, N_MOE_W1 // 512), dtype=np.uint32).view("<i4")
    w1 = np.tile(w_unit, (64, 1)).ravel()
    w2 = np.tile(rng.integers(0, 2**32, size=(8, N_MOE_W2 // 512), dtype=np.uint32).view("<i4"), (64, 1)).ravel()
    s1_raw = np.zeros(N_MOE_S1 * 4, dtype=np.uint8)
    s1_raw[: 512 * 4096 * 24] = rng.integers(118, 125, size=512 * 4096 * 24, dtype=np.uint8)
    # Mark all 512 experts as raw (uncompressed) scales in trailing 512xi32 flag table!
    s1_raw[512 * 4096 * 24 :].view("<i4")[:] = 1
    s2_raw = rng.integers(118, 125, size=N_MOE_S2 * 4, dtype=np.uint8)
    np.save(tmp / "moe_w1.npy", w1)
    np.save(tmp / "moe_s1.npy", s1_raw.view("<i4"))
    np.save(tmp / "moe_w2.npy", w2)
    np.save(tmp / "moe_s2.npy", s2_raw.view("<i4"))

    xin = _bf16_round_f32(rng.normal(0.0, 0.35, size=(32, 768)).astype("<f4"))
    np.save(tmp / "moe_xin.npy", xin.ravel().view("<i4"))
    np.save(tmp / "moe_xin_lo.npy", xin[:16].ravel().view("<i4"))
    np.save(tmp / "moe_xin_hi.npy", xin[16:].ravel().view("<i4"))

    # Craft logits so nlive=32 exercises cold (cnt=1..3), hot 1-M-tile (cnt=4..16), AND hot 2-M-tile (cnt=20, 32)!
    biases = rng.normal(0.0, 0.1, size=512).astype("<f4")
    logits = rng.normal(-3.0, 0.3, size=(32, 512)).astype("<f4")
    for t in range(32):
        # 2 super-hot experts shared by all 32 tokens (cnt=32 -> 2-M-tile!)
        logits[t, 5] = 8.0
        logits[t, 17] = 7.5
        # 2 hot experts shared by 20 tokens (cnt=20 -> 2-M-tile!)
        if t < 20:
            logits[t, 33] = 7.0
            logits[t, 49] = 6.5
        # 2 hot experts shared by 10 tokens (cnt=10 -> 1-M-tile!)
        if t < 10:
            logits[t, 77] = 6.0
            logits[t, 88] = 5.5
        # Remaining top-10 picks spread across cold cnt=1..3 experts
        for k in range(6):
            e_cold = 120 + (t // 2) * 6 + k if k < 2 else 260 + t * 4 + (k - 2)
            logits[t, e_cold % 512] = 5.0 - 0.2 * k

    np.save(tmp / "moe_logits.npy", logits.ravel().view("<i4"))
    np.save(tmp / "moe_logits_lo.npy", logits[:16].ravel().view("<i4"))
    np.save(tmp / "moe_logits_hi.npy", logits[16:].ravel().view("<i4"))
    np.save(tmp / "moe_biases.npy", biases.ravel().view("<i4"))

    for nl in NLIVES:
        rows32 = np.array([t // 2 if t < nl else -1 for t in range(32)], dtype="<i4")
        np.save(tmp / f"moe_rows32_{nl}.npy", rows32)
        np.save(tmp / f"moe_rowslo_{nl}.npy", rows32[:16])
        np.save(tmp / f"moe_rowshi_{nl}.npy", rows32[16:])

        parts.append(f"check.case public @case_moe_{nl} {{")
        parts.append(f'  %w1 = check.file.read.npy path("{tmp / "moe_w1.npy"}") : tensor<{N_MOE_W1}xi32>')
        parts.append(f'  %s1 = check.file.read.npy path("{tmp / "moe_s1.npy"}") : tensor<{N_MOE_S1}xi32>')
        parts.append(f'  %w2 = check.file.read.npy path("{tmp / "moe_w2.npy"}") : tensor<{N_MOE_W2}xi32>')
        parts.append(f'  %s2 = check.file.read.npy path("{tmp / "moe_s2.npy"}") : tensor<{N_MOE_S2}xi32>')
        parts.append(f'  %b = check.file.read.npy path("{tmp / "moe_biases.npy"}") : tensor<{N_MOE_BIASES}xi32>')
        # 32-token path
        parts.append(f'  %l32 = check.file.read.npy path("{tmp / "moe_logits.npy"}") : tensor<{N_MOE_LOGITS_32}xi32>')
        parts.append(f'  %r32 = check.file.read.npy path("{tmp / f"moe_rows32_{nl}.npy"}") : tensor<32xi32>')
        parts.append(f'  %x32 = check.file.read.npy path("{tmp / "moe_xin.npy"}") : tensor<{N_MOE_IN_32}xi32>')
        parts.append("  %c32 = check.generate.fill value(0) : tensor<320xi32>")
        parts.append(f"  %pa32 = check.generate.fill value(0) : tensor<{N_PLAN_ALL_32}xi32>")
        parts.append(f"  %pc32 = check.generate.fill value(0) : tensor<{N_PLAN_COLD_32}xi32>")
        parts.append(f"  %ph32 = check.generate.fill value(0) : tensor<{N_PLAN_HOT_32}xi32>")
        parts.append(f"  %pn32 = check.generate.fill value(0) : tensor<{N_PLAN_CNT}xi32>")
        parts.append(f"  %m32 = check.generate.fill value(0) : tensor<{N_MOE_MID_32}xi32>")
        parts.append(f"  %y32 = check.generate.fill value({SENTINEL_I32}) : tensor<{N_MOE_OUT_32}xi32>")
        parts.append(f"  kernel.launch @v32_moe_route_dedup(%l32, %b, %r32, %c32, %pa32, %pc32, %ph32, %pn32) : (tensor<{N_MOE_LOGITS_32}xi32>, tensor<{N_MOE_BIASES}xi32>, tensor<32xi32>, tensor<320xi32>, tensor<{N_PLAN_ALL_32}xi32>, tensor<{N_PLAN_COLD_32}xi32>, tensor<{N_PLAN_HOT_32}xi32>, tensor<{N_PLAN_CNT}xi32>)")
        parts.append(f"  kernel.launch @v32_moe_w1(%x32, %w1, %s1, %pa32, %m32) : (tensor<{N_MOE_IN_32}xi32>, tensor<{N_MOE_W1}xi32>, tensor<{N_MOE_S1}xi32>, tensor<{N_PLAN_ALL_32}xi32>, tensor<{N_MOE_MID_32}xi32>)")
        parts.append(f"  kernel.launch @v32_moe_w2_cold(%m32, %w2, %s2, %pc32, %y32) : (tensor<{N_MOE_MID_32}xi32>, tensor<{N_MOE_W2}xi32>, tensor<{N_MOE_S2}xi32>, tensor<{N_PLAN_COLD_32}xi32>, tensor<{N_MOE_OUT_32}xi32>)")
        parts.append(f"  kernel.launch @v32_moe_w2_hot_wmma(%m32, %w2, %s2, %ph32, %y32) : (tensor<{N_MOE_MID_32}xi32>, tensor<{N_MOE_W2}xi32>, tensor<{N_MOE_S2}xi32>, tensor<{N_PLAN_HOT_32}xi32>, tensor<{N_MOE_OUT_32}xi32>)")
        parts.append(f'  check.file.write.npy value(%c32) path("moe_{nl}_c32.npy") mode(always) : tensor<320xi32>')
        parts.append(f'  check.file.write.npy value(%pn32) path("moe_{nl}_pn32.npy") mode(always) : tensor<{N_PLAN_CNT}xi32>')
        parts.append(f'  check.file.write.npy value(%y32) path("moe_{nl}_y32.npy") mode(always) : tensor<{N_MOE_OUT_32}xi32>')

        # 2-pass 16-token reference
        for sfx, lfile, xfile, rfile in (
            ("lo", "moe_logits_lo.npy", "moe_xin_lo.npy", f"moe_rowslo_{nl}.npy"),
            ("hi", "moe_logits_hi.npy", "moe_xin_hi.npy", f"moe_rowshi_{nl}.npy"),
        ):
            parts.append(f'  %l_{sfx} = check.file.read.npy path("{tmp / lfile}") : tensor<{N_MOE_LOGITS_16}xi32>')
            parts.append(f'  %r_{sfx} = check.file.read.npy path("{tmp / rfile}") : tensor<16xi32>')
            parts.append(f'  %x_{sfx} = check.file.read.npy path("{tmp / xfile}") : tensor<{N_MOE_IN_16}xi32>')
            parts.append(f"  %c_{sfx} = check.generate.fill value(0) : tensor<160xi32>")
            parts.append(f"  %pa_{sfx} = check.generate.fill value(0) : tensor<{N_PLAN_ALL_16}xi32>")
            parts.append(f"  %pc_{sfx} = check.generate.fill value(0) : tensor<{N_PLAN_COLD_16}xi32>")
            parts.append(f"  %ph_{sfx} = check.generate.fill value(0) : tensor<{N_PLAN_HOT_16}xi32>")
            parts.append(f"  %pn_{sfx} = check.generate.fill value(0) : tensor<{N_PLAN_CNT}xi32>")
            parts.append(f"  %m_{sfx} = check.generate.fill value(0) : tensor<{N_MOE_MID_16}xi32>")
            parts.append(f"  %y_{sfx} = check.generate.fill value({SENTINEL_I32}) : tensor<{N_MOE_OUT_16}xi32>")
            parts.append(f"  kernel.launch @v16_moe_route_dedup(%l_{sfx}, %b, %r_{sfx}, %c_{sfx}, %pa_{sfx}, %pc_{sfx}, %ph_{sfx}, %pn_{sfx}) : (tensor<{N_MOE_LOGITS_16}xi32>, tensor<{N_MOE_BIASES}xi32>, tensor<16xi32>, tensor<160xi32>, tensor<{N_PLAN_ALL_16}xi32>, tensor<{N_PLAN_COLD_16}xi32>, tensor<{N_PLAN_HOT_16}xi32>, tensor<{N_PLAN_CNT}xi32>)")
            parts.append(f"  kernel.launch @v16_moe_w1(%x_{sfx}, %w1, %s1, %pa_{sfx}, %m_{sfx}) : (tensor<{N_MOE_IN_16}xi32>, tensor<{N_MOE_W1}xi32>, tensor<{N_MOE_S1}xi32>, tensor<{N_PLAN_ALL_16}xi32>, tensor<{N_MOE_MID_16}xi32>)")
            parts.append(f"  kernel.launch @v16_moe_w2_cold(%m_{sfx}, %w2, %s2, %pc_{sfx}, %y_{sfx}) : (tensor<{N_MOE_MID_16}xi32>, tensor<{N_MOE_W2}xi32>, tensor<{N_MOE_S2}xi32>, tensor<{N_PLAN_COLD_16}xi32>, tensor<{N_MOE_OUT_16}xi32>)")
            parts.append(f"  kernel.launch @v16_moe_w2_hot_wmma(%m_{sfx}, %w2, %s2, %ph_{sfx}, %y_{sfx}) : (tensor<{N_MOE_MID_16}xi32>, tensor<{N_MOE_W2}xi32>, tensor<{N_MOE_S2}xi32>, tensor<{N_PLAN_HOT_16}xi32>, tensor<{N_MOE_OUT_16}xi32>)")
            parts.append(f'  check.file.write.npy value(%c_{sfx}) path("moe_{nl}_c_{sfx}.npy") mode(always) : tensor<160xi32>')
            parts.append(f'  check.file.write.npy value(%y_{sfx}) path("moe_{nl}_y_{sfx}.npy") mode(always) : tensor<{N_MOE_OUT_16}xi32>')
        parts.append("  check.return")
        parts.append("}")

    _run_loom_test(loom_bin, device, "\n".join(parts) + "\n", tmp, "suite_moe")

    for nl in NLIVES:
        pn = np.load(tmp / f"moe_{nl}_pn32.npy")
        c32 = np.load(tmp / f"moe_{nl}_c32.npy").view("<f4").reshape(32, 10)
        clo = np.load(tmp / f"moe_{nl}_c_lo.npy").view("<f4").reshape(16, 10)
        chi = np.load(tmp / f"moe_{nl}_c_hi.npy").view("<f4").reshape(16, 10)
        y32 = np.load(tmp / f"moe_{nl}_y32.npy").view("<f4").reshape(32, 2, 10, 768)
        ylo = np.load(tmp / f"moe_{nl}_y_lo.npy").view("<f4").reshape(16, 2, 10, 768)
        yhi = np.load(tmp / f"moe_{nl}_y_hi.npy").view("<f4").reshape(16, 2, 10, 768)
        if nl == 0:
            assert tuple(pn[:3]) == (0, 0, 0), f"nlive=0 plan_cnt={pn}"
        elif nl == 32:
            assert pn[1] > 0 and pn[2] > 0, f"nlive=32 expected both cold and hot experts, got plan_cnt={pn}"
        if nl > 0:
            ref_c = np.concatenate([clo, chi], axis=0)
            np.testing.assert_allclose(c32[:nl], ref_c[:nl], atol=1e-6, rtol=1e-6)
        _check_2pass_parity("moe_w1_w2", y32, ylo, yhi, nl, atol=5e-3, rtol=2e-3)
    print(f"GPU SUITE 3 PASS: v32_moe_{{route_dedup,w1,w2_cold,w2_hot_wmma}} matched 2-pass v16 across nlive={list(NLIVES)}")


def run_suite_gdp(loom_bin: str, device: str, src: str, tmp: Path, rng: np.random.Generator) -> None:
    """Suite 4: @v32c_gdp_fused (16 spans / rows 0..15) vs 2-pass @v16c_gdp_fused across nlive=0,1,16,17,32."""
    parts = []
    m_tgt = re.search(r"^amdgpu\.target<[^>]+> @qt_km_dec_w32 \{[^\n]*\}", src, re.M)
    assert m_tgt
    parts.append(m_tgt.group(0))
    parts.append(_extract_func(src, "recurrent_base"))
    parts.append(_extract_kernel(src, "v16c_gdp_fused"))
    parts.append(_extract_kernel(src, "v32c_gdp_fused"))

    # Compact recurrent arena: 16 slots x 2,000,000 B (enough for conv q/k/v + 24*64*128*4=786432B state)
    row_stride = 2 * 1024 * 1024
    n_arena_i32 = (16 * row_stride) // 4
    q_off = 0
    k_off = 3072 * 4 * 4           # 49,152 B
    v_off = k_off + 9216 * 4 * 4   # 196,608 B
    st_off = v_off + 4608 * 4 * 4  # 270,336 B (state = 24*64*128*4 = 786,432 B)
    # Origins: 16 x 5 i64; col 1 = writer base in arena
    origins32 = np.zeros((16, 5), dtype="<i8")
    origins32[:, 1] = np.arange(16, dtype="<i8") * row_stride
    origins_lo = np.zeros((16, 5), dtype="<i8")
    origins_lo[:8] = origins32[:8]
    origins_hi = np.zeros((16, 5), dtype="<i8")
    origins_hi[:8] = origins32[8:]

    arena_init = rng.normal(0.0, 0.05, size=n_arena_i32).astype("<f4").view("<i4")
    np.save(tmp / "gdp_arena.npy", arena_init)
    np.save(tmp / "gdp_orig32.npy", origins32.ravel().view("<i4"))
    np.save(tmp / "gdp_origlo.npy", origins_lo.ravel().view("<i4"))
    np.save(tmp / "gdp_orighi.npy", origins_hi.ravel().view("<i4"))

    qx = rng.normal(0.0, 0.3, size=(32, 3072)).astype("<f4")
    kx = rng.normal(0.0, 0.3, size=(32, 9216)).astype("<f4")
    vx = rng.normal(0.0, 0.3, size=(32, 4608)).astype("<f4")
    dec = rng.normal(0.0, 0.5, size=(32, 24)).astype("<f4")
    bet = rng.normal(0.0, 0.5, size=(32, 72)).astype("<f4")
    gate = rng.normal(0.0, 0.3, size=(32, 1536)).astype("<f4")
    qw = _synth_bf16(3072, 4, rng)
    kw = _synth_bf16(9216, 4, rng)
    vw = _synth_bf16(4608, 4, rng)
    alog = _synth_bf16(1, 24, rng)
    bias = _synth_bf16(1, 24, rng)
    onorm = _synth_bf16(1, 1536, rng)

    for nm, arr in (
        ("qx", qx), ("kx", kx), ("vx", vx), ("dec", dec), ("bet", bet), ("gate", gate),
    ):
        np.save(tmp / f"gdp_{nm}32.npy", arr.ravel().view("<i4"))
        np.save(tmp / f"gdp_{nm}lo.npy", arr[:16].ravel().view("<i4"))
        np.save(tmp / f"gdp_{nm}hi.npy", arr[16:].ravel().view("<i4"))
    for nm, arr in (("qw", qw), ("kw", kw), ("vw", vw), ("alog", alog), ("bias", bias), ("onorm", onorm)):
        np.save(tmp / f"gdp_{nm}.npy", arr)

    # pairs buffer: 16 spans x 32 layers x 989184 B is huge; we test layer 0 with rep_off=0
    # and pairs_flag=0 (non-speculative) so pairs isn't written, keeping buffer compact (4 KB).
    for nl in NLIVES:
        # Pack spans of length 2 (last partial span of length 1 when nl is odd)
        n_sp = (nl + 1) // 2
        meta32 = np.zeros(4 + 16 * 9, dtype="<i4")
        pm32 = np.zeros(N_V32_PM, dtype="<i4")
        meta32[0] = n_sp; pm32[0] = nl; pm32[1] = n_sp
        cur = 0
        for s in range(n_sp):
            ln = min(2, nl - cur)
            meta32[4 + s * 9 : 4 + (s + 1) * 9] = [ln, 100 + s * 4, 0, s, cur, 0, 1, 0, 0]
            pm32[2 + s] = cur
            pm32[18 + s] = ln
            cur += ln
        np.save(tmp / f"gdp_meta32_{nl}.npy", meta32)
        np.save(tmp / f"gdp_pm32_{nl}.npy", pm32)

        # Split into lo (spans 0..min(n_sp,8)-1) and hi (spans 8..n_sp-1 re-indexed 0..7)
        for sfx, s0, s1 in (("lo", 0, min(n_sp, 8)), ("hi", min(n_sp, 8), n_sp)):
            nsp_h = max(0, s1 - s0)
            m16 = np.zeros(4 + 8 * 9, dtype="<i4")
            p16 = np.zeros(N_V16_PM, dtype="<i4")
            m16[0] = nsp_h; p16[1] = nsp_h
            c_h = 0
            for i, s in enumerate(range(s0, s1)):
                ln = int(pm32[18 + s])
                m16[4 + i * 9 : 4 + (i + 1) * 9] = [ln, 100 + s * 4, 0, i, c_h, 0, 1, 0, 0]
                p16[2 + i] = c_h
                p16[10 + i] = ln
                c_h += ln
            p16[0] = c_h
            np.save(tmp / f"gdp_meta{sfx}_{nl}.npy", m16)
            np.save(tmp / f"gdp_pm{sfx}_{nl}.npy", p16)

        parts.append(f"check.case public @case_gdp_{nl} {{")
        parts.append("  %rep_o = check.literal value(0) : offset")
        parts.append(f"  %q_o = check.literal value({q_off}) : offset")
        parts.append(f"  %k_o = check.literal value({k_off}) : offset")
        parts.append(f"  %v_o = check.literal value({v_off}) : offset")
        parts.append(f"  %st_o = check.literal value({st_off}) : offset")
        parts.append("  %pairs = check.generate.fill value(0) : tensor<1048576xi32>")
        for nm, arr in (("qw", qw), ("kw", kw), ("vw", vw), ("alog", alog), ("bias", bias), ("onorm", onorm)):
            parts.append(f'  %{nm} = check.file.read.npy path("{tmp / f"gdp_{nm}.npy"}") : tensor<{arr.size}xi32>')

        for fn, sfx, m, nmeta, npm, norig in (
            ("v32c_gdp_fused", "32", 32, 4 + 16 * 9, N_V32_PM, 16 * 10),
            ("v16c_gdp_fused", "lo", 16, 4 + 8 * 9, N_V16_PM, 16 * 10),
            ("v16c_gdp_fused", "hi", 16, 4 + 8 * 9, N_V16_PM, 16 * 10),
        ):
            parts.append(f'  %orig_{sfx} = check.file.read.npy path("{tmp / f"gdp_orig{sfx}.npy"}") : tensor<{norig}xi32>')
            parts.append(f'  %meta_{sfx} = check.file.read.npy path("{tmp / f"gdp_meta{sfx}_{nl}.npy"}") : tensor<{nmeta}xi32>')
            parts.append(f'  %pm_{sfx} = check.file.read.npy path("{tmp / f"gdp_pm{sfx}_{nl}.npy"}") : tensor<{npm}xi32>')
            parts.append(f'  %ar_{sfx} = check.file.read.npy path("{tmp / "gdp_arena.npy"}") : tensor<{n_arena_i32}xi32>')
            for nm, c in (("qx", 3072), ("kx", 9216), ("vx", 4608), ("dec", 24), ("bet", 72), ("gate", 1536)):
                parts.append(f'  %{nm}_{sfx} = check.file.read.npy path("{tmp / f"gdp_{nm}{sfx}.npy"}") : tensor<{m*c}xi32>')
            parts.append(f"  %y_{sfx} = check.generate.fill value({SENTINEL_I32}) : tensor<{m*1536}xi32>")
            parts.append(
                f"  kernel.launch @{fn}(%orig_{sfx}, %meta_{sfx}, %pm_{sfx}, %ar_{sfx}, %pairs, %rep_o, "
                f"%qx_{sfx}, %qw, %q_o, %kx_{sfx}, %kw, %k_o, %vx_{sfx}, %vw, %v_o, "
                f"%dec_{sfx}, %bet_{sfx}, %alog, %bias, %st_o, %gate_{sfx}, %onorm, %y_{sfx}) : ("
                f"tensor<{norig}xi32>, tensor<{nmeta}xi32>, tensor<{npm}xi32>, tensor<{n_arena_i32}xi32>, "
                f"tensor<1048576xi32>, offset, tensor<{m*3072}xi32>, tensor<{qw.size}xi32>, offset, "
                f"tensor<{m*9216}xi32>, tensor<{kw.size}xi32>, offset, tensor<{m*4608}xi32>, tensor<{vw.size}xi32>, offset, "
                f"tensor<{m*24}xi32>, tensor<{m*72}xi32>, tensor<{alog.size}xi32>, tensor<{bias.size}xi32>, offset, "
                f"tensor<{m*1536}xi32>, tensor<{onorm.size}xi32>, tensor<{m*1536}xi32>)"
            )
            parts.append(f'  check.file.write.npy value(%y_{sfx}) path("gdp_{nl}_y_{sfx}.npy") mode(always) : tensor<{m*1536}xi32>')
        parts.append("  check.return")
        parts.append("}")

    _run_loom_test(loom_bin, device, "\n".join(parts) + "\n", tmp, "suite_gdp")

    for nl in NLIVES:
        y32 = np.load(tmp / f"gdp_{nl}_y_32.npy").view("<f4").reshape(32, 1536)
        ylo = np.load(tmp / f"gdp_{nl}_y_lo.npy").view("<f4").reshape(16, 1536)
        yhi = np.load(tmp / f"gdp_{nl}_y_hi.npy").view("<f4").reshape(16, 1536)
        _check_2pass_parity("v32c_gdp_fused", y32, ylo, yhi, nl, atol=1e-4, rtol=1e-4)
    print(f"GPU SUITE 4 PASS: @v32c_gdp_fused (16 spans / rows 0..15) matched 2-pass @v16c_gdp_fused across nlive={list(NLIVES)}")


def run_suite_dsa(loom_bin: str, device: str, src: str, tmp: Path, rng: np.random.Generator) -> None:
    """Suite 5: Full @dsa32c_* chain (rows 0..15) vs 2-pass @dsa16c_* across nlive=0,1,16,17,32."""
    pool_pos = 1024  # 16 pages of 64 positions (1 page per resident row 0..15, pos in 0..63 -> short-ctx exact!)
    def patch_pool(code: str) -> str:
        return code.replace(
            "config.get @llm.pool : index",
            f"index.constant {pool_pos} : index",
        )

    parts = [
        _extract_func(src, "kv_map"),
        _extract_func(src, "kv_row"),
        _extract_func(src, "dsa8c_f32_to_sort_key"),
    ]
    for pfx in ("dsa16c", "dsa32c"):
        for suf in ("proj_qnorm", "proj_knorm", "append", "score", "select_k", "scores", "softmax", "value", "merge"):
            parts.append(patch_pool(_extract_kernel(src, f"{pfx}_{suf}")))

    # Paged KV arena for 1 layer (680 B/pos * pool_pos)
    arena_bytes = 680 * pool_pos
    n_arena_i32 = arena_bytes // 4
    k_off = 0
    v_off = 256 * pool_pos
    ic_off = 512 * pool_pos
    # Page table: 16 rows x (40 B header + 16384 * 4 B map)
    blocks = 1048576 // 64
    hdr_bytes = 16 * 40
    tbl = np.zeros(hdr_bytes + 16 * blocks * 4, dtype=np.uint8)
    origs = tbl[:hdr_bytes].view("<i8").reshape(16, 5)
    maps = tbl[hdr_bytes:].view("<i4").reshape(16, blocks)
    origs[:, 4] = hdr_bytes + np.arange(16, dtype="<i8") * blocks * 4
    # Each row r owns page r (positions 0..63 -> physical slots r*64..r*64+63)
    maps[:, 0] = np.arange(16, dtype="<i4")

    # Separate 16-row-header page tables for lo (rows 0..7) and hi (rows 8..15 mapped to 0..7)
    tbl_lo = np.zeros(hdr_bytes + 16 * blocks * 4, dtype=np.uint8)
    tbl_lo[:hdr_bytes].view("<i8").reshape(16, 5)[:, 4] = hdr_bytes + np.arange(16, dtype="<i8") * blocks * 4
    tbl_lo[hdr_bytes:].view("<i4").reshape(16, blocks)[:8, 0] = np.arange(8, dtype="<i4")
    tbl_hi = np.zeros(hdr_bytes + 16 * blocks * 4, dtype=np.uint8)
    tbl_hi[:hdr_bytes].view("<i8").reshape(16, 5)[:, 4] = hdr_bytes + np.arange(16, dtype="<i8") * blocks * 4
    tbl_hi[hdr_bytes:].view("<i4").reshape(16, blocks)[:8, 0] = np.arange(8, 16, dtype="<i4")

    np.save(tmp / "dsa_tbl32.npy", tbl.view("<i4"))
    np.save(tmp / "dsa_tbllo.npy", tbl_lo.view("<i4"))
    np.save(tmp / "dsa_tblhi.npy", tbl_hi.view("<i4"))

    # Pre-populate KV cache pages 0..15 with deterministic random int8 + f16 scales
    arena_init = np.zeros(arena_bytes, dtype=np.uint8)
    arena_init[: 640 * pool_pos] = rng.integers(0, 256, size=640 * pool_pos, dtype=np.uint8)
    sc_slice = rng.uniform(0.005, 0.02, size=20 * pool_pos).astype("<f2").view(np.uint8)
    arena_init[640 * pool_pos :] = sc_slice
    np.save(tmp / "dsa_arena.npy", arena_init.view("<i4"))

    q_in = rng.normal(0.0, 0.4, size=(32, 4096)).astype("<f4")
    k_in = rng.normal(0.0, 0.4, size=(32, 256)).astype("<f4")
    v_in = rng.normal(0.0, 0.4, size=(32, 256)).astype("<f4")
    dk_in = rng.normal(0.0, 0.4, size=(32, 128)).astype("<f4")
    iq_in = rng.normal(0.0, 0.4, size=(32, 512)).astype("<f4")
    iw_in = rng.normal(0.0, 0.4, size=(32, 4)).astype("<f4")
    qnorm_x = rng.normal(0.0, 0.4, size=(32, 3072)).astype("<f4")
    g3072 = _synth_bf16(1, 3072, rng)
    b3072 = _synth_bf16(1, 3072, rng)
    g128 = _synth_bf16(1, 128, rng)
    b128 = _synth_bf16(1, 128, rng)

    for nm, arr in (
        ("q", q_in), ("k", k_in), ("v", v_in), ("dk", dk_in), ("iq", iq_in), ("iw", iw_in), ("qnx", qnorm_x),
    ):
        np.save(tmp / f"dsa_{nm}32.npy", arr.ravel().view("<i4"))
        np.save(tmp / f"dsa_{nm}lo.npy", arr[:16].ravel().view("<i4"))
        np.save(tmp / f"dsa_{nm}hi.npy", arr[16:].ravel().view("<i4"))
    for nm, arr in (("g3072", g3072), ("b3072", b3072), ("g128", g128), ("b128", b128)):
        np.save(tmp / f"dsa_{nm}.npy", arr)

    for nl in NLIVES:
        n_sp = (nl + 1) // 2
        meta32 = np.zeros(4 + 16 * 9, dtype="<i4")
        pm32 = np.zeros(N_V32_PM, dtype="<i4")
        pos32 = np.full(32, -1, dtype="<i4")
        row32 = np.full(32, -1, dtype="<i4")
        meta32[0] = n_sp; pm32[0] = nl; pm32[1] = n_sp
        cur = 0
        for s in range(n_sp):
            ln = min(2, nl - cur)
            st = 20 + (s % 10) * 3  # 20..47 (< 64 -> single page per row!)
            meta32[4 + s * 9 : 4 + (s + 1) * 9] = [ln, st, 0, s, cur, 0, 1, 0, 0]
            pm32[2 + s] = cur; pm32[18 + s] = ln
            for j in range(ln):
                pos32[cur + j] = st + j
                row32[cur + j] = s
            cur += ln
        np.save(tmp / f"dsa_meta32_{nl}.npy", meta32)
        np.save(tmp / f"dsa_pm32_{nl}.npy", pm32)
        np.save(tmp / f"dsa_pos32_{nl}.npy", pos32)
        np.save(tmp / f"dsa_row32_{nl}.npy", row32)

        for sfx, s0, s1 in (("lo", 0, min(n_sp, 8)), ("hi", min(n_sp, 8), n_sp)):
            nsp_h = max(0, s1 - s0)
            m16 = np.zeros(4 + 8 * 9, dtype="<i4")
            p16 = np.zeros(N_V16_PM, dtype="<i4")
            pos16 = np.full(16, -1, dtype="<i4")
            row16 = np.full(16, -1, dtype="<i4")
            m16[0] = nsp_h; p16[1] = nsp_h
            c_h = 0
            for i, s in enumerate(range(s0, s1)):
                ln = int(pm32[18 + s])
                st = int(meta32[4 + s * 9 + 1])
                m16[4 + i * 9 : 4 + (i + 1) * 9] = [ln, st, 0, i, c_h, 0, 1, 0, 0]
                p16[2 + i] = c_h; p16[10 + i] = ln
                for j in range(ln):
                    pos16[c_h + j] = st + j
                    row16[c_h + j] = i
                c_h += ln
            p16[0] = c_h
            np.save(tmp / f"dsa_meta{sfx}_{nl}.npy", m16)
            np.save(tmp / f"dsa_pm{sfx}_{nl}.npy", p16)
            np.save(tmp / f"dsa_pos{sfx}_{nl}.npy", pos16)
            np.save(tmp / f"dsa_row{sfx}_{nl}.npy", row16)

        parts.append(f"check.case public @case_dsa_{nl} {{")
        parts.append(f"  %ko = check.literal value({k_off}) : offset")
        parts.append(f"  %vo = check.literal value({v_off}) : offset")
        parts.append(f"  %io = check.literal value({ic_off}) : offset")
        for nm, arr in (("g3072", g3072), ("b3072", b3072), ("g128", g128), ("b128", b128)):
            parts.append(f'  %{nm} = check.file.read.npy path("{tmp / f"dsa_{nm}.npy"}") : tensor<{arr.size}xi32>')

        for pfx, sfx, m, nmeta, npm, ntbl in (
            ("dsa32c", "32", 32, 4 + 16 * 9, N_V32_PM, tbl.size // 4),
            ("dsa16c", "lo", 16, 4 + 8 * 9, N_V16_PM, tbl_lo.size // 4),
            ("dsa16c", "hi", 16, 4 + 8 * 9, N_V16_PM, tbl_hi.size // 4),
        ):
            parts.append(f'  %tbl_{sfx} = check.file.read.npy path("{tmp / f"dsa_tbl{sfx}.npy"}") : tensor<{ntbl}xi32>')
            parts.append(f'  %ar_{sfx} = check.file.read.npy path("{tmp / "dsa_arena.npy"}") : tensor<{n_arena_i32}xi32>')
            parts.append(f'  %meta_{sfx} = check.file.read.npy path("{tmp / f"dsa_meta{sfx}_{nl}.npy"}") : tensor<{nmeta}xi32>')
            parts.append(f'  %pm_{sfx} = check.file.read.npy path("{tmp / f"dsa_pm{sfx}_{nl}.npy"}") : tensor<{npm}xi32>')
            parts.append(f'  %pos_{sfx} = check.file.read.npy path("{tmp / f"dsa_pos{sfx}_{nl}.npy"}") : tensor<{m}xi32>')
            parts.append(f'  %row_{sfx} = check.file.read.npy path("{tmp / f"dsa_row{sfx}_{nl}.npy"}") : tensor<{m}xi32>')
            for nm, c in (("q", 4096), ("k", 256), ("v", 256), ("dk", 128), ("iq", 512), ("iw", 4), ("qnx", 3072)):
                parts.append(f'  %{nm}_{sfx} = check.file.read.npy path("{tmp / f"dsa_{nm}{sfx}.npy"}") : tensor<{m*c}xi32>')
            parts.append(f"  %qno_{sfx} = check.generate.fill value({SENTINEL_I32}) : tensor<{m*3072}xi32>")
            parts.append(f"  %isc_{sfx} = check.generate.fill value(0) : tensor<{m*1048576}xi32>")
            parts.append(f"  %idx_{sfx} = check.generate.fill value(-1) : tensor<{m*2048}xi32>")
            parts.append(f"  %asc_{sfx} = check.generate.fill value(0) : tensor<{m*16*2048}xi32>")
            parts.append(f"  %apr_{sfx} = check.generate.fill value(0) : tensor<{m*16*2048}xi32>")
            parts.append(f"  %apa_{sfx} = check.generate.fill value(0) : tensor<{m*16*16*256}xi32>")
            parts.append(f"  %out_{sfx} = check.generate.fill value({SENTINEL_I32}) : tensor<{m*4096}xi32>")

            parts.append(f"  kernel.launch @{pfx}_proj_qnorm(%qnx_{sfx}, %g3072, %b3072, %qno_{sfx}, %pm_{sfx}) : (tensor<{m*3072}xi32>, tensor<{g3072.size}xi32>, tensor<{b3072.size}xi32>, tensor<{m*3072}xi32>, tensor<{npm}xi32>)")
            parts.append(f"  kernel.launch @{pfx}_proj_knorm(%tbl_{sfx}, %dk_{sfx}, %g128, %b128, %ar_{sfx}, %io, %pos_{sfx}, %row_{sfx}) : (tensor<{ntbl}xi32>, tensor<{m*128}xi32>, tensor<{g128.size}xi32>, tensor<{b128.size}xi32>, tensor<{n_arena_i32}xi32>, offset, tensor<{m}xi32>, tensor<{m}xi32>)")
            parts.append(f"  kernel.launch @{pfx}_append(%tbl_{sfx}, %pos_{sfx}, %row_{sfx}, %k_{sfx}, %v_{sfx}, %ar_{sfx}, %ko, %vo) : (tensor<{ntbl}xi32>, tensor<{m}xi32>, tensor<{m}xi32>, tensor<{m*256}xi32>, tensor<{m*256}xi32>, tensor<{n_arena_i32}xi32>, offset, offset)")
            parts.append(f"  kernel.launch @{pfx}_score(%tbl_{sfx}, %meta_{sfx}, %pm_{sfx}, %iq_{sfx}, %iw_{sfx}, %ar_{sfx}, %io, %isc_{sfx}) : (tensor<{ntbl}xi32>, tensor<{nmeta}xi32>, tensor<{npm}xi32>, tensor<{m*512}xi32>, tensor<{m*4}xi32>, tensor<{n_arena_i32}xi32>, offset, tensor<{m*1048576}xi32>)")
            parts.append(f"  kernel.launch @{pfx}_select_k(%pos_{sfx}, %isc_{sfx}, %idx_{sfx}, %pm_{sfx}) : (tensor<{m}xi32>, tensor<{m*1048576}xi32>, tensor<{m*2048}xi32>, tensor<{npm}xi32>)")
            parts.append(f"  kernel.launch @{pfx}_scores(%tbl_{sfx}, %pos_{sfx}, %q_{sfx}, %ar_{sfx}, %idx_{sfx}, %asc_{sfx}, %row_{sfx}, %ko, %pm_{sfx}) : (tensor<{ntbl}xi32>, tensor<{m}xi32>, tensor<{m*4096}xi32>, tensor<{n_arena_i32}xi32>, tensor<{m*2048}xi32>, tensor<{m*16*2048}xi32>, tensor<{m}xi32>, offset, tensor<{npm}xi32>)")
            parts.append(f"  kernel.launch @{pfx}_softmax(%asc_{sfx}, %apr_{sfx}, %pm_{sfx}) : (tensor<{m*16*2048}xi32>, tensor<{m*16*2048}xi32>, tensor<{npm}xi32>)")
            parts.append(f"  kernel.launch @{pfx}_value(%tbl_{sfx}, %pos_{sfx}, %apr_{sfx}, %ar_{sfx}, %idx_{sfx}, %apa_{sfx}, %row_{sfx}, %vo, %pm_{sfx}) : (tensor<{ntbl}xi32>, tensor<{m}xi32>, tensor<{m*16*2048}xi32>, tensor<{n_arena_i32}xi32>, tensor<{m*2048}xi32>, tensor<{m*16*16*256}xi32>, tensor<{m}xi32>, offset, tensor<{npm}xi32>)")
            parts.append(f"  kernel.launch @{pfx}_merge(%apa_{sfx}, %out_{sfx}, %pm_{sfx}, %pos_{sfx}) : (tensor<{m*16*16*256}xi32>, tensor<{m*4096}xi32>, tensor<{npm}xi32>, tensor<{m}xi32>)")
            parts.append(f'  check.file.write.npy value(%qno_{sfx}) path("dsa_{nl}_qno_{sfx}.npy") mode(always) : tensor<{m*3072}xi32>')
            parts.append(f'  check.file.write.npy value(%out_{sfx}) path("dsa_{nl}_out_{sfx}.npy") mode(always) : tensor<{m*4096}xi32>')
        parts.append("  check.return")
        parts.append("}")

    _run_loom_test(loom_bin, device, "\n".join(parts) + "\n", tmp, "suite_dsa")

    for nl in NLIVES:
        qno32 = np.load(tmp / f"dsa_{nl}_qno_32.npy").view("<f4").reshape(32, 3072)
        qnolo = np.load(tmp / f"dsa_{nl}_qno_lo.npy").view("<f4").reshape(16, 3072)
        qnohi = np.load(tmp / f"dsa_{nl}_qno_hi.npy").view("<f4").reshape(16, 3072)
        _check_2pass_parity("dsa32c_proj_qnorm", qno32, qnolo, qnohi, nl, atol=1e-5, rtol=1e-5)

        out32 = np.load(tmp / f"dsa_{nl}_out_32.npy").view("<f4").reshape(32, 4096)
        outlo = np.load(tmp / f"dsa_{nl}_out_lo.npy").view("<f4").reshape(16, 4096)
        outhi = np.load(tmp / f"dsa_{nl}_out_hi.npy").view("<f4").reshape(16, 4096)
        _check_2pass_parity("dsa32c_full_chain", out32, outlo, outhi, nl, atol=1e-4, rtol=1e-4)
    print(f"GPU SUITE 5 PASS: full @dsa32c_* chain (rows 0..15) matched 2-pass @dsa16c_* across nlive={list(NLIVES)}")


def run_suite_dsa_long(loom_bin: str, device: str, src: str, tmp: Path, rng: np.random.Generator) -> None:
    """Suite 5B: Paged long-context @dsa32c_* chain across all 16 spans straddling pos 2047/2048 and beyond.

    Exercises real sparse indexer scoring (@dsa32c_score) and radix top-2048 selection (@dsa32c_select_k)
    across multi-page resident rows 0..15, comparing selected top-2048 IDs AND final attention outputs
    against two @dsa16c_* passes (rows 0..7 and rows 8..15).
    """
    shared_pages = 30        # positions 0..1919 (shared prefix)
    priv_pages_per_row = 12  # positions 1920..2687 (unique private pages per row 0..15)
    total_pages = shared_pages + 16 * priv_pages_per_row  # 222 pages
    pool_pos = total_pages * 64  # 14,208 slots (~9.66 MiB arena)

    def patch_pool(code: str) -> str:
        return code.replace(
            "config.get @llm.pool : index",
            f"index.constant {pool_pos} : index",
        )

    parts = [
        _extract_func(src, "kv_map"),
        _extract_func(src, "kv_row"),
        _extract_func(src, "dsa8c_f32_to_sort_key"),
    ]
    for pfx in ("dsa16c", "dsa32c"):
        for suf in ("proj_knorm", "append", "score", "select_k", "scores", "softmax", "value", "merge"):
            parts.append(patch_pool(_extract_kernel(src, f"{pfx}_{suf}")))

    arena_bytes = 680 * pool_pos
    n_arena_i32 = arena_bytes // 4
    k_off = 0
    v_off = 256 * pool_pos
    ic_off = 512 * pool_pos

    blocks = 1048576 // 64
    hdr_bytes = 16 * 40
    tbl = np.zeros(hdr_bytes + 16 * blocks * 4, dtype=np.uint8)
    origs = tbl[:hdr_bytes].view("<i8").reshape(16, 5)
    maps = tbl[hdr_bytes:].view("<i4").reshape(16, blocks)
    origs[:, 4] = hdr_bytes + np.arange(16, dtype="<i8") * blocks * 4
    # Assign non-trivial permuted physical page IDs across shared prefix + private per-row pages
    perm = rng.permutation(total_pages).astype("<i4")
    for r in range(16):
        maps[r, :shared_pages] = perm[:shared_pages]
        p0 = shared_pages + r * priv_pages_per_row
        maps[r, shared_pages : shared_pages + priv_pages_per_row] = perm[p0 : p0 + priv_pages_per_row]

    tbl_lo = np.zeros(hdr_bytes + 16 * blocks * 4, dtype=np.uint8)
    tbl_lo[:hdr_bytes].view("<i8").reshape(16, 5)[:, 4] = hdr_bytes + np.arange(16, dtype="<i8") * blocks * 4
    tbl_lo[hdr_bytes:].view("<i4").reshape(16, blocks)[:8, :] = maps[:8, :]

    tbl_hi = np.zeros(hdr_bytes + 16 * blocks * 4, dtype=np.uint8)
    tbl_hi[:hdr_bytes].view("<i8").reshape(16, 5)[:, 4] = hdr_bytes + np.arange(16, dtype="<i8") * blocks * 4
    tbl_hi[hdr_bytes:].view("<i4").reshape(16, blocks)[:8, :] = maps[8:16, :]

    np.save(tmp / "dsal_tbl32.npy", tbl.view("<i4"))
    np.save(tmp / "dsal_tbllo.npy", tbl_lo.view("<i4"))
    np.save(tmp / "dsal_tblhi.npy", tbl_hi.view("<i4"))

    arena_init = np.zeros(arena_bytes, dtype=np.uint8)
    arena_init[: 640 * pool_pos] = rng.integers(0, 256, size=640 * pool_pos, dtype=np.uint8)
    arena_init[640 * pool_pos :] = rng.uniform(0.005, 0.02, size=20 * pool_pos).astype("<f2").view(np.uint8)
    np.save(tmp / "dsal_arena.npy", arena_init.view("<i4"))

    q_in = rng.normal(0.0, 0.4, size=(32, 4096)).astype("<f4")
    k_in = rng.normal(0.0, 0.4, size=(32, 256)).astype("<f4")
    v_in = rng.normal(0.0, 0.4, size=(32, 256)).astype("<f4")
    dk_in = rng.normal(0.0, 0.4, size=(32, 128)).astype("<f4")
    iq_in = rng.normal(0.0, 0.4, size=(32, 512)).astype("<f4")
    iw_in = rng.normal(0.0, 0.4, size=(32, 4)).astype("<f4")
    g128 = _synth_bf16(1, 128, rng)
    b128 = _synth_bf16(1, 128, rng)

    for nm, arr in (("q", q_in), ("k", k_in), ("v", v_in), ("dk", dk_in), ("iq", iq_in), ("iw", iw_in)):
        np.save(tmp / f"dsal_{nm}32.npy", arr.ravel().view("<i4"))
        np.save(tmp / f"dsal_{nm}lo.npy", arr[:16].ravel().view("<i4"))
        np.save(tmp / f"dsal_{nm}hi.npy", arr[16:].ravel().view("<i4"))
    for nm, arr in (("g128", g128), ("b128", b128)):
        np.save(tmp / f"dsal_{nm}.npy", arr)

    # 16 spans x 2 tokens = 32 live tokens: explicitly test <2048, 2047/2048 straddle, and >2048 on rows 0..7 & 8..15
    starts = [2046, 2047, 2048, 2049, 2050, 2111, 2175, 2240,
              2046, 2047, 2048, 2049, 2112, 2200, 2368, 2558]
    meta32 = np.zeros(4 + 16 * 9, dtype="<i4")
    pm32 = np.zeros(N_V32_PM, dtype="<i4")
    pos32 = np.full(32, -1, dtype="<i4")
    row32 = np.full(32, -1, dtype="<i4")
    meta32[0] = 16; pm32[0] = 32; pm32[1] = 16
    for s, st in enumerate(starts):
        cur = 2 * s
        meta32[4 + s * 9 : 4 + (s + 1) * 9] = [2, st, 0, s, cur, 0, 1, 0, 0]
        pm32[2 + s] = cur; pm32[18 + s] = 2
        pos32[cur] = st; pos32[cur + 1] = st + 1
        row32[cur] = s; row32[cur + 1] = s
    np.save(tmp / "dsal_meta32.npy", meta32)
    np.save(tmp / "dsal_pm32.npy", pm32)
    np.save(tmp / "dsal_pos32.npy", pos32)
    np.save(tmp / "dsal_row32.npy", row32)

    for sfx, s0, s1 in (("lo", 0, 8), ("hi", 8, 16)):
        m16 = np.zeros(4 + 8 * 9, dtype="<i4")
        p16 = np.zeros(N_V16_PM, dtype="<i4")
        pos16 = np.full(16, -1, dtype="<i4")
        row16 = np.full(16, -1, dtype="<i4")
        m16[0] = 8; p16[0] = 16; p16[1] = 8
        for i, s in enumerate(range(s0, s1)):
            st = starts[s]
            cur = 2 * i
            m16[4 + i * 9 : 4 + (i + 1) * 9] = [2, st, 0, i, cur, 0, 1, 0, 0]
            p16[2 + i] = cur; p16[10 + i] = 2
            pos16[cur] = st; pos16[cur + 1] = st + 1
            row16[cur] = i; row16[cur + 1] = i
        np.save(tmp / f"dsal_meta{sfx}.npy", m16)
        np.save(tmp / f"dsal_pm{sfx}.npy", p16)
        np.save(tmp / f"dsal_pos{sfx}.npy", pos16)
        np.save(tmp / f"dsal_row{sfx}.npy", row16)

    parts.append("check.case public @case_dsa_long_16spans {")
    parts.append(f"  %ko = check.literal value({k_off}) : offset")
    parts.append(f"  %vo = check.literal value({v_off}) : offset")
    parts.append(f"  %io = check.literal value({ic_off}) : offset")
    for nm, arr in (("g128", g128), ("b128", b128)):
        parts.append(f'  %{nm} = check.file.read.npy path("{tmp / f"dsal_{nm}.npy"}") : tensor<{arr.size}xi32>')

    for pfx, sfx, m, nmeta, npm, ntbl in (
        ("dsa32c", "32", 32, 4 + 16 * 9, N_V32_PM, tbl.size // 4),
        ("dsa16c", "lo", 16, 4 + 8 * 9, N_V16_PM, tbl_lo.size // 4),
        ("dsa16c", "hi", 16, 4 + 8 * 9, N_V16_PM, tbl_hi.size // 4),
    ):
        parts.append(f'  %tbl_{sfx} = check.file.read.npy path("{tmp / f"dsal_tbl{sfx}.npy"}") : tensor<{ntbl}xi32>')
        parts.append(f'  %ar_{sfx} = check.file.read.npy path("{tmp / "dsal_arena.npy"}") : tensor<{n_arena_i32}xi32>')
        parts.append(f'  %meta_{sfx} = check.file.read.npy path("{tmp / f"dsal_meta{sfx}.npy"}") : tensor<{nmeta}xi32>')
        parts.append(f'  %pm_{sfx} = check.file.read.npy path("{tmp / f"dsal_pm{sfx}.npy"}") : tensor<{npm}xi32>')
        parts.append(f'  %pos_{sfx} = check.file.read.npy path("{tmp / f"dsal_pos{sfx}.npy"}") : tensor<{m}xi32>')
        parts.append(f'  %row_{sfx} = check.file.read.npy path("{tmp / f"dsal_row{sfx}.npy"}") : tensor<{m}xi32>')
        for nm, c in (("q", 4096), ("k", 256), ("v", 256), ("dk", 128), ("iq", 512), ("iw", 4)):
            parts.append(f'  %{nm}_{sfx} = check.file.read.npy path("{tmp / f"dsal_{nm}{sfx}.npy"}") : tensor<{m*c}xi32>')
        parts.append(f"  %isc_{sfx} = check.generate.fill value(0) : tensor<{m*1048576}xi32>")
        parts.append(f"  %idx_{sfx} = check.generate.fill value(-1) : tensor<{m*2048}xi32>")
        parts.append(f"  %asc_{sfx} = check.generate.fill value(0) : tensor<{m*16*2048}xi32>")
        parts.append(f"  %apr_{sfx} = check.generate.fill value(0) : tensor<{m*16*2048}xi32>")
        parts.append(f"  %apa_{sfx} = check.generate.fill value(0) : tensor<{m*16*16*256}xi32>")
        parts.append(f"  %out_{sfx} = check.generate.fill value({SENTINEL_I32}) : tensor<{m*4096}xi32>")

        parts.append(f"  kernel.launch @{pfx}_proj_knorm(%tbl_{sfx}, %dk_{sfx}, %g128, %b128, %ar_{sfx}, %io, %pos_{sfx}, %row_{sfx}) : (tensor<{ntbl}xi32>, tensor<{m*128}xi32>, tensor<{g128.size}xi32>, tensor<{b128.size}xi32>, tensor<{n_arena_i32}xi32>, offset, tensor<{m}xi32>, tensor<{m}xi32>)")
        parts.append(f"  kernel.launch @{pfx}_append(%tbl_{sfx}, %pos_{sfx}, %row_{sfx}, %k_{sfx}, %v_{sfx}, %ar_{sfx}, %ko, %vo) : (tensor<{ntbl}xi32>, tensor<{m}xi32>, tensor<{m}xi32>, tensor<{m*256}xi32>, tensor<{m*256}xi32>, tensor<{n_arena_i32}xi32>, offset, offset)")
        parts.append(f"  kernel.launch @{pfx}_score(%tbl_{sfx}, %meta_{sfx}, %pm_{sfx}, %iq_{sfx}, %iw_{sfx}, %ar_{sfx}, %io, %isc_{sfx}) : (tensor<{ntbl}xi32>, tensor<{nmeta}xi32>, tensor<{npm}xi32>, tensor<{m*512}xi32>, tensor<{m*4}xi32>, tensor<{n_arena_i32}xi32>, offset, tensor<{m*1048576}xi32>)")
        parts.append(f"  kernel.launch @{pfx}_select_k(%pos_{sfx}, %isc_{sfx}, %idx_{sfx}, %pm_{sfx}) : (tensor<{m}xi32>, tensor<{m*1048576}xi32>, tensor<{m*2048}xi32>, tensor<{npm}xi32>)")
        parts.append(f"  kernel.launch @{pfx}_scores(%tbl_{sfx}, %pos_{sfx}, %q_{sfx}, %ar_{sfx}, %idx_{sfx}, %asc_{sfx}, %row_{sfx}, %ko, %pm_{sfx}) : (tensor<{ntbl}xi32>, tensor<{m}xi32>, tensor<{m*4096}xi32>, tensor<{n_arena_i32}xi32>, tensor<{m*2048}xi32>, tensor<{m*16*2048}xi32>, tensor<{m}xi32>, offset, tensor<{npm}xi32>)")
        parts.append(f"  kernel.launch @{pfx}_softmax(%asc_{sfx}, %apr_{sfx}, %pm_{sfx}) : (tensor<{m*16*2048}xi32>, tensor<{m*16*2048}xi32>, tensor<{npm}xi32>)")
        parts.append(f"  kernel.launch @{pfx}_value(%tbl_{sfx}, %pos_{sfx}, %apr_{sfx}, %ar_{sfx}, %idx_{sfx}, %apa_{sfx}, %row_{sfx}, %vo, %pm_{sfx}) : (tensor<{ntbl}xi32>, tensor<{m}xi32>, tensor<{m*16*2048}xi32>, tensor<{n_arena_i32}xi32>, tensor<{m*2048}xi32>, tensor<{m*16*16*256}xi32>, tensor<{m}xi32>, offset, tensor<{npm}xi32>)")
        parts.append(f"  kernel.launch @{pfx}_merge(%apa_{sfx}, %out_{sfx}, %pm_{sfx}, %pos_{sfx}) : (tensor<{m*16*16*256}xi32>, tensor<{m*4096}xi32>, tensor<{npm}xi32>, tensor<{m}xi32>)")
        parts.append(f'  check.file.write.npy value(%idx_{sfx}) path("dsal_idx_{sfx}.npy") mode(always) : tensor<{m*2048}xi32>')
        parts.append(f'  check.file.write.npy value(%out_{sfx}) path("dsal_out_{sfx}.npy") mode(always) : tensor<{m*4096}xi32>')
    parts.append("  check.return")
    parts.append("}")

    _run_loom_test(loom_bin, device, "\n".join(parts) + "\n", tmp, "suite_dsa_long")

    idx32 = np.load(tmp / "dsal_idx_32.npy").reshape(32, 2048)
    idxlo = np.load(tmp / "dsal_idx_lo.npy").reshape(16, 2048)
    idxhi = np.load(tmp / "dsal_idx_hi.npy").reshape(16, 2048)
    idx_ref = np.concatenate([idxlo, idxhi], axis=0)
    assert np.array_equal(idx32, idx_ref), (
        f"dsa32c long-ctx selected IDs mismatch: {(idx32 != idx_ref).sum()} diffs across 32x2048"
    )
    # Prove sparse scoring + top-k selection actually ran on >=2048 tokens (including rows 8..15)
    seq2048 = np.arange(2048, dtype="<i4")
    for t in range(32):
        p = int(pos32[t])
        if p >= 2048:
            assert not np.array_equal(np.sort(idx32[t]), seq2048), (
                f"tok {t} (pos={p}) returned sequential 0..2047 instead of sparse top-k!"
            )
            assert int(idx32[t].max()) >= 2048 and int(idx32[t].max()) <= p, (
                f"tok {t} (pos={p}) max selected id {int(idx32[t].max())} out of [2048, {p}]"
            )
        else:
            assert np.array_equal(idx32[t, : p + 1], np.arange(p + 1, dtype="<i4")), (
                f"tok {t} (pos={p}) short boundary mismatch"
            )

    out32 = np.load(tmp / "dsal_out_32.npy").view("<f4").reshape(32, 4096)
    outlo = np.load(tmp / "dsal_out_lo.npy").view("<f4").reshape(16, 4096)
    outhi = np.load(tmp / "dsal_out_hi.npy").view("<f4").reshape(16, 4096)
    _check_2pass_parity("dsa32c_long_chain", out32, outlo, outhi, 32, atol=1e-4, rtol=1e-4)
    print(
        f"GPU SUITE 5B PASS: paged long-ctx @dsa32c_* (16 spans, pos 2046..2559, rows 0..15) "
        f"bit-exact top-2048 IDs & output parity vs 2-pass @dsa16c_*"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--static-only", action="store_true", help="run static checks only (no GPU)")
    parser.add_argument("--device", default="amdgpu", help="loom-test --device value (default: amdgpu)")
    args = parser.parse_args()

    llm_src = LLM_PATH.read_text()
    prep_src = PREPARE_PATH.read_text()
    ctrl_src = CONTROL_PATH.read_text()
    check_static(llm_src, prep_src, ctrl_src)

    if args.static_only:
        return

    loom_bin = _loom_test_bin()
    rng = np.random.default_rng(17017)
    with tempfile.TemporaryDirectory(prefix="wave17b_v32c_") as td:
        tmp = Path(td)
        run_suite_linears(loom_bin, args.device, llm_src, tmp, rng)
        run_suite_lmhead(loom_bin, args.device, llm_src, tmp, rng)
        run_suite_moe(loom_bin, args.device, llm_src, tmp, rng)
        run_suite_gdp(loom_bin, args.device, llm_src, tmp, rng)
        run_suite_dsa(loom_bin, args.device, llm_src, tmp, rng)
        run_suite_dsa_long(loom_bin, args.device, llm_src, tmp, rng)

    print("ALL WAVE 17B GPU PARITY SUITES PASSED!")


if __name__ == "__main__":
    main()
