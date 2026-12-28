#!/usr/bin/env python3
"""Standalone verification & AMDGPU numerical parity test for the v8c Q1K Screened 262K Target LM Head.

Checks:
  1. Static graph, LDS budget, indirect bit-30 fallback, and wiring invariants on
     programs/Quat3rnion/nemochonk/program/llm.loom (always run; no GPU required).
  2. AMDGPU (`gfx1151`) numerical parity via `loom-test --device=amdgpu` on all
     262,144 vocab rows x 3,072 dims x 8 tokens:
       - Runs the real @q1k_mean1 / @q1k_mean2 / @q1k_top_dims / @q1k_table load-time
         kernels on non-zero synthetic Q4_0 weights with 8 planted target rows.
       - Verifies @v8c_q1k_pack_x -> @v8c_q1k_screen_rm -> @v8c_q1k_pick_cands ->
         @v8c_q1k_rescore_exact matches exact FP32 @v8c_q4_linear_262144x3072:
           * 8/8 tokens match exact argmax (and recover the 8 planted non-zero vocab IDs)
           * 0 mismatches (|out - ref| > 1e-4) across every rescored candidate
           * ctrl == [0, 1, 8, 0] and deterministic candidate counts > 0
       - Verifies bit-30 controlled-row fallback (rows_meta[3, 7] = 1 << 30):
           * ctrl == [1, 0, 8, 0]
           * 0 bit-differences across all 8 x 262,144 = 2,097,152 logits vs
             @v8c_q4_linear_262144x3072_wmma

Usage:
  python3 tools/test-v8c-q1k-target-head.py --static-only
  python3 tools/test-v8c-q1k-target-head.py --device amdgpu
  LOOM_BIN=/path/to/loom/bin python3 tools/test-v8c-q1k-target-head.py --device amdgpu
"""

import argparse
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile


LLM_PATH = Path(__file__).resolve().parents[1] / "programs/Quat3rnion/nemochonk/program/llm.loom"

EXPECTED_LDS = {
    "v8c_q1k_pack_x": 0,
    "v8c_q1k_screen_rm": 8832,
    "v8c_q1k_pick_cands": 12304,
    "v8c_q1k_rescore_exact": 16,
    "v8c_q4_linear_262144x3072_wmma_fb": 15360,
}

PLANTED_ROWS = (17, 1029, 31337, 65535, 131071, 199999, 250003, 262140)


def _extract_block(src: str, prefix: str) -> str:
    idx = src.index(prefix)
    end = src.index("\n}\n", idx) + 3
    return src[idx:end]


def _sum_workgroup_lds(k: str) -> int:
    consts = {
        m.group(1): int(m.group(2))
        for m in re.finditer(r"(%\w+)\s*=\s*index\.constant\s+(\d+)\s*:\s*offset", k)
    }
    total = 0
    for m in re.finditer(r"buffer\.alloca<workgroup>[^%\n]*(%\w+)\s*:\s*buffer", k):
        sym = m.group(1)
        assert sym in consts, f"Unresolved LDS constant {sym}"
        total += consts[sym]
    return total


def run_static_checks(src: str) -> None:
    for name, expected_lds in EXPECTED_LDS.items():
        k = _extract_block(src, f'kernel.def export("{name}")')
        got_lds = _sum_workgroup_lds(k)
        assert got_lds == expected_lds, f"@{name} LDS={got_lds} B != expected {expected_lds} B"
        assert got_lds <= 32768, f"@{name} exceeds 32 KiB LDS ({got_lds} B)"

    k_pack = _extract_block(src, 'kernel.def export("v8c_q1k_pack_x")')
    assert "scalar.constant 1073741824 : i32" in k_pack, "Missing bit-30 controlled-row check in @v8c_q1k_pack_x"
    assert "index.constant 521142272 : offset" in k_pack, "Missing @q1k_table dims offset"
    assert "index.constant 521150464 : offset" in k_pack, "Missing @q1k_table mu offset"

    k_scr = _extract_block(src, 'kernel.def export("v8c_q1k_screen_rm")')
    assert "index.constant 452984832 : offset" in k_scr, "Missing @q1k_table sign offset"
    assert "scalar.constant -32.0 : f32" in k_scr, "Missing finite -32.0 background shift"
    assert "vector.mma" in k_scr, "Expected WMMA screen in @v8c_q1k_screen_rm"

    k_pick = _extract_block(src, 'kernel.def export("v8c_q1k_pick_cands")')
    assert "scalar.cmpf oge, %v, %thr_hi : f32" in k_pick, "Pass A must use deterministic thr_hi invariant"
    assert "scalar.addf %thr_hi, %shift32 : f32" in k_pick, "Pass B must use thr_hi + shift32"

    # Verify unconditional v8c LM-head call site and untouched halogen-sampler targets
    for sym in (
        "kernel.launch @v8c_q1k_pack_x(",
        "kernel.launch @v8c_q1k_screen_rm[%v8_q1k_ctrl](",
        "kernel.launch @v8c_q1k_pick_cands[%v8_q1k_ctrl](",
        "kernel.launch @v8c_q1k_rescore_exact[%v8_q1k_ctrl](",
        "kernel.launch @v8c_q4_linear_262144x3072_wmma_fb[%v8_q1k_ctrl](",
        "kernel.launch @nemo_row_maxima[%v8_draws](%v8_draws, %v8_rows_meta, %w1111, %v8_part, %v8_log)",
        "kernel.launch @nemo_select[%v8_draws](%v8_draws, %v8_rows_meta, %v8_part, %v8_log, %v8_preds)",
    ):
        assert src.count(sym) == 1, f"Expected exactly 1 occurrence of {sym!r}, found {src.count(sym)}"

    print(
        "STATIC CHECK PASS: v8c Q1K screened target LM head wired cleanly "
        f"(LDS: screen={EXPECTED_LDS['v8c_q1k_screen_rm']} B, "
        f"pick={EXPECTED_LDS['v8c_q1k_pick_cands']} B, "
        f"rescore={EXPECTED_LDS['v8c_q1k_rescore_exact']} B, "
        f"fb={EXPECTED_LDS['v8c_q4_linear_262144x3072_wmma_fb']} B)"
    )


def _specialize_indirect(b: str, name: str, gx: int, gy: int, th: int) -> str:
    m = re.match(rf'^(kernel\.def export\("{name}"\) @{name})\(%lc_ctrl: buffer\) \{{.*?\n\}} launch\(', b, re.S)
    if not m:
        return b
    hdr = (
        f"{m.group(1)}() {{\n"
        f"  %gx = index.constant {gx} : index\n"
        f"  %gy = index.constant {gy} : index\n"
        f"  %gz = index.constant 1 : index\n"
        f"  %th = index.constant {th} : index\n"
        f"  kernel.launch.config workgroups(%gx, %gy, %gz) workgroup_size(%th, %gz, %gz) : index\n"
        f"}} launch("
    )
    return hdr + b[m.end() :]


HELPER_KERNELS = r'''
kernel.def export("init_synth_x") @init_synth_x() {
  %gx = index.constant 8 : index
  %gy = index.constant 1 : index
  %th = index.constant 256 : index
  kernel.launch.config workgroups(%gx, %gy, %gy) workgroup_size(%th, %gy, %gy) : index
} launch(%x_a: buffer) {
  %o0 = index.constant 0 : offset
  %tok = kernel.workgroup.id<x> : index
  %tid = kernel.workitem.id<x> : index
  %c256 = index.constant 256 : index
  %c3072 = index.constant 3072 : index
  %xv = buffer.view %x_a[%o0] : buffer -> view<8x3072xf32>
  %tok32 = index.cast %tok : index to i32
  %mul1 = scalar.constant 1664525 : i32
  %add1 = scalar.constant 1013904223 : i32
  %sh16 = scalar.constant 16 : i32
  %m255 = scalar.constant 255 : i32
  %c128 = scalar.constant 128 : i32
  %inv = scalar.constant 0.0078125 : f32
  scf.for %j = [%tid to %c3072 step %c256] {
    %jb = index.assume %j [range(%j, 0, 3071)] : index
    %j32 = index.cast %jb : index to i32
    %t1 = scalar.muli %tok32, %mul1 : i32
    %s0 = scalar.addi %t1, %j32 : i32
    %h0 = scalar.muli %s0, %mul1 : i32
    %h1 = scalar.addi %h0, %add1 : i32
    %h2 = scalar.shrui %h1, %sh16 : i32
    %b0 = scalar.andi %h2, %m255 : i32
    %s = scalar.subi %b0, %c128 : i32
    %sf = scalar.sitofp %s : i32 to f32
    %v = scalar.mulf %sf, %inv : f32
    view.store %v, %xv[%tok, %jb] : f32, view<8x3072xf32>
  }
  kernel.return
}

kernel.def export("init_synth_w") @init_synth_w() {
  %gx = index.constant 4096 : index
  %gy = index.constant 1 : index
  %th = index.constant 64 : index
  kernel.launch.config workgroups(%gx, %gy, %gy) workgroup_size(%th, %gy, %gy) : index
} launch(%w_a: buffer, %x_a: buffer) {
  %o0 = index.constant 0 : offset
  %wg = kernel.workgroup.id<x> : index
  %tid = kernel.workitem.id<x> : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c3 = index.constant 3 : index
  %c4 = index.constant 4 : index
  %c48 = index.constant 48 : index
  %c64 = index.constant 64 : index
  %c192 = index.constant 192 : index
  %head = index.constant 100663296 : index
  %row_base = index.mul %wg, %c64 : index
  %row_r = index.add %row_base, %tid : index
  %row = index.assume %row_r [range(%row_r, 0, 262143)] : index
  %row32 = index.cast %row : index to i32

  %w_v = buffer.view %w_a[%o0] : buffer -> view<50331648x8xi8>
  %d_v = buffer.view %w_a[%o0] : buffer -> view<113246208x2xf16>
  %xv = buffer.view %x_a[%o0] : buffer -> view<8x3x2x16x2x4x4xf32>

  %r0 = scalar.constant 17 : i32
  %r1 = scalar.constant 1029 : i32
  %r2 = scalar.constant 31337 : i32
  %r3 = scalar.constant 65535 : i32
  %r4 = scalar.constant 131071 : i32
  %r5 = scalar.constant 199999 : i32
  %r6 = scalar.constant 250003 : i32
  %r7 = scalar.constant 262140 : i32
  %neg1 = scalar.constant -1 : i32
  %i0 = scalar.constant 0 : i32
  %i1 = scalar.constant 1 : i32
  %i2 = scalar.constant 2 : i32
  %i3 = scalar.constant 3 : i32
  %i4 = scalar.constant 4 : i32
  %i5 = scalar.constant 5 : i32
  %i6 = scalar.constant 6 : i32
  %i7 = scalar.constant 7 : i32
  %e0 = scalar.cmpi eq, %row32, %r0 : i32
  %e1 = scalar.cmpi eq, %row32, %r1 : i32
  %e2 = scalar.cmpi eq, %row32, %r2 : i32
  %e3 = scalar.cmpi eq, %row32, %r3 : i32
  %e4 = scalar.cmpi eq, %row32, %r4 : i32
  %e5 = scalar.cmpi eq, %row32, %r5 : i32
  %e6 = scalar.cmpi eq, %row32, %r6 : i32
  %e7 = scalar.cmpi eq, %row32, %r7 : i32
  %m0 = scf.select %e0, %i0, %neg1 : i32
  %m1 = scf.select %e1, %i1, %m0 : i32
  %m2 = scf.select %e2, %i2, %m1 : i32
  %m3 = scf.select %e3, %i3, %m2 : i32
  %m4 = scf.select %e4, %i4, %m3 : i32
  %m5 = scf.select %e5, %i5, %m4 : i32
  %m6 = scf.select %e6, %i6, %m5 : i32
  %ptok = scf.select %e7, %i7, %m6 : i32
  %is_planted = scalar.cmpi sge, %ptok, %i0 : i32

  %sc_bg = scalar.constant 0.015625 : f16
  %sc_pl = scalar.constant 0.0625 : f16
  %sc_use = scf.select %is_planted, %sc_pl, %sc_bg : f16
  %sc2 = vector.splat %sc_use : vector<2xf16>

  %dbase0 = index.mul %row, %c48 : index
  %dbase = index.add %dbase0, %head : index
  scf.for %di = [%c0 to %c48 step %c1] {
    %idx = index.add %dbase, %di : index
    vector.store %sc2, %d_v[%idx, 0] : vector<2xf16>, view<113246208x2xf16>
  }

  %wbase = index.mul %row, %c192 : index
  scf.if %is_planted {
    %ptb = scalar.assume %ptok [range(%ptok, 0, 7)] : i32
    %pti = index.cast %ptb : i32 to index
    %zf = scalar.constant 0.0 : f32
    %c13 = scalar.constant 13 : i8
    %c3_8 = scalar.constant 3 : i8
    %sh4 = scalar.constant 4 : i8
    scf.for %i = [%c0 to %c3 step %c1] {
      %wi_i = index.mul %i, %c64 : index
      scf.for %lane = [%c0 to %c64 step %c1] {
        %blk = index.div %lane, %c4 : index
        %part = index.rem %lane, %c4 : index
        %wi0 = index.add %wbase, %wi_i : index
        %wi = index.add %wi0, %lane : index
        scf.for %sb = [%c0 to %c2 step %c1] {
          %xlo = vector.load %xv[%pti, %i, %sb, %blk, 0, %part, 0] : view<8x3x2x16x2x4x4xf32> -> vector<4xf32>
          %xhi = vector.load %xv[%pti, %i, %sb, %blk, 1, %part, 0] : view<8x3x2x16x2x4x4xf32> -> vector<4xf32>
          %boff = index.mul %sb, %c4 : index
          scf.for %k = [%c0 to %c4 step %c1] {
            %vl = vector.extract %xlo[%k] : vector<4xf32> -> f32
            %vh = vector.extract %xhi[%k] : vector<4xf32> -> f32
            %pl = scalar.cmpf oge, %vl, %zf : f32
            %ph = scalar.cmpf oge, %vh, %zf : f32
            %nl = scf.select %pl, %c13, %c3_8 : i8
            %nh = scf.select %ph, %c13, %c3_8 : i8
            %nhs = scalar.shli %nh, %sh4 : i8
            %byte = scalar.ori %nl, %nhs : i8
            %bidx = index.add %boff, %k : index
            view.store %byte, %w_v[%wi, %bidx] : i8, view<50331648x8xi8>
          }
        }
      }
    }
  } else {
    %mul = scalar.constant 1103515245 : i32
    %add = scalar.constant 12345 : i32
    %sh16 = scalar.constant 16 : i32
    %m255 = scalar.constant 255 : i32
    %s_init = scalar.muli %row32, %mul : i32
    scf.for %wi_off = [%c0 to %c192 step %c1] {
      %wi = index.add %wbase, %wi_off : index
      %wo32 = index.cast %wi_off : index to i32
      %s0 = scalar.addi %s_init, %wo32 : i32
      %h0 = scalar.muli %s0, %mul : i32
      %h1 = scalar.addi %h0, %add : i32
      %b0 = scalar.shrui %h1, %sh16 : i32
      %b1 = scalar.andi %b0, %m255 : i32
      %b8 = scalar.trunci %b1 : i32 to i8
      %v8 = vector.splat %b8 : vector<8xi8>
      vector.store %v8, %w_v[%wi, 0] : vector<8xi8>, view<50331648x8xi8>
    }
  }
  kernel.return
}

kernel.def export("verify_screen_parity") @verify_screen_parity() {
  %gx = index.constant 8 : index
  %gy = index.constant 1 : index
  %th = index.constant 256 : index
  kernel.launch.config workgroups(%gx, %gy, %gy) workgroup_size(%th, %gy, %gy) : index
} launch(%ref_a: buffer, %out_a: buffer, %cids_a: buffer, %ccnt_a: buffer, %res_a: buffer) {
  %o0 = index.constant 0 : offset
  %tok = kernel.workgroup.id<x> : index
  %tid = kernel.workitem.id<x> : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c8 = index.constant 8 : index
  %c16 = index.constant 16 : index
  %c256 = index.constant 256 : index
  %c262144 = index.constant 262144 : index
  %ref = buffer.view %ref_a[%o0] : buffer -> view<8x262144xf32>
  %out = buffer.view %out_a[%o0] : buffer -> view<8x262144xf32>
  %cids = buffer.view %cids_a[%o0] : buffer -> view<8x1536xi32>
  %ccnt = buffer.view %ccnt_a[%o0] : buffer -> view<8xi32>
  %res = buffer.view %res_a[%o0] : buffer -> view<24xi32>

  %lds_sz = index.constant 4096 : offset
  %lds = buffer.alloca<workgroup> align(16) %lds_sz : buffer
  %rv = buffer.view %lds[%o0] : buffer -> view<256xf32>
  %o1k = index.constant 1024 : offset
  %ri = buffer.view %lds[%o1k] : buffer -> view<256xi32>
  %o2k = index.constant 2048 : offset
  %ov = buffer.view %lds[%o2k] : buffer -> view<256xf32>
  %o3k = index.constant 3072 : offset
  %oi = buffer.view %lds[%o3k] : buffer -> view<256xi32>

  %ninf = scalar.constant -3.0e38 : f32
  %z32 = scalar.constant 0 : i32
  %one32 = scalar.constant 1 : i32
  %rm, %rid, %om, %oid = scf.for %i = [%tid to %c262144 step %c256](%a = %ninf : f32, %ai = %z32 : i32, %b = %ninf : f32, %bi = %z32 : i32) -> (f32, i32, f32, i32) {
    %ib = index.assume %i [range(%i, 0, 262143)] : index
    %i32 = index.cast %ib : index to i32
    %vr = view.load %ref[%tok, %ib] : view<8x262144xf32> -> f32
    %vo = view.load %out[%tok, %ib] : view<8x262144xf32> -> f32
    %gr = scalar.cmpf ogt, %vr, %a : f32
    %na = scf.select %gr, %vr, %a : f32
    %nai = scf.select %gr, %i32, %ai : i32
    %go = scalar.cmpf ogt, %vo, %b : f32
    %nb = scf.select %go, %vo, %b : f32
    %nbi = scf.select %go, %i32, %bi : i32
    scf.yield %na, %nai, %nb, %nbi : f32, i32, f32, i32
  }
  view.store %rm, %rv[%tid] : f32, view<256xf32>
  view.store %rid, %ri[%tid] : i32, view<256xi32>
  view.store %om, %ov[%tid] : f32, view<256xf32>
  view.store %oid, %oi[%tid] : i32, view<256xi32>
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)

  %nc = view.load %ccnt[%tok] : view<8xi32> -> i32
  %nc_b = scalar.assume %nc [range(%nc, 0, 1536)] : i32
  %nc_i = index.cast %nc_b : i32 to index
  %eps = scalar.constant 0.0001 : f32
  %bad_l = scf.for %ci = [%tid to %nc_i step %c256](%err = %z32 : i32) -> (i32) {
    %cib = index.assume %ci [range(%ci, 0, 1535)] : index
    %vid32 = view.load %cids[%tok, %cib] : view<8x1536xi32> -> i32
    %vidb = scalar.assume %vid32 [range(%vid32, 0, 262143)] : i32
    %vid = index.cast %vidb : i32 to index
    %vr = view.load %ref[%tok, %vid] : view<8x262144xf32> -> f32
    %vo = view.load %out[%tok, %vid] : view<8x262144xf32> -> f32
    %diff = scalar.subf %vo, %vr : f32
    %ad = scalar.absf %diff : f32
    %bad = scalar.cmpf ogt, %ad, %eps : f32
    %inc = scf.select %bad, %one32, %z32 : i32
    %nerr = scalar.addi %err, %inc : i32
    scf.yield %nerr : i32
  }
  %bad_tot = kernel.workgroup.reduce<addi> %bad_l : i32

  %is0 = index.cmp eq, %tid, %c0 : index
  scf.if %is0 {
    %frm, %frid, %fom, %foid = scf.for %k = [%c0 to %c256 step %c1](%a = %ninf : f32, %ai = %z32 : i32, %b = %ninf : f32, %bi = %z32 : i32) -> (f32, i32, f32, i32) {
      %vr = view.load %rv[%k] : view<256xf32> -> f32
      %ir = view.load %ri[%k] : view<256xi32> -> i32
      %vo = view.load %ov[%k] : view<256xf32> -> f32
      %io = view.load %oi[%k] : view<256xi32> -> i32
      %gr = scalar.cmpf ogt, %vr, %a : f32
      %na = scf.select %gr, %vr, %a : f32
      %nai = scf.select %gr, %ir, %ai : i32
      %go = scalar.cmpf ogt, %vo, %b : f32
      %nb = scf.select %go, %vo, %b : f32
      %nbi = scf.select %go, %io, %bi : i32
      scf.yield %na, %nai, %nb, %nbi : f32, i32, f32, i32
    }
    %same = scalar.cmpi eq, %frid, %foid : i32
    %ok = scf.select %same, %one32, %z32 : i32
    view.store %ok, %res[%tok] : i32, view<24xi32>
    %tok8 = index.add %tok, %c8 : index
    view.store %bad_tot, %res[%tok8] : i32, view<24xi32>
    %tok16 = index.add %tok, %c16 : index
    view.store %foid, %res[%tok16] : i32, view<24xi32>
  }
  kernel.return
}

kernel.def export("set_bit30") @set_bit30() {
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c1, %c1, %c1) : index
} launch(%meta_a: buffer) {
  %o16 = index.constant 16 : offset
  %recs = buffer.view %meta_a[%o16] : buffer -> view<8x9xi32>
  %bit30 = scalar.constant 1073741824 : i32
  view.store %bit30, %recs[3, 7] : i32, view<8x9xi32>
  kernel.return
}

kernel.def export("verify_fb_exact") @verify_fb_exact() {
  %gx = index.constant 8 : index
  %gy = index.constant 1 : index
  %th = index.constant 256 : index
  kernel.launch.config workgroups(%gx, %gy, %gy) workgroup_size(%th, %gy, %gy) : index
} launch(%ref_a: buffer, %out_a: buffer, %res_a: buffer) {
  %o0 = index.constant 0 : offset
  %tok = kernel.workgroup.id<x> : index
  %tid = kernel.workitem.id<x> : index
  %c0 = index.constant 0 : index
  %c256 = index.constant 256 : index
  %c262144 = index.constant 262144 : index
  %ref = buffer.view %ref_a[%o0] : buffer -> view<8x262144xi32>
  %out = buffer.view %out_a[%o0] : buffer -> view<8x262144xi32>
  %res = buffer.view %res_a[%o0] : buffer -> view<8xi32>
  %z32 = scalar.constant 0 : i32
  %one32 = scalar.constant 1 : i32
  %diff_l = scf.for %i = [%tid to %c262144 step %c256](%d = %z32 : i32) -> (i32) {
    %ib = index.assume %i [range(%i, 0, 262143)] : index
    %a = view.load %ref[%tok, %ib] : view<8x262144xi32> -> i32
    %b = view.load %out[%tok, %ib] : view<8x262144xi32> -> i32
    %ne = scalar.cmpi ne, %a, %b : i32
    %inc = scf.select %ne, %one32, %z32 : i32
    %nd = scalar.addi %d, %inc : i32
    scf.yield %nd : i32
  }
  %tot = kernel.workgroup.reduce<addi> %diff_l : i32
  %is0 = index.cmp eq, %tid, %c0 : index
  scf.if %is0 {
    view.store %tot, %res[%tok] : i32, view<8xi32>
  }
  kernel.return
}
'''

TESTS = r'''
check.case public @test_v8c_q1k_screen_parity {
  %x = check.generate.fill value(0) : tensor<24576xi32>
  %w = check.generate.fill value(0) : tensor<130290688xi32>
  %pm = check.generate.fill value(8) : tensor<16xi32>
  %meta = check.generate.fill value(0) : tensor<76xi32>
  %xp = check.generate.fill value(0) : tensor<8192xi32>
  %md = check.generate.fill value(0) : tensor<8xi32>
  %ctrl = check.generate.fill value(0) : tensor<4xi32>
  %cmax = check.generate.fill value(0) : tensor<16384xi32>
  %cid = check.generate.fill value(0) : tensor<16384xi32>
  %cids = check.generate.fill value(0) : tensor<12288xi32>
  %ccnt = check.generate.fill value(0) : tensor<8xi32>
  %ref = check.generate.fill value(0) : tensor<2097152xi32>
  %out = check.generate.fill value(0) : tensor<2097152xi32>
  %res = check.generate.fill value(0) : tensor<24xi32>

  kernel.launch @init_synth_x(%x) : (tensor<24576xi32>)
  kernel.launch @init_synth_w(%w, %x) : (tensor<130290688xi32>, tensor<24576xi32>)
  kernel.launch @q1k_mean1(%w) : (tensor<130290688xi32>)
  kernel.launch @q1k_mean2(%w) : (tensor<130290688xi32>)
  kernel.launch @q1k_top_dims(%w) : (tensor<130290688xi32>)
  kernel.launch @q1k_table(%w) : (tensor<130290688xi32>)

  kernel.launch @v8c_q4_linear_262144x3072(%x, %w, %pm, %ref) : (tensor<24576xi32>, tensor<130290688xi32>, tensor<16xi32>, tensor<2097152xi32>)

  kernel.launch @v8c_q1k_pack_x(%x, %w, %pm, %meta, %xp, %md, %ctrl) : (tensor<24576xi32>, tensor<130290688xi32>, tensor<16xi32>, tensor<76xi32>, tensor<8192xi32>, tensor<8xi32>, tensor<4xi32>)
  kernel.launch @v8c_q1k_screen_rm(%xp, %md, %w, %out, %cmax, %cid) : (tensor<8192xi32>, tensor<8xi32>, tensor<130290688xi32>, tensor<2097152xi32>, tensor<16384xi32>, tensor<16384xi32>)
  kernel.launch @v8c_q1k_pick_cands(%cmax, %cid, %out, %cids, %ccnt) : (tensor<16384xi32>, tensor<16384xi32>, tensor<2097152xi32>, tensor<12288xi32>, tensor<8xi32>)
  kernel.launch @v8c_q1k_rescore_exact(%x, %w, %cids, %ccnt, %out) : (tensor<24576xi32>, tensor<130290688xi32>, tensor<12288xi32>, tensor<8xi32>, tensor<2097152xi32>)

  kernel.launch @verify_screen_parity(%ref, %out, %cids, %ccnt, %res) : (tensor<2097152xi32>, tensor<2097152xi32>, tensor<12288xi32>, tensor<8xi32>, tensor<24xi32>)

  check.file.write.npy value(%res) path("q1k_par_res.npy") mode(always) : tensor<24xi32>
  check.file.write.npy value(%ctrl) path("q1k_par_ctrl.npy") mode(always) : tensor<4xi32>
  check.file.write.npy value(%ccnt) path("q1k_par_ccnt.npy") mode(always) : tensor<8xi32>
  check.return
}

check.case public @test_v8c_q1k_fallback_bit30 {
  %x = check.generate.fill value(0) : tensor<24576xi32>
  %w = check.generate.fill value(0) : tensor<130290688xi32>
  %pm = check.generate.fill value(8) : tensor<16xi32>
  %meta = check.generate.fill value(0) : tensor<76xi32>
  %xp = check.generate.fill value(0) : tensor<8192xi32>
  %md = check.generate.fill value(0) : tensor<8xi32>
  %ctrl = check.generate.fill value(0) : tensor<4xi32>
  %ref = check.generate.fill value(0) : tensor<2097152xi32>
  %out = check.generate.fill value(0) : tensor<2097152xi32>
  %res = check.generate.fill value(0) : tensor<8xi32>

  kernel.launch @init_synth_x(%x) : (tensor<24576xi32>)
  kernel.launch @init_synth_w(%w, %x) : (tensor<130290688xi32>, tensor<24576xi32>)
  kernel.launch @set_bit30(%meta) : (tensor<76xi32>)

  kernel.launch @v8c_q4_linear_262144x3072_wmma(%x, %w, %pm, %ref) : (tensor<24576xi32>, tensor<130290688xi32>, tensor<16xi32>, tensor<2097152xi32>)
  kernel.launch @v8c_q1k_pack_x(%x, %w, %pm, %meta, %xp, %md, %ctrl) : (tensor<24576xi32>, tensor<130290688xi32>, tensor<16xi32>, tensor<76xi32>, tensor<8192xi32>, tensor<8xi32>, tensor<4xi32>)
  kernel.launch @v8c_q4_linear_262144x3072_wmma_fb(%x, %w, %pm, %out) : (tensor<24576xi32>, tensor<130290688xi32>, tensor<16xi32>, tensor<2097152xi32>)

  kernel.launch @verify_fb_exact(%ref, %out, %res) : (tensor<2097152xi32>, tensor<2097152xi32>, tensor<8xi32>)

  check.file.write.npy value(%res) path("q1k_fb_res.npy") mode(always) : tensor<8xi32>
  check.file.write.npy value(%ctrl) path("q1k_fb_ctrl.npy") mode(always) : tensor<4xi32>
  check.return
}
'''


def _read_npy_i32(path: Path) -> tuple[int, ...]:
    raw = path.read_bytes()
    assert raw[:6] == b"\x93NUMPY"
    hdr_len = struct.unpack("<H", raw[8:10])[0]
    body = raw[10 + hdr_len :]
    return struct.unpack(f"<{len(body) // 4}i", body)


def run_gpu_parity(src: str, device: str) -> None:
    loom_bin = os.environ.get("LOOM_BIN")
    loom_test = Path(loom_bin) / "loom-test" if loom_bin else Path(shutil.which("loom-test") or "")
    if not loom_test.is_file():
        raise FileNotFoundError("loom-test not found (set LOOM_BIN or add loom-test to PATH)")

    blocks = [
        _extract_block(src, 'func.def inline @q1k_w('),
        _extract_block(src, 'kernel.def target(@qt_km_dec_w32) export("q1k_mean1")'),
        _extract_block(src, 'kernel.def target(@qt_km_dec_w32) export("q1k_mean2")'),
        _extract_block(src, 'kernel.def target(@qt_km_dec_w32) export("q1k_top_dims")'),
        _extract_block(src, 'func.def inline @q1k_block_dims('),
        _extract_block(src, 'kernel.def target(@qt_km_dec_w32) export("q1k_table")'),
        _extract_block(src, 'kernel.def export("v8c_q4_linear_262144x3072")'),
        _extract_block(src, 'kernel.def export("v8c_q4_linear_262144x3072_wmma")'),
        _extract_block(src, 'kernel.def export("v8c_q4_linear_262144x3072_wmma_fb")'),
        _extract_block(src, 'kernel.def export("v8c_q1k_pack_x")'),
        _extract_block(src, 'kernel.def export("v8c_q1k_screen_rm")'),
        _extract_block(src, 'kernel.def export("v8c_q1k_pick_cands")'),
        _extract_block(src, 'kernel.def export("v8c_q1k_rescore_exact")'),
    ]
    blocks = [b.replace("target(@qt_km_dec_w32) ", "") for b in blocks]
    blocks = [
        _specialize_indirect(
            _specialize_indirect(
                _specialize_indirect(
                    _specialize_indirect(b, "v8c_q1k_screen_rm", 2048, 1, 256),
                    "v8c_q1k_pick_cands", 8, 1, 256,
                ),
                "v8c_q1k_rescore_exact", 768, 8, 128,
            ),
            "v8c_q4_linear_262144x3072_wmma_fb", 8192, 1, 128,
        )
        for b in blocks
    ]

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        loom_file = tmp / "test_v8c_q1k_target_head.loom"
        loom_file.write_text("\n\n".join(blocks + [HELPER_KERNELS, TESTS]) + "\n", encoding="utf-8")
        subprocess.run(
            [str(loom_test), f"--device={device}", f"--file-output-root={tmp}", str(loom_file)],
            check=True,
        )
        par_res = _read_npy_i32(tmp / "q1k_par_res.npy")
        par_ctrl = _read_npy_i32(tmp / "q1k_par_ctrl.npy")
        par_ccnt = _read_npy_i32(tmp / "q1k_par_ccnt.npy")
        fb_res = _read_npy_i32(tmp / "q1k_fb_res.npy")
        fb_ctrl = _read_npy_i32(tmp / "q1k_fb_ctrl.npy")

        argmax_ok = par_res[:8]
        rescore_errs = par_res[8:16]
        argmax_ids = par_res[16:24]
        assert argmax_ok == (1,) * 8, f"Argmax mismatch: {argmax_ok}"
        assert rescore_errs == (0,) * 8, f"Rescore >1e-4 errors: {rescore_errs}"
        assert argmax_ids == PLANTED_ROWS, f"Expected planted IDs {PLANTED_ROWS}, got {argmax_ids}"
        assert par_ctrl == (0, 1, 8, 0), f"Unexpected screen ctrl: {par_ctrl}"
        assert all(c > 0 for c in par_ccnt), f"Empty candidate counts: {par_ccnt}"
        assert fb_res == (0,) * 8, f"Bit-30 fallback bit diffs: {fb_res}"
        assert fb_ctrl == (1, 0, 8, 0), f"Unexpected fallback ctrl: {fb_ctrl}"

        print(
            f"GPU PARITY PASS ({device}): 8/8 exact argmax {argmax_ids}, "
            f"0 rescore diffs across {sum(par_ccnt)} candidates {par_ccnt}, "
            f"0/2,097,152 bit-30 fallback diffs"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--static-only", action="store_true")
    ap.add_argument("--device", default="amdgpu")
    args = ap.parse_args()
    src = LLM_PATH.read_text(encoding="utf-8")
    run_static_checks(src)
    if not args.static_only:
        run_gpu_parity(src, args.device)


if __name__ == "__main__":
    main()
