"""Check NemoChonk WY prefill, fused GDP prefill, and residual scratch.

Use --baseline old.loom --device amdgpu under the GPU and quiet build gates
to compare synthetic prefill outputs, recurrent states and rollback snapshots.
"""
import argparse
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import tempfile

LLM = Path(__file__).resolve().parents[1] / "programs/Quat3rnion/nemochonk/program/llm.loom"
WY1, WY2, NORM = "wy_wmma_stage1_m", "wy_wmma_stage2_m", "batch_gdp_norm_pack"
CONVS = ("batch_gdp_conv_q_m", "batch_gdp_conv_k_m", "batch_gdp_conv_v_m")
FUSED = "nemo_gdp_pf"

# Compact per-lane arena layout for one GDP layer (multiple of 256 B):
# hq: 3*24*128 f32 (36,864 B), hk: 3*72*128 f32 (110,592 B),
# hv: 3*72*64 f32 (55,296 B), state: 24*64*128 f32 (786,432 B).
HQ_OFF, HK_OFF, HV_OFF, ST_OFF, LANE_BYTES = 0, 36864, 147456, 202752, 989184


def check_graph(src):
    sizes = dict(re.findall(r"(%\w+) = index.constant (\d+) : offset", src))
    calls = re.findall(r"kernel.launch @pp_res_dual_pack\(([^)]+)\)", src)
    stages = re.findall(r"kernel.launch @(" + "|".join((WY1, WY2, NORM)) + r")\(([^)]+)\)", src)
    for path in ("apf", "vpf"):
        packs = [call.split(", ")[9] for call in calls if f"%{path}_" in call]
        assert len(set(packs)) == len(packs) == 28
        for pack in packs:
            assert int(sizes[pack+"b"]) == 4096*3072*2, pack
            assert f"buffer.view {pack}[" not in src
            for op in ("512x3072_2048", "768x3072_2048_bf16"):
                assert src.count(f"kernel.launch @pp_linear_{op}({pack},") == 1
        chain = [(op, args.split(", ")) for op, args in stages if f"%{path}_" in args]
        assert [op for op, _ in chain] == [WY1, WY2, NORM]*32
        for i in range(0, len(chain), 3):
            first, second, norm = [args for _, args in chain[i:i+3]]
            assert second.pop(0) == "%origins"
            assert first == second[:3] + second[4:9]
            assert second[13] == f"%{path}_save_sn" and second[14] == norm[0]
            assert norm[3:5] == [f"%{path}_dense64_x", f"%{path}_tmeta"]
            assert len(norm) == 5 or norm[5:] == ["%metadata" if path == "apf" else "%vpf_meta"]


def _extract_kernel(src, name):
    start = src.index(f'kernel.def export("{name}")')
    return src[start:src.index("\n}", src.index("} launch(", start))+2]


def _inline_const(k, arg, dtype, val, anchor):
    k = k.replace(f", %{arg}: {dtype}", "")
    return k.replace(anchor, f"  %{arg} = index.constant {val} : {dtype}\n{anchor}", 1)


def module(src, tag, tmp, bench):
    import numpy as np

    lines = re.findall(r"^func.def inline @wy_step16\(.*?^}", src, re.M | re.S)
    origins = re.findall(r"^func.def inline @recurrent_base\(.*?^}", src, re.M | re.S)
    lines.extend(origins)
    gdp_alt = re.findall(r"^func.def inline @nemo_gdp_(?:neu|alt)\(.*?^}", src, re.M | re.S)
    lines.extend(gdp_alt)
    for name in (WY1, WY2, NORM):
        k = _extract_kernel(src, name)
        if name == WY2:
            # Use compact independent state and snapshot arrays instead of
            # the server's arena. Keep the same per-lane tensor layout.
            k = k.replace("5744312832 : offset", "786432 : offset")
            k = k.replace("31653888 : offset", "786432 : offset")
            for arg, dtype, val in (("st_off", "offset", 0), ("sn_off", "offset", 0),
                                    ("save_snap", "index", 1), ("baseArg", "index", 0)):
                k = _inline_const(k, arg, dtype, val, "  %off = index.constant")
        lines.append(k)
    lines.append(f"check.case public @{tag}_case {{")
    t = 4096*24
    sizes = dict(meta=40, q=t*64, k=t*192, v=t*96, g=t*4, gate=t*32,
                 weight=24*32, state=4*24*64*128, counts=6)
    if origins:
        table = np.zeros((4, 5), dtype="<i8")
        table[:, 1] = 8704 + np.arange(4)*786432
        np.save(tmp/"origins", table.view("<i4").ravel())
        sizes["origins"] = 40
    for key, size in sizes.items():
        lines.append(f'  %{key} = check.file.read.npy path("{tmp/key}.npy") : tensor<{size}xi32>')
    work = dict(M=256*24*48*24, A=256*24*16*24, gt=t, ge=t*3,
                snap=sizes["state"], out=t*32, pack=t*32)
    for key, size in work.items():
        lines.append(f"  %{key} = check.generate.fill value(0) : tensor<{size}xi32>")
    sizes.update(work)
    norm_args = "out gate weight pack counts meta" if gdp_alt else "out gate weight pack counts"
    for name, args in ((WY1, "meta q k g M A gt ge"),
                       (WY2, "meta q k v g M A gt ge state snap out"),
                       (NORM, norm_args)):
        if origins and name == WY2:
            args = "origins " + args
        values = ", ".join("%"+key for key in args.split())
        types = ", ".join(f"tensor<{sizes[key]}xi32>" for key in args.split())
        lines.append(f"  kernel.launch @{name}({values}) : ({types})")
    if not bench:
        for key in ("state", "snap", "out", "pack"):
            lines.append(f'  check.file.write.npy value(%{key}) path("{tag}_{key}.npy") '
                         f'mode(always) : tensor<{sizes[key]}xi32>')
    lines.extend(["  check.return", "}"])
    if bench:
        lines.append(f"check.benchmark<@{tag}_case> @{tag}_lat {{}}")
    text = "\n".join(lines) + "\n"
    for name in (WY1, WY2, NORM, "wy_step16", "recurrent_base", "nemo_gdp_neu", "nemo_gdp_alt"):
        text = text.replace(name, tag+"_"+name)
    return text


def fused_module(src, tag, tmp, bench, use_fused):
    """Build either the unfused 6-kernel GDP reference or the fused @nemo_gdp_pf candidate."""
    lines = re.findall(r"^func.def inline @recurrent_base\(.*?^}", src, re.M | re.S)
    if use_fused:
        lines.extend(re.findall(r"^func.def inline @nemo_gdp_neu\(.*?^}", src, re.M | re.S))
        for fn in ("nc_gdp_pf16_res_to_vec16", "nc_gdp_pf16_res_to_rhs", "nc_gdp_pf16_decay_exp"):
            lines.extend(re.findall(rf"^func.def inline @{fn}\(.*?^}}", src, re.M | re.S))
        k = _extract_kernel(src, FUSED)
        for arg, val in (("hq_off", HQ_OFF), ("hk_off", HK_OFF), ("hv_off", HV_OFF), ("st_off", ST_OFF)):
            k = _inline_const(k, arg, "offset", val, "  %head_raw =")
        lines.append(k)
    else:
        lines.extend(re.findall(r"^func.def inline @wy_step16\(.*?^}", src, re.M | re.S))
        gdp_alt = re.findall(r"^func.def inline @nemo_gdp_(?:neu|alt)\(.*?^}", src, re.M | re.S)
        for fn in gdp_alt:
            if "@nemo_gdp_alt(" in fn:
                fn = "func.def inline @nemo_gdp_alt(%meta: buffer) -> (i1) {\n  %t = scalar.constant true : i1\n  func.return %t : i1\n}"
            lines.append(fn)
        for name, h_off in zip(CONVS, (HQ_OFF, HK_OFF, HV_OFF)):
            k = _extract_kernel(src, name)
            k = k.replace("31653888 : offset", f"{LANE_BYTES} : offset")
            for arg, dtype, val in (("h_off", "offset", h_off), ("sn_off", "offset", 0), ("save_snap", "index", 0)):
                k = _inline_const(k, arg, dtype, val, "  %o = index.constant")
            # Avoid cross-WG race in unfused conv when a longer span follows a shorter one:
            # read initial history from read-only %arena_in and write updated history to %arena.
            k = k.replace("%arena: buffer,", "%arena_in: buffer, %arena: buffer,", 1)
            k = re.sub(
                r"(%history = buffer\.view %arena\[%ho\] : buffer -> (view<[^>]+>))",
                r"\1\n          %history_in = buffer.view %arena_in[%ho] : buffer -> \2",
                k, count=1,
            )
            k = k.replace(".load %history[", ".load %history_in[")
            lines.append(k)
        for name in (WY1, WY2, NORM):
            k = _extract_kernel(src, name)
            if name == WY2:
                k = k.replace("5744312832 : offset", f"{LANE_BYTES} : offset")
                k = k.replace("31653888 : offset", f"{LANE_BYTES} : offset")
                for arg, dtype, val in (("st_off", "offset", ST_OFF), ("sn_off", "offset", 0),
                                        ("save_snap", "index", 0), ("baseArg", "index", 0)):
                    k = _inline_const(k, arg, dtype, val, "  %off = index.constant")
            lines.append(k)

    lines.append(f"check.case public @{tag}_case {{")
    t = 4096*24
    sizes = dict(
        f_origins=40, f_meta=40, f_q_raw=t*64, f_k_raw=t*192, f_v_raw=t*96,
        f_g=t*4, f_gate=t*32, f_wq=6144, f_wk=18432, f_wv=9216,
        f_weight=768, f_arena=4*(LANE_BYTES//4), f_counts=6,
    )
    if not use_fused:
        sizes["f_arena_in"] = 4*(LANE_BYTES//4)
    for key, size in sizes.items():
        path = tmp / ("f_arena.npy" if key == "f_arena_in" else f"{key}.npy")
        lines.append(f'  %{key} = check.file.read.npy path("{path}") : tensor<{size}xi32>')
    work = dict(f_pack=t*32)
    if not use_fused:
        work.update(f_q=t*64, f_k=t*192, f_v=t*96, f_M=256*24*48*24, f_A=256*24*16*24,
                    f_gt=t, f_ge=t*3, f_snap=4*(LANE_BYTES//4), f_out=t*32)
    for key, size in work.items():
        lines.append(f"  %{key} = check.generate.fill value(0) : tensor<{size}xi32>")
    sizes.update(work)

    if use_fused:
        launches = [(FUSED, "f_origins f_meta f_q_raw f_k_raw f_v_raw f_g f_gate f_wq f_wk f_wv f_weight f_arena f_pack")]
    else:
        norm_args = "f_out f_gate f_weight f_pack f_counts f_meta" if gdp_alt else "f_out f_gate f_weight f_pack f_counts"
        launches = [
            (CONVS[0], "f_origins f_meta f_q_raw f_wq f_arena_in f_arena f_snap f_q"),
            (CONVS[1], "f_origins f_meta f_k_raw f_wk f_arena_in f_arena f_snap f_k"),
            (CONVS[2], "f_origins f_meta f_v_raw f_wv f_arena_in f_arena f_snap f_v"),
            (WY1, "f_meta f_q f_k f_g f_M f_A f_gt f_ge"),
            (WY2, "f_origins f_meta f_q f_k f_v f_g f_M f_A f_gt f_ge f_arena f_snap f_out"),
            (NORM, norm_args),
        ]
    for name, args in launches:
        values = ", ".join("%"+key for key in args.split())
        types = ", ".join(f"tensor<{sizes[key]}xi32>" for key in args.split())
        lines.append(f"  kernel.launch @{name}({values}) : ({types})")
    if not bench:
        for key in ("f_arena", "f_pack"):
            lines.append(f'  check.file.write.npy value(%{key}) path("{tag}_{key}.npy") '
                         f'mode(always) : tensor<{sizes[key]}xi32>')
    lines.extend(["  check.return", "}"])
    if bench:
        lines.append(f"check.benchmark<@{tag}_case> @{tag}_lat {{}}")
    text = "\n".join(lines) + "\n"
    syms = (*CONVS, WY1, WY2, NORM, FUSED, "wy_step16", "recurrent_base",
            "nemo_gdp_neu", "nemo_gdp_alt", "nc_gdp_pf16_res_to_vec16",
            "nc_gdp_pf16_res_to_rhs", "nc_gdp_pf16_decay_exp")
    for name in syms:
        text = text.replace(name, tag+"_"+name)
    return text


def _run_loom(args, ir, tmp, bench):
    tool = "loom-benchmark" if bench else "loom-test"
    cmd = [Path(os.getenv("LOOM_BIN", "")) / tool, "-", f"--device={args.device}",
           "--target=amdgpu:gfx1151", f"--file-output-root={tmp}"]
    if bench:
        cmd += ["--compare=@a_lat,@b_lat", "--measure=dispatch_complete",
                "--interleave=ABABA", "--repetitions=5", "--batch-size=2",
                "--warmup-iterations=3", "--min-time-ms=75", "--input-ring-count=1",
                "--output-format=jsonl"]
    proc = subprocess.run(cmd, input=ir, text=True, stdout=subprocess.PIPE)
    if proc.returncode:
        raise RuntimeError(proc.stdout[-1500:])
    if bench:
        samples = {"A": [], "B": []}
        for event in map(json.loads, proc.stdout.splitlines()):
            if event.get("row") == "benchmark.repetition":
                ns = event["benchmark_result"]["measurement"]["operation_timing_ns"]["p50"]
                samples[event["schedule_token"]].append(ns / 1000)
        return tuple(median(v) for v in samples.values())
    assert json.loads(proc.stdout)["sample_count"] == 2
    return None


def run(args, sources, tmp, spans, bench):
    import numpy as np

    ir = "".join(module(s, tag, tmp, bench) for s, tag in zip(sources, "ab"))
    res = _run_loom(args, ir, tmp, bench)
    if bench:
        a, b = res
        print(f"WY fallback {spans}: {a:.2f} -> {b:.2f} us ({100*(b/a-1):+.1f}%)")
    else:
        for key in ("state", "snap", "out", "pack"):
            a, b = (np.load(tmp / f"{tag}_{key}.npy") for tag in "ab")
            if key != "snap" or any(n < 16 for n in spans):
                assert np.any(a) and np.any(b), key
            np.testing.assert_array_equal(a, b, err_msg=key)
        print("WY fallback", spans, "state, snapshot, FP16 and packed BF16 outputs identical")


def _unpack_bf16_pack(raw_i32, total_tokens):
    import numpy as np

    u16 = raw_i32.view("<u2").reshape(8, 96, 512, 16)
    f32 = (u16.astype("<u4") << 16).view("<f4")
    # (slab=8, slice=96, r_in_slab=512, c=16) -> (4096, 1536)
    out = f32.transpose(0, 2, 1, 3).reshape(4096, 1536)
    return out[:total_tokens]


def run_fused(args, sources, tmp, spans, bench):
    import numpy as np

    ir = fused_module(sources[0], "a", tmp, bench, False) + fused_module(sources[1], "b", tmp, bench, True)
    res = _run_loom(args, ir, tmp, bench)
    if bench:
        a, b = res
        print(f"Fused GDP {spans}: {a:.2f} -> {b:.2f} us ({100*(b/a-1):+.1f}%)")
        return

    a_ar = np.load(tmp / "a_f_arena.npy").view("<f4").reshape(4, LANE_BYTES // 4)
    b_ar = np.load(tmp / "b_f_arena.npy").view("<f4").reshape(4, LANE_BYTES // 4)
    init_ar = np.load(tmp / "f_arena.npy").view("<f4").reshape(4, LANE_BYTES // 4)
    a_pk = _unpack_bf16_pack(np.load(tmp / "a_f_pack.npy"), sum(spans))
    b_pk = _unpack_bf16_pack(np.load(tmp / "b_f_pack.npy"), sum(spans))

    assert np.any(a_pk) and np.any(b_pk), "pack is zero"
    n = len(spans)
    # Inactive lanes must remain untouched.
    if n < 4:
        np.testing.assert_array_equal(b_ar[n:], init_ar[n:], err_msg="inactive lane mutated")

    # Conv1d histories (exact in f32) and recurrent state (f32) on active lanes.
    a_hq, b_hq = a_ar[:n, HQ_OFF//4:HK_OFF//4], b_ar[:n, HQ_OFF//4:HK_OFF//4]
    a_hk, b_hk = a_ar[:n, HK_OFF//4:HV_OFF//4], b_ar[:n, HK_OFF//4:HV_OFF//4]
    a_hv, b_hv = a_ar[:n, HV_OFF//4:ST_OFF//4], b_ar[:n, HV_OFF//4:ST_OFF//4]
    a_st, b_st = a_ar[:n, ST_OFF//4:], b_ar[:n, ST_OFF//4:]
    assert np.any(a_st) and np.any(b_st), "recurrent state is zero"

    # Both paths compute the exact same math; fused uses f16/f32 WMMA tile ordering vs unfused WY.
    conv_max = max(float(np.max(np.abs(a_hq - b_hq))),
                   float(np.max(np.abs(a_hk - b_hk))),
                   float(np.max(np.abs(a_hv - b_hv))))
    st_max = float(np.max(np.abs(a_st - b_st)))
    st_cos = float(np.dot(a_st.ravel(), b_st.ravel()) / (np.linalg.norm(a_st) * np.linalg.norm(b_st)))
    pk_max = float(np.max(np.abs(a_pk - b_pk)))
    pk_cos = float(np.dot(a_pk.ravel(), b_pk.ravel()) / (np.linalg.norm(a_pk) * np.linalg.norm(b_pk)))

    assert np.all(np.isfinite(b_ar)) and np.all(np.isfinite(b_pk)), "non-finite fused output"
    np.testing.assert_allclose(b_hq, a_hq, rtol=1e-4, atol=1e-5, err_msg="hq history mismatch")
    np.testing.assert_allclose(b_hk, a_hk, rtol=1e-4, atol=1e-5, err_msg="hk history mismatch")
    np.testing.assert_allclose(b_hv, a_hv, rtol=1e-4, atol=1e-5, err_msg="hv history mismatch")
    assert st_cos > 0.9999 and st_max < 5e-2, f"state mismatch: cos={st_cos:.6f} max_abs={st_max:.6f}"
    assert pk_cos > 0.9995 and pk_max < 1e-1, f"pack mismatch: cos={pk_cos:.6f} max_abs={pk_max:.6f}"
    print(f"Fused GDP {spans}: conv_max={conv_max:.2e} state(cos={st_cos:.6f}, max={st_max:.2e}) "
          f"pack(cos={pk_cos:.6f}, max={pk_max:.2e}) OK")


def native(args, src, tmp):
    import numpy as np

    rng = np.random.default_rng(71)
    sources = (args.baseline.read_text(), src)
    for key, width in (("q", 128), ("k", 384), ("v", 192), ("gate", 64)):
        data = rng.standard_normal((4096, 24, width), dtype=np.float32)
        np.save(tmp/key, (data * .07).astype("<f2").view("<i4").ravel())
    g = rng.uniform(.1, .9, (4096, 24, 4)).astype("<f4")
    g[:, :, 0] = .98
    np.save(tmp/"g", g.view("<i4").ravel())
    w = rng.uniform(.5, 1.5, 24*64).astype("<f4")
    np.save(tmp/"weight", (w.view("<u4") >> 16).astype("<u2").view("<i4"))
    initial = rng.normal(0, .02, 4*24*64*128).astype("<f4")
    np.save(tmp/"state", initial.view("<i4"))

    # 1. Explicit WY fallback parity on both sides (flags=4 disables fused @nemo_gdp_pf).
    for spans in args.spans:
        meta = np.zeros(40, dtype="<i4")
        meta[0] = len(spans)
        for i, length in enumerate(spans):
            # The first lane resets. Other lanes continue a nonzero state.
            # Set flags=4 on every lane so both sides explicitly run the WY fallback path.
            meta[4+9*i:11+9*i] = [length, 57 if i else 0, 0, i, sum(spans[:i]), 0, 4]
        np.save(tmp/"meta", meta)
        np.save(tmp/"counts", np.array([0, 0, 0, 0, sum(spans), 0], dtype="<i4"))
        run(args, sources, tmp, spans, False)
        if args.bench:
            run(args, sources, tmp, spans, True)

    # 2. Separate fused @nemo_gdp_pf validation against baseline's unfused 6-kernel chain.
    if f'kernel.def export("{FUSED}")' in src:
        table = np.zeros((4, 5), dtype="<i8")
        table[:, 1] = 8704 + np.arange(4)*LANE_BYTES
        np.save(tmp/"f_origins", table.view("<i4").ravel())
        for key, width in (("f_q_raw", 128), ("f_k_raw", 384), ("f_v_raw", 192), ("f_gate", 64)):
            data = rng.standard_normal((4096, 24, width), dtype=np.float32)
            np.save(tmp/key, (data * .07).astype("<f2").view("<i4").ravel())
        np.save(tmp/"f_g", g.view("<i4").ravel())
        for key, n_elem in (("f_wq", 24*128*4), ("f_wk", 72*128*4), ("f_wv", 72*64*4)):
            cw = rng.normal(0, .25, n_elem).astype("<f4")
            np.save(tmp/key, (cw.view("<u4") >> 16).astype("<u2").view("<i4"))
        np.save(tmp/"f_weight", (w.view("<u4") >> 16).astype("<u2").view("<i4"))
        arena_init = rng.normal(0, .02, 4*(LANE_BYTES//4)).astype("<f4")
        np.save(tmp/"f_arena", arena_init.view("<i4"))

        for spans in args.fused_spans:
            if any(length < 32 for length in spans):
                raise ValueError(f"fused spans must all have length >= 32: {spans}")
            meta = np.zeros(40, dtype="<i4")
            meta[0] = len(spans)
            for i, length in enumerate(spans):
                # flags=0 with length >= 32 enables @nemo_gdp_pf on candidate.
                # Lane 0 starts fresh (start=0); lanes 1..3 continue nonzero conv history & state.
                meta[4+9*i:11+9*i] = [length, 57 if i else 0, 0, i, sum(spans[:i]), 0, 0]
            np.save(tmp/"f_meta", meta)
            np.save(tmp/"f_counts", np.array([0, 0, 0, 0, sum(spans), 0], dtype="<i4"))
            run_fused(args, sources, tmp, spans, False)
            if args.bench:
                run_fused(args, sources, tmp, spans, True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=LLM)
    parser.add_argument("--device")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--spans", type=lambda s: list(map(int, s.split(","))), nargs="+",
                        default=[[4096], [4095], [31, 1, 32, 17], [2049, 9, 1023, 1015]])
    parser.add_argument("--fused-spans", type=lambda s: list(map(int, s.split(","))), nargs="+",
                        default=[[4096], [4095], [2048, 2048], [512, 1024, 32, 64]])
    args = parser.parse_args()
    src = args.source.read_text()
    check_graph(src)
    if args.device:
        if not args.baseline:
            parser.error("--device requires --baseline")
        for group in (args.spans, args.fused_spans):
            if any(len(s) > 4 or min(s) < 1 or sum(s) > 4096 for s in group):
                parser.error("use up to four positive span lengths totaling at most 4096")
        with tempfile.TemporaryDirectory() as tmp:
            native(args, src, Path(tmp))
