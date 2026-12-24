"""Check NemoChonk WY prefill and residual scratch.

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


def module(src, tag, tmp, bench):
    import numpy as np

    lines = re.findall(r"^func.def inline @wy_step16\(.*?^}", src, re.M | re.S)
    origins = re.findall(r"^func.def inline @recurrent_base\(.*?^}", src, re.M | re.S)
    lines.extend(origins)
    gdp_alt = re.findall(r"^func.def inline @nemo_gdp_(?:neu|alt)\(.*?^}", src, re.M | re.S)
    lines.extend(gdp_alt)
    for name in (WY1, WY2, NORM):
        start = src.index(f'kernel.def export("{name}")')
        k = src[start:src.index("\n}", src.index("} launch(", start))+2]
        if name == WY2:
            # Use compact independent state and snapshot arrays instead of
            # the server's arena. Keep the same per-lane tensor layout.
            k = k.replace("5744312832 : offset", "786432 : offset")
            k = k.replace("31653888 : offset", "786432 : offset")
            for arg, dtype, val in (("st_off", "offset", 0), ("sn_off", "offset", 0),
                                    ("save_snap", "index", 1), ("baseArg", "index", 0)):
                k = k.replace(f", %{arg}: {dtype}", "")
                k = k.replace("  %off = index.constant",
                              f"  %{arg} = index.constant {val} : {dtype}\n  %off = index.constant", 1)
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


def run(args, sources, tmp, spans, bench):
    import numpy as np

    tool = "loom-benchmark" if bench else "loom-test"
    cmd = [Path(os.getenv("LOOM_BIN", "")) / tool, "-", f"--device={args.device}",
           "--target=amdgpu:gfx1151", f"--file-output-root={tmp}"]
    if bench:
        cmd += ["--compare=@a_lat,@b_lat", "--measure=dispatch_complete",
                "--interleave=ABABA", "--repetitions=5", "--batch-size=2",
                "--warmup-iterations=3", "--min-time-ms=75", "--input-ring-count=1",
                "--output-format=jsonl"]
    ir = "".join(module(s, tag, tmp, bench) for s, tag in zip(sources, "ab"))
    proc = subprocess.run(cmd, input=ir, text=True, stdout=subprocess.PIPE)
    if proc.returncode:
        raise RuntimeError(proc.stdout[-1500:])
    if bench:
        samples = {"A": [], "B": []}
        for event in map(json.loads, proc.stdout.splitlines()):
            if event.get("row") == "benchmark.repetition":
                ns = event["benchmark_result"]["measurement"]["operation_timing_ns"]["p50"]
                samples[event["schedule_token"]].append(ns / 1000)
        a, b = (median(v) for v in samples.values())
        print(f"{spans}: {a:.2f} -> {b:.2f} us ({100*(b/a-1):+.1f}%)")
    else:
        assert json.loads(proc.stdout)["sample_count"] == 2
        for key in ("state", "snap", "out", "pack"):
            a, b = (np.load(tmp / f"{tag}_{key}.npy") for tag in "ab")
            if key != "snap" or any(n < 16 for n in spans[1:]):
                assert np.any(a), key
            np.testing.assert_array_equal(a, b, err_msg=key)
        print(spans, "state, snapshot, FP16 and packed BF16 outputs identical")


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
    for spans in args.spans:
        meta = np.zeros(40, dtype="<i4")
        meta[0] = len(spans)
        for i, length in enumerate(spans):
            # The first lane resets. Other lanes continue a nonzero state.
            meta[4+9*i:11+9*i] = [length, 57 if i else 0, 0, i, sum(spans[:i]), 0, 4 if i else 0]
        np.save(tmp/"meta", meta)
        np.save(tmp/"counts", np.array([0, 0, 0, 0, sum(spans), 0], dtype="<i4"))
        run(args, sources, tmp, spans, False)
        if args.bench:
            run(args, sources, tmp, spans, True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=LLM)
    parser.add_argument("--device")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--spans", type=lambda s: list(map(int, s.split(","))), nargs="+",
                        default=[[4096], [4095], [31, 1, 32, 17], [2049, 9, 1023, 1015]])
    args = parser.parse_args()
    src = args.source.read_text()
    check_graph(src)
    if args.device:
        if not args.baseline:
            parser.error("--device requires --baseline")
        if any(len(s) > 4 or min(s) < 1 or sum(s) > 4096 for s in args.spans):
            parser.error("use up to four positive span lengths totaling at most 4096")
        with tempfile.TemporaryDirectory() as tmp:
            native(args, src, Path(tmp))
