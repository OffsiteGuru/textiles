"""Check NemoChonk's exported prefill MoE chain.

For a gfx1151 comparison, pass --device amdgpu --baseline old.loom and
--parameter PATH to the prepared, coalesced parameter directory. Use the
GPU and quiet build gates. Only the projections use real checkpoint data;
the route and latent fixtures are synthetic. No server is needed.
"""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np


LLM = Path(__file__).resolve().parents[1] / "programs/Quat3rnion/nemochonk/program/llm.loom"


def chain(src, prefix):
    calls = re.findall(r"kernel.launch @pp_moe_(\w+)\(([^)]+)\)", src)
    return [(op, args.split(", ")) for op, args in calls
            if op != "round" and f"%{prefix}_" in args]


def check_graph(src):
    sizes = dict(re.findall(r"(%\w+) = index.constant (\d+) : offset", src))
    for prefix in ("apf", "vpf"):
        calls = chain(src, prefix)
        stages = ["route", "hist", "sort", "scatter", "w1", "w2", "mix_norm_pack"]
        assert [op for op, _ in calls] == stages * 28, f"{prefix}: incomplete MoE pipeline"
        for i in range(0, len(calls), len(stages)):
            route, hist, sort, scatter, up, down, mix = [args for _, args in calls[i:i+len(stages)]]
            assert hist == scatter == [route[2], up[3], mix[-1]]
            assert sort == [up[3]] and down[3] == up[3]
            assert down[0] == up[-1] and mix[:2] == [down[-1], route[3]]
            assert int(sizes[up[3]+"_bytes"]) == (832*4 + 40960 + 512 + 40*512)*4
            assert int(sizes[up[-1]+"b"]) == 40960*4096*2
            assert int(sizes[down[-1]+"b"]) == 40960*768*2


def weights(directory, tmp):
    for path in sorted(directory.glob("layers_*.safetensors")):
        with path.open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(length))
        prefix = "layers.5.experts.ALL."
        if prefix + "w1.weight" not in header:
            continue
        for stage in (1, 2):
            for name, suffix in (("w", ""), ("s", "_scale")):
                lo, hi = header[f"{prefix}w{stage}.weight{suffix}"]["data_offsets"]
                data = np.memmap(path, mode="r", dtype="<i4", offset=8+length+lo,
                                 shape=((hi-lo)//4,))
                np.save(tmp / f"{name}{stage}.npy", data)
        return
    raise ValueError("Missing layer 5")


def module(src, tag, tmp, benchmark):
    calls = chain(src, "apf")
    steps = calls[1:next(i for i, (name, _) in enumerate(calls) if name == "mix_norm_pack")+1]
    perm = steps[0][1][1]
    size = int(re.search(perm + r"_bytes = index.constant (\d+)", src)[1]) // 4
    shapes = dict(ids=40960, perm=size, meta=6, x=4096*768//2, w1=805306368//4,
                  s1=50331648//4, mid=335544320//4, w2=805306368//4, s2=50331648//4,
                  y=62914560//4, coeff=40960, norm=384, out=4096*768//2)
    names = {"hist": "ids perm meta", "sort": "perm" if len(steps)>4 else "ids perm meta",
             "scatter": "ids perm meta", "w1": "x w1 s1 perm mid",
             "w2": "mid w2 s2 perm y", "mix_norm_pack": "y coeff norm out meta"}
    lines = re.findall(r"^func.def inline @pp_moe_.*?^}", src, re.M | re.S)
    for op, _ in steps:
        symbol = "pp_moe_" + op
        start = src.index(f'kernel.def export("{symbol}")')
        lines.append(src[start:src.index("\n}", src.index("} launch(", start))+2])
    lines.append(f"check.case public @{tag}_case {{")
    for name, n in shapes.items():
        init = ("check.generate.fill value(-1)" if name in ("perm", "mid", "y", "out")
                else f'check.file.read.npy path("{tmp / name}.npy")')
        lines.append(f"  %{name} = {init} : tensor<{n}xi32>")
    for op, _ in steps:
        keys = names[op].split()
        values = ", ".join("%"+key for key in keys)
        types = ", ".join(f"tensor<{shapes[key]}xi32>" for key in keys)
        lines.append(f"  kernel.launch @pp_moe_{op}({values}) : ({types})")
    if not benchmark:
        for key in ("perm", "y", "out"):
            lines.append(f'  check.file.write.npy value(%{key}) path("{tag}_{key}.npy") '
                         f'mode(always) : tensor<{shapes[key]}xi32>')
    lines.extend(["  check.return", "}"])
    if benchmark:
        lines.append(f"check.benchmark<@{tag}_case> @{tag}_lat {{}}")
    return "\n".join(lines).replace("pp_moe_", tag + "_pp_moe_") + "\n"


def run(args, tmp):
    rng = np.random.default_rng(71)
    weights(args.parameter, tmp)
    for name, shape in (("x", (4096, 768)), ("norm", (768,))):
        bf = (rng.normal(size=shape).astype("<f4").view("<u4") >> 16).astype("<u2")
        np.save(tmp / name, bf.view("<i4").ravel())
    np.save(tmp / "coeff", rng.uniform(.01, .2, 40960).astype("<f4").view("<i4"))
    arms = [("a", args.baseline.read_text()), ("b", args.source.read_text())]
    for n in args.rows:
        ids = np.full(40960, -1, dtype="<i4")
        # Include hot experts, empty experts, and many partial panels.
        probabilities = np.linspace(0, 1, 512)**2
        probabilities /= probabilities.sum()
        if args.routing == "hot":
            ids[:10*n] = np.tile(np.arange(502, 512), n)
        else:
            p = probabilities if args.routing == "skew" else None
            ids[:10*n] = np.array([rng.choice(512, 10, replace=False, p=p)
                                   for _ in range(n)]).ravel()
        np.save(tmp / "ids", ids)
        np.save(tmp / "meta", np.array([0, 0, 0, 0, n, 0], dtype="<i4"))
        for bench in ([False, True] if args.bench else [False]):
            tool = "loom-benchmark" if bench else "loom-test"
            exe = Path(os.environ["LOOM_BIN"]) / tool if "LOOM_BIN" in os.environ else tool
            cmd = [exe, "-", f"--device={args.device}", "--target=amdgpu:gfx1151",
                   f"--file-output-root={tmp}"]
            if bench:
                cmd += ["--compare=@a_lat,@b_lat", "--measure=dispatch_complete",
                        "--interleave=ABABA", "--repetitions=5", "--batch-size=2",
                        "--warmup-iterations=2", "--min-time-ms=70", "--input-ring-count=1",
                        "--output-format=jsonl"]
            ir = "".join(module(src, tag, tmp, bench) for tag, src in arms)
            result = subprocess.run(cmd, input=ir, text=True, stdout=subprocess.PIPE)
            if result.returncode:
                raise RuntimeError(result.stdout[-1800:])
            if bench:
                samples = {"A": [], "B": []}
                for row in map(json.loads, result.stdout.splitlines()):
                    if row.get("row") == "benchmark.repetition":
                        ns = row["benchmark_result"]["measurement"]["operation_timing_ns"]["p50"]
                        samples[row["schedule_token"]].append(ns/1e6)
                assert [len(v) for v in samples.values()] == [6, 5]
                print("layer ms", samples)
                continue
            assert json.loads(result.stdout)["sample_count"] == 2
            p = np.load(tmp / "b_perm.npy")
            panels = p[:832*4].reshape(-1, 4)
            routes = p[832*4:832*4+10*n]
            np.testing.assert_array_equal(np.sort(routes), np.arange(10*n))
            counts = np.bincount(ids[:10*n], minlength=512)
            assert np.count_nonzero(panels[:, 2]) == sum((counts+127)//128)
            cursor = 0
            for expert, start, count, _ in panels:
                if count:
                    assert start == cursor and 0 < count <= 128
                    assert np.all(ids[routes[start:start+count]] == expert)
                    cursor += count
            assert cursor == 10*n
            for key in ("y", "out"):
                a, b = (np.load(tmp / f"{tag}_{key}.npy") for tag in "ab")
                assert np.any(a != -1) and np.any(a != 0)
                np.testing.assert_array_equal(a, b)
            print(n, "rows: route, BF16 projection and packed output match", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=LLM)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--parameter", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--rows", type=int, nargs="+", default=[9, 129, 4096])
    parser.add_argument("--routing", choices=("hot", "uniform", "skew"), default="skew")
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()
    check_graph(args.source.read_text())
    if args.device:
        if not args.parameter or not args.baseline or not all(1 <= n <= 4096 for n in args.rows):
            parser.error("Supply --baseline, --parameter and row counts in 1..4096")
        with tempfile.TemporaryDirectory() as root:
            run(args, Path(root))
