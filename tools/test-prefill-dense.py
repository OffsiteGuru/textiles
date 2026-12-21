"""Validate dense prefill coverage. Use --baseline p2.loom --device amdgpu
under the GPU and quiet build gates for byte comparisons on synthetic inputs.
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
PROJECTIONS = {
    "pp_linear_512x3072_2048": 28,
    "pp_linear_768x3072_2048_bf16": 28,
    "pp_linear_3072x12288_2048": 4,
}


def kernel(src, name):
    start = src.index(f'kernel.def export("{name}")')
    return src[start:src.index("\n}", src.index("} launch(", start))+2]


def constants(text):
    return {key: int(value) for key, value in
            re.findall(r"%(\w+) = index.constant (\d+) : index", text)}


def check_tiles(k, columns):
    # Both schedules have the same launch grid. A short schedule only needs
    # to cover its cutoff; a long schedule must cover the entire chunk.
    head, schedules = k.split("  scf.if %short {")
    limit = int(re.search(r"%limit = scalar.constant (\d+) : i32", head)[1])
    short, long = schedules.split("\n  } else {")
    groups = constants(head)["gx"]
    for body, rows in ((short, limit), (long, 4096)):
        c = constants(body)
        assert c["bm"] == 2*c["wm"] and c["bn"] == 2*c["wn"]
        assert columns % (c["sw"]*c["bn"]) == 0
        assert c["span"]*c["bn"] == columns*c["rows"]
        assert groups*c["bm"]*c["bn"] == rows*columns
    assert "vector.store" in long


def check_graph(src):
    for name, count in PROJECTIONS.items():
        for path in ("apf", "vpf"):
            assert src.count(f"kernel.launch @{name}(%{path}_") == count, name
        n = int(name.split("_")[2].split("x")[0])
        k = kernel(src, name)
        assert "scf.if %short {" in k, f"missing adaptive tiles: {name}"
        check_tiles(k, n)


def module(src, tag, name, tmp, sizes, bench):
    lines = re.findall(r"^func.def inline @pp_dense_interleave.*?^}", src, re.M | re.S)
    lines.append(kernel(src, name))
    lines.append(f"check.case public @{tag}_case {{")
    for key, size in sizes.items():
        init = ("check.generate.fill value(-1)" if key == "out"
                else f'check.file.read.npy path("{tmp / key}.npy")')
        lines.append(f"  %{key} = {init} : tensor<{size}xi32>")
    args = ", ".join("%"+key for key in sizes)
    types = ", ".join(f"tensor<{size}xi32>" for size in sizes.values())
    lines.append(f"  kernel.launch @{name}({args}) : ({types})")
    if not bench:
        lines.append(f'  check.file.write.npy value(%out) path("{tag}_out.npy") '
                     f'mode(always) : tensor<{sizes["out"]}xi32>')
    lines.extend(["  check.return", "}"])
    if bench:
        lines.append(f"check.benchmark<@{tag}_case> @{tag}_lat {{}}")
    return "\n".join(lines).replace("pp_", tag+"_pp_") + "\n"


def run(args, sources, name, rows, tmp, sizes, bench):
    import numpy as np

    tool = "loom-benchmark" if bench else "loom-test"
    cmd = [Path(os.getenv("LOOM_BIN", "")) / tool, "-", f"--device={args.device}",
           "--target=amdgpu:gfx1151", f"--file-output-root={tmp}"]
    if bench:
        cmd += ["--compare=@a_lat,@b_lat", "--measure=dispatch_complete",
                "--interleave=ABABA", "--repetitions=5", "--batch-size=2",
                "--warmup-iterations=3", "--min-time-ms=70", "--input-ring-count=1",
                "--output-format=jsonl"]
    ir = "".join(module(src, tag, name, tmp, sizes, bench) for src, tag in zip(sources, "ab"))
    result = subprocess.run(cmd, input=ir, text=True, stdout=subprocess.PIPE)
    if result.returncode:
        raise RuntimeError(result.stdout[-1500:])
    if bench:
        samples = {"A": [], "B": []}
        for event in map(json.loads, result.stdout.splitlines()):
            if event.get("row") == "benchmark.repetition":
                ns = event["benchmark_result"]["measurement"]["operation_timing_ns"]["p50"]
                samples[event["schedule_token"]].append(ns / 1000)
        a, b = (median(v) for v in samples.values())
        print(f"{name} {rows}: {a:.2f} -> {b:.2f} us ({100*(b/a-1):+.1f}%)")
    else:
        assert json.loads(result.stdout)["sample_count"] == 2
        a, b = (np.load(tmp / f"{tag}_out.npy", mmap_mode="r") for tag in "ab")
        assert np.any(a != -1)
        np.testing.assert_array_equal(a, b)
        print(f"{name} {rows}: identical")


def native(args, src, names, tmp):
    import numpy as np

    sources = (args.baseline.read_text(), src)
    rng = np.random.default_rng(71)
    for name in sorted(names):
        n, k = map(int, name.split("_")[2].split("x"))
        fp32 = f"view<4096x{n}xf32>" in kernel(sources[0], name)
        sizes = dict(x=4096*k//2, w=n*k//2, out=4096*n//(1 if fp32 else 2), meta=6)
        for key in ("x", "w"):
            data = rng.standard_normal(sizes[key]*2, dtype=np.float32)
            bf = (data.view("<u4") >> 16).astype("<u2")
            np.save(tmp / key, bf.view("<i4"))
        for rows in args.rows:
            np.save(tmp / "meta", np.array([0, 0, 0, 0, rows, 0], dtype="<i4"))
            run(args, sources, name, rows, tmp, sizes, False)
            if args.bench:
                run(args, sources, name, rows, tmp, sizes, True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=LLM)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--match", default=".")
    parser.add_argument("--rows", nargs="+", type=int,
                        default=[129, 1024, 1025, 2048, 2049, 4096])
    args = parser.parse_args()
    source = args.source.read_text()
    check_graph(source)
    if args.device:
        names = {name for name in PROJECTIONS if re.search(args.match, name)}
        if not args.baseline or not names:
            parser.error("provide a baseline and match at least one kernel")
        if not all(1 <= rows <= 4096 for rows in args.rows):
            parser.error("rows must be between 1 and 4096")
        with tempfile.TemporaryDirectory() as tmp:
            native(args, source, names, Path(tmp))
