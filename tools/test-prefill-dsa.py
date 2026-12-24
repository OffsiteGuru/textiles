"""Check NemoChonk DSA prefill slices. For native comparisons, supply
--baseline old.loom --device amdgpu under the GPU and quiet build gates.
"""
import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile


LLM = Path(__file__).resolve().parents[1] / "programs/Quat3rnion/nemochonk/program/llm.loom"


def check_graph(src):
    sizes = {name: int(size) for name, size in
             re.findall(r"(%\w+) = index.constant (\d+) : offset", src)}
    views = {name: (base, sizes.get(off), int(size)) for name, base, off, size in
             re.findall(r"(%\w+) = buffer.view (%\w+)\[(%\w+)] : buffer -> view<(\d+)xi8>", src)}
    widths = set()
    for path in ("apf", "vpf"):
        prefix = "%" + path + "_"
        calls = re.findall(r"kernel.launch @dsa(\d+)_(score_m|select_k)\((?:%origins, )?("
                           + prefix + r"[^)]+)\)", src)
        assert calls, f"{path}: missing prefill indexer"
        width = int(calls[0][0])
        widths.add(width)
        assert width in (128, 256), f"{path}: still scoring {width} tokens per slice"
        assert len(calls) == 8 * 2 * (4096 // width)
        scratch = prefix + "dsa_sc"
        assert sizes[scratch+"b"] in (width * 1048576 * 2, width * 1048576 * 4)
        for i in range(0, len(calls), 2):
            (n, op, score), (m, select, top) = calls[i:i+2]
            assert int(n) == int(m) == width and (op, select) == ("score_m", "select_k")
            pos, row, q, w, arena, offset, out = score.split(", ")
            p, buf, ids = top.split(", ")
            assert p == pos and out == buf == scratch and arena == "%arena"
            assert offset == prefix + f"store{2 + 11 * (i//2 * width // 4096)}o"
            start = (i//2 * width) % 4096
            for name, base, stride in ((pos, "pref_t0", 4), (row, "row", 4),
                                       (q, "dsa_q", 1024), (w, "dsa_w", 16),
                                       (ids, "dsa_tk", 8192)):
                assert views[name] == (prefix + base, start * stride, width * stride), name
    assert len(widths) == 1, "prefill paths disagree on slice width"
    return width


def module(src, tag, tmp, inputs, arena, capacity, bench):
    import numpy as np

    width = int(re.search(r"kernel.launch @dsa(\d+)_score_m", src)[1])
    lines = re.findall(r"^func.def inline @dsa\d+_f32_to_(?:sort|u16)_key\(.*?^}", src, re.M | re.S)
    origins = re.findall(r"^func.def inline @recurrent_base\(.*?^}", src, re.M | re.S)
    paged = re.findall(r"^func.def inline @kv_(?:map|row)\(.*?^}", src, re.M | re.S)
    lines.extend(origins + paged)
    if paged:
        lines += re.findall(r"^config.decl @llm.pool .*$", src, re.M)
    for op in ("score_m", "select_k"):
        start = src.index(f'kernel.def export("dsa{width}_{op}")')
        kernel = src[start:src.index("\n}", src.index("} launch(", start))+2]
        # The fixture starts at offset zero and packs just the index keys and
        # scales for each lane instead of the entire 1M-token server arena.
        kernel = kernel.replace("%k_off: offset, ", "").replace(
            "index.add %k_off,", "index.add %off,").replace("%arena[%k_off]", "%arena[%off]")
        kernel = kernel.replace("5744312832 : offset", f"{capacity*136} : offset")
        kernel = kernel.replace("134217728 : offset", f"{capacity*128} : offset")
        lines.append(kernel)
    lines.append(f"check.case public @{tag}_case {{")
    types = {}

    def tensor(name, data):
        if isinstance(data, int):
            size = data
            init = "check.generate.fill value(-2)"
        else:
            path = tmp / f"{tag}_{name}.npy"
            np.save(path, data.view("<i4").ravel())
            size = data.nbytes // 4
            init = f'check.file.read.npy path("{path}")'
        types[name] = f"tensor<{size}xi32>"
        lines.append(f"  %{name} = {init} : {types[name]}")

    def launch(op, names):
        if origins and op == "score_m":
            names = ["origins"] + names
        args = ", ".join("%"+s for s in names)
        sig = ", ".join(types[s] for s in names)
        lines.append(f"  kernel.launch @dsa{width}_{op}({args}) : ({sig})")

    table = np.zeros((4, 5), dtype="<i8")
    if paged:
        # Scatter each row's pages over the pool. Key scales follow K, V, keys and the K and V scales.
        rows, count = len(arena), capacity // 64
        table[:, 4] = 160 + np.arange(4)*65536
        pages = np.random.default_rng(5).permutation(rows*count).reshape(rows, count)
        maps = np.zeros((4, 16384), dtype="<i4")
        maps[:rows, :count] = pages
        pool = np.zeros(rows*capacity*168, dtype="u1")
        for first, size in ((0, 128), (128, 8)):
            start = rows*capacity*(first and 160)
            pool[start:start + rows*capacity*size].reshape(rows*count, 64*size)[pages.ravel()] = (
                arena[:, first*capacity:(first + size)*capacity].reshape(rows*count, 64*size))
        tensor("arena", pool)
        tensor("origins", np.concatenate([table.view("<i4").ravel(), maps.ravel()]))
    else:
        tensor("arena", arena)
        if origins:
            table[:, 1] = 8704 + np.arange(4)*capacity*136
            tensor("origins", table)
    tensor("scores", width * capacity)
    for first in range(0, 256, width):
        for key, data in inputs.items():
            tensor(f"{key}{first}", data[first:first+width])
        pos, row, q, w, out = [f"{s}{first}" for s in ("pos", "row", "q", "w", "out")]
        tensor(out, width * 2048)
        launch("score_m", [pos, row, q, w, "arena", "scores"])
        launch("select_k", [pos, "scores", out])
        if not bench:
            lines.append(f'  check.file.write.npy value(%{out}) path("{tag}_{out}.npy") '
                         f'mode(always) : {types[out]}')
    lines.extend(["  check.return", "}"])
    if bench:
        lines.append(f"check.benchmark<@{tag}_case> @{tag}_lat {{}}")
    text = "\n".join(lines).replace("@recurrent_base", f"@{tag}_base")
    return re.sub(r"@kv_(map|row)\b", rf"@{tag}_kv_\1", text) + "\n"


def native(args, src, width, tmp):
    import numpy as np

    old = args.baseline.read_text()
    assert "kernel.launch @dsa64_score_m(" in old
    rng = np.random.default_rng(71)
    for context in [None, *args.contexts]:
        # Leave room for the last vector load and the odd 64-key stride.
        capacity = min(((context or 8192) + 127) // 64 * 64, 1048576)
        pos = np.arange(256, dtype="<i4") + (context or 4096) - 256
        row = np.zeros_like(pos)
        q = rng.normal(size=(256, 4, 128)).astype("<f2")
        w = rng.normal(size=(256, 4)).astype("<f4")
        if context is None:
            row[:] = (np.arange(256)//43) % 4
            pos[::64] = [0, 2047, 2048, 8191]
            row[-7:] = pos[-7:] = -1
            q[5::23] = 0  # tied scores
        inputs = dict(pos=pos, row=row, q=q, w=w)
        arena = np.empty((int(row.max())+1, capacity*136), dtype="u1")
        for lane in arena:
            lane[:capacity*128] = rng.integers(0, 256, capacity*128, dtype="u1")
            lane[capacity*128:].view("<f2")[:] = rng.uniform(.001, .01, capacity*4)
        for bench in ([False, True] if context and args.bench else [False]):
            tool = "loom-benchmark" if bench else "loom-test"
            cmd = [Path(os.getenv("LOOM_BIN", "")) / tool, "-", f"--device={args.device}",
                   "--target=amdgpu:gfx1151", f"--file-output-root={tmp}", f"--config=llm.pool={len(arena)*capacity}"]
            if bench:
                cmd += ["--compare=@a_lat,@b_lat", "--measure=dispatch_complete",
                        "--interleave=ABABA", "--repetitions=5", "--batch-size=4",
                        "--warmup-iterations=3", "--min-time-ms=70", "--input-ring-count=1",
                        "--output-format=jsonl"]
            ir = "".join(module(s, tag, tmp, inputs, arena, capacity, bench)
                         for tag, s in (("a", old), ("b", src)))
            run = subprocess.run(cmd, input=ir, text=True, stdout=subprocess.PIPE)
            if run.returncode:
                raise RuntimeError(run.stdout[-1800:])
            if bench:
                samples = {"A": [], "B": []}
                for event in map(json.loads, run.stdout.splitlines()):
                    if event.get("row") == "benchmark.repetition":
                        ns = event["benchmark_result"]["measurement"]["operation_timing_ns"]["p50"]
                        samples[event["schedule_token"]].append(ns / 1000)
                print(context, "median us / 256 queries",
                      {k: round(statistics.median(v), 2) for k, v in samples.items()})
                continue
            assert json.loads(run.stdout)["sample_count"] == 2

            def selected(tag, size):
                return np.concatenate([np.load(tmp / f"{tag}_out{i}.npy")
                                       for i in range(0, 256, size)]).reshape(256, 2048)

            ids = selected("b", width)
            # The packer generates identity IDs below the cutoff. The paged-KV
            # differential test runs that consumer with unreadable top-k rows.
            short = pos < 2048
            np.testing.assert_array_equal(ids[short], -2)
            keys = np.arange(2048)
            ids[short] = np.where(keys <= pos[short, None], keys, -1)
            np.testing.assert_array_equal(ids, selected("a", 64))
            assert np.all(np.sum(ids >= 0, axis=1) == np.minimum(pos+1, 2048))
            assert np.all(ids <= pos[:, None])
            print(context or "mixed lanes", "all selected IDs match")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=LLM)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--contexts", type=int, nargs="+", default=[8192, 16384, 32768],
                        help="Context lengths for the native test (256 to 1048576)")
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()
    if not all(256 <= n <= 1048576 for n in args.contexts):
        parser.error("contexts must be between 256 and 1048576")
    source = args.source.read_text()
    width = check_graph(source)
    if args.device:
        if not args.baseline:
            parser.error("--device requires --baseline")
        with tempfile.TemporaryDirectory() as tmp:
            native(args, source, width, Path(tmp))
