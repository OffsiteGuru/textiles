"""Compare NemoChonk's indexer kernels on flat state with the same kernels on Loom's paged cache.

The paged kernels are derived from the packaged ones, so the only difference is where a
position lives: page[t / 64] * 64 + t % 64 instead of t. Pages are scattered over the pool.
First both layouts must give identical scores, for keys copied in and for keys written by
the kernels. Then loom-benchmark times each pair, interleaved.

Needs numpy, the Loom 0.3.0 tools (on PATH or in LOOM_BIN) and an idle gfx1151 GPU with about
2 GiB free. --compile-only needs no GPU. No weights are used.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

LLM = Path(__file__).parents[1] / "programs/Quat3rnion/nemochonk/program/llm.loom"
PAGE, CONTEXT, POOL, POOL_LIMIT = 64, 1 << 20, 1 << 20, 1 << 23
ROW, BIAS, CUT = 2, 8704, 2048  # A row other than 0, the recurrent bias, and the first position the indexer scores.
HELPERS = f"""
config.decl @llm.pool : %value: index where [range(%value, 16, 2147483584)]

// Byte offset of a row's page map in the origin table.
func.def inline @kv_map(%table: buffer, %row: index) -> (offset) {{
  %zero = index.constant 0 : offset
  %origins = buffer.view %table[%zero] : buffer -> view<4x5xi64>
  %rid = index.assume %row [range(%row, 0, 3)] : index
  %at = view.load %origins[%rid, 4] : view<4x5xi64> -> i64
  %bounded = scalar.assume %at [range(%at, 0, {160 + 3 * (CONTEXT // PAGE * 4)})] : i64
  %result = index.cast %bounded : i64 to offset
  func.return %result : offset
}}

// First cache row of the page that holds a position.
func.def inline @kv_page(%table: buffer, %map: offset, %position: index) -> (index) {{
  %pages = buffer.view %table[%map] : buffer -> view<{CONTEXT // PAGE}xi32>
  %size = index.constant {PAGE} : index
  %logical = index.div %position, %size : index
  %entry = index.assume %logical [range(%logical, 0, {CONTEXT // PAGE - 1})] : index
  %page = view.load %pages[%entry] : view<{CONTEXT // PAGE}xi32> -> i32
  %bounded = scalar.assume %page [range(%page, 0, {POOL_LIMIT // PAGE - 1})] : i32
  %physical = index.cast %bounded : i32 to index
  %first = index.mul %physical, %size : index
  func.return %first : index
}}

// Cache row of a position.
func.def inline @kv_row(%table: buffer, %map: offset, %position: index) -> (index) {{
  %size = index.constant {PAGE} : index
  %first = func.call @kv_page(%table, %map, %position) : (buffer, offset, index) -> (index)
  %within = index.rem %position, %size : index
  %sum = index.add %first, %within : index
  %result = index.assume %sum [range(%sum, 0, {POOL_LIMIT - 1})] : index
  func.return %result : index
}}
"""


def swap(text, old, new, count=1):
    assert text.count(old) == count, (text.count(old), old)
    return text.replace(old, new)


def paged(name, text):
    """The kernel with its key plane in the pool. Key scales follow the K, V, key and K/V scale planes."""
    text = swap(text, f'export("{name}") @{name}()', f'export("{name}_paged") @{name}_paged()')
    delta = re.search(r"^( *)(%\w+) = index.constant 134217728 : offset$", text, re.M)
    text = swap(text, delta[0], f"""\
{delta[1]}%kv_pool = config.get @llm.pool : index
{delta[1]}%kv_scale_gap = index.constant 160 : offset
{delta[1]}{delta[2]} = index.scale %kv_pool, %kv_scale_gap : index, offset -> offset""")
    text = re.sub(r"^(.*buffer\.view.*view<)1048576x((?:128|32x4)xi8|4xf16>)", rf"\g<1>{POOL_LIMIT}x\2", text, flags=re.M)
    text = re.sub(r"^(.*(?:vector|view)\.(?:load|store) .*view<)1048576x((?:128|32x4)xi8|4xf16>)", rf"\g<1>{POOL_LIMIT}x\2", text,
                  flags=re.M)
    # The plane starts at a fixed offset; the row now only selects a page map.
    call = re.search(r"^( *)(%\w+) = func\.call @recurrent_base\((%\w+), (%\w+)\) : \(buffer, index\) -> \(offset\)$", text, re.M)
    text = swap(text, call[0], f"{call[1]}%kv_at = func.call @kv_map({call[3]}, {call[4]}) : (buffer, index) -> (offset)")
    base = re.search(rf"^( *)(%\w+) = index\.add (%\w+), {call[2]} : offset$", text, re.M)
    text = swap(text, base[0] + "\n", "")
    text = re.sub(rf"{base[2]}\b", base[3], text)
    table = call[3]
    if name == "dsa1_score_r":
        text = swap(text, "    scf.if %live {\n", f"""    scf.if %live {{
      %kv_home = func.call @kv_page({table}, %kv_at, %base) : (buffer, offset, index) -> (index)
""")
        text = swap(text, "      %safe = scf.select %valid, %s, %base : index\n", f"""\
      %kv_within = scf.select %valid, %row, %c0 : index
      %kv_sum = index.add %kv_home, %kv_within : index
      %safe = index.assume %kv_sum [range(%kv_sum, 0, {POOL_LIMIT - 1})] : index
""")
    elif name == "dsa128_score_m":
        text = swap(text, "          %ks_safe = scf.select %ks_ok, %ks_raw, %base : index\n", f"""\
          %kv_home = func.call @kv_page({table}, %kv_at, %base) : (buffer, offset, index) -> (index)
          %kv_within = scf.select %ks_ok, %kr, %c0 : index
          %kv_sum = index.add %kv_home, %kv_within : index
          %ks_safe = index.assume %kv_sum [range(%kv_sum, 0, {POOL_LIMIT - 1})] : index
""")
    else:
        slot = re.search(r"^( *)%slot = (index\.assume %idx \[range\(%idx, 0, 1048575\)\] : index)$", text, re.M)
        text = swap(text, slot[0], f"""{slot[1]}%kv_position = {slot[2]}
{slot[1]}%slot = func.call @kv_row({table}, %kv_at, %kv_position) : (buffer, offset, index) -> (index)""")
    return text


def fixtures(folder, last):
    """Positions 0..last of random keys in both layouts, plus queries for the last tokens."""
    rng = np.random.default_rng(last)
    used = last + 1
    keys = rng.integers(-127, 128, (used, 128), "i1")
    scales = rng.uniform(0.001, 0.02, (used, 4)).astype("<f2")
    pages = rng.permutation(POOL // PAGE).astype("<i4")
    table = np.concatenate([np.zeros(40, "<i4"), np.full(4 * (CONTEXT // PAGE), -1, "<i4")])
    origins = table[:40].view("<i8").reshape(4, 5)
    origins[:, 1] = BIAS
    origins[:, 4] = 160 + np.arange(4) * (CONTEXT // PAGE * 4)
    maps = table[40:].reshape(4, -1)
    live = -(-used // PAGE)
    maps[ROW, :live] = pages[:live]
    where = pages[np.arange(used) // PAGE].astype("i8") * PAGE + np.arange(used) % PAGE
    flat, pool = np.zeros(136 * CONTEXT, "i1"), np.zeros(168 * POOL, "i1")
    flat[:128 * CONTEXT].reshape(-1, 128)[:used] = keys
    flat[128 * CONTEXT:].view("<f2").reshape(-1, 4)[:used] = scales
    pool[:128 * POOL].reshape(-1, 128)[where] = keys
    pool[160 * POOL:].view("<f2").reshape(-1, 4)[where] = scales
    chunk = np.arange(last - 4095, last + 1, dtype="<i4")
    arrays = dict(flat=flat, pool=pool, table=table, meta=np.array([1, 0, 0, 0, 0, 0, 0, ROW], "<i4"),
                  last=np.array([last], "<i4"), chunk=chunk, chunk_rows=np.full(4096, ROW, "<i4"),
                  tail=chunk[-128:].copy(), tail_rows=np.full(128, ROW, "<i4"),
                  q1=rng.normal(size=(1, 4, 128)).astype("<f4"), w1=rng.uniform(0.1, 1, (1, 4)).astype("<f4"),
                  q128=rng.normal(size=(128, 4, 128)).astype("<f2"), w128=rng.uniform(0.1, 1, (128, 4)).astype("<f4"),
                  hidden=rng.normal(size=(4096, 128)).astype("<f4"), gain=np.full(128, 0x3F80, "<i2"), bias=np.zeros(128, "<i2"))
    for name, value in arrays.items():
        np.save(folder / f"{name}_{last}.npy", value)
    return arrays


def module(source, folder, lengths):
    text = source.read_text()
    out = [re.search(r"^func\.def inline @recurrent_base.*?^}$", text, re.M | re.S)[0], HELPERS]
    for name in ("dsa1_score_r", "dsa128_score_m", "dsa1_proj_knorm_r", "dsa2048_proj_knorm_m"):
        kernel = re.search(rf'^kernel\.def export\("{name}"\).*?^}}$', text, re.M | re.S)[0]
        out += [kernel, paged(name, kernel)]
    kinds = {"i1": "i8", "i2": "i16", "i4": "i32", "f2": "f16", "f4": "f32"}
    pairs = []
    for last in lengths:
        arrays = fixtures(folder, last)
        types = {k: f"tensor<{'x'.join(map(str, v.shape))}x{kinds[v.dtype.str[1:]]}>" for k, v in arrays.items()}
        stride = min(((last + 67) // 64 | 1) * 64, CONTEXT)
        types.update(one=f"tensor<{CONTEXT}xf32>", many=f"tensor<{128 * stride}xf32>", offset="offset")

        def read(*names):
            return "".join(f'  %{n} = check.file.read.npy path("{n}_{last}.npy") : {types[n]}\n' for n in names)

        def launch(name, args, out):
            shown = [types[a.lstrip("%")] if a.lstrip("%") in types else types[out] for a in args]
            return f"  kernel.launch @{name}({', '.join('%' + a for a in args)}) : ({', '.join(shown)})\n"

        def score(kind, side, cache, out):
            suffix = "_paged" if side == "paged" else ""
            if kind == "decode":
                return launch("dsa1_score_r" + suffix, ["table", "last", "q1", "w1", cache, out, "meta", "offset"], "one")
            return launch("dsa128_score_m" + suffix, ["table", "tail", "tail_rows", "q128", "w128", cache, "offset", out], "many")

        inputs = {"decode": ("table", "last", "q1", "w1", "meta"), "prefill": ("table", "tail", "tail_rows", "q128", "w128")}
        writes = {"decode": ("hidden", "gain", "bias"), "prefill": ("hidden", "gain", "bias", "chunk", "chunk_rows")}
        zero = "  %offset = check.literal value(0) : offset\n"
        for kind, shape in (("decode", "one"), ("prefill", "many")):
            blank = "  %{} = check.generate.fill value(0.0) : " + types[shape] + "\n"
            for side, cache in (("flat", "flat"), ("paged", "pool")):
                name = f"{kind}_{side}_{last}"
                out.append(f"check.case @{name}_case {{\n{read(cache, *inputs[kind])}{zero}{blank.format('scores')}"
                           f"{score(kind, side, cache, 'scores')}  check.return\n}}\ncheck.benchmark<@{name}_case> @{name}")
            pairs.append((f"@{kind}_flat_{last}", f"@{kind}_paged_{last}"))
            for written in (False, True):
                body = read("flat", "pool", *inputs[kind], *(writes[kind] if written else ())) + zero
                for side, cache in (("flat", "flat"), ("paged", "pool")):
                    suffix = "_paged" if side == "paged" else ""
                    if written and kind == "decode":
                        body += launch("dsa1_proj_knorm_r" + suffix,
                                       ["table", "hidden", "gain", "bias", cache, "last", "meta", "offset"], "one")
                    elif written:
                        body += launch("dsa2048_proj_knorm_m" + suffix,
                                       ["table", "hidden", "gain", "bias", cache, "offset", "chunk", "chunk_rows"], "one")
                    body += blank.format(side + "_scores") + score(kind, side, cache, side + "_scores")
                body += f"  check.expect.equal actual(%paged_scores) expected(%flat_scores) : {types[shape]}\n"
                out.append(f"check.case @same_{kind}_{'written' if written else 'copied'}_{last} {{\n{body}  check.return\n}}")
    path = folder / "scan.loom"
    path.write_text("\n\n".join(out) + "\n")
    return path, pairs


def tool(name):
    return str(Path(os.environ["LOOM_BIN"]) / name) if "LOOM_BIN" in os.environ else name


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=LLM)
    parser.add_argument("--lengths", type=int, nargs="+", default=[8192, 57344, 262144], help="prompt lengths in tokens")
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--compile-only", action="store_true", help="compile for gfx1151 and stop, without a GPU")
    args = parser.parse_args()
    assert all(CUT + 4096 < n <= CONTEXT for n in args.lengths), "lengths must be above 6144 and at most 1048576"
    config = f"--config=llm.pool={POOL}"
    with tempfile.TemporaryDirectory() as folder:
        path, pairs = module(args.source, Path(folder), [n - 1 for n in args.lengths])
        if args.compile_only:
            for name in re.findall(r'^kernel\.def export\("(\w+)"\)', path.read_text(), re.M):
                target = Path(folder) / f"{name}.hsaco"
                subprocess.run([tool("loom-compile"), path, f"--root={name}", "--target=amdgpu:gfx1151", config,
                                f"--output={target}"], check=True)
                print(f"{name:30} {target.stat().st_size} bytes")
            return
        result = subprocess.run([tool("loom-test"), path, config, "--device=amdgpu", "--target=amdgpu:gfx1151"], text=True,
                                stdout=subprocess.PIPE)
        if not result.stdout.strip():
            sys.exit("FAIL: loom-test did not run; see its message above")
        checks = [s for s in json.loads(result.stdout)["samples"] if s["case"].startswith("same_")]
        for sample in checks:
            print(f"{'same' if sample['passed'] else 'DIFFERENT'}  {sample['case']}")
        if result.returncode or len(checks) != 4 * len(args.lengths) or not all(s["passed"] for s in checks):
            sys.exit(f"FAIL: the paged kernels do not match the flat ones\n{result.stdout[-1500:]}")
        for flat, new in pairs:
            result = subprocess.run([tool("loom-benchmark"), path, f"--compare={flat},{new}", "--device=amdgpu", config,
                                     "--measure=dispatch_complete", f"--iterations={args.iterations}", "--repetitions=3",
                                     "--output-format=jsonl"], text=True, stdout=subprocess.PIPE, check=True)
            rows = [json.loads(line) for line in result.stdout.splitlines()]
            for row in rows:
                if row["row"] == "comparison":
                    print(f"{new[1:]:28} paged / flat time: p50 {row['ratio_p50']}, p90 {row['ratio_p90']}")


if __name__ == "__main__":
    main()
