"""Check NemoChonk's paged K, V and index-key cache without a GPU.

1. Every kernel that touches the cache runs in a small interpreter, next to the same kernel from the last
   package that kept these planes in recurrent state (--baseline, by default taken from git). Both must write
   the same results. The paged one may only touch mapped pages, and may not write a page that another row can share.
2. The launches in llm.loom must use the planes that storage.loom declares. With loom-test from hrx-loom==0.3.0 (on
   PATH or in LOOM_BIN), storage.loom itself runs, and its records must follow the rules Loom applies at startup.

The interpreter runs whole workgroups in lockstep, 32 lanes to a subgroup. Large grids are sampled. Its cooperative
matrix layout is a model: it shows that both kernels feed the same values in, not how gfx1151 orders them.
Needs numpy. Timing and real hardware results need tools/bench-nemochonk-paged-scan.py.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zlib

import numpy as np

ROOT = Path(__file__).parents[1]
PROGRAM = "programs/Quat3rnion/nemochonk/program"
FLAT = "b385a8b"  # The last package with flat planes.
PAGE, CONTEXT, POOL, LAYER = 64, 1 << 20, 1 << 15, 1
WIDTHS = dict(K=256, V=256, I=128, KS=16, VS=16, IS=8)
GAPS = dict(K=0, V=256, I=512, KS=640, VS=656, IS=672)
FLAT_AT = dict(K=0, KS=256 << 20, V=272 << 20, VS=528 << 20, I=544 << 20, IS=672 << 20)  # One row's planes.
ROW_BYTES = 713031680
TYPES = dict(f32="<f4", f16="<f2", bf16="<u2", i32="<i4", i64="<i8", i16="<i2", i8="i1", i1="?", index="<i8", offset="<i8")
KV = r"view<(?:1048576|33554432)x(?:32x4xi8|4xf16|64x4xi8|8xf16|128xi8|32x8xi8|2x32x4xi8|256xi8)>"
np.seterr(all="ignore")


# ---- interpreter

def parse(lines):
    """Lines of a region as (outs, op, rest, regions)."""
    ops = []
    while lines:
        line = re.sub(r"\s*//.*", "", lines.pop(0)).strip()
        if not line:
            continue
        if line.startswith("}"):
            return ops, line
        m = re.match(r"(?:(%[\w, %]+?) = )?([a-z]+(?:\.\w+)+)(<[^>]*>)?\s*(.*)$", line)
        assert m, line
        outs, regions = (m[1] or "").split(", ") if m[1] else [], []
        if line.endswith("{"):
            body, end = parse(lines)
            regions.append(body)
            if end.startswith("} else"):
                regions.append(parse(lines)[0])
        ops.append((outs, m[2], (m[3] or "").strip("<>"), m[4], re.findall(r"%\w+", m[4]), regions))
    return ops, ""


def functions(text):
    out = {}
    for m in re.finditer(r'^(?:kernel\.def export\("\w+"\)|func\.def inline) @(\w+)\((.*?)^\}$', text, re.M | re.S):
        body = m[0]
        head = body.index("} launch(") if body.startswith("kernel") else 0
        names = re.findall(r"(%\w+): (\w+)", body[head:body.index("{\n", head + 2)])
        grid = parse(body[:head].split("\n")[1:])[0] if head else None
        out[m[1]] = (names, body[body.index("{\n", head + 2) + 2:], grid, body)
    return out


class Buffer:
    def __init__(self, raw, readable=None, writable=None):
        self.raw, self.readable, self.writable = raw, readable, writable


class Group:
    """One workgroup."""

    def __init__(self, code, config, lanes, where, grid):
        self.code, self.config, self.n, self.where, self.grid = code, config, lanes, where, grid
        self.lane = np.arange(lanes)

    def full(self, value, kind):
        return np.full(self.n, value, TYPES[kind])

    def address(self, view, at):
        buffer, base, shape, kind = view
        size, index = np.dtype(TYPES[kind]).itemsize, np.zeros(self.n, "i8")
        for a, dim in zip(at, shape):
            index = index * dim + a
        return buffer, base + index * size, size, TYPES[kind]

    def reach(self, address, size, count, on, guard, what):
        at = (address[on][:, None] + np.arange(count) * size)
        if guard is not None:
            assert guard[at].all(), f"{what} a page that the row {'does not map' if what == 'reads' else 'may share'}"
        return at // size

    def load(self, view, at, count, on):
        buffer, address, size, kind = self.address(view, at)
        out = np.zeros((self.n, count), kind)
        out[on] = buffer.raw[:len(buffer.raw) // size * size].view(kind)[self.reach(address, size, count, on, buffer.readable, "reads")]
        return out

    def store(self, view, at, value, on):
        buffer, address, size, kind = self.address(view, at)
        value = value.reshape(self.n, -1)
        buffer.raw[:len(buffer.raw) // size * size].view(kind)[
            self.reach(address, size, value.shape[1], on, buffer.writable, "writes")] = value[on]

    def region(self, ops, env, on):
        for outs, op, tag, rest, names, regions in ops:
            if op in ("scf.yield", "func.return"):
                return [env[n] for n in names]
            if op == "kernel.return" or op == "kernel.barrier":
                continue
            a = [env.get(n) for n in names]
            if op == "scf.if":
                cond, result = a[0].astype(bool), None
                for body, live in zip(regions, (on & cond, on & ~cond)):
                    if live.any():
                        got = self.region(body, dict(env), live)
                        if outs:
                            result = got if result is None else [np.where(live.reshape(-1, *[1] * (g.ndim - 1)), g, r)
                                                                 for g, r in zip(got, result)]
                env.update(zip(outs, result or []))
            elif op == "scf.for":
                m = re.match(r"(%\w+) = \[(%\w+) to (%\w+) step (%\w+)\](?:\((.*)\) -> )?", rest)
                i, end, step = env[m[2]], env[m[3]], env[m[4]]
                carried = re.findall(r"(%\w+) = (%\w+) :", m[5] or "")
                state = [env[v] for _, v in carried]
                live = on & (i < end)
                while live.any():
                    inner = dict(env)
                    inner.update({m[1]: i, **{k: v for (k, _), v in zip(carried, state)}})
                    got = self.region(regions[0], inner, live)
                    if carried:
                        state = [np.where(live.reshape(-1, *[1] * (g.ndim - 1)), g, s) for g, s in zip(got, state)]
                    i = i + step
                    live = live & (i < end)
                env.update(zip(outs, state))
            else:
                got = self.step(op, tag, rest, a, env, on)
                if outs:
                    env[outs[0]] = got
                    for extra in outs[1:]:
                        env[extra] = None
        return []

    def reduce(self, value, how, on, size):
        fill = dict(addf=0.0, maxnumf=-np.inf, maxsi=-2**31, minsi=2**31 - 1)[how]
        f = dict(addf=np.sum, maxnumf=np.max, maxsi=np.max, minsi=np.min)[how]
        v = np.where(on, value, np.array(fill, value.dtype)).reshape(-1, size)
        return np.repeat(f(v, axis=1), size).astype(value.dtype)

    def step(self, op, tag, rest, a, env, on):
        dialect, name = op.split(".", 1)
        kind = rest.rsplit(" to ", 1)[-1].rsplit(" -> ", 1)[-1].rsplit(" : ", 1)[-1].strip()
        inner = re.sub(r"vector<\d+x(\w+)>", r"\1", kind)
        if op == "func.call":
            names, body, _, _ = self.code[re.match(r"@(\w+)", rest)[1]]
            if isinstance(body, str):
                body = parse(body.split("\n"))[0]
                self.code[re.match(r"@(\w+)", rest)[1]] = (names, body, None, None)
            return self.region(body, dict(zip([n for n, _ in names], a)), on)[0]
        if op == "config.get":
            return self.full(self.config[re.match(r"@([\w.]+)", rest)[1]], "index")
        if op == "buffer.alloca":
            size = int(a[0][0])
            return Buffer(self.shared.setdefault(rest + str(len(self.shared)), np.zeros(size, "u1")))
        if op == "buffer.view":
            shape = re.search(r"view<([\dx]+)x(\w+)>", rest)
            return a[0], a[1], [int(d) for d in shape[1].split("x")], shape[2]
        if name.endswith("constant"):
            text, kind = re.match(r"(\S+) : (\w+)", rest).groups()
            return self.full(text == "true" if kind == "i1" else float(text) if kind[0] in "fb" else int(text), kind)
        if op in ("view.load", "vector.load", "view.store", "vector.store"):
            write = name == "store"
            view, value = (a[1], a[0]) if write else (a[0], None)
            spots = re.search(r"%\w+\[(.*?)\]", rest)[1].split(", ")
            at = [env[s] if s[0] == "%" else self.full(int(s), "index") for s in spots]
            if write:
                return self.store(view, at, value, on)
            count = int(re.match(r"vector<(\d+)x", kind)[1]) if dialect == "vector" else 1
            got = self.load(view, at, count, on)
            return got if dialect == "vector" else got[:, 0]
        if op == "vector.fragment.load":
            return self.load(a[0], [a[1] + self.lane % 16, a[2]], 16, on)
        if op == "vector.fragment.store":
            return self.store(a[1], [a[2] + self.lane % 32 // 2, a[3] + self.lane % 2 * 8], a[0], on)
        if op == "vector.fragment":
            return a[0]
        if op == "vector.mma":
            left, right = (v.astype("f4").reshape(-1, 32, 16)[:, :16] for v in a[:2])
            return a[2] + (left @ right).reshape(-1, 8).astype("f4")
        if op.startswith("kernel."):
            if name in ("workgroup.id", "workitem.id"):
                axis = "xyz".index(tag)
                return self.full(self.where[axis], "index") if name == "workgroup.id" else self.lane.copy()
            if name == "subgroup.id":
                return self.lane // 32
            if name == "subgroup.lane.id":
                return self.lane % 32
            if name.endswith("reduce"):
                return self.reduce(a[0], tag, on, self.n if name.startswith("workgroup") else 32)
            other = a[1].astype("i8")
            return a[0][self.lane // 32 * 32 + (self.lane % 32 ^ other if tag == "xor" else other)]
        if name == "assume":
            low, high = re.search(r"range\(%\w+, (-?\d+), (-?\d+)\)", rest).groups() if "range(" in rest else (0, 2**62)
            assert ((a[0] >= int(low)) & (a[0] <= int(high)))[on].all(), rest
            return a[0]
        if name in ("cmpi", "cmp", "cmpf"):
            how, x, y = rest.split(",")[0], a[0], a[1]
            if how[0] == "u" and x.dtype == "<i4":
                x, y = x.view("<u4"), y.view("<u4")
            return dict(eq=np.equal, ne=np.not_equal, gt=np.greater, ge=np.greater_equal, lt=np.less,
                        le=np.less_equal)[how if how in ("eq", "ne") else how[1:]](x, y)
        if name == "select":
            cond = a[0].astype(bool)
            return np.where(cond[:, None] if a[1].ndim > cond.ndim else cond, a[1], a[2])
        if name == "extui":
            if a[0].dtype == np.bool_:
                return a[0].astype(TYPES[inner])
            return a[0].view(a[0].dtype.str.replace("i", "u")).astype(TYPES[inner])
        if name in ("cast", "sitofp", "fptosi", "fptrunc", "trunci", "bitcast"):
            return a[0].view(TYPES[inner]) if name == "bitcast" else a[0].astype(TYPES[inner])
        if name == "extf":
            return (a[0].astype("<u4") << 16).view("<f4") if "bf16" in rest else a[0].astype("<f4")
        if name == "splat":
            return np.repeat(a[0][:, None], int(re.match(r"vector<(\d+)", kind)[1]), 1)
        if name == "splatf":
            return np.full((self.n, int(re.match(r"vector<(\d+)", kind)[1])), float(rest.split()[0]), TYPES[inner])
        if name == "from_elements":
            return np.stack(a, 1)
        if name == "extract":
            return a[0][:, int(re.search(r"\[(\d+)\]", rest)[1])]
        if name == "interleave":
            return np.stack(a, 2).reshape(self.n, -1)
        if op == "vector.reduce":
            return np.concatenate([a[1][:, None], a[0]], 1).sum(1) if tag == "addf" else np.maximum(a[0].max(1), a[1])
        if name == "dotf":
            return (a[0] * a[1]).sum(1) + a[2]
        if name in ("madd", "fmaf"):
            return a[0] * a[1] + a[2]
        one = dict(absf=np.abs, expf=np.exp, roundevenf=np.rint, rsqrtf=lambda x: 1 / np.sqrt(x))
        two = dict(add=np.add, addi=np.add, addf=np.add, sub=np.subtract, subi=np.subtract, subf=np.subtract, mul=np.multiply,
                   scale=np.multiply, mulf=np.multiply, divf=np.divide, div=np.floor_divide, divsi=np.floor_divide, rem=np.mod,
                   max=np.maximum, maxsi=np.maximum, maxnumf=np.fmax, minsi=np.minimum, minnumf=np.fmin, andi=np.bitwise_and,
                   ori=np.bitwise_or, xori=np.bitwise_xor, shli=np.left_shift, shrsi=np.right_shift,
                   shrui=lambda x, y: (x.view("<u4") >> y.view("<u4")).view("<i4"))
        return one[name](a[0]) if name in one else two[name](a[0], a[1])


def run(code, name, arguments, sample=None, *, groups=None):
    names, body, grid, _ = code[name]
    shape = Group(code, {}, 1, (0, 0, 0), None)
    env = {}
    shape.region([o for o in grid if o[1] != "kernel.launch.config"], env, np.ones(1, bool))
    sizes = [int(env[n][0]) for n in re.findall(r"%\w+", grid[-1][3])]
    ops, total = parse(body.split("\n"))[0], int(np.prod(sizes[:3]))
    code = dict(code)
    if groups is None:
        indices = range(total) if sample is None or total <= sample else sample_grid(name, sizes, sample)
        groups = ((i % sizes[0], i // sizes[0] % sizes[1], i // (sizes[0] * sizes[1])) for i in indices)
    for where in groups:
        assert all(0 <= i < bound for i, bound in zip(where, sizes))
        group = Group(code, {"llm.pool": POOL}, sizes[3], where, sizes)
        group.shared = {}
        group.region(ops, {n: arguments[n] if k == "buffer" else group.full(arguments[n], k) for n, k in names},
                     np.ones(sizes[3], bool))
    return total


def sample_grid(name, sizes, count):
    """The first and last groups of each axis, then random ones. Lane slots past 48 tokens stay idle in every fixture."""
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    picks = [np.concatenate([[0, s - 1], rng.integers(0, s, count)]) for s in sizes[:3]]
    if sizes[0] == 4096:
        picks[0] = np.concatenate([[0, 4095], rng.integers(0, 48, count)])
    if sizes[1] == 4096:
        picks[1] = np.concatenate([[0, 4095], rng.integers(0, 48, count)])
    groups = {int(x + sizes[0] * (y + sizes[1] * z)) for x, y, z in zip(*picks)}
    if name == "dsa2048_wmma_pack_m":
        groups.update(range(len(DSA_BOUNDARIES)))
    return sorted(groups)


# ---- fixtures

DSA_BOUNDARIES = (0, 15, 16, 63, 64, 2047, 2048)


def short_selection(code):
    """Short and idle rows must leave the selector output untouched, without reading scores."""
    sel = "dsa256_select_k" if "dsa256_select_k" in code else "dsa128_select_k"
    width = 256 if sel == "dsa256_select_k" else 128
    pos = np.full(width, -1, "<i4")
    pos[:len(DSA_BOUNDARIES) - 1] = DSA_BOUNDARIES[:-1]
    ids = np.full((width, 2048), -2, "<i4")
    run(code, sel, {"%pos": Buffer(pos.view("u1")), "%scores": Buffer(np.empty(0, "u1")),
                    "%indices": Buffer(ids.ravel().view("u1"))}, 32 if width == 256 else 128)
    assert (ids == -2).all(), "short rows wrote top-k scratch"


def plan(tokens, draft):
    """Token slots over two rows that forked at a page boundary, a third row, and idle slots.

    Row 0 maps nothing. Kernels fall back to it for idle slots, so it must not be read.
    """
    starts = {2: 2176, 1: 5120, 3: 4095}
    counts = {1: [(2, 1)], 2: [(2, 2)], 4: [(2, 2), (1, 1)], 8: [(2, 3), (1, 1), (3, 2)], 16: [(2, 9), (1, 3), (3, 2)]}.get(
        tokens, [(2, 19), (1, 3), (3, 7)])
    if tokens == 2 and draft:
        counts = [(2, 1)]
    pos, row, records, cursor = np.full(tokens, -1, "<i4"), np.full(tokens, -1, "<i4"), [], 0
    for r, n in counts:
        pos[cursor:cursor + n] = np.arange(n) + starts[r] - draft
        row[cursor:cursor + n] = r
        records.append([n, starts[r], 0, r, cursor, 0, 0, 0, 0])
        cursor += n
    meta = np.zeros(4 + 36, "<i4")
    meta[0] = len(records)
    meta[4:4 + 9 * len(records)] = np.ravel(records)
    if draft and tokens in (2, 4):  # The drafter packs slots by span. Its first span can be idle.
        pos, row = np.roll(pos, 1), np.roll(row, 1)
    ends = {r: starts[r] + n for r, n in counts}
    return pos, row, meta, ends, starts, cursor


def planes(draft):
    base = 12288 if draft else 8704 + 4096
    return {k: base + v for k, v in FLAT_AT.items()}


def check(name):
    flat, paged = CODE
    draft, body = "_carry_" in name, paged[name][3]
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    tokens = int(re.match(r"dsa(\d+)", name)[1])
    tokens = 4096 if tokens == 2048 else tokens
    pos, row, meta, ends, starts, live = plan(tokens, draft)
    pack = name == "dsa2048_wmma_pack_m"
    if pack:
        short_selection(paged)
        pos[:len(DSA_BOUNDARIES)] = DSA_BOUNDARIES
    stride = 713363712 if draft else 713100000 // 256 * 256
    # Page maps. Entries past a row's end name pages it does not own.
    # Rows 1 and 2 fork at slot 2176. Row 1 has already extended its branch.
    fork = starts[2] // PAGE
    pages, taken = rng.permutation(POOL // PAGE), fork
    table = np.zeros(160 + 4 * CONTEXT // PAGE * 4, "u1")
    origins, maps = table[:160].view("<i8").reshape(4, 5), table[160:].view("<i4").reshape(4, -1)
    origins[:, 1] = 8704 + np.arange(4) * stride
    origins[:, 4] = 160 + np.arange(4) * CONTEXT // PAGE * 4
    maps[:] = pages[-1]
    pool = np.zeros(680 * POOL * (LAYER + 1), "u1")
    readable, writable = np.zeros(len(pool), bool), np.zeros(len(pool), bool)
    arena, at = np.zeros(4 * stride + ROW_BYTES, "u1"), planes(draft)
    shift = int(draft)
    where = {}
    for r, end in ends.items():
        count = -(-end // PAGE)
        shared = fork if r in (1, 2) else 0
        maps[r, :shared] = pages[:shared]
        maps[r, shared:count] = pages[taken:taken + count - shared]
        taken += count - shared
        used = np.arange(end - shift)
        where[r] = maps[r, (used + shift) // PAGE].astype("i8") * PAGE + (used + shift) % PAGE
        for key, width in WIDTHS.items():
            first = 680 * POOL * LAYER + GAPS[key] * POOL
            data = (rng.integers(-127, 128, (len(used), width), "i1").view("u1") if len(key) == 1 else
                    rng.uniform(0.001, 0.02, (len(used), width // 2)).astype("<f2").view("u1").reshape(len(used), width))
            if r == 1:
                # Draft position 2175 already depends on the first private token.
                prefix = fork * PAGE - shift
                source = 2 * stride + at[key]
                data[:prefix] = arena[source:source + prefix * width].reshape(prefix, width)
            arena[r * stride + at[key]:][:len(used) * width] = data.ravel()
            pool[first:first + POOL * width].reshape(-1, width)[where[r]] = data
            for mask, begin in ((readable, 0), (writable, starts[r] // PAGE)):
                mask[first:first + POOL * width].reshape(-1, PAGE * width)[maps[r, begin:count]] = True
    if 1 in ends:
        assert np.array_equal(maps[1, :fork], maps[2, :fork]), "missing shared prefix"
        assert maps[1, fork] != maps[2, fork], "fork writes would alias"
    common = {}

    def value(parameter):
        """An argument by the way the kernel views it."""
        shapes = re.findall(rf"buffer\.view {re.escape(parameter)}\[[^\]]*\] : buffer -> view<([\dx]+)x(\w+)>", body)
        assert shapes, (name, parameter)
        size, kind = max((int(np.prod([int(d) for d in s.split("x")])), k) for s, k in shapes)
        short = parameter.strip("%")
        if short in ("positions", "pos", "buf_pos"):
            data = pos
        elif short == "row_of_tok":
            data = row
        elif short in ("meta", "r_meta"):
            data = meta
        elif short in ("pack_meta", "w_pm"):
            spans = meta[4:].reshape(4, 9)
            data = np.concatenate([[live, meta[0]], spans[:, 4], spans[:, 0], np.zeros(6)]).astype("<i4")
        elif short == "need_mtp":
            data = np.ones(size, "<i4")
        elif short in ("buf_indices", "topk"):  # Selected positions, with empty and not yet valid candidates.
            last = np.maximum(pos, 0)[:, None]
            data = (rng.random((tokens, 2048)) * (last + 1)).astype("<i4")
            data[:, ::17], data[:, 5::97], data[:, 1] = -1, CONTEXT - 1, last[:, 0]
            if pack:
                # The flat kernel needs explicit IDs. The paged kernel must derive them itself.
                short_rows = (0 <= pos) & (pos < 2048)
                ids = np.arange(2048)
                data[short_rows] = np.where(ids <= pos[short_rows, None], ids, -1)
        elif kind == "i32":
            raise AssertionError((name, parameter))
        elif size > 1 << 24:  # Outputs.
            data = np.zeros(size, TYPES[kind])
        elif kind == "bf16":
            data = (rng.normal(size=size).astype("<f4").view("<u4") >> 16).astype("<u2")
        else:
            data = rng.normal(size=size).astype(TYPES[kind])
        return data.reshape(-1).view("u1")

    cache = set(re.findall(rf"buffer\.view (%\w+)\[[^\]]*\] : buffer -> {KV}", body))
    u16_wide = name == "dsa256_score_m" and name not in flat
    results = []
    for code, side in ((flat, "flat"), (paged, "paged")):
        kname = "dsa128_score_m" if (side == "flat" and u16_wide) else name
        arguments = {}
        for parameter, kind in code[kname][0]:
            if kind == "offset":
                key = "V" if "v_off" in parameter or "_value" in name else "I" if re.search("knorm|score(_|$)", name) else "K"
                arguments[parameter] = at[key] if side == "flat" else (680 * LAYER + GAPS[key]) * POOL
            elif parameter in cache:
                arguments[parameter] = Buffer(arena) if side == "flat" else Buffer(pool, readable, writable)
            elif parameter == "%row_origins":
                arguments[parameter] = Buffer(table)
            else:
                if parameter not in common:
                    common[parameter] = value(parameter)
                arr = common[parameter].copy()
                if side == "flat" and u16_wide:
                    if parameter == "%scores":
                        arr = np.zeros(128 * 1048576 * 4, "u1")
                    else:
                        arr = arr[:len(arr) // 2].copy()
                arguments[parameter] = Buffer(arr)
                if pack and side == "paged" and parameter == "%topk":
                    arguments[parameter].readable = np.repeat(pos >= 2048, 2048 * 4)
        shared = [p for p in arguments if p in common]
        fixed_groups = [(0, y, 0) for y in (0, 1, 17, 42, 79)] if u16_wide else None
        groups = run(code, kname, arguments, 60 if tokens < 128 else 10, groups=fixed_groups)
        results.append({p: arguments[p].raw for p in shared})
    for parameter in results[0]:
        if u16_wide and parameter == "%scores":
            f32 = results[0][parameter].view("<f4")
            u16_got = results[1][parameter].view("<u2")[:len(f32)]
            # Compare only written elements (non-zero scores in f32) converted via exact f32_to_u16_key
            nz = f32 != 0
            assert nz.any(), "dsa128_score_m produced no scores"
            cl = np.clip(f32[nz], -65504.0, 65504.0) + np.float32(0.0)
            hb = cl.astype("<f2").view("<u2")
            want_u16 = np.where((hb & 0x8000) != 0, hb, hb ^ 0x7FFF).astype("<u2")
            assert np.array_equal(want_u16, u16_got[nz]), f"{name}: u16 scores differ from flat f32"
        elif u16_wide:
            assert np.array_equal(results[0][parameter], results[1][parameter][:len(results[0][parameter])]), f"{name}: {parameter} differs"
        else:
            assert np.array_equal(results[0][parameter], results[1][parameter]), f"{name}: {parameter} differs"
    outputs = sum(not np.array_equal(results[1][p], common[p]) for p in results[1])
    # The whole pool must hold exactly what the flat rows hold.
    want, changed = np.zeros_like(pool), 0
    for r, end in ends.items():
        used = end - shift
        for key, width in WIDTHS.items():
            first = 680 * POOL * LAYER + GAPS[key] * POOL
            want[first:first + POOL * width].reshape(-1, width)[where[r]] = arena[r * stride + at[key]:][:used * width].reshape(-1, width)
    assert np.array_equal(want, pool), f"{name}: the cache differs"
    writes = bool(re.search("append|knorm", name))
    assert writes or outputs, f"{name}: the fixture produced nothing"
    return name, groups


def geometry(folder):
    """Evaluate storage.loom's region records and compare them with the launches' plane offsets."""
    text = (folder / "storage.loom").read_text()
    calls = re.findall(r"%before(\d) = scalar\.constant (\d+) : i64\n  %width\1 = scalar\.constant (\d+) : i64", text)
    assert [(int(b), int(w)) for _, b, w in calls] == [(GAPS[k], WIDTHS[k]) for k in WIDTHS]
    llm = (folder / "llm.loom").read_text()
    # Follow the pool multipliers through to each launch. A set of constants
    # cannot distinguish swapping K and V, or reading another layer's keys.
    offsets = {}
    layers = launches = 0
    for line in llm.splitlines():
        if line.startswith("command.def"):
            offsets.clear()
        elif "offset" not in line:
            continue
        elif match := re.match(r"  (%\w+) = index\.constant (\d+) : offset$", line):
            offsets[match[1]] = int(match[2])
        elif match := re.match(r"  (%\w+) = index\.scale %kv_pool, (%\w+)", line):
            offsets[match[1]] = POOL * offsets[match[2]]
        elif match := re.match(r"  (%\w*store\d+o) = index\.add %private, (%\w+)", line):
            offsets[match[1]] = offsets["%private"] + offsets[match[2]]
        elif match := re.match(r"  kernel\.launch @(dsa\w+)\(([^)]*)\) : \(([^)]*)\)", line):
            name, args, types = match.groups()
            if "_carry_" in name:
                layer = 0
            elif "_proj_knorm" in name:
                layer = layers % 8
                layers += 1
            planes = ("KV" if "_append" in name or "_wmma_pack" in name else
                      "V" if "_value" in name else "K" if "_scores" in name else "I")
            operands = zip(args.split(", "), types.split(", "), strict=True)
            actual = [offsets[arg] for arg, kind in operands if kind == "offset"]
            expected = [(680 * layer + GAPS[k]) * POOL for k in planes]
            assert actual == expected, (name, layer, planes, actual, expected)
            launches += 1
    assert (layers, launches) == (9 * 8, 621), (layers, launches)
    return launches


def records(context, pool, rows, pins, drafting):
    """The geometry and allocations that storage.loom should return, after checking them as Loom does."""
    layer = 680 * pool
    chunk, spans = 4096, 4
    slots = 2 * rows + pins if pins else rows
    tokens = -(-4 * chunk // 256) * 256
    state = 40042496
    slot = 256 + tokens + 256 + -(-state // 256) * 256
    private = 8 * layer
    blocks = -(-context // PAGE)
    maps = rows * 40
    table = maps + rows * blocks * 4
    carry = 332032 if drafting else 0
    geometry = [PAGE, maps, carry, 40 * spans if drafting else 4, private + 512 + tokens, slot, state, slots]
    regions = [(a, GAPS[k] * pool, n, layer, PAGE * WIDTHS[k]) for a, n in ((1, 8), (9, 1))[:1 + bool(drafting)] for k in WIDTHS]
    carry_size = (max((rows + pins) * carry, 5312512) + 101712128) if drafting else 0
    sizes = {1: private + slots * slot, 3: table, 6: carry_size, 9: layer * bool(drafting), 10: table * bool(drafting)}
    taken = {1: [(private, sizes[1])], 9: []}
    for allocation, origin, count, stride, page in regions:
        assert page * (pool // PAGE) <= stride and pool % PAGE == 0
        for i in range(count):
            begin = origin + i * stride
            taken[allocation].append((begin, begin + page * (pool // PAGE)))
    for allocation, ranges in taken.items():
        ranges.sort()
        assert all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:])), "planes overlap"
        assert not ranges or ranges[-1][1] <= sizes[allocation], "a plane leaves its allocation"
    assert sum(n for _, _, n, _, _ in regions) <= 64, "a page copy needs a second transfer"
    assert sum(n * page for _, _, n, _, page in regions) == PAGE * 680 * (9 if drafting else 8)
    return geometry + [w for r in regions for w in r], sizes, [maps + r * blocks * 4 for r in range(rows)]


def storage(folder):
    tool = str(Path(os.environ["LOOM_BIN"]) / "loom-test") if "LOOM_BIN" in os.environ else shutil.which("loom-test")
    if not tool:
        return "storage.loom not run (no loom-test)"
    text = [(folder / "storage.loom").read_text()]
    # A 125 GiB host, one context, a context that ends inside a page, no drafter, and the kernels' limit.
    shapes = [(CONTEXT, 342688 * 64, 4, 2, 7), (CONTEXT, CONTEXT, 4, 2, 7), (100001, 1 << 17, 3, 0, 7), (CONTEXT, CONTEXT, 4, 2, 0),
              (CONTEXT, 1 << 25, 1, 1, 7)]
    for n, shape in enumerate(shapes):
        geometry, sizes, maps = records(*shape)
        want = [("geometry", len(geometry), i, w) for i, w in enumerate(geometry)]
        want += [("allocations", 33, 3 * i, w) for i, w in sizes.items()]
        want += [("origins", 5 * shape[2], 5 * r + 4, w) for r, w in enumerate(maps)]
        if shape[4]:
            want += [("draft", 5 * shape[2], 5 * r + 4, w) for r, w in enumerate(maps)]
        types = ", ".join(["i64"] * len(want))
        values = (4096, 4, *shape)
        lines = [f"func.def public @run{n}() -> ({types}) {{", "  %o = index.constant 0 : offset"]
        lines += [f"  %a{i} = scalar.constant {v} : i64" for i, v in enumerate(values)]
        lines.append(f"  %allocations, %views, %origins, %draft, %geometry = func.call @llm_storage({', '.join(f'%a{i}' for i in range(7))}) : "
                     "(i64, i64, i64, i64, i64, i64, i64) -> (buffer, buffer, buffer, buffer, buffer)")
        for i, (buffer, size, at, _) in enumerate(want):
            lines += [f"  %v{i} = buffer.view %{buffer}[%o] : buffer -> view<{size}xi64>",
                      f"  %w{i} = view.load %v{i}[{at}] : view<{size}xi64> -> i64"]
        got = ", ".join(f"%w{i}" for i in range(len(want)))
        lines += [f"  func.return {got} : {types}", "}", f"check.case public @case{n} {{", f"  {got} = func.call @run{n}() : () -> ({types})"]
        for i, (*_, value) in enumerate(want):
            lines += [f"  %e{i} = check.literal value({value}) : i64", f"  check.expect.equal actual(%w{i}) expected(%e{i}) : i64"]
        text += [*lines, "  check.return", "}"]
    result = subprocess.run([tool, "-"], input="\n".join(text) + "\n", text=True, capture_output=True)
    if result.returncode or f'"sample_count":{len(shapes)}' not in result.stdout.replace(" ", ""):
        details = re.findall(r'"detail":\s*"([^"]+)"', result.stdout)
        sys.exit(f"FAIL storage.loom: {details[:4] or (result.stdout + result.stderr)[-1500:]}")
    return f"storage.loom gives the expected records for {len(shapes)} shapes"


def source(path):
    if Path(path).exists():
        return Path(path).read_text()
    return subprocess.run(["git", "-C", ROOT, "show", f"{path}:{PROGRAM}/llm.loom"], check=True, capture_output=True, text=True).stdout


def start(old, new):
    global CODE
    CODE = functions(old), functions(new)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=ROOT / PROGRAM / "llm.loom")
    parser.add_argument("--baseline", default=FLAT, help="flat llm.loom, or a git revision that has it")
    parser.add_argument("--kernel", action="append", help="check only this kernel (repeatable)")
    parser.add_argument("--jobs", type=int, default=min(6, os.cpu_count()))
    args = parser.parse_args()
    old, new = source(args.baseline), args.source.read_text()
    names = args.kernel or [n for n, f in functions(new).items() if re.search(KV, f[3]) and f[3].startswith("kernel")]
    assert args.kernel or len(names) == 50, f"{len(names)} kernels use the cache"
    whole = args.source.name == "llm.loom" and not args.kernel
    notes = [f"{geometry(args.source.parent)} launches match storage.loom", storage(args.source.parent)] if whole else []
    failed = 0
    with ProcessPoolExecutor(args.jobs, initializer=start, initargs=(old, new)) as pool_:
        jobs = {n: pool_.submit(check, n) for n in names}
        for n, job in jobs.items():
            try:
                job.result()
            except Exception as error:
                failed += 1
                print(f"FAIL {n}: {type(error).__name__}: {str(error)[:300]}")
    if failed:
        sys.exit(f"{failed} of {len(names)} kernels failed")
    print("; ".join([f"OK: {len(names)} kernels match the flat ones and stay on their own pages", *notes]))
