"""Experimental gfx1151 BF16 WMMA prompt path for the 2048-token tail5 graph.

Only prompt W2 consumes the extra sidecar. Decode, verification and the
seam retain the original weights. Every trunk command must bind both
layouts before the compiler specializes the prompt/decode branch.
"""

import json
from pathlib import Path
import re

SIDECAR = "parameter/ppw2.safetensors"
LAYERS = (
    5,
    7,
    9,
    12,
    14,
    16,
    18,
    21,
    23,
    25,
    27,
    30,
    32,
    34,
    36,
    39,
    41,
    43,
    45,
    48,
    50,
    52,
    54,
    57,
    59,
    61,
    64,
    66,
)
BAR = "kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)"
LDS = "view<4x192x8xbf16>"

# One scan packs the route prefix above the descriptor prefix. Each of
# 512 experts can leave one partial 64-row panel: 20480/64+512 = 832.
# Each descriptor stores expert, first sorted slot and live row count.
# The following 20480 route IDs restore original order after W2.
SORT = """kernel.def export("pp_moe_sort") @pp_moe_sort() {
  %c1 = index.constant 1 : index
  %threads = index.constant 512 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%threads, %c1, %c1) : index
} launch(%ids: buffer, %permutation: buffer, %buf_metadata: buffer) {
  %o = index.constant 0 : offset
  %id = buffer.view %ids[%o] : buffer -> view<20480xi32>
  %bytes = index.constant 6144 : offset
  %lds = buffer.alloca<workgroup> align(16) %bytes : buffer
  %counts = buffer.view %lds[%o] : buffer -> view<3x512xi32>
  %tid = kernel.workitem.id<x> : index
  %stride = index.constant 512 : index
  %metadata = buffer.view %buf_metadata[%o] : buffer -> view<6xi32>
  %length = view.load %metadata[4] : view<6xi32> -> i32
  %limit = scalar.constant 2048 : i32
  %slots = scalar.constant 10 : i32
  %c0 = scalar.constant 0 : i32
  %c1 = scalar.constant 1 : i32
  %c2 = scalar.constant 2 : i32
  %c3 = scalar.constant 3 : i32
  %c4 = scalar.constant 4 : i32
  %c16 = scalar.constant 16 : i32
  %mask = scalar.constant 65535 : i32
  %nonnegative = scalar.maxsi %length, %c0 : i32
  %live = scalar.minsi %nonnegative, %limit : i32
  %routes = scalar.muli %live, %slots : i32
  %raw_n = index.cast %routes : i32 to index
  %n = index.assume %raw_n [range(%raw_n, 0, 20480)] : index
  view.store %c0, %counts[0, %tid] : i32, view<3x512xi32>
  view.store %c0, %counts[1, %tid] : i32, view<3x512xi32>
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  scf.for %j = [%tid to %n step %stride] {
    %word = view.load %id[%j] : view<20480xi32> -> i32
    %idx = index.cast %word : i32 to index
    %e = index.assume %idx [range(%idx, 0, 511)] : index
    view.atomic.reduce<addi> %c1, %counts[0, %e] {ordering = relaxed, scope = workgroup} : i32, view<3x512xi32>
  }
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %num = view.load %counts[0, %tid] : view<3x512xi32> -> i32
  %hoff = index.constant 13312 : offset
  %desc = buffer.view %permutation[%o] : buffer -> view<832x4xi32>
  %order = buffer.view %permutation[%hoff] : buffer -> view<20480xi32>
  %origin = index.constant 0 : index
  %step = index.constant 1 : index
  %capacity = index.constant 832 : index
  %rows = scalar.constant 64 : i32
  %rounding = scalar.constant 63 : i32
  %shift = scalar.constant 6 : i32
  %padded = scalar.addi %num, %rounding : i32
  %panels = scalar.shrui %padded, %shift : i32
  %high = scalar.shli %num, %c16 : i32
  %both = scalar.ori %high, %panels : i32
  %prefix = kernel.workgroup.scan<addi> %both {direction = forward, mode = exclusive} : i32
  %base = scalar.shrui %prefix, %c16 : i32
  %first = scalar.andi %prefix, %mask : i32
  view.store %base, %counts[1, %tid] : i32, view<3x512xi32>
  %total = scalar.addi %first, %panels : i32
  view.store %total, %counts[2, %tid] : i32, view<3x512xi32>
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %used = view.load %counts[2, 511] : view<3x512xi32> -> i32
  %num_used = index.cast %used : i32 to index
  %pad = index.add %num_used, %tid : index
  scf.for %p = [%pad to %capacity step %stride] {
    %empty = index.assume %p [range(%p, 0, 831)] : index
    view.store %c0, %desc[%empty, 2] : i32, view<832x4xi32>
  }
  %expert = index.cast %tid : index to i32
  %end = index.cast %panels : i32 to index
  scf.for %t = [%origin to %end step %step] {
    %tile = index.cast %t : index to i32
    %at = scalar.addi %first, %tile : i32
    %raw_h = index.cast %at : i32 to index
    %h = index.assume %raw_h [range(%raw_h, 0, 831)] : index
    %start = scalar.shli %tile, %shift : i32
    %pos = scalar.addi %base, %start : i32
    %left = scalar.subi %num, %start : i32
    %count = scalar.minsi %left, %rows : i32
    view.store %expert, %desc[%h, 0] : i32, view<832x4xi32>
    view.store %pos, %desc[%h, 1] : i32, view<832x4xi32>
    view.store %count, %desc[%h, 2] : i32, view<832x4xi32>
  }
  scf.for %r = [%tid to %n step %stride] {
    %raw = view.load %id[%r] : view<20480xi32> -> i32
    %ix = index.cast %raw : i32 to index
    %ex = index.assume %ix [range(%ix, 0, 511)] : index
    %ticket = view.atomic.rmw<addi> %c1, %counts[1, %ex] {ordering = relaxed, scope = workgroup} : i32, view<3x512xi32> -> i32
    %slot = index.cast %ticket : i32 to index
    %dst = index.assume %slot [range(%slot, 0, 20479)] : index
    %route = index.cast %r : index to i32
    view.store %route, %order[%dst] : i32, view<20480xi32>
  }
  kernel.return
}"""

# Do not read uninitialized W2 outputs for inactive tokens.
MIX = """kernel.def export("pp_moe_mix") @pp_moe_mix() {
  %nx = index.constant 6 : index
  %ny = index.constant 1 : index
  %nt = index.constant 128 : index
  %nz = index.constant 1 : index
  %batch = index.constant 2048 : index
  kernel.launch.config workgroups(%nx, %ny, %batch) workgroup_size(%nt, %nz, %nz) : index
} launch(%partials: buffer, %coefficients: buffer, %output: buffer, %meta: buffer) {
  %batch_id = kernel.workgroup.id<z> : index
  %o = index.constant 0 : offset
  %lane = kernel.workitem.id<x> : index
  %p = buffer.view %partials[%o] : buffer -> view<2048x10x768xf32>
  %w = buffer.view %coefficients[%o] : buffer -> view<2048x10xf32>
  %y = buffer.view %output[%o] : buffer -> view<2048x768xf32>
  %block = kernel.workgroup.id<x> : index
  %width = index.constant 128 : index
  %base = index.mul %block, %width : index
  %i = index.add %base, %lane : index
  %start = index.constant 0 : index
  %step = index.constant 1 : index
  %end = index.constant 10 : index
  %init = scalar.constant 0.0 : f32
  %metadata = buffer.view %meta[%o] : buffer -> view<6xi32>
  %length = view.load %metadata[4] : view<6xi32> -> i32
  %row = index.cast %batch_id : index to i32
  %active = scalar.cmpi slt, %row, %length : i32
  %stop = scf.select %active, %end, %start : index
  %sum = scf.for %r = [%start to %stop step %step](%acc = %init : f32) -> (f32) {
    %v = view.load %p[%batch_id, %r, %i] : view<2048x10x768xf32> -> f32
    %coeff = view.load %w[%batch_id, %r] : view<2048x10xf32> -> f32
    %next = scalar.fmaf %v, %coeff, %acc : f32
    scf.yield %next : f32
  }
  view.store %sum, %y[%batch_id, %i] : f32, view<2048x768xf32>
  kernel.return
}"""


def inline_lut(tag=""):
    # Paired BF16 encodings for (0,.5), (1,1.5), (2,3), (4,6).
    # E8M0 = 0 or 1 requires subnormal handling. Saturate overflowing
    # magnitudes to infinity before the packed addition can wrap.
    constants = dict(
        slope=128 * 65537,
        exp_shift=23,
        bias=1 << 23,
        tiny=32 << 16,
        small=64 << 16,
        pair=64 << 16,
        sub=96 * 65536 + 64,
        third=192 * 65536 + 128,
        fourth=320 * 65536 + 256,
        top3=253,
        top4=252,
        inf=0x7F807F80,
        nanpair=0x7FC07FC0,
        minimum=0,
        reserved=255,
    )
    return (
        "\n".join(f"      %{key}{tag} = scalar.constant {val} : i32" for key, val in constants.items())
        + f"""
      %lowcode{tag} = scalar.cmpi eq, %u{tag}, %minimum{tag} : i32
      %isnan{tag} = scalar.cmpi eq, %u{tag}, %reserved{tag} : i32
      %subhalf{tag} = scf.select %lowcode{tag}, %tiny{tag}, %small{tag} : i32
      %exponent{tag} = scalar.shli %u{tag}, %exp_shift{tag} : i32
      %halfexp{tag} = scalar.subi %exponent{tag}, %bias{tag} : i32
      %pair0{tag} = scalar.maxsi %halfexp{tag}, %subhalf{tag} : i32
      %rep{tag} = scalar.muli %u{tag}, %slope{tag} : i32
      %second{tag} = scalar.addi %rep{tag}, %pair{tag} : i32
      %pair1{tag} = scf.select %lowcode{tag}, %sub{tag}, %second{tag} : i32
      %big3{tag} = scalar.cmpi ugt, %u{tag}, %top3{tag} : i32
      %big4{tag} = scalar.cmpi ugt, %u{tag}, %top4{tag} : i32
      %t3{tag} = scalar.addi %rep{tag}, %third{tag} : i32
      %t4{tag} = scalar.addi %rep{tag}, %fourth{tag} : i32
      %pair2{tag} = scf.select %big3{tag}, %inf{tag}, %t3{tag} : i32
      %pair3{tag} = scf.select %big4{tag}, %inf{tag}, %t4{tag} : i32
"""
        + "".join(f"      %packed{i}{tag} = scf.select %isnan{tag}, %nanpair{tag}, %pair{i}{tag} : i32\n" for i in range(4))
        + f"""      %pairs{tag} = vector.from_elements %packed0{tag}, %packed1{tag}, %packed2{tag}, %packed3{tag} : vector<4xi32>
      %lut{tag} = vector.bitcast %pairs{tag} : vector<4xi32> to vector<8xbf16>"""
    )


def _store(var, half, row, tag):
    # Two 16-byte planes per K16 fragment. Eight adjacent lanes span
    # all 32 dword banks instead of striding by 40 bytes per lane.
    return "\n".join(
        f"""      {var}part{i}{tag} = vector.slice {var}{tag}[{8 * i}] : vector<16xbf16> -> vector<8xbf16>
      vector.store {var}part{i}{tag}, %lds[{half * 2 + i}, {row}, 0] : vector<8xbf16>, {LDS}"""
        for i in range(2)
    )


def _load(var, half, row, tag):
    return f"""      {var}part0{tag} = vector.load %lds[{half * 2}, {row}, 0] : {LDS} -> vector<8xbf16>
      {var}part1{tag} = vector.load %lds[{half * 2 + 1}, {row}, 0] : {LDS} -> vector<8xbf16>
      {var}{tag} = vector.concat<0> {var}part0{tag}, {var}part1{tag} : vector<8xbf16>, vector<8xbf16> -> vector<16xbf16>"""


def _mma(rows, tag, part):
    # Each of four waves owns 32 columns. Two subfragments process
    # the even and odd K positions, matching the MXFP4 nibble planes.
    for h in range(2):
        for j in range(2):
            yield _load(f"%bv{h}_{j}", h, f"%br{j}", tag)
            yield f"      %rhs{h}_{j}{tag} = vector.fragment<rhs> %bv{h}_{j}{tag} shape [%c16, %c16] : vector<16xbf16>"
        for i in range(rows // 16):
            yield _load(f"%av{h}_{i}", h, f"%ar{i}", tag)
            yield f"      %lhs{h}_{i}{tag} = vector.fragment<lhs> %av{h}_{i}{tag} shape [%c16, %c16] : vector<16xbf16>"
            for j in range(2):
                src = f"%next{i}_{j}_k{part - 1}" if part else f"%acc{i}_{j}"
                if h:
                    src = f"%mid{i}_{j}{tag}"
                dst = "next" if h else "mid"
                yield f"      %{dst}{i}_{j}{tag} = vector.mma %lhs{h}_{i}{tag}, %rhs{h}_{j}{tag}, {src} : vector<16xbf16>, vector<16xbf16>, vector<8xf32>"


def _epilogue(stage, m, y):
    # Each lane owns alternating rows of its two columns. W1 applies the
    # original BF16 clamp/square epilogue in sorted K32-major W2 layout.
    out = []
    emit = out.append
    for r in range(m // 2):
        emit(f"""    %delta{r} = index.constant {2 * r} : index
    %row{r} = index.add %delta{r}, %half : index
    %write{r} = index.cmp ult, %row{r}, %count : index
    scf.if %write{r} {{
      %addr{r} = index.add %base, %row{r} : index
      %dst{r} = index.assume %addr{r} [range(%addr{r}, 0, 20479)] : index""")
        if stage == 2:
            emit(f"""      %id{r} = view.load %ids[%dst{r}] : view<20480xi32> -> i32
      %raw{r} = index.cast %id{r} : i32 to index
      %route{r} = index.assume %raw{r} [range(%raw{r}, 0, 20479)] : index""")
        for j in range(2):
            p = f"%v{r}_{j}"
            emit(f"""      {p}sum = vector.extract %sum{r // 8}_{j}[{r % 8}] : vector<8xf32> -> f32
      {p}bf = scalar.fptrunc {p}sum : f32 to bf16
      {p}f = scalar.extf {p}bf : bf16 to f32""")
            if stage == 1:
                emit(f"""      {p}small = scalar.mulf {p}f, %inv : f32
      {p}t = scalar.tanhf<afn> {p}small : f32
      {p}scaled = scalar.mulf {p}t, %factor : f32
      {p}pos = scalar.maxnumf {p}scaled, %bound : f32
      {p}sq = scalar.mulf {p}pos, {p}pos : f32
      {p}val = scalar.fptrunc {p}sq : f32 to bf16
      {p}k = index.rem %col{j}, %c32 : index
      view.store {p}val, %y[%block, %dst{r}, {p}k] : bf16, {y}""")
            else:
                emit(f"      view.store {p}f, %y[%route{r}, %col{j}] : f32, {y}")
        emit("    }")
    return "\n".join(out)


def _k32(stage, m, a, part):
    tag = f"_k{part}"

    out = []
    emit = out.append
    emit(f"""      %bytes16{tag} = vector.bitcast %lut{tag} : vector<8xbf16> to vector<16xi8>
      %lo{tag}, %hi{tag} = vector.deinterleave<0> %bytes16{tag} : vector<16xi8> -> vector<8xi8>, vector<8xi8>
      %words{tag} = vector.bitcast %q{tag} : vector<16xi8> to vector<4xi32>
      %l{tag} = vector.shli %words{tag}, %shift : vector<4xi32>
      %right{tag} = vector.shrui %words{tag}, %shift : vector<4xi32>
      %left{tag} = vector.bitcast %l{tag} : vector<4xi32> to vector<16xi8>
      %odd{tag} = vector.bitcast %right{tag} : vector<4xi32> to vector<16xi8>
      {BAR}""")
    for h, bits, sign in ((0, "q", "left"), (1, "odd", "q")):
        emit(f"""      %ix{h}{tag} = vector.andi %{bits}{tag}, %mask : vector<16xi8>
      %sg{h}{tag} = vector.andi %{sign}{tag}, %sign : vector<16xi8>
      %low{h}{tag} = vector.table.lookup %lo{tag}[%ix{h}{tag}] : vector<8xi8>, vector<16xi8> -> vector<16xi8>
      %abs{h}{tag} = vector.table.lookup %hi{tag}[%ix{h}{tag}] : vector<8xi8>, vector<16xi8> -> vector<16xi8>
      %high{h}{tag} = vector.ori %abs{h}{tag}, %sg{h}{tag} : vector<16xi8>
      %joined{h}{tag} = vector.interleave<0> %low{h}{tag}, %high{h}{tag} : vector<16xi8>, vector<16xi8> -> vector<32xi8>
      %bf{h}{tag} = vector.bitcast %joined{h}{tag} : vector<32xi8> to vector<16xbf16>""")
        emit(_store(f"%bf{h}", h, "%wr", tag))
    emit(f"      %loader{tag} = index.cmp ult, %tid, %limit{m} : index\n      scf.if %loader{tag} {{")
    if stage == 1:
        emit(f"""      %fp{tag} = vector.load %x[%token, %j{tag}, 0] : {a} -> vector<32xf32>
      %bits{tag} = vector.bitcast %fp{tag} : vector<32xf32> to vector<64xbf16>
      %discard{tag}, %act{tag} = vector.deinterleave<0> %bits{tag} : vector<64xbf16> -> vector<32xbf16>, vector<32xbf16>""")
    else:
        emit(f"      %act{tag} = vector.load %x[%j{tag}, %slot, 0] : {a} -> vector<32xbf16>")
    emit(
        f"      %x0{tag}, %x1{tag} = vector.deinterleave<0> %act{tag} : vector<32xbf16> -> vector<16xbf16>, vector<16xbf16>"
    )
    for h in range(2):
        emit(_store(f"%x{h}", h, "%tid", tag))
    emit("      }")
    emit("      " + BAR)
    out.extend(_mma(m, tag, part))
    return "\n".join(out)


def _path(stage, m, a, w, s, y):
    out = [
        f"""    %limit{m} = index.constant {m} : index
    %lower{m} = index.constant {m - 16} : index
    %fits{m} = index.cmp ule, %count, %limit{m} : index
    %above{m} = index.cmp ugt, %count, %lower{m} : index
    %choose{m} = scalar.andi %fits{m}, %above{m} : i1
    scf.if %choose{m} {{"""
    ]
    emit = out.append
    for i in range(m // 16):
        emit(f"""    %start{i} = index.constant {i * 16} : index
    %ar{i} = index.add %start{i}, %lane : index""")
    cells = [f"{i}_{j}" for i in range(m // 16) for j in range(2)]

    def fields(expr):
        return ", ".join(expr.replace("@", c) for c in cells)

    types = fields("vector<8xf32>")

    sums = fields("%sum@")
    init = fields("%acc@ = %init : vector<8xf32>")
    values = fields("%next@_k3")
    loop = f"    {sums} = scf.for %group = [%origin to %end step %step]({init}) -> ({types}) {{"
    if stage == 2:
        # Packed W2 has 128 adjacent columns per K32. Issue four coalesced
        # loads 2048 bytes apart before consuming the low scale byte.
        emit(f"""    %stride = index.constant 4 : index
    %byte = scalar.constant 255 : i32
{loop}
      %startK = index.mul %group, %stride : index
      %codes = view.load %s[%e, %tile, %group, %tid] : {s} -> i32""")
        for part in range(4):
            emit(f"""      %deltaK{part} = index.constant {part} : index
      %j_k{part} = index.add %startK, %deltaK{part} : index
      %q_k{part} = vector.load %w[%e, %tile, %j_k{part}, %tid, 0] : {w} -> vector<16xi8>""")
    else:
        # Read one contiguous K128 segment of each raw 384-byte row.
        emit(f"""{loop}

      %strideK = index.constant 4 : index
      %startK = index.mul %group, %strideK : index
      %codes = view.load %s[%e, %col, %group] : {s} -> i32
      %line = vector.load %w[%e, %col, %group, 0] : {w} -> vector<64xi8>""")
    # Both projections retain the original K32 accumulator order.
    for part in range(4):
        tag = f"_k{part}"
        if stage == 2:
            emit(f"""      %shr{part} = scalar.constant {8 * part} : i32
      %word{part} = scalar.shrui %codes, %shr{part} : i32
      %u{tag} = scalar.andi %word{part}, %byte : i32""")
        else:
            emit(f"""      %delta{part} = index.constant {part} : index
      %j{tag} = index.add %startK, %delta{part} : index
      %shr{part} = scalar.constant {8 * part} : i32
      %mask{part} = scalar.constant 255 : i32
      %byte{part} = scalar.shrui %codes, %shr{part} : i32
      %u{tag} = scalar.andi %byte{part}, %mask{part} : i32
      %q{tag} = vector.slice %line[{16 * part}] : vector<64xi8> -> vector<16xi8>""")
        emit(inline_lut(tag))
        emit(_k32(stage, m, a, part))
    emit(f"      scf.yield {values} : {types}\n    }}")
    emit(_epilogue(stage, m, y))
    emit("    }")
    return "\n".join(out)


def projection(stage, *, mtp=False, attention=False, draft_q4=False):
    # The 64-row allocation and the RHS offset stay fixed across tails.
    width = 128
    cap, off = 832, 13312
    # Shared attention favors adjacent W1 panels except with the Q4 draft.
    near = not draft_q4 if attention else mtp
    group = 8 if near and stage == 1 else 1
    if group > 1:
        coords = f"""  %colgroup = kernel.workgroup.id<x> : index
  %panelgroup = kernel.workgroup.id<y> : index
  %grouping = index.constant {group} : index
  %panel = index.rem %colgroup, %grouping : index
  %tile = index.div %colgroup, %grouping : index
  %g = index.madd %panelgroup, %grouping, %panel : index"""
    else:
        coords = """  %tile = kernel.workgroup.id<x> : index
  %g = kernel.workgroup.id<y> : index"""
    m = 64
    n, k = (4096, 768) if stage == 1 else (768, 4096)
    a = "view<2048x24x32xf32>" if stage == 1 else "view<128x20480x32xbf16>"
    y = "view<20480x768xf32>" if stage == 2 else "view<128x20480x32xbf16>"
    w = "view<512x4096x6x64xi8>" if stage == 1 else "view<512x6x128x128x16xi8>"
    s = "view<512x4096x6xi32>" if stage == 1 else "view<512x6x32x128xi32>"
    out = [
        f"""kernel.def export("pp_moe_w{stage}") @pp_moe_w{stage}() {{
  %nx = index.constant {n // width * group} : index
  %ny = index.constant {cap // group} : index
  %nt = index.constant {width} : index
  %unit = index.constant 1 : index
  kernel.launch.config workgroups(%nx, %ny, %unit) workgroup_size(%nt, %unit, %unit) : index
}} launch(%input: buffer, %packed: buffer, %scales: buffer, %permutation: buffer, %output: buffer) {{
  %o = index.constant 0 : offset
  %off = index.constant {off} : offset
  %desc = buffer.view %permutation[%o] : buffer -> view<{cap}x4xi32>
  %ids = buffer.view %permutation[%off] : buffer -> view<20480xi32>
  %x = buffer.view %input[%o] : buffer -> {a}
  %w = buffer.view %packed[%o] : buffer -> {w}
  %s = buffer.view %scales[%o] : buffer -> {s}
  %y = buffer.view %output[%o] : buffer -> {y}
  %bytes = index.constant 12288 : offset
  %sm = buffer.alloca<workgroup> align(16) %bytes : buffer
  %lds = buffer.view %sm[%o] : buffer -> {LDS}
{coords}
  %tid = kernel.workitem.id<x> : index
  %origin = index.constant 0 : index
  %step = index.constant 1 : index
  %c16 = index.constant 16 : index
  %c32 = index.constant 32 : index
  %width = index.constant {width} : index
  %rows = index.constant {m} : index
  %end = index.constant {k // 128} : index
  %num = view.load %desc[%g, 2] : view<{cap}x4xi32> -> i32
  %count = index.cast %num : i32 to index
  %live = index.cmp ugt, %count, %origin : index
  scf.if %live {{
    %expert = view.load %desc[%g, 0] : view<{cap}x4xi32> -> i32
    %base32 = view.load %desc[%g, 1] : view<{cap}x4xi32> -> i32
    %raw = index.cast %expert : i32 to index
    %e = index.assume %raw [range(%raw, 0, 511)] : index
    %base = index.cast %base32 : i32 to index
    %lane = index.rem %tid, %c16 : index
    %local = index.rem %tid, %c32 : index
    %half = index.div %local, %c16 : index
    %wave = index.div %tid, %c32 : index
    %b0 = index.madd %wave, %c32, %lane : index
    %b1 = index.add %b0, %c16 : index
    %wr = index.add %rows, %tid : index
    %br0 = index.add %rows, %b0 : index
    %br1 = index.add %rows, %b1 : index
    %col = index.madd %tile, %width, %tid : index
    %col0 = index.madd %tile, %width, %b0 : index
    %col1 = index.add %col0, %c16 : index
    %valid = index.cmp ult, %tid, %count : index
    %safe = scf.select %valid, %tid, %origin : index
    %offset = index.add %base, %safe : index
    %slot = index.assume %offset [range(%offset, 0, 20479)] : index
    %mask = vector.splati 7 : vector<16xi8>
    %sign = vector.splati -128 : vector<16xi8>
    %shift = vector.splati 4 : vector<4xi32>
    %seed = vector.splatf 0.0 : vector<8xf32>
    %init = vector.fragment<init> %seed shape [%c16, %c16] : vector<8xf32>"""
    ]
    emit = out.append
    if stage == 1:
        emit("""    %route = view.load %ids[%slot] : view<20480xi32> -> i32
    %idx = index.cast %route : i32 to index
    %r = index.assume %idx [range(%idx, 0, 20479)] : index
    %topk = index.constant 10 : index
    %token = index.div %r, %topk : index
    %bound = scalar.constant 0.0 : f32
    %factor = scalar.constant 16.0 : f32
    %inv = scalar.constant 0.0625 : f32
    %block = index.div %col0, %c32 : index""")
    for rows in (16, 32, 48, 64):
        emit(_path(stage, rows, a, w, s, y))
    return "\n".join(out + ["  }", "  kernel.return", "}"])


def exports(*, mtp=False, attention=False, draft_q4=False):
    w1 = projection(1, mtp=mtp, attention=attention, draft_q4=draft_q4)
    return {"sort": SORT, "w1": w1, "w2": projection(2), "mix": MIX}


KERNEL = re.compile(r'(?ms)^kernel\.def export\("pp_moe_(sort|w1|w2|mix)"\).*?^}$')
STAGE = re.compile(
    r"(?ms)^command\.def public @(llm_(?:advance|verify|seam))\(\) launch\(%weights: buffer,.*?^}$"
)
PARAM = re.compile(
    r'(?m)^  (%w\d+) = command\.parameter %weights, "(layers\.(\d+)\.experts\.ALL\.w2\.weight(_scale)?)" : (view<\d+xi8>)$'
)
SCRATCH = "  %bind_dst = buffer.alloca<global> align(256) %bind_dst_bytes : buffer\n"
PROMPT = "  scf.if %prompt {\n"
DECODE = "\n  } else {"


def _bindings(body):
    """Keep the same ordered root after DCE for either value of %prompt."""
    args = []
    packed = {}

    def declare(m):
        raw, key, layer, scale, ty = m.groups()
        expected = "view<50331648xi8>" if scale else "view<805306368xi8>"
        if ty != expected or raw in packed:
            raise ValueError(f"Invalid W2 view: {key}")
        var = "%pppanel_" + raw[1:]
        packed[raw] = (int(layer), bool(scale), var)
        args.extend(((raw, ty), (var, ty)))
        return m[0] + f'\n  {var} = command.parameter %weights, "ppw2.{key}" : {ty}'

    body = PARAM.sub(declare, body)
    if [(l, s) for l, s, _ in packed.values()] != [(l, s) for l in LAYERS for s in (False, True)]:
        raise ValueError("Expected all 28 ordered W2 code/scale pairs")
    if body.count(SCRATCH) != 1:
        raise ValueError("Missing unconditional pp_touch scratch")
    # Advance can drop raw W2 in prefill or packed W2 in decode. Verify
    # and seam share root 0 with advance. Touch both views on every root.
    launches = []
    for i in range(0, len(args), 8):
        names, types = zip(*args[i : i + 8])
        launches.append(
            f"  kernel.launch @pp_touch({', '.join(names)}, %bind_dst) : ({', '.join(types)}, buffer)\n"
        )
    return body.replace(SCRATCH, SCRATCH + "".join(launches)), packed


def _prompt(text, packed):
    # 832 four-word descriptors, followed by all 20480 route IDs.
    sizes = re.compile(r"(?m)^(  %pp_perm(\d+)_bytes = index.constant )81920 : offset$")
    if [int(i) for _, i in sizes.findall(text)] != list(range(len(LAYERS))):
        raise ValueError("Expected 2048-token permutation buffers")
    text = sizes.sub(r"\g<1>95232 : offset", text)
    order = re.findall(r"kernel\.launch @pp_moe_(sort|w1|w2|mix)\(", text)
    if order != ["sort", "w1", "w2", "mix"] * len(LAYERS):
        raise ValueError("Unexpected prompt schedule")

    def redirect(m):
        prefix, q, s, slot = m.groups()
        i = int(slot)
        if i >= len(LAYERS) or q not in packed or s not in packed:
            raise ValueError("Unbound W2 projection")
        if packed[q][:2] != (LAYERS[i], False) or packed[s][:2] != (LAYERS[i], True):
            raise ValueError("W2 projection does not match its route plan")
        return f"{prefix}{packed[q][2]}, {packed[s][2]}, %pp_perm{slot},"

    text, count = re.subn(
        r"(kernel\.launch @pp_moe_w2\(%\w+, )(%w\d+), (%w\d+), %pp_perm(\d+),", redirect, text
    )
    text, mixes = re.subn(
        r"(?m)^(  kernel\.launch @pp_moe_mix\([^)]+)\) : \(buffer, buffer, buffer\)$",
        r"\1, %metadata) : (buffer, buffer, buffer, buffer)",
        text,
    )
    if count != len(LAYERS) or mixes != len(LAYERS):
        raise ValueError("Unexpected W2 or mix signature")
    return text


def apply(src, *, attention=False, draft_q4=False):
    """Transform the tail5 graph after verifier_grid and decode_grid."""
    stages = STAGE.findall(src)
    if stages not in (["llm_advance", "llm_seam"], ["llm_advance", "llm_verify", "llm_seam"]):
        raise ValueError("Unexpected trunk stages")
    mtp = "llm_verify" in stages
    grid = "verify_fuse_gdp" if mtp else "decode_fuse_gdp"
    if f"kernel.launch @{grid}(" not in src or '"ppw2.' in src:
        raise ValueError("Run once, after decode_grid.configure")
    if KERNEL.findall(src) != ["sort", "w1", "w2", "mix"] or "view<2048x10x4096xbf16>" not in src:
        raise ValueError("Expected raw 2048-token BF16 expert projections")

    def command(m):
        body, packed = _bindings(m[0])
        if m[1] != "llm_advance":
            return body
        pre, branches = body.split(PROMPT, 1)
        prompt, decode = branches.split(DECODE, 1)
        return pre + PROMPT + _prompt(prompt, packed) + DECODE + decode

    replacements = exports(mtp=mtp, attention=attention, draft_q4=draft_q4)
    return STAGE.sub(command, KERNEL.sub(lambda m: replacements[m[1]], src))


def configure(package, *, attention=False):
    """Select W1 before the optional shared attention pass. Pack weights separately."""
    package = Path(package)
    program = package / "program/llm.loom"
    manifest = package / "model.json"
    card = json.loads(manifest.read_text())
    files = card["variants"]["native"]["services"]["chat"]["parameters"]["model"]["files"]
    paths = {f["path"] for f in files}
    if (
        card["presets"]["chat"]["execution"]["prefill_capacity"] != 2048
        or not {"parameter/aq.safetensors", "parameter/n16.safetensors"} <= paths
    ):
        raise ValueError("WMMA requires --width 2048 --aligned-q4 --tiled-weights")
    if SIDECAR in paths:
        raise ValueError("Duplicate W2 sidecar")
    result = apply(program.read_text(), attention=attention, draft_q4="parameter/draftq.safetensors" in paths)
    files.append({"path": SIDECAR, "format": "safetensors"})
    program.write_text(result)
    manifest.write_text(json.dumps(card, indent=2) + "\n")
