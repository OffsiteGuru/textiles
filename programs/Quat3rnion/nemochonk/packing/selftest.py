#!/usr/bin/env python3
"""Tiny-fixture self-tests for the weight-prep tools. No real checkpoint needed.

Run:  python selftest.py            (uses a temp work dir; set TMPDIR as desired)

Covers the pieces that are cheap to prove locally: the Q4/Q8 quantiser against
the reference packer's own known-answer vectors, BF16 widening, both lossless
re-indexers, the SafeTensors reader/writer, the target filters, an end-to-end
build of trunk/index/mtp/q4, and integration builds of the aq / n16 / draftq
files checked against the binding names and shapes the real program uses
(``aq.q4.<name>``, ``n16.<name>``, ``q4.<name>``), plus a guard that the
row-blocked streaming quantisers equal whole-tensor quantisation.  Full-size
reproduction of the real 95B checkpoint is the separate heavy gate.
"""

import json
import shutil
import struct
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loompack import build, checkpoint, numeric, stio  # noqa: E402

FAILURES = []


def _check(cond, label):
    print(("[ OK ] " if cond else "[FAIL] ") + label)
    if not cond:
        FAILURES.append(label)


# -- quantiser ------------------------------------------------------------
def test_quant_known_answer():
    """The reference pack_dense.check() vectors, re-expressed in NumPy."""
    x = np.array([list(range(-8, 8)) * 2], dtype=np.float32)      # [1, 32]
    _check(numeric.pack_q(x, 4).tolist() == [[0, 60] + [i * 17 for i in range(16)]],
           "Q4_0 known-answer block matches reference")
    _check(numeric.pack_q(x, 8)[0, 2].item() == 129, "Q8_0 known-answer byte matches reference")
    z = np.zeros_like(x)
    _check(not numeric.pack_q(z, 8).any(), "Q8_0 of zeros is all-zero")
    _check(numeric.pack_q(z, 4)[0, 2:].tolist() == [136] * 16, "Q4_0 of zeros packs to 0x88")
    # scale must be FP16 of the symmetric Q4 scale: for a block whose min is
    # the larger magnitude, scale = min / -8  (here -4 / -8 = 0.5)
    blk = np.array([[-4.0] * 16 + [3.0] * 16], dtype=np.float32)
    scale_bytes = numeric.pack_q(blk, 4)[0, :2].tobytes()
    _check(float(np.frombuffer(scale_bytes, dtype=np.float16)[0]) == 0.5,
           "Q4_0 scale is FP16(min / -8) = 0.5")


def test_bf16_widen_known_values():
    raw = np.array([0x3F80, 0x4000, 0x3F00, 0xC000], dtype="<u2").tobytes()
    out = numeric.bf16_to_f32(raw)
    _check(out.tolist() == [1.0, 2.0, 0.5, -2.0], "BF16->FP32 widens known bit patterns exactly")


# -- lossless re-indexers --------------------------------------------------
def test_wtile_n16_lossless():
    n, k = 32, 256
    words = np.arange(n * k, dtype="<i2").reshape(n, k)
    tiled = numeric.wtile_n16(words.tobytes(), n, k)
    back = (np.frombuffer(tiled, dtype="<i2").reshape(n // 16, k // 16, 16, 16)
            .transpose(0, 2, 1, 3).reshape(n, k))
    _check((back == words).all(), "n16 tile is a lossless re-index (inverse round-trips)")
    _check(len(tiled) == n * k * 2, "n16 tile preserves byte count")


def test_q4_aligned_is_permutation():
    rng = np.random.default_rng(0)
    for k in (768, 1536, 3072, 4096, 6144, 12288):
        n = 8
        x = rng.normal(size=(n, k)).astype(np.float32)
        q = numeric.pack_q(x, 4)
        aligned = numeric.q4_aligned_pack(q.tobytes(), n, k)
        _check(len(aligned) == q.size, f"aligned Q4 (k={k}) preserves byte count")
        src = np.frombuffer(q.tobytes(), dtype=np.uint8)
        dst = np.frombuffer(aligned, dtype=np.uint8)
        _check(np.array_equal(np.sort(src), np.sort(dst)), f"aligned Q4 (k={k}) is a permutation of source bytes")


def test_pack_moe_expert_lossless():
    rng = np.random.default_rng(42)
    specs = [
        (1, False, (4096, 384), (32, 24, 128, 16)),
        (1, True,  (4096, 24),  (32, 6,  128, 4)),
        (2, False, (768, 2048), (6,  128, 128, 16)),
        (2, True,  (768, 128),  (6,  32,  128, 4)),
    ]
    for stage, is_scale, raw_shape, packed_shape in specs:
        src = rng.integers(0, 256, size=raw_shape, dtype=np.uint8)
        packed = numeric.pack_moe_expert(src.tobytes(), stage, is_scale)
        _check(len(packed) == src.size,
               f"pack_moe_expert(w{stage}, scale={is_scale}) preserves byte count")
        back = (np.frombuffer(packed, dtype=np.uint8)
                .reshape(packed_shape).swapaxes(1, 2).reshape(raw_shape))
        _check(np.array_equal(back, src),
               f"pack_moe_expert(w{stage}, scale={is_scale}) round-trips losslessly")


# -- SafeTensors I/O -------------------------------------------------------
def test_stio_roundtrip(tmp: Path):
    path = tmp / "rt.safetensors"
    data = {"a": np.arange(4, dtype=np.float32), "b": b"\x01\x02"}
    entries = [("a", "F32", (2, 2), data["a"]), ("b", "U8", (2,), data["b"])]
    stio.write_file(path, entries)
    _header, tensors = stio.read_header(path)
    _check([t.name for t in tensors] == ["a", "b"], "SafeTensors writer stores tensors in order")
    with stio.Shard(path) as sh:
        _check(np.frombuffer(sh.get("a"), dtype="<f4").tolist() == list(range(4)),
               "SafeTensors round-trips an F32 tensor")
        _check(sh.get("b") == b"\x01\x02", "SafeTensors round-trips raw bytes")
    # the header region must be 256-byte aligned and valid JSON
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = f.read(n)
        _check((8 + n) % 256 == 0, "SafeTensors header is 256-byte aligned")
        _check(json.loads(header)["a"]["dtype"] == "F32", "SafeTensors header round-trips as JSON")
    try:
        stio.write_file(path, entries)
        _check(False, "SafeTensors writer refuses to overwrite without force")
    except FileExistsError:
        _check(True, "SafeTensors writer refuses to overwrite without force")


# -- target filters on a synthetic map -----------------------------------
def test_filters_synthetic():
    wm = {
        "tok_embeddings.weight": "s", "norm.weight": "s", "output.weight": "s",
        "wide_residual_readout.read_logit": "s",
        "layers.0.attention.wq.weight": "s",
        "layers.0.attention.wq.qscale_weight": "s",
        "layers.0.attention.indexer.wk.weight": "s",
        "mtp_layers.0.attention_norm.weight": "s",
        "mtp_layers.0.attention.indexer.wk.weight": "s",
        "patch_merger.merging_layer.weight": "s",
    }
    _check(checkpoint.io_names(wm) == list(checkpoint.IO_KEYS), "io filter returns the four io keys")
    _check(checkpoint.trunk_layer_names(wm) == ["layers.0.attention.wq.weight"],
           "trunk filter keeps layers.* and drops scales/indexer")
    _check(checkpoint.indexer_names(wm) == ["layers.0.attention.indexer.wk.weight",
                                            "mtp_layers.0.attention.indexer.wk.weight"],
           "indexer filter keeps indexer tensors, drops scales")
    _check(sorted(checkpoint.mtp_names(wm)) == ["mtp_layers.0.attention_norm.weight"],
           "mtp filter drops indexer")
    experts = [f"layers.0.experts.{i}.w1.weight" for i in range(checkpoint.NUM_EXPERTS)]
    entries = checkpoint.group_experts(experts)
    _check(entries == [("layers.0.experts.ALL.w1.weight", experts)],
           "group_experts regroups 512 experts in numeric order")


def test_q4_target_derivation_synthetic():
    llm = '''
    command.def public @x() launch(%weights: buffer) {
      %w0 = command.parameter %weights, "q4.layers.0.attention.wq.weight" : view<1xi8>
      %w1 = command.parameter %weights, "aq.q4.output.weight" : view<1xi8>
      %w2 = command.parameter %weights, "q4.mtp_layers.0.attention.wo.weight" : view<1xi8>
      %w3 = command.parameter %weights, "n16.layers.0.attention.wo.weight" : view<1xi8>
      command.return
    }
    '''
    _check(build.q4_targets(llm) == {"layers.0.attention.wq.weight", "output.weight"},
           "q4_targets = q4 + aq bindings minus mtp")
    _check(build.aq_targets(llm) == {"output.weight"}, "aq_targets strips the aq.q4. prefix")
    _check(build.n16_targets(llm) == {"layers.0.attention.wo.weight"}, "n16_targets strips n16.")


# -- end-to-end on a synthetic checkpoint --------------------------------
def _fake_bf16(name, shape):
    """Deterministic, finite BF16 bit patterns for a fixture tensor."""
    rng = np.random.default_rng(zlib.crc32(name.encode()) % 2 ** 32)
    f32 = (rng.normal(size=shape) * 2.0).astype("<f4")
    return (f32.view("<u4") >> np.uint32(16)).astype("<u2")


def _read_file(path):
    """Return ``{tensor_name: raw_bytes}`` for a SafeTensors file."""
    with stio.Shard(path) as sh:
        return {t.name: sh.get(t.name) for t in sh.tensors}


def _make_checkpoint(dirpath: Path):
    tensors = {
        "tok_embeddings.weight": ("BF16", (8, 4)),
        "norm.weight": ("BF16", (4,)),
        "output.weight": ("BF16", (8, 4)),
        "wide_residual_readout.read_logit": ("BF16", (3,)),
        "layers.0.attention.wq.weight": ("BF16", (8, 64)),
        "layers.0.attention.wo.weight": ("BF16", (16, 16)),
        "layers.7.attention.wq.weight": ("BF16", (16, 16)),
        "layers.0.attention.indexer.wk.weight": ("BF16", (8, 16)),
        "mtp_layers.0.attention_norm.weight": ("BF16", (8,)),
    }
    shard = "consolidated-00001-of-00001.safetensors"
    entries = []
    for name, (dtype, shape) in tensors.items():
        raw = _fake_bf16(name, shape).astype("<u2").tobytes()
        entries.append((name, dtype, shape, raw))
    stio.write_file(dirpath / shard, entries)
    (dirpath / "consolidated.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {n: shard for n in tensors}}))


def test_end_to_end(tmp: Path):
    ckdir = tmp / "ckpt"
    ckdir.mkdir()
    _make_checkpoint(ckdir)
    pkg = tmp / "pkg"
    (pkg / "program").mkdir(parents=True)
    (pkg / "program" / "llm.loom").write_text(
        'command.def public @x() launch(%weights: buffer) {\n'
        '  %w0 = command.parameter %weights, "q4.layers.0.attention.wq.weight" : view<1xi8>\n'
        '  command.return\n}\n')
    param = pkg / "parameter"
    param.mkdir()

    with checkpoint.Checkpoint(ckdir, verify_edits=False) as ckpt:
        build.build_trunk(ckpt, param)
        build.build_index(ckpt, param)
        build.build_mtp(ckpt, param)
        build.build_q4(ckpt, param, (pkg / "program" / "llm.loom").read_text())

    # io.safetensors holds exactly the four io tensors
    _header, io_tensors = stio.read_header(param / "io.safetensors")
    _check(sorted(t.name for t in io_tensors) == sorted(checkpoint.IO_KEYS),
           "io.safetensors contains exactly the four io tensors")

    # Raw-copy fidelity: every trunk/index/mtp tensor must equal the source bytes.
    copied = {
        "io.safetensors": list(checkpoint.IO_KEYS),
        "layers_00.safetensors": ["layers.0.attention.wq.weight",
                                  "layers.0.attention.wo.weight"],
        "layers_06.safetensors": ["layers.7.attention.wq.weight"],
        "index.safetensors": ["layers.0.attention.indexer.wk.weight"],
        "mtp.safetensors": ["mtp_layers.0.attention_norm.weight"],
    }
    with checkpoint.Checkpoint(ckdir) as src:
        for fname, names in copied.items():
            out = _read_file(param / fname)
            for n in names:
                _check(out.get(n) == b"".join(src.read(n)),
                       f"{fname}: {n} is byte-identical to the source tensor")

    # layers_00 has the two layer-0 tensors; layers_06 has layer 7; others empty
    _h, l00 = stio.read_header(param / "layers_00.safetensors")
    _check(sorted(t.name for t in l00) == ["layers.0.attention.wo.weight",
                                           "layers.0.attention.wq.weight"],
           "layers_00.safetensors holds exactly the layer-0 trunk tensors")
    _h, l06 = stio.read_header(param / "layers_06.safetensors")
    _check([t.name for t in l06] == ["layers.7.attention.wq.weight"],
           "layers_06.safetensors holds the layer-7 trunk tensor")
    _h, l12 = stio.read_header(param / "layers_12.safetensors")
    _check(l12 == [], "unused layer file is written empty")

    _h, idx = stio.read_header(param / "index.safetensors")
    _check([t.name for t in idx] == ["layers.0.attention.indexer.wk.weight"],
           "index.safetensors holds the indexer tensor")
    _h, mtp = stio.read_header(param / "mtp.safetensors")
    _check([t.name for t in mtp] == ["mtp_layers.0.attention_norm.weight"],
           "mtp.safetensors holds the mtp tensor")

    # q4_layers_00 quantises the one Q4 target; shape/dtype must be right
    _h, q4 = stio.read_header(param / "q4_layers_00.safetensors")
    _check([t.name for t in q4] == ["q4.layers.0.attention.wq.weight"],
           "q4_layers_00 holds the quantised target")
    if q4:
        t = q4[0]
        # reference layout: [n, k//32 * 18] for a [n, k] BF16 source (k = 64)
        _check(t.dtype == "U8" and t.shape == (8, 36),
               "q4 target is U8 [n, k//32*18] = [8, 36] for an [8,64] BF16 source")


def _make_binding_checkpoint(dirpath: Path, tensors):
    """Write a synthetic one-shard checkpoint for binding-level tests.

    ``tensors`` maps name -> (dtype, shape, fill) where ``fill`` is ``"rand"``
    for deterministic random BF16 patterns or ``"zeros"`` for all-zero bytes.
    """
    shard = "consolidated-00001-of-00001.safetensors"
    entries = []
    for name, (dtype, shape, fill) in tensors.items():
        if fill == "zeros":
            raw = bytes(_shape_bytes(dtype, shape))
        else:
            raw = _fake_bf16(name, shape).astype("<u2").tobytes()
        entries.append((name, dtype, shape, raw))
    stio.write_file(dirpath / shard, entries)
    (dirpath / "consolidated.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {n: shard for n in tensors}}))


def _shape_bytes(dtype, shape):
    n = 1
    for d in shape:
        n *= d
    return n * stio.DTYPES[dtype]


def _bind(*names):
    """A synthetic llm.loom fragment binding each name as a parameter view."""
    lines = ["command.def public @x() launch(%weights: buffer) {"]
    for i, name in enumerate(names):
        lines.append(f'  %w{i} = command.parameter %weights, "{name}" : view<1xi8>')
    lines.append("  command.return")
    lines.append("}")
    return "\n".join(lines) + "\n"


def test_vision(tmp: Path):
    src = tmp / "pixtral"
    src.mkdir()
    name = "vision_encoder.patch_conv.weight"
    adapter = "vision_language_adapter.w_out.weight"
    _make_binding_checkpoint(src, {
        name: ("BF16", (4, 3), "rand"),
        adapter: ("BF16", (2, 4), "rand"),
        "output.weight": ("BF16", (4, 4), "zeros"),
    })
    encoder = _bind(name, adapter).replace("1xi8", "24xi8", 1).replace("1xi8", "16xi8")
    with checkpoint.Checkpoint(src) as ckpt:
        path, = build.build_vision(ckpt, src, encoder)
        with stio.Shard(path) as vision:
            _check(vision.names() == [name, adapter], "Pixtral binds only encoder and adapter weights")
            for key in vision.names():
                _check(vision.get(key) == b"".join(ckpt.read(key)), f"lossless BF16 copy: {key}")
        for bad in ("", encoder.replace("24xi8", "48xi8"), encoder.replace(adapter, "missing.weight")):
            try:
                build.build_vision(ckpt, src, bad, force=True)
            except (KeyError, ValueError):
                continue
            _check(False, "invalid vision bindings must fail")


def test_aq_binding_names_and_shapes(tmp: Path):
    """aq.safetensors must use the real ``aq.q4.<name>`` binding keys, flat
    ``[n * k//32 * 18]`` U8, and include every MTP aq key the program binds."""
    ckdir = tmp / "aq-ckpt"
    ckdir.mkdir()
    _make_binding_checkpoint(ckdir, {
        "layers.5.attention.wk.weight": ("BF16", (64, 3072), "rand"),
        "mtp_layers.0.attention.wq.weight": ("BF16", (64, 3072), "zeros"),
    })
    out = tmp / "aq-out"
    out.mkdir()
    llm = _bind("aq.q4.layers.5.attention.wk.weight",
                "aq.q4.mtp_layers.0.attention.wq.weight")
    with checkpoint.Checkpoint(ckdir, verify_edits=False) as ckpt:
        build.build_aq(ckpt, out, llm)
    _h, tensors = stio.read_header(out / "aq.safetensors")
    want = {"aq.q4.layers.5.attention.wk.weight",
            "aq.q4.mtp_layers.0.attention.wq.weight"}
    _check({t.name for t in tensors} == want,
           "aq.safetensors keys are exactly the aq.q4.<name> bindings")
    _check(all(t.dtype == "U8" and t.shape == (64 * 1728,) for t in tensors),
           "aq tensors are flat U8 [n * k//32*18]")
    _check(any("mtp" in t.name for t in tensors),
           "aq.safetensors includes the MTP wq binding")
    data = _read_file(out / "aq.safetensors")
    # All-zero source: the aligned layout is codes-then-scales.  The code half
    # is all 0x88 (Q4_0 zero code); the scale half is FP16 -0.0 (00 80), which
    # is what the reference's ``where(-lo > hi, lo, hi) / -8`` yields for zeros.
    z = data["aq.q4.mtp_layers.0.attention.wq.weight"]
    cut = 64 * 3072 // 2
    _check(z[:cut] == b"\x88" * cut and z[cut:] == b"\x00\x80" * (64 * 3072 // 32),
           "aq of zeros is codes(0x88) then scales(FP16 -0.0) in aligned order")
    # Random source: aligned output must be a permutation of the plain Q4 bytes.
    r = data["aq.q4.layers.5.attention.wk.weight"]
    with checkpoint.Checkpoint(ckdir, verify_edits=False) as src_ckpt:
        plain = numeric.quantize_bf16(
            b"".join(src_ckpt.read("layers.5.attention.wk.weight")), 64, 3072, 4)
    _check(np.array_equal(np.sort(plain.view(np.uint8).ravel()),
                          np.sort(np.frombuffer(r, dtype=np.uint8))),
           "aq of a random tensor permutes the Q4 bytes without duplication")


def test_n16_binding_names_and_shapes(tmp: Path):
    """n16.safetensors must use ``n16.<name>`` keys, BF16
    ``[n//16, k//16, 16, 16]`` tiles, and stay a lossless re-index."""
    ckdir = tmp / "n16-ckpt"
    ckdir.mkdir()
    name = "layers.5.attention.wk.weight"
    _make_binding_checkpoint(ckdir, {name: ("BF16", (64, 3072), "rand")})
    out = tmp / "n16-out"
    out.mkdir()
    with checkpoint.Checkpoint(ckdir, verify_edits=False) as ckpt:
        build.build_n16(ckpt, out, _bind(f"n16.{name}"))
    _h, tensors = stio.read_header(out / "n16.safetensors")
    _check([t.name for t in tensors] == [f"n16.{name}"],
           "n16.safetensors keys are exactly the n16.<name> bindings")
    _check(all(t.dtype == "BF16" and t.shape == (4, 192, 16, 16) for t in tensors),
           "n16 tensor is BF16 [n//16, k//16, 16, 16]")
    src = np.frombuffer(
        b"".join(checkpoint.Checkpoint(ckdir, verify_edits=False).read(name)),
        dtype="<i2").reshape(64, 3072)
    tiled = np.frombuffer(_read_file(out / "n16.safetensors")[f"n16.{name}"],
                          dtype="<i2").reshape(4, 192, 16, 16)
    back = tiled.transpose(0, 2, 1, 3).reshape(64, 3072)
    _check((back == src).all(), "n16 file content is the lossless tile of the source")


def test_draftq_binding_names_and_shapes(tmp: Path):
    """draftq.safetensors must hold the three fixed MTP projections as
    ``q4.<name>`` U8 ``[n*k//32, 18]`` flat-block tensors."""
    ckdir = tmp / "dq-ckpt"
    ckdir.mkdir()
    _make_binding_checkpoint(ckdir, {
        n: ("BF16", (64, 3072), "zeros") for n in build.DRAFT_PROJECTIONS
    })
    out = tmp / "dq-out"
    out.mkdir()
    with checkpoint.Checkpoint(ckdir, verify_edits=False) as ckpt:
        build.build_draftq(ckpt, out)
    _h, tensors = stio.read_header(out / "draftq.safetensors")
    _check(sorted(t.name for t in tensors) ==
           sorted(f"q4.{n}" for n in build.DRAFT_PROJECTIONS),
           "draftq.safetensors keys are exactly q4.<mtp projection>")
    _check(all(t.dtype == "U8" and t.shape == (64 * 3072 // 32, 18) for t in tensors),
           "draftq tensors are U8 [n*k//32, 18] flat blocks")
    data = _read_file(out / "draftq.safetensors")
    # Zero source: every 18-byte block row is [FP16 -0.0 scale][16 x 0x88 code],
    # the reference draft-Q4 layout (scale = where(-lo > hi, lo, hi) / -8).
    row = b"\x00\x80" + b"\x88" * 16
    _check(all(v == row * (64 * 3072 // 32) for v in data.values()),
           "draftq of zeros is scale-then-code flat blocks, reference layout")


def test_row_block_streaming_matches_whole_tensor(tmp: Path):
    """The row-blocked streaming quantisers must equal whole-tensor
    quantisation byte for byte, even with a tiny block size."""
    name = "layers.3.attention.wq.weight"
    n, k = 48, 3072
    ckdir = tmp / "rb-ckpt"
    ckdir.mkdir()
    _make_binding_checkpoint(ckdir, {name: ("BF16", (n, k), "rand")})
    whole = numeric.quantize_bf16(
        b"".join(checkpoint.Checkpoint(ckdir, verify_edits=False).read(name)),
        n, k, 4)
    out = tmp / "rb-out"
    out.mkdir()
    saved, build.ROW_BLOCK = build.ROW_BLOCK, 7   # force many chunks of a small tensor
    try:
        with checkpoint.Checkpoint(ckdir, verify_edits=False) as ckpt:
            build.build_q4(ckpt, out, _bind(f"q4.{name}"))
            build.build_aq(ckpt, out, _bind(f"aq.q4.{name}"))
    finally:
        build.ROW_BLOCK = saved
    q4 = _read_file(out / "q4_layers_00.safetensors")[f"q4.{name}"]
    _check(q4 == whole.reshape(n, -1).tobytes(),
           "row-blocked Q4 output equals whole-tensor Q4 output")
    aq = _read_file(out / "aq.safetensors")[f"aq.q4.{name}"]
    _check(aq == numeric.q4_aligned_pack(whole.tobytes(), n, k),
           "row-blocked aligned Q4 output equals whole-tensor aligned output")

    # Also verify per_row aligned streaming (k=4096) matches whole-tensor packing
    name2 = "layers.3.attention.wo.weight"
    n2, k2 = 24, 4096
    ckdir2 = tmp / "rb-ckpt-4096"
    ckdir2.mkdir()
    _make_binding_checkpoint(ckdir2, {name2: ("BF16", (n2, k2), "rand")})
    whole2 = numeric.quantize_bf16(
        b"".join(checkpoint.Checkpoint(ckdir2, verify_edits=False).read(name2)),
        n2, k2, 4)
    out2 = tmp / "rb-out-4096"
    out2.mkdir()
    saved, build.ROW_BLOCK = build.ROW_BLOCK, 7
    try:
        with checkpoint.Checkpoint(ckdir2, verify_edits=False) as ckpt2:
            build.build_aq(ckpt2, out2, _bind(f"aq.q4.{name2}"))
    finally:
        build.ROW_BLOCK = saved
    aq2 = _read_file(out2 / "aq.safetensors")[f"aq.q4.{name2}"]
    _check(aq2 == numeric.q4_aligned_pack(whole2.tobytes(), n2, k2),
           "row-blocked per_row aligned Q4 (k=4096) equals whole-tensor aligned output")


def main():
    tmp = Path(tempfile.mkdtemp(prefix="loomprep-selftest-"))
    try:
        test_quant_known_answer()
        test_bf16_widen_known_values()
        test_wtile_n16_lossless()
        test_q4_aligned_is_permutation()
        test_pack_moe_expert_lossless()
        test_stio_roundtrip(tmp)
        test_filters_synthetic()
        test_q4_target_derivation_synthetic()
        test_end_to_end(tmp)
        test_vision(tmp)
        test_aq_binding_names_and_shapes(tmp)
        test_n16_binding_names_and_shapes(tmp)
        test_draftq_binding_names_and_shapes(tmp)
        test_row_block_streaming_matches_whole_tensor(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if FAILURES:
        print(f"\n{len(FAILURES)} FAILURE(S): {FAILURES}")
        return 1
    print("\nALL SELF-TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
