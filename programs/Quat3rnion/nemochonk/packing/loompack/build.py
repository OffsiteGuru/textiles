"""Build the 32 external parameter files of the NemoChonk Nano package.

Every file is derived from two inputs only: the pinned checkpoint directory and
(for program-bound files) the Loom sources already in the
package.  Nothing is downloaded and no side manifest is vendored; the routed
experts, the indexer set and the MTP set are filters over the checkpoint index,
and the Q4 / aligned-Q4 / n16 target sets are the bindings the program itself
makes.

File groups
-----------
``io``, ``layers_00..66``        BF16 trunk, raw bytes, edit-hash verified
``index``                        DSA indexer tensors, raw bytes
``mtp``                          MTP draft tensors, experts regrouped
``q4_io``, ``q4_layers_00..66`` Q4_0 of the program's Q4 projections
``n16``                          lossless tile re-index of packed prefill weights
``draftq``                       Q4_0 of the three MTP proposal projections
``aq``                           aligned re-pack of the large Q4 projections
``vision``                       BF16 Pixtral encoder, merger and adapter
"""

import re
from functools import partial
from math import prod

from . import stio, checkpoint, numeric

#: MTP proposal projections quantised into ``draftq.safetensors`` by the
#: reference draft-Q4 tool.  Shapes are read from the checkpoint and validated
#: to be BF16 with K a multiple of 32.
DRAFT_PROJECTIONS = (
    "mtp_layers.0.attention.wo.weight",
    "mtp_layers.0.attention.wq.weight",
    "mtp_layers.0.shared_experts.w2.weight",
)

_LAYM = re.compile(r"^layers\.(\d+)\.")
_MOE_EXPERT = re.compile(r"^(?:layers\.\d+|mtp_layers\.0)\.experts\.ALL\.w([12])\.weight(_scale)?$")
_BIND = r'command\.parameter %\w+, "([^"]+)"'


# -- helpers ---------------------------------------------------------------
def _layer_of(name):
    m = _LAYM.match(name)
    return int(m.group(1)) if m else None


def _plan_copy(ckpt, names):
    """Plan raw-copy entries ``(out_name, dtype, shape, source)`` for tensors
    that are stored as-is (no expert grouping)."""
    entries = []
    for name in names:
        dtype, shape = ckpt.info(name)
        entries.append((name, dtype, shape, lambda n=name: ckpt.read(n)))
    return entries


def _read_moe_packed(ckpt, sources, stage, is_scale):
    for s in sources:
        yield numeric.pack_moe_expert(b"".join(ckpt.read(s)), stage, is_scale)


def _plan_trunk(ckpt, names):
    """Plan BF16 trunk and MTP entries, regrouping routed experts into
    ``.experts.ALL`` and packing MXFP4 ``w1``/``w2`` weights and scales
    in-place into coalesced ``[ntiles, kblocks, 128, elem]`` order."""
    entries = []
    for out_name, sources in checkpoint.group_experts(names):
        if len(sources) == 1:
            dtype, shape = ckpt.info(sources[0])
            entries.append((out_name, dtype, shape, lambda n=sources[0]: ckpt.read(n)))
        else:
            dtype, shape = ckpt.info(sources[0])
            for s in sources[1:]:
                if ckpt.info(s) != (dtype, shape):
                    raise ValueError(f"{out_name}: expert {s} shape/dtype mismatch")
            m = _MOE_EXPERT.match(out_name)
            if m:
                stage, is_scale = int(m.group(1)), bool(m.group(2))
                entries.append((out_name, dtype, (checkpoint.NUM_EXPERTS,) + shape,
                                partial(_read_moe_packed, ckpt, sources, stage, is_scale)))
            else:
                entries.append((out_name, dtype, (checkpoint.NUM_EXPERTS,) + shape,
                                lambda ss=sources: ckpt.read_concat(ss)))
    return entries


# -- BF16 trunk, indexer, MTP --------------------------------------------
def build_trunk(ckpt, param_dir, force=False):
    written = []
    io = checkpoint.io_names(ckpt.weight_map)
    p = stio.write_file(param_dir / "io.safetensors", _plan_trunk(ckpt, io), force)
    written.append(p)
    layers = checkpoint.trunk_layer_names(ckpt.weight_map)
    for start in range(0, 72, 6):
        group = [k for k in layers if start <= _layer_of(k) < start + 6]
        p = stio.write_file(param_dir / f"layers_{start:02}.safetensors",
                            _plan_trunk(ckpt, group), force)
        written.append(p)
    return written


def build_vision(ckpt, param_dir, encoder, force=False):
    """Preserve the BF16 tensors in the image component's binding order."""
    bindings = re.findall(_BIND + r'\s*:\s*view<(\d+)xi8>', encoder)
    if not bindings or len(bindings) != len(re.findall(_BIND, encoder)):
        raise ValueError("Expected fixed-size Pixtral weight bindings")
    if len(dict(bindings)) != len(bindings):
        raise ValueError("Duplicate Pixtral weight binding")
    entries = _plan_copy(ckpt, [name for name, _ in bindings])
    for (name, dtype, shape, _), (_, size) in zip(entries, bindings):
        if dtype != "BF16" or 2 * prod(shape) != int(size):
            raise ValueError(f"{name}: expected {size} bytes of BF16 Pixtral weights")
    return [stio.write_file(param_dir / "vision.safetensors", entries, force)]


def build_index(ckpt, param_dir, force=False):
    names = checkpoint.indexer_names(ckpt.weight_map)
    return [stio.write_file(param_dir / "index.safetensors",
                            _plan_copy(ckpt, names), force)]


def build_mtp(ckpt, param_dir, force=False):
    names = checkpoint.mtp_names(ckpt.weight_map)
    return [stio.write_file(param_dir / "mtp.safetensors",
                            _plan_trunk(ckpt, names), force)]


# -- program-derived target sets -----------------------------------------
def _bound_names(llm_src, prefix):
    """Unique tensor names bound under ``prefix`` (prefix stripped)."""
    found = set(re.findall(_BIND, llm_src))
    out = set()
    for name in found:
        if name.startswith(prefix):
            out.add(name[len(prefix):])
    return out


_Q4_BIND = r'command\.parameter %\w+, "q4\.([^"]+)"'
_AQ_BIND = r'command\.parameter %\w+, "aq\.q4\.([^"]+)"'


def q4_targets(llm_src):
    """BF16 projections the program quantises to Q4 (dense target set).

    These are the tensors bound as ``q4.<name>`` plus those bound as the
    aligned ``aq.q4.<name>``, minus the MTP proposal projections (which live in
    ``draftq``/``aq`` and are handled separately).
    """
    q4 = set(re.findall(_Q4_BIND, llm_src))
    aq = set(re.findall(_AQ_BIND, llm_src))
    return {n for n in (q4 | aq) if not n.startswith("mtp")}


def n16_targets(llm_src):
    """Packed prefill projections bound as ``n16.<name>``."""
    return _bound_names(llm_src, "n16.")


def aq_targets(llm_src):
    """Large Q4 projections bound as ``aq.q4.<name>`` (dense-style names)."""
    return set(re.findall(_AQ_BIND, llm_src))


# -- Q4, n16, draftq, aq (streamed one tensor at a time) ----------------
#: Rows quantised per chunk when streaming a projection, so that even the
#: 262144-row output head never holds more than a modest block in memory.
ROW_BLOCK = 4096

_BF16_ITEM = 2  # bytes per BF16 element


def _require_bf16(ckpt, name):
    dtype, shape = ckpt.info(name)
    if dtype != "BF16":
        raise ValueError(f"{name}: expected BF16 source, got {dtype}")
    if len(shape) != 2:
        raise ValueError(f"{name}: expected a 2-D projection, got shape {shape}")
    return shape


def _n16_source(ckpt, name, n, k):
    """Yield the tiled BF16 bytes of one packed prefill projection."""
    _require_bf16(ckpt, name)
    if n % 16 or k % 128:
        raise ValueError(f"{name}: n16 tile needs n%16==0 and k%128==0, got {n}x{k}")
    yield numeric.wtile_n16(b"".join(ckpt.read(name)), n, k)


def _q4_source(ckpt, name, n, k, bits):
    """Yield one projection's Q4/Q8 bytes in the reference ``[n, k//32*(2+4*bits)]``
    layout, reading and quantising ``ROW_BLOCK`` rows at a time."""
    _require_bf16(ckpt, name)
    if k % 32:
        raise ValueError(f"{name}: K={k} is not a multiple of 32")
    stride = k * _BF16_ITEM
    for start in range(0, n, ROW_BLOCK):
        rows = min(ROW_BLOCK, n - start)
        raw = b"".join(ckpt.read_span(name, start * stride, (start + rows) * stride))
        yield numeric.quantize_bf16(raw, rows, k, bits).reshape(rows, -1).tobytes()


def _draftq_source(ckpt, name, n, k):
    """Yield one MTP proposal projection's Q4 bytes in the flat ``[n*k//32, 18]``
    layout the draft-Q4 tool uses."""
    _require_bf16(ckpt, name)
    if k % 32:
        raise ValueError(f"{name}: K={k} is not a multiple of 32")
    yield numeric.quantize_bf16(b"".join(ckpt.read(name)), n, k, 4).tobytes()


def _aq_source(ckpt, name, n, k):
    """Yield one projection's aligned Q4 bytes, reading and repacking
    ``ROW_BLOCK`` rows at a time.

    For ``global`` layouts (``k % 1024 != 0``, e.g. 768, 1536, 3072), codes
    stream first and scales follow at the end.  For ``per_row`` layouts
    (``k % 1024 == 0``, e.g. 4096, 6144, 12288), each row is self-contained
    and streams straight to disk.
    """
    _require_bf16(ckpt, name)
    mode, _, _ = numeric.q4_aligned_layout_spec(k)
    stride = k * _BF16_ITEM
    scales = bytearray()
    for start in range(0, n, ROW_BLOCK):
        rows = min(ROW_BLOCK, n - start)
        raw = b"".join(ckpt.read_span(name, start * stride, (start + rows) * stride))
        aligned = numeric.q4_aligned_pack(
            numeric.quantize_bf16(raw, rows, k, 4).tobytes(), rows, k)
        if mode == "per_row":
            yield aligned
        else:
            cut = rows * k // 2
            yield aligned[:cut]
            scales += aligned[cut:]
    if mode == "global":
        yield bytes(scales)


def build_q4(ckpt, param_dir, llm_src, force=False):
    groups = {"io.safetensors": []}
    for start in range(0, 72, 6):
        groups[f"layers_{start:02}.safetensors"] = []
    for name in sorted(q4_targets(llm_src)):
        layer = _layer_of(name)
        if layer is None:
            groups["io.safetensors"].append(name)      # e.g. output.weight
        else:
            groups[f"layers_{(layer // 6) * 6:02}.safetensors"].append(name)
    written = []
    for trunk_name, names in groups.items():
        entries = []
        for name in names:
            n, k = _require_bf16(ckpt, name)
            entries.append((f"q4.{name}", "U8", (n, k // 32 * 18),
                            partial(_q4_source, ckpt, name, n, k, 4)))
        written.append(stio.write_file(param_dir / ("q4_" + trunk_name), entries, force))
    return written


def build_n16(ckpt, param_dir, llm_src, force=False):
    entries = []
    for name in sorted(n16_targets(llm_src)):
        n, k = _require_bf16(ckpt, name)
        entries.append((f"n16.{name}", "BF16", (n // 16, k // 16, 16, 16),
                        partial(_n16_source, ckpt, name, n, k)))
    return [stio.write_file(param_dir / "n16.safetensors", entries, force)]


def build_draftq(ckpt, param_dir, force=False):
    entries = []
    for name in DRAFT_PROJECTIONS:
        n, k = _require_bf16(ckpt, name)
        entries.append((f"q4.{name}", "U8", (n * k // 32, 18),
                        partial(_draftq_source, ckpt, name, n, k)))
    return [stio.write_file(param_dir / "draftq.safetensors", entries, force)]


def build_aq(ckpt, param_dir, llm_src, force=False):
    entries = []
    for name in sorted(aq_targets(llm_src)):
        n, k = _require_bf16(ckpt, name)
        entries.append((f"aq.q4.{name}", "U8", (n * (k // 32 * 18),),
                        partial(_aq_source, ckpt, name, n, k)))
    return [stio.write_file(param_dir / "aq.safetensors", entries, force)]
