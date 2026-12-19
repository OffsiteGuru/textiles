"""The pinned source checkpoint and the target sets derived from it.

A checkpoint directory holds the four consolidated SafeTensors shards plus
``consolidated.safetensors.index.json`` (the tensor -> shard map), and
optionally ``edits.json`` and ``params.json``.  Nothing here downloads
anything; the directory is passed in on the command line.

Every set of tensors the package needs is a pure filter over the index, so no
side manifest has to be vendored:

* the BF16 trunk is ``layers.*`` minus the quantisation scales (``qscale``) and
  the DSA ``indexer``, plus four fixed top-level tensors;
* ``index.safetensors`` is the ``.attention.indexer.`` tensors (layers and
  MTP), minus scales;
* ``mtp.safetensors`` is every ``mtp*`` tensor minus scales and indexer;
* the routed experts are stored per-expert in the checkpoint and regrouped here
  into the single ``layers.N.experts.ALL.*`` / ``mtp_layers.0.experts.ALL.*``
  ``[512, ...]`` tensors the program binds.
"""

import hashlib
import json
import re
from pathlib import Path

from . import stio

#: The four top-level tensors that go in ``io.safetensors``.  These are fixed
#: by the model architecture (embedding, final norm, output head, and the
#: wide-residual readout); they are the only non-``layers`` trunk tensors.
IO_KEYS = (
    "tok_embeddings.weight",
    "norm.weight",
    "output.weight",
    "wide_residual_readout.read_logit",
)

#: Number of routed experts per MoE layer, and the placeholder the grouped
#: tensor name uses in place of the expert index.
NUM_EXPERTS = 512

_EXPERT_RE = re.compile(r"^(?P<pre>.*?)\.experts\.(?P<idx>\d+)\.(?P<post>.*)$")


def _is_scale(name):
    return ".qscale_weight" in name


def _is_indexer(name):
    return ".indexer." in name


class Checkpoint:
    """Read-only view of a consolidated SafeTensors checkpoint."""

    def __init__(self, directory, verify_edits=True):
        self.dir = Path(directory)
        index_path = self.dir / "consolidated.safetensors.index.json"
        if not index_path.is_file():
            raise FileNotFoundError(index_path)
        weight_map = json.loads(index_path.read_text())["weight_map"]
        self.weight_map = weight_map
        edits_path = self.dir / "edits.json"
        self.edits = json.loads(edits_path.read_text()) if edits_path.is_file() else {}
        self._headers = {}
        self._handles = {}
        self._verify_edits = verify_edits

    # -- shard access ---------------------------------------------------------
    def _header(self, shard):
        """Return ``{name: Tensor}`` for one shard, reading it once."""
        if shard not in self._headers:
            self._headers[shard] = {t.name: t for t in stio.read_header(self.dir / shard)[1]}
        return self._headers[shard]

    def _handle(self, shard):
        if shard not in self._handles:
            self._handles[shard] = (self.dir / shard).open("rb")
        return self._handles[shard]

    def _tensor(self, name):
        shard = self.weight_map.get(name)
        if shard is None:
            raise KeyError(name)
        t = self._header(shard).get(name)
        if t is None:
            raise KeyError(name)
        return shard, t

    def info(self, name):
        """Return ``(dtype, shape)`` for a source tensor."""
        _shard, t = self._tensor(name)
        return t.dtype, t.shape

    def read(self, name, chunk=1 << 23):
        """Yield the raw bytes of one source tensor in ``chunk``-sized pieces."""
        shard, t = self._tensor(name)
        f = self._handle(shard)
        f.seek(t.begin)
        remaining = t.nbytes
        while remaining > 0:
            data = f.read(min(chunk, remaining))
            if not data:
                raise IOError(f"short read on {name}")
            remaining -= len(data)
            yield data

    def read_concat(self, names, chunk=1 << 23):
        """Yield the concatenation of several source tensors, in order."""
        for name in names:
            yield from self.read(name, chunk)

    def read_span(self, name, begin, end, chunk=1 << 23):
        """Yield bytes ``[begin, end)`` of one source tensor (tensor-relative).

        Used to read a bounded block of rows at a time so that quantising a
        large projection never holds the whole tensor in memory.
        """
        shard, t = self._tensor(name)
        if begin < 0 or end < begin or end > t.nbytes:
            raise ValueError(f"{name}: bad span [{begin}, {end}) of {t.nbytes}")
        f = self._handle(shard)
        f.seek(t.begin + begin)
        remaining = end - begin
        while remaining > 0:
            data = f.read(min(chunk, remaining))
            if not data:
                raise IOError(f"short read on {name}")
            remaining -= len(data)
            yield data

    def close(self):
        for f in self._handles.values():
            f.close()
        self._handles.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    # -- integrity ----------------------------------------------------------
    def verify_edits(self, names=None):
        """Check edited tensors against their post-edit SHA-256 (``after``).

        ``edits.json`` lists the BF16 projections the abliteration edit
        changed.  Verifying ``after`` confirms the directory really is the
        edited checkpoint the package was built from.  Returns the number of
        tensors checked.
        """
        if not self.edits:
            return 0
        checked = 0
        for name, meta in self.edits.items():
            if names is not None and name not in names:
                continue
            digest = hashlib.sha256()
            for data in self.read(name):
                digest.update(data)
            if digest.hexdigest() != meta["after"]:
                raise ValueError(f"edit hash mismatch for {name}")
            checked += 1
        return checked


# -- target filters ---------------------------------------------------------
def trunk_layer_names(weight_map):
    """``layers.*`` tensors for the BF16 trunk, minus scales and indexer."""
    return [k for k in weight_map
            if k.startswith("layers.") and not _is_scale(k) and not _is_indexer(k)]


def io_names(weight_map):
    """The four fixed top-level trunk tensors, in :data:`IO_KEYS` order."""
    missing = [k for k in IO_KEYS if k not in weight_map]
    if missing:
        raise KeyError(f"checkpoint is missing io tensors: {missing}")
    return list(IO_KEYS)


def indexer_names(weight_map):
    """DSA indexer tensors for ``index.safetensors`` (layers and MTP)."""
    return sorted(k for k in weight_map
                  if k.startswith(("layers.", "mtp_layers."))
                  and ".attention.indexer." in k and not _is_scale(k))


def mtp_names(weight_map):
    """Every MTP tensor except scales and indexer, for ``mtp.safetensors``."""
    return [k for k in weight_map
            if k.startswith("mtp") and not _is_scale(k) and not _is_indexer(k)]


def group_experts(names):
    """Split tensor names into ordered output entries.

    Returns a list of ``(output_name, source_names)`` sorted by output name.
    Per-expert tensors are regrouped into a single ``.experts.ALL.*`` entry
    whose ``source_names`` are the 512 experts in numeric order; every other
    name maps to itself.  The caller resolves dtype/shape (grouped entries
    prepend the expert axis) and streams the bytes.
    """
    groups = {}   # template -> {expert_index: source_name}
    plain = []
    for name in names:
        m = _EXPERT_RE.match(name)
        if m:
            template = f"{m['pre']}.experts.ALL.{m['post']}"
            groups.setdefault(template, {})[int(m["idx"])] = name
        else:
            plain.append(name)
    entries = [(name, [name]) for name in plain]
    for template, experts in groups.items():
        if sorted(experts) != list(range(NUM_EXPERTS)):
            raise ValueError(f"{template}: expected {NUM_EXPERTS} experts, "
                             f"found {len(experts)}")
        entries.append((template, [experts[i] for i in range(NUM_EXPERTS)]))
    entries.sort(key=lambda e: e[0])
    return entries
