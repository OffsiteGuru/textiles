"""Minimal SafeTensors reader and writer.

The format (little-endian throughout):

    u64  header length N
    N bytes of JSON: {name: {"dtype": str, "shape": [ints],
                             "data_offsets": [start, end]}, ...}
    raw tensor data, each tensor contiguous, tensors placed in the order the
    header lists them.

Only the dtypes this model uses are supported.  Reading a tensor returns its
raw bytes; nothing is decoded unless a caller asks for it.  Writing takes raw
bytes per tensor, so the BF16 trunk and the copied indexer/MTP files are
pure byte motion with no floating point involved.

The header is padded with spaces so that 8 + len(header) is a multiple of 256,
matching the alignment the reference packer uses.
"""

import json
import struct
from pathlib import Path

#: dtype name -> element size in bytes.
DTYPES = {
    "BF16": 2, "F16": 2, "F32": 4, "F64": 8,
    "U8": 1, "I8": 1, "U16": 2, "I16": 2, "U32": 4, "I32": 4, "U64": 8, "I64": 8,
    "F8_E4M3": 1, "F8_E5M2": 1, "F4": 1,
}

_HEADER_ALIGN = 256


class Tensor:
    """One tensor: its metadata plus a callable that yields its raw bytes."""

    __slots__ = ("name", "dtype", "shape", "begin", "end")

    def __init__(self, name, dtype, shape, begin, end):
        self.name = name
        self.dtype = dtype
        self.shape = tuple(shape)
        self.begin = begin
        self.end = end

    @property
    def nbytes(self):
        n = 1
        for d in self.shape:
            n *= d
        return n * DTYPES[self.dtype]

    def __repr__(self):  # pragma: no cover - debugging aid
        return f"Tensor({self.name!r}, {self.dtype}, {list(self.shape)})"


def read_header(path):
    """Return (data_start, [Tensor, ...]) for a SafeTensors file, in order."""
    path = Path(path)
    with path.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
        data_start = f.tell()
    tensors = []
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        dtype = meta["dtype"]
        if dtype not in DTYPES:
            raise ValueError(f"{path.name}: unsupported dtype {dtype!r} for {name}")
        begin, end = meta["data_offsets"]
        t = Tensor(name, dtype, meta["shape"], data_start + begin, data_start + end)
        if t.nbytes != end - begin:
            raise ValueError(f"{path.name}: {name} offsets do not match its shape")
        tensors.append(t)
    return data_start, tensors


class Shard:
    """Random-access reader over one consolidated shard."""

    def __init__(self, path):
        self.path = Path(path)
        self._f = None
        _, self.tensors = read_header(self.path)
        self._index = {t.name: t for t in self.tensors}

    def names(self):
        return [t.name for t in self.tensors]

    def get(self, name):
        t = self._index[name]
        if self._f is None:
            self._f = self.path.open("rb")
        self._f.seek(t.begin)
        return self._f.read(t.nbytes)

    def close(self):
        if self._f is not None:
            self._f.close()
            self._f = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def _pad(header_bytes):
    """Pad the header so that 8 + len(header) is a multiple of 256."""
    pad = (-8 - len(header_bytes)) % _HEADER_ALIGN
    return header_bytes + b" " * pad


def _shape_nbytes(dtype, shape):
    n = 1
    for d in shape:
        n *= d
    return n * DTYPES[dtype]


def _iter_chunks(source):
    """Yield ``source`` as byte chunks.

    Accepts ``bytes``/``bytearray``/``memoryview`` (one chunk), any object with
    a ``tobytes`` method such as a NumPy array (one chunk), or a zero-argument
    callable returning an iterable of ``bytes`` chunks (streamed).  Streaming
    keeps multi-gigabyte tensors off the heap one chunk at a time.
    """
    if isinstance(source, (bytes, bytearray, memoryview)):
        yield bytes(source)
    elif hasattr(source, "tobytes"):
        yield source.tobytes()
    elif callable(source):
        yield from source()
    else:
        raise TypeError(f"cannot write tensor data of type {type(source).__name__}")


def write_file(path, entries, force=False):
    """Write a SafeTensors file.

    ``entries`` is a sequence of ``(name, dtype, shape, source)``.  ``source``
    supplies the tensor's bytes; see :func:`_iter_chunks` for the accepted
    forms.  Tensors are stored in the given order.  The file is written to a
    temporary name and atomically renamed.  An existing file is left untouched
    unless ``force`` is true.
    """
    path = Path(path)
    if path.exists() and not force:
        raise FileExistsError(path)
    header = {}
    pos = 0
    planned = []
    for name, dtype, shape in ((e[0], e[1], e[2]) for e in entries):
        if dtype not in DTYPES:
            raise ValueError(f"unsupported dtype {dtype!r} for {name}")
        size = _shape_nbytes(dtype, shape)
        header[name] = {"dtype": dtype, "shape": list(shape),
                        "data_offsets": [pos, pos + size]}
        pos += size
        planned.append(size)
    hb = _pad(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    tmp = path.with_name(path.name + ".part")
    with tmp.open("wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for (name, _dtype, _shape, source), size in zip(entries, planned):
            written = 0
            for chunk in _iter_chunks(source):
                f.write(chunk)
                written += len(chunk)
            if written != size:
                raise ValueError(f"{name}: wrote {written} bytes, expected {size}")
        f.flush()
    tmp.replace(path)
    return path
