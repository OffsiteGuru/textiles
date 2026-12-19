"""Build or verify the WMMA W2 sidecar (`parameter/ppw2.safetensors`); never replace a weight file."""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np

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

SHAPES = {1: (4096, 768), 2: (768, 4096)}
# Measured trunk E8M0 extrema. Only this model's range is qualified.
# Check W1 as well: the raw W1 prompt path uses the BF16 LUT too.
SCALE_RANGE = {1: (61, 124), 2: (90, 125)}
KEY = re.compile(r"layers\.(\d+)\.experts\.ALL\.w([12])\.weight(_scale)?")


@dataclass(frozen=True)
class Tensor:
    path: Path
    offset: int
    length: int
    stage: int
    scale: bool

    def chunks(self):
        n, k = SHAPES[self.stage]
        stride = 8 * n * (k // (32 if self.scale else 2))
        with self.path.open("rb") as f:
            f.seek(self.offset)
            for pos in range(0, self.length, stride):
                size = min(stride, self.length - pos)
                data = f.read(size)
                if len(data) != size:
                    raise EOFError(self.path)
                yield np.frombuffer(data, "u1")


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate safetensors key")
    return result


def header(path):
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        if not 0 < n <= 100_000_000:
            raise ValueError(f"Invalid header: {path}")
        table = json.loads(f.read(n), object_pairs_hook=_unique)
    return 8 + n, table


def records(directory, layers=LAYERS, experts=512):
    """Keep source file/key order: it is part of the existing ppw2 file format."""
    index = {}
    for path in sorted(directory.glob("layers_*.safetensors")):
        start, items = header(path)
        for key, d in items.items():
            m = KEY.fullmatch(key)
            if not m:
                continue
            stage, scale = int(m[2]), bool(m[3])
            n, k = SHAPES[stage]
            width = k // (32 if scale else 2)
            a, b = d["data_offsets"]
            if (
                key in index
                or d["dtype"] != "U8"
                or d["shape"] != [experts, n, width]
                or b - a != experts * n * width
                or a < 0
                or start + b > path.stat().st_size
            ):
                raise ValueError(f"Invalid or duplicate MXFP4 tensor: {key}")
            index[key] = Tensor(path, start + a, b - a, stage, scale)
    expected = {
        f"layers.{l}.experts.ALL.w{j}.weight{s}" for l in layers for j in (1, 2) for s in ("", "_scale")
    }
    if index.keys() != expected:
        raise ValueError(f"Missing/unexpected weights: {index.keys() ^ expected}")
    return index


def validate_scales(index):
    for key, tensor in index.items():
        if tensor.scale:
            lo, hi = SCALE_RANGE[tensor.stage]
            for block in tensor.chunks():
                low, high = int(block.min()), int(block.max())
                if low < lo or high > hi:
                    raise ValueError(f"{key}: E8M0 range {low}..{high} outside {lo}..{hi}")


def descriptor(index):
    table = {}
    pos = 0
    for key, tensor in index.items():
        if tensor.stage == 2:
            length = tensor.length
            table["ppw2." + key] = {"dtype": "U8", "shape": [length], "data_offsets": [pos, pos + length]}
            pos += length
    return table, pos


def transpose(x, scale):
    # [expert, N128, column, K strip, bytes] -> [expert, N128, K strip, column, bytes].
    # A code vector spans K32; a scale dword spans four consecutive K32s.
    blocks, size = (32, 4) if scale else (128, 16)
    return x.reshape(-1, 6, 128, blocks, size).swapaxes(2, 3).copy()


def _verify(index, path):
    start, table = header(path)
    expected, total = descriptor(index)
    if table != expected or path.stat().st_size != start + total:
        raise ValueError("Bad W2 sidecar header or length")
    with path.open("rb") as f:
        for name, d in table.items():
            tensor = index[name.removeprefix("ppw2.")]
            f.seek(start + d["data_offsets"][0])
            for i, x in enumerate(tensor.chunks()):
                buf = np.frombuffer(f.read(x.size), "u1")
                if tensor.scale:
                    original = buf.reshape(-1, 6, 32, 128, 4).transpose(0, 1, 3, 2, 4)
                else:
                    original = buf.reshape(-1, 6, 128, 128, 16).transpose(0, 1, 3, 2, 4)
                if not np.array_equal(original.ravel(), x):
                    raise ValueError(f"Bit mismatch: {name}, first expert in chunk {8 * i}")


def write(index, dest):
    if os.path.lexists(dest):
        raise FileExistsError(dest)
    validate_scales(index)
    table, total = descriptor(index)
    h = json.dumps(table, separators=(",", ":")).encode()
    h += b" " * ((-len(h) - 8) % 256)
    if shutil.disk_usage(dest.parent).free < total + len(h) + 8:
        raise OSError("Insufficient space for W2 sidecar")
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / dest.name
        with path.open("xb") as out:
            out.write(len(h).to_bytes(8, "little") + h)
            for name in table:
                tensor = index[name.removeprefix("ppw2.")]
                for block in tensor.chunks():
                    out.write(memoryview(transpose(block, tensor.scale)).cast("B"))
        _verify(index, path)
        os.link(path, dest)


def pack(package, verify_only=False):
    package = Path(package)
    dest = package / SIDECAR
    card = json.loads((package / "model.json").read_text())
    files = card["variants"]["native"]["services"]["chat"]["parameters"]["model"]["files"]
    if [f for f in files if f["path"] == SIDECAR] != [{"path": SIDECAR, "format": "safetensors"}]:
        raise ValueError(f"model.json does not declare {SIDECAR}")
    index = records(dest.parent)
    if verify_only:
        validate_scales(index)
        _verify(index, dest)
    else:
        write(index, dest)
    print("Verified 56 W2 tensors:", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    pack(args.package, args.verify_only)
