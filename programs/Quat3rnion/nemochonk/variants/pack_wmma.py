"""Convert or verify in-place coalesced MXFP4 MoE expert weights (w1/w2) for a 31-file package.

When building from the public checkpoint with ``packing/prep.py``, routed-expert
``w1`` and ``w2`` weights and scales are already written in the coalesced
``[512, ntiles, kblocks, 128, elem]`` layout inside ``layers_*.safetensors`` and
``mtp.safetensors`` (no ``ppw2.safetensors`` sidecar is needed).

Use this tool only to migrate an older prebuilt ``parameter/`` directory whose
``experts.ALL.w{1,2}`` tensors are still in raw ``[512, N, K]`` order, or with
``--verify-only`` to validate E8M0 scale ranges across all 29 MoE layers.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import time

import numpy as np

TRUNK_LAYERS = (
    5, 7, 9, 12, 14, 16, 18, 21, 23, 25, 27, 30, 32, 34,
    36, 39, 41, 43, 45, 48, 50, 52, 54, 57, 59, 61, 64, 66,
)
SHAPES = {1: (4096, 768), 2: (768, 4096)}
# Measured E8M0 extrema (covers all 28 trunk layers + MTP layer 0).
SCALE_RANGE = {1: (61, 125), 2: (90, 126)}
KEY_RE = re.compile(r"(?:layers\.(\d+)|mtp_layers\.0)\.experts\.ALL\.w([12])\.weight(_scale)?$")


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
        raw = f.read(n)
        table = json.loads(raw, object_pairs_hook=_unique)
    return 8 + n, raw, table


def records(param_dir, experts=512):
    index = {}
    candidates = sorted(param_dir.glob("layers_*.safetensors"))
    mtp = param_dir / "mtp.safetensors"
    if mtp.is_file():
        candidates.append(mtp)
    for path in candidates:
        start, _raw, items = header(path)
        for key, d in items.items():
            if key == "__metadata__":
                continue
            m = KEY_RE.fullmatch(key)
            if not m:
                continue
            stage, scale = int(m.group(2)), bool(m.group(3))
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
        f"layers.{l}.experts.ALL.w{j}.weight{s}"
        for l in TRUNK_LAYERS for j in (1, 2) for s in ("", "_scale")
    } | {
        f"mtp_layers.0.experts.ALL.w{j}.weight{s}"
        for j in (1, 2) for s in ("", "_scale")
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


def _repack_file(src: Path, dst: Path) -> tuple[str, int, float]:
    t0 = time.monotonic()
    data_start, hraw, table = header(src)
    targets = []
    for k, v in table.items():
        if k == "__metadata__":
            continue
        m = KEY_RE.fullmatch(k)
        if m:
            a, b = v["data_offsets"]
            targets.append((a, b, k, int(m.group(2)), bool(m.group(3))))
    if not targets:
        if src != dst:
            os.link(src, dst)
        return (src.name, 0, time.monotonic() - t0)

    targets.sort()
    file_size = src.stat().st_size
    tmp = dst.with_suffix(".safetensors.tmp")
    with src.open("rb") as fin, tmp.open("wb") as fout:
        fout.write(len(hraw).to_bytes(8, "little"))
        fout.write(hraw)
        cur = 0
        for a, b, k, stage, is_scale in targets:
            if a > cur:
                fin.seek(data_start + cur)
                rem = a - cur
                while rem > 0:
                    chunk = fin.read(min(rem, 16 * 1024 * 1024))
                    if not chunk:
                        raise EOFError(src)
                    fout.write(chunk)
                    rem -= len(chunk)
            fin.seek(data_start + a)
            ntiles, kblocks, elem = (
                ((32, 6, 4) if is_scale else (32, 24, 16))
                if stage == 1
                else ((6, 32, 4) if is_scale else (6, 128, 16))
            )
            exp_stride = ntiles * 128 * kblocks * elem
            if b - a != 512 * exp_stride:
                raise ValueError(f"{k}: length {b - a} != {512 * exp_stride}")
            for _ in range(0, 512, 16):
                raw = fin.read(16 * exp_stride)
                if len(raw) != 16 * exp_stride:
                    raise EOFError(f"{src}:{k}")
                arr = np.frombuffer(raw, dtype=np.uint8).reshape(16, ntiles, 128, kblocks, elem)
                out = np.ascontiguousarray(arr.swapaxes(2, 3))
                fout.write(memoryview(out).cast("B"))
            cur = b
        total_data = file_size - data_start
        if cur < total_data:
            fin.seek(data_start + cur)
            rem = total_data - cur
            while rem > 0:
                chunk = fin.read(min(rem, 16 * 1024 * 1024))
                if not chunk:
                    raise EOFError(src)
                fout.write(chunk)
                rem -= len(chunk)
    if tmp.stat().st_size != file_size:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"Size mismatch repacking {src}")
    os.replace(tmp, dst)
    return (src.name, len(targets), time.monotonic() - t0)


def pack(package: Path, verify_only: bool = False):
    param_dir = package / "parameter"
    index = records(param_dir)
    validate_scales(index)
    if verify_only:
        print(f"Verified 116 MXFP4 MoE tensors (28 trunk + 1 MTP) in {param_dir}")
        return
    files = sorted({t.path for t in index.values()})
    t0 = time.monotonic()
    total = 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        for name, cnt, dt in ex.map(lambda p: _repack_file(p, p), files):
            total += cnt
            print(f"  repacked {name:24s}: {cnt:2d} tensors in {dt:.2f}s", flush=True)
    if total != 116:
        raise ValueError(f"Expected 116 repacked tensors, got {total}")
    ppw2 = param_dir / "ppw2.safetensors"
    if ppw2.exists():
        ppw2.unlink()
        print(f"Removed obsolete sidecar: {ppw2}")
    print(f"Repacked {total} MXFP4 MoE tensors in-place in {time.monotonic() - t0:.2f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    pack(args.package, args.verify_only)
