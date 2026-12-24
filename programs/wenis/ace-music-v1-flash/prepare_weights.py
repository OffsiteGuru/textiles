#!/usr/bin/env python3
"""Prepare ACE-Music/ACE-Music-V1-Flash weights for this Loom package."""
import argparse
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hf-dir", type=Path, required=True, help="Local ACE-Music/ACE-Music-V1-Flash snapshot directory")
    ap.add_argument("--pkg-dir", type=Path, required=True, help="Target package directory containing model.json")
    args = ap.parse_args()

    w_dst = args.pkg_dir / "weights"
    param_dir = args.pkg_dir / "parameter"
    (w_dst / "lm" / "loop").mkdir(parents=True, exist_ok=True)
    (w_dst / "dit").mkdir(parents=True, exist_ok=True)
    param_dir.mkdir(parents=True, exist_ok=True)

    copies = [
        ("lm/tokenizer.json", "lm/tokenizer.json"),
        ("lm/model.safetensors", "lm/model.safetensors"),
        ("lm/loop/weights.safetensors", "lm/loop/weights.safetensors"),
        ("dit/weights.safetensors", "dit/weights.safetensors"),
    ]
    for src_rel, dst_rel in copies:
        dst_file = w_dst / dst_rel
        if not dst_file.exists():
            shutil.copy2(args.hf_dir / src_rel, dst_file)

    t0 = time.perf_counter()
    src = args.hf_dir / "decoder" / "weights.safetensors"
    dst = param_dir / "decoder_f16.safetensors"
    out = {}
    with safe_open(str(src), framework="pt", device="cpu") as f:
        for k in sorted(f.keys()):
            t = f.get_tensor(k)
            if k == "output_conv.weight":
                out[k] = t.contiguous().float()
            elif k.endswith(".weight") and t.ndim == 4:
                out[k] = t.permute(1, 2, 0, 3).contiguous().half()
            elif k.endswith(".weight") and t.ndim == 2:
                out[k] = t.contiguous().half()
            else:
                out[k] = t.contiguous().float()
    save_file(out, str(dst))
    print(f"Wrote parameter/decoder_f16.safetensors ({len(out)} tensors, {dst.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
