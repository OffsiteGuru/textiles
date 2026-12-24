#!/usr/bin/env python3
"""Prepare OpenMOSS-Team/MOSS-SoundEffect-v2.0 weights for this Loom package."""
import argparse
import shutil
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def fold_weight_norm(sd: dict) -> dict:
    out = {}
    g_keys = {k for k in sd if k.endswith(".weight_g")}
    consumed = set()
    for gk in sorted(g_keys):
        prefix = gk[: -len(".weight_g")]
        vk = prefix + ".weight_v"
        if vk not in sd:
            continue
        g = sd[gk].float()
        v = sd[vk].float()
        dims = tuple(range(1, v.ndim))
        norm_v = torch.linalg.vector_norm(v, dim=dims, keepdim=True).clamp_min(1e-12)
        out[prefix + ".weight"] = (g * (v / norm_v)).contiguous()
        consumed.add(gk)
        consumed.add(vk)
    for k, v in sd.items():
        if k not in consumed:
            out[k] = v.float().contiguous()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hf-dir", type=Path, required=True, help="Local OpenMOSS-Team/MOSS-SoundEffect-v2.0 snapshot directory")
    ap.add_argument("--pkg-dir", type=Path, required=True, help="Target package directory containing model.json")
    args = ap.parse_args()

    param_dir = args.pkg_dir / "parameter"
    te_dir = args.pkg_dir / "weights" / "text_encoder"
    param_dir.mkdir(parents=True, exist_ok=True)
    te_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(args.hf_dir / "tokenizer" / "tokenizer.json", args.pkg_dir / "tokenizer.json")
    te_dst = te_dir / "model-00001-of-00002.safetensors"
    if not te_dst.exists():
        shutil.copy2(args.hf_dir / "text_encoder" / "model-00001-of-00002.safetensors", te_dst)

    t0 = time.perf_counter()
    dit_in = load_file(str(args.hf_dir / "transformer" / "diffusion_pytorch_model.safetensors"))
    dit_out = {}
    for k, v in dit_in.items():
        t = v.to(torch.bfloat16).contiguous()
        if k == "patch_embedding.weight":
            t = t.squeeze(-1).contiguous()
        elif k.endswith("scale_shift_table"):
            t = t.squeeze(0).contiguous()
        dit_out[k] = t
    save_file(dit_out, str(param_dir / "dit_bf16.safetensors"))
    print(f"Wrote parameter/dit_bf16.safetensors ({len(dit_out)} tensors) in {time.perf_counter() - t0:.2f}s")

    t0 = time.perf_counter()
    vae_obj = torch.load(str(args.hf_dir / "vae" / "vae_128d_48k.pth"), map_location="cpu", weights_only=False)
    rates = list(vae_obj["metadata"]["kwargs"]["decoder_rates"])
    dec_sd = {k: v for k, v in vae_obj["state_dict"].items() if k.startswith(("post_quant_conv.", "decoder."))}
    folded = fold_weight_norm(dec_sd)
    vae_out = {}
    for k, v in folded.items():
        if k.endswith(".alpha"):
            vae_out[k] = v.reshape(-1).contiguous()
        elif k == "decoder.model.7.weight":
            vae_out[k] = v[0].transpose(0, 1).contiguous()
        elif any(k == f"decoder.model.{i + 1}.block.1.weight" for i in range(len(rates))):
            idx = int(k.split(".")[2]) - 1
            s = rates[idx]
            cin, cout, ks = v.shape
            assert ks == 2 * s, (k, v.shape, s)
            w = torch.empty((s, 2, cout, cin), dtype=torch.float32)
            for r in range(s):
                w[r, 0] = v[:, :, r].transpose(0, 1)
                w[r, 1] = v[:, :, r + s].transpose(0, 1)
            vae_out[k] = w.contiguous()
        elif k.endswith(".weight") and v.ndim == 3:
            vae_out[k] = v.permute(2, 0, 1).contiguous()
        else:
            vae_out[k] = v
    save_file(vae_out, str(param_dir / "vae_decoder_cl.safetensors"))
    print(f"Wrote parameter/vae_decoder_cl.safetensors ({len(vae_out)} tensors, rates={rates}) in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
