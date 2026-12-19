# NemoChonk Nano 95B-A7B Preview

This text-only Loom 0.3.0 package for AMD Strix Halo (gfx1151) runs an
optimized **mixed-precision WMMA + FP16-attention conversion** of the
[abliterated checkpoint](https://huggingface.co/Quat3rnion/NemoChonk-Nano-95B-A7B-Preview-abliterated/tree/945f590642a107e70afecc58303282876cf4a112).
That checkpoint is the conversion input, not a set of ready-to-load Loom weights.
The edit can reduce safeguards and affect accuracy. Review the
[Mistral license](MISTRAL-LICENSE.md) before use.

The conversion retains BF16 weights for dense prefill and the original MXFP4
codes and scales for routed experts, plus a packed `ppw2.safetensors` copy of
routed-expert W2 weights for register-B BF16 WMMA prefill and Split-K=2
verification decode. It also creates **lossy Q4_0 copies** of selected BF16
matrices for target decode and verification (including the output head) and
aligned Q4_0 copies of target and MTP draft projections (keeping the 512-way
MTP router in BF16). Tiling BF16 weights, repacking W2 panels, and aligning
Q4_0 codes and scales change their layout, not their values.

The default graph uses:
- **Prefill (2,048-token chunks)**: Register-B BF16 WMMA routed experts with
  L2-resident BF16 W1 input, 2048-token FP16-WMMA sparse attention with fused
  pack (`dsa2048_wmma_pack`), 8-wave shared-K LDS sparse indexer (`dsa64_score`),
  FP16 GDP Q/K/V intermediates, 2-Stage FP16-WMMA Chunkwise Parallel WY linear
  attention, 10 DRAM-fusing prefill kernels, and un-sliced 1×2048 zero-LDS WMMA
  GEMMs (`3072×768`, `512×3072`). Persistent KV caches, linear-attention states,
  and accumulators remain FP32.
- **Decode & verification**: 1-token MTP speculative drafting (`draft_depth = 1`),
  aligned Q4_0 GEMVs (`aq.safetensors`), fused `verify_gdp_prep`, optimistic
  in-place GDP state updates, fused residual/norm verification kernels, matched-expert
  `verify_moe_w1`, and 256-thread Split-K=2 `ppw2` matched-expert `verify_moe_w2`.

It supports one request at a time, a 33,792-token context, 2,048-token prefill
chunks and up to 128 output tokens. Prefix and session caches are off.

## Prepare a local package

Run the commands from this folder with Python 3.11 or later and the Hugging
Face CLI (`hf`). Keep the checkpoint and output **outside the repository**.
The package needs about 87.83 GiB of prepared weights (32 files, including
`parameter/ppw2.safetensors`). Use a fresh output directory. Choose one of the
two routes below.

### Convert from the public source

This route needs NumPy and space for the full source checkpoint. Allow about
165 GiB for the source and prepared output together. The
[packing guide](packing/README.md) describes the base 31 file groups and checks.

```bash
python3 -m pip install numpy
export CHECKPOINT="$HOME/models/nemochonk-source"
export PACKAGE="$HOME/models/nemochonk-loom"
hf download Quat3rnion/NemoChonk-Nano-95B-A7B-Preview-abliterated \
  --revision 945f590642a107e70afecc58303282876cf4a112 --local-dir "$CHECKPOINT"
python3 variants/export.py "$PACKAGE"
python3 packing/prep.py --checkpoint "$CHECKPOINT" --package "$PACKAGE"
python3 variants/pack_wmma.py "$PACKAGE"
python3 variants/pack_wmma.py "$PACKAGE" --verify-only
```

The card pins the source checkpoint for provenance. Its four consolidated
shards are not the 32 parameter files the program reads. Halogen does not
convert the checkpoint at startup.

### Download prepared weights (private access)

If you have access to the [private Halogen Loom conversion](https://huggingface.co/Quat3rnion/NemoChonk-Nano-95B-A7B-Preview-abliterated-Halogen-Loom/tree/a909b3601fb0acfe103c8e49c1dcc5a907a5197b),
sign in with `hf auth login`, download all 32 parameter files, and regenerate
`parameter/aq.safetensors` from the public checkpoint if starting from an older
prebuilt `parameter/` directory:

```bash
export PACKAGE="$HOME/models/nemochonk-loom"
python3 variants/export.py "$PACKAGE"
hf download Quat3rnion/NemoChonk-Nano-95B-A7B-Preview-abliterated-Halogen-Loom \
  --revision a909b3601fb0acfe103c8e49c1dcc5a907a5197b \
  --include 'parameter/*' --local-dir "$PACKAGE"
python3 packing/prep.py --checkpoint "$CHECKPOINT" --package "$PACKAGE" --only aq --force
python3 variants/pack_wmma.py "$PACKAGE" --verify-only
```

## Run on Halogen

Use a host with the AMD GPU available and enough free unified memory.
These settings target Halogen 0.23.4. The root tokenizer is for Loom.
Point Halogen at `tekken/` for the original digit grouping and the Mistral
chat template. Use token mode: the native chat path in this release needs
more than one row. Its template probe expects `<think>` instead of Mistral's
`[THINK]`, so the command skips that probe for this template only.

```bash
podman run --rm --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt seccomp=unconfined -p 127.0.0.1:8731:8731 \
  -v "$PACKAGE:/models/nemochonk:ro" \
  -e HALOGEN_CHECKPOINT=/models/nemochonk \
  -e HALOGEN_TOKENIZER=/models/nemochonk/tekken \
  -e HALOGEN_LOOM_PRESET=chat -e HALOGEN_LOOM_MODE=token \
  -e HALOGEN_LOOM_SAMPLER=0 -e HALOGEN_ENABLE_THINKING=0 \
  -e HALOGEN_TEMPLATE_UNCHECKED=1 \
  -e HALOGEN_MAX_TOKENS_DEFAULT=64 -e HALOGEN_MAX_TOKENS_CAP=128 \
  ghcr.io/peonist-ai/halogen-flash-server@sha256:2a239d9f167f7e00a8de62c1b05065e11d2b98f41277b990756482cde08136d1
```

Check a real completion, not just `/health`:

```bash
curl -fsS http://127.0.0.1:8731/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Quat3rnion/nemochonk","messages":[{"role":"user","content":"What is the capital of France?"}],"temperature":0,"max_tokens":64}'
```

## Evidence

Halogen 0.23.4, Radeon 8060S (gfx1151), greedy streaming, one uncached request
at a time, 64 output tokens, aligned Q4_0 decode/MTP (BF16 MTP router). Each
cell is **prefill / decode** in tokens/s. Prefill is prompt tokens divided by
time to first output. Decode is `(tokens - 1)` divided by seconds from first
output to last.

| Prompt tokens | Default (WMMA + Attention) | Previous Exact baseline | Previous WMMA + Attention |
| ---: | ---: | ---: | ---: |
| 12 (short) | 87.21 / 79.41 | — / ~75.8 | — |
| 8,192 | 2400.00 / 71.49 | 1061.30 / 68.32 | 1912.32 / 65.48 |
| 16,384 | 2392.45 / 67.38 | 1050.08 / 69.67 | 1873.98 / 63.35 |
| 32,768 | 2345.03 / 69.90 | 1032.37 / 68.67 | 1805.42 / 65.76 |

Every needle label was retrieved across all tested prompt lengths (12, 8,192,
16,384, and 32,768 tokens). The `ppw2.safetensors` W2 sidecar layout is
unchanged (`083fe31850b277b2b696a83f72218f416e12d96ca16638e09c55ab77047ae6dd`).
See [provenance](provenance.json) and
[attention credits](variants/wmma_attention_src/CREDITS.md).

With `hrx-loom==0.3.0` installed, run `python3 variants/check.py` to verify the
card, runtime files, and program hash without a GPU or weights.
