# NemoChonk Nano 95B-A7B Preview

This text-only Loom 0.3.0 package for AMD Strix Halo (gfx1151) runs an
optimized **mixed-precision WMMA + FP16-attention conversion** of the
[abliterated checkpoint](https://huggingface.co/Quat3rnion/NemoChonk-Nano-95B-A7B-Preview-abliterated/tree/945f590642a107e70afecc58303282876cf4a112)
with **4-lane concurrent speculative drafting (`rows = 4`, `draft_depth = 1`)**
and **in-place coalesced MXFP4 MoE packing (31 files, 65.5 GiB)**.
That checkpoint is the conversion input, not a set of ready-to-load Loom weights.
The edit can reduce safeguards and affect accuracy. Review the
[Mistral license](MISTRAL-LICENSE.md) before use.

The conversion retains BF16 weights for dense prefill and the original MXFP4
codes and scales for routed experts, packing all 116 routed-expert `w1` and `w2`
weight and scale tensors (28 trunk layers + MTP layer 0) **in-place** inside
`layers_*.safetensors` and `mtp.safetensors` into the coalesced
`[512, ntiles, kblocks, 128, elem]` layout. This removes the separate 22.3 GiB
`ppw2.safetensors` sidecar completely (`87.83 GiB -> 65.5 GiB`, 31 files). It
also creates **lossy Q4_0 copies** of selected BF16 matrices for target decode
and verification (including the output head) and aligned Q4_0 copies of target
and MTP draft projections (keeping the 512-way MTP router in BF16). Tiling BF16
weights, packing MXFP4 expert panels in-place, and aligning Q4_0 codes and
scales change their layout, not their values.

The default graph uses:
- **Prefill (4,096-token chunks, multi-span aware)**: Register-B BF16 WMMA
  routed experts (`pp_moe_w1` / `pp_moe_w2`) reading in-place coalesced MXFP4
  weights with 2-half L2 swizzle, 4,096-token FP16-WMMA sparse attention with
  fused pack (`dsa2048_wmma_pack_m`), 8-wave shared-K LDS sparse indexer
  (`dsa64_score_m`), FP16 GDP Q/K/V intermediates with 64-row/WG multi-span
  depthwise conv (`batch_gdp_conv_{q,k,v}_m`), 2-Stage FP16-WMMA Chunkwise
  Parallel WY linear attention (`wy_wmma_stage{1,2}_m`), DRAM-fusing prefill
  kernels, and un-sliced zero-LDS WMMA GEMMs. Persistent KV caches,
  linear-attention states, and accumulators remain FP32.
- **Single-lane decode & verification**: 1-token MTP speculative drafting
  (`draft_depth = 1`), aligned Q4_0 GEMVs (`aq.safetensors`), fused decode
  projections (`verify_fuse_gdp`, `verify_fuse_dsa`, `verify_fuse_index` vec8,
  `verify_fuse_512_768_round`), parallel 2-WG `verify_moe_route_2g` +
  `verify_moe_match_2g`, matched-expert `verify_moe_w1`, and 24-tile 4-K-split
  in-place `verify_moe_w2`.
- **Multi-lane decode & speculative drafting (`rows = 4`)**: Up to 4 concurrent
  lanes (`B ∈ {2, 4, 8}` verification tokens and `S ∈ {1, 2, 4}` MTP proposals
  plus mixed prefill+decode epochs), per-row arena and carry isolation,
  cross-lane deduplicated MoE (`v{4,8}_moe_dedup`, `v{4,8}_moe_w1`,
  `v{4,8}_moe_w2`), multi-row tiled Q4_0 GEMVs (`R = 4` rows/WG; `R = 8` for
  the 262k LM head with single-barrier subgroup reduction, and 32-thread
  zero-barrier wave32 for `K = 768/1536`), and shared-prefix multi-span MTP
  shortlist drafting (`mtp_short_head_{2,4}`).

It supports up to **4 concurrent requests**, a 33,792-token context per lane,
4,096-token prefill chunks, and up to 128 output tokens. Prefix and session
caches are off.

## Prepare a local package

Run the commands from this folder with Python 3.11 or later and the Hugging
Face CLI (`hf`). Keep the checkpoint and output **outside the repository**.
The package needs about **65.5 GiB** of prepared weights (31 files, no
`ppw2.safetensors`). Use a fresh output directory. Choose one of the two routes
below.

### Convert from the public source

This route needs NumPy and space for the full source checkpoint. Allow about
145 GiB for the source and prepared output together. The
[packing guide](packing/README.md) describes all 31 file groups and checks.

```bash
python3 -m pip install numpy
export CHECKPOINT="$HOME/models/nemochonk-source"
export PACKAGE="$HOME/models/nemochonk-loom"
hf download Quat3rnion/NemoChonk-Nano-95B-A7B-Preview-abliterated \
  --revision 945f590642a107e70afecc58303282876cf4a112 --local-dir "$CHECKPOINT"
python3 variants/export.py "$PACKAGE"
python3 packing/prep.py --checkpoint "$CHECKPOINT" --package "$PACKAGE"
python3 variants/pack_wmma.py "$PACKAGE" --verify-only
```

`packing/prep.py` writes all 116 MXFP4 routed-expert `w1`/`w2` weight and scale
tensors directly in their in-place coalesced layout inside `layers_*.safetensors`
and `mtp.safetensors`. The card pins the source checkpoint for provenance;
Halogen does not convert the checkpoint at startup.

### Migrate an older prebuilt package (private access)

If you have access to the [private Halogen Loom conversion](https://huggingface.co/Quat3rnion/NemoChonk-Nano-95B-A7B-Preview-abliterated-Halogen-Loom/tree/a909b3601fb0acfe103c8e49c1dcc5a907a5197b)
whose `layers_*.safetensors` and `mtp.safetensors` are still in raw
`[512, N, K]` expert order, sign in with `hf auth login`, download the parameter
files, regenerate `parameter/aq.safetensors` if needed, and run
`variants/pack_wmma.py` once to repack all 116 MoE tensors in-place and remove
any obsolete `ppw2.safetensors` sidecar:

```bash
export PACKAGE="$HOME/models/nemochonk-loom"
python3 variants/export.py "$PACKAGE"
hf download Quat3rnion/NemoChonk-Nano-95B-A7B-Preview-abliterated-Halogen-Loom \
  --revision a909b3601fb0acfe103c8e49c1dcc5a907a5197b \
  --include 'parameter/*' --local-dir "$PACKAGE"
python3 packing/prep.py --checkpoint "$CHECKPOINT" --package "$PACKAGE" --only aq --force
python3 variants/pack_wmma.py "$PACKAGE"
python3 variants/pack_wmma.py "$PACKAGE" --verify-only
```

## Run on Halogen

Use a host with the AMD GPU available and enough free unified memory
(~70 GiB total for 65.5 GiB weights + 4 active lanes).
These settings target Halogen 0.23.4. The root tokenizer is for Loom.
Point Halogen at `tekken/` for the original digit grouping and the Mistral
chat template. Use token mode with `HALOGEN_TEMPLATE_UNCHECKED=1` because the
template probe in Halogen 0.23.4 expects `<think>` instead of Mistral's
`[THINK]`.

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

Halogen 0.23.4, Radeon 8060S (gfx1151), greedy streaming (`temperature = 0`),
uncached requests, 64 output tokens per request, `draft_depth = 1`, 31-file
in-place coalesced weights (`65.5 GiB`).

### Single-lane (`concur = 1`)

Each cell is **prefill / decode** in tokens/s. Prefill is prompt tokens divided
by time to first output. Decode is `(tokens - 1)` divided by seconds from first
output to last.

| Prompt tokens | Current (4-lane, 4096 PF, 65.5 GiB) | Previous WMMA + Attention (87.8 GiB) | Original Exact baseline |
| ---: | ---: | ---: | ---: |
| 12 (short) | — / **82.13** | 87.21 / 79.41 | — / ~75.8 |
| 8,192 | **2461.5** / **71.60** | 2400.00 / 71.49 | 1061.30 / 68.32 |
| 16,384 | **2544.7** / **79.13** | 2392.45 / 67.38 | 1050.08 / 69.67 |
| 32,768 | **2485.8** / **73.01** | 2345.03 / 69.90 | 1032.37 / 68.67 |

### Multi-lane concurrent decode (`concur = 2` and `concur = 4`)

Concurrent requests with distinct per-lane needle tokens
(`LANE0..3-ORCHID-*`) embedded in 8K and 16K prompts, 64 output tokens per lane,
with full multi-lane speculative drafting enabled:

| Concurrency | Prompt tokens / lane | Aggregate decode | Per-lane decode | Needle retrieval |
| ---: | ---: | ---: | ---: | --- |
| 2 lanes | 8,196 | **109.18 tok/s** | 54.6–55.5 tok/s | 2/2 distinct needles (`LANE0..1`) |
| 2 lanes | 16,388 | **113.15 tok/s** | 56.7–56.7 tok/s | 2/2 distinct needles (`LANE0..1`) |
| 4 lanes | 8,196 | **152.10 tok/s** | 38.1–41.2 tok/s | 4/4 distinct needles (`LANE0..3`) |
| 4 lanes | 16,388 | **139.29 tok/s** | 34.9–36.2 tok/s | 4/4 distinct needles (`LANE0..3`) |

Every needle label was retrieved across all tested single-lane prompt lengths
(8,192, 16,384, and 32,768 tokens) and across every concurrent lane (`LANE0`
through `LANE3`) with zero cross-lane interference. See
[provenance](provenance.json) and
[attention credits](variants/wmma_attention_src/CREDITS.md).

With `hrx-loom==0.3.0` installed, run `python3 variants/check.py` and
`python3 packing/selftest.py` to verify the card, runtime files, packing
transforms, and program hash without a GPU or weights.
