# NemoChonk Nano 95B-A7B Preview

This text-only Loom 0.3.0 package for AMD Strix Halo (gfx1151) runs an
optimized **mixed-precision WMMA + FP16-attention conversion** of the
[abliterated checkpoint](https://huggingface.co/Quat3rnion/NemoChonk-Nano-95B-A7B-Preview-abliterated/tree/945f590642a107e70afecc58303282876cf4a112)
with **4-lane concurrent hybrid 6-gram + MTP speculative drafting (`rows = 4`,
`draft_depth = 7`)** and **in-place coalesced MXFP4 MoE packing (31 files, 65.5 GiB)**.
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
- **Hybrid 6-gram + MTP speculative drafting (`draft_depth = 7`, `rows = 4`)**:
  Per-lane 33,792-token history buffer in `%carry` (`hist_append_multi`) feeds a
  512-thread GPU longest-match suffix matcher (`ngram_propose_{1,2,4}`) before
  the MTP pass: on an exact 6-gram+ hit it drafts up to 7 continuation tokens
  (`sc == 1`) or 3 per lane (`sc == 2`) and skips the S=1 MTP neural pass via
  gated kernels (`*_g` + `mtp_short_head_{1,2,4}` early exit); on a miss it
  falls back to 1-token MTP drafting with zero prose regression.
- **Compacted dynamic verification & warm (`v8c`, `warm_c32`, gap-free `vpf`)**:
  All 1/2/4-lane verification (`2 < tokens <= 32`) compacts live tokens into
  `0..nlive-1` (`<= 8`) via `map_tokens_c8`, runs dynamic-`nlive` (`<= 2 / <= 4 / <= 8`)
  Q4_0 GEMVs (`v8c_q4_linear_*`, `v8c_fuse_*`), exact 128-thread `v8c_fuse_tiny`,
  compensated-softplus `v8c_gdp_prep`, multi-snapshot rollback (`v8c_gdp_step` +
  `spec_commit_c`, 7 snapshots), `nlive`-gated per-token early exits across all
  16 per-token kernels, and exact Nemotron-3 `bf16(relu(tanh(bf16(x)*0.0625)*16)^2)`
  activations across every lane. Drafter catch-up (`4 < width <= 32`) uses
  compacted dynamic Q4 `warm_c32` (`10.6 MB` vs `37.7 MB` BF16). Mixed
  prefill+decode epochs exceeding 8 live tokens route cleanly through gap-free
  `vpf_pack_meta` / `vpf_pack_tokens` / `vpf_scatter_export`.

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
These settings target Halogen 0.23.8 (required for `draft_depth = 7`). The root
tokenizer is for Loom. Point Halogen at `tekken/` for the original digit
grouping and the Mistral chat template. Use token mode with
`HALOGEN_TEMPLATE_UNCHECKED=1` because the template probe expects `<think>`
instead of Mistral's `[THINK]`.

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
  ghcr.io/peonist-ai/halogen-flash-server:0.23.8
```

Check a real completion, not just `/health`:

```bash
curl -fsS http://127.0.0.1:8731/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Quat3rnion/nemochonk","messages":[{"role":"user","content":"What is the capital of France?"}],"temperature":0,"max_tokens":64}'
```

## Evidence

Halogen 0.23.8, Radeon 8060S (gfx1151), greedy streaming (`temperature = 0`),
uncached requests, `draft_depth = 7` (hybrid 6-gram + MTP), 31-file in-place
coalesced weights (`65.5 GiB`).

### Hybrid 6-gram + MTP vs 1-token MTP (`draft_depth = 1`) on Halogen 0.23.8

All single-lane and multi-lane outputs verified **100% byte-identical** against
single-lane `draft_depth = 1` (`v2_r`) greedy ground truth (fixing the previous
multi-lane `v{4,8}` activation divergence).

| Workload | `draft_depth = 1` (MTP only) | Current (`draft_depth = 7`, 6-gram + MTP) | Speedup |
| --- | ---: | ---: | ---: |
| 1-lane novel prose (172 tok) | 66.11 tok/s | **66.63 tok/s** | **1.01×** |
| 1-lane Python refactor (256 tok) | 80.88 tok/s | **80.23 tok/s** | 0.99× |
| 1-lane JSON config edit (222 tok) | 88.54 tok/s | **147.35 tok/s** | **1.66×** |
| 1-lane verbatim quote copy (95 tok) | 87.87 tok/s | **166.21 tok/s** | **1.89×** |
| 2-lane concurrent prose (320 tok agg) | 93.74 tok/s | **95.90 tok/s** | **1.02×** |
| 4-lane concurrent prose (640 tok agg) | 118.78 tok/s | **121.87 tok/s** | **1.03×** |

### Single-lane long-context needle retrieval (`concur = 1`, 64 output tokens)

Each cell is **prefill / decode** in tokens/s. Prefill is prompt tokens divided
by time to first output. Decode is `(tokens - 1)` divided by seconds from first
output to last.

| Prompt tokens | Current (`draft_depth = 7`, 65.5 GiB) | Previous 4-lane (`draft_depth = 1`, 65.5 GiB) | Original Exact baseline |
| ---: | ---: | ---: | ---: |
| 12 (short) | — / **80.27** | — / 82.13 | — / ~75.8 |
| 8,192 | **2427.8** / **68.62** | 2461.5 / 71.60 | 1061.30 / 68.32 |
| 16,384 | **2547.6** / **75.29** | 2544.7 / 79.13 | 1050.08 / 69.67 |
| 32,768 | **2489.9** / **72.05** | 2485.8 / 73.01 | 1032.37 / 68.67 |

### Multi-lane concurrent needle retrieval (`concur = 2` and `concur = 4`)

Concurrent requests with distinct per-lane needle tokens
(`LANE0..3-ORCHID-*`) embedded in 8K and 16K prompts, 64 output tokens per lane,
with full multi-lane hybrid speculative drafting enabled:

| Concurrency | Prompt tokens / lane | Aggregate decode | Per-lane decode | Needle retrieval |
| ---: | ---: | ---: | ---: | --- |
| 2 lanes | 8,196 | **110.21 tok/s** | 55.2–55.2 tok/s | 2/2 distinct needles (`LANE0..1`) |
| 2 lanes | 16,388 | **110.95 tok/s** | 55.5–56.4 tok/s | 2/2 distinct needles (`LANE0..1`) |
| 4 lanes | 8,196 | **144.17 tok/s** | 36.1–37.6 tok/s | 4/4 distinct needles (`LANE0..3`) |
| 4 lanes | 16,388 | **142.83 tok/s** | 35.8–36.8 tok/s | 4/4 distinct needles (`LANE0..3`) |

Every needle label was retrieved across all tested single-lane prompt lengths
(8,192, 16,384, and 32,768 tokens), across the 1,024/1,025/1,026-token chunked
prefill seam, and across every concurrent lane (`LANE0` through `LANE3`) with
zero cross-lane interference. See [provenance](provenance.json) and
[attention credits](variants/wmma_attention_src/CREDITS.md).

With `hrx-loom==0.3.0` installed, run `python3 variants/check.py` and
`python3 packing/selftest.py` to verify the card, runtime files, packing
transforms, and program hash without a GPU or weights.
