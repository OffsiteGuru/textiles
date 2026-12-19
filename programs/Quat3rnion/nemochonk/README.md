# NemoChonk Nano 95B-A7B Preview

This text-only Loom 0.3.0 package for AMD Strix Halo (gfx1151) runs an
optimized **mixed-precision WMMA + FP16-attention conversion** of the
[abliterated checkpoint](https://huggingface.co/Quat3rnion/NemoChonk-Nano-95B-A7B-Preview-abliterated/tree/945f590642a107e70afecc58303282876cf4a112)
with **4 concurrent lanes × 1,048,576-token (1M) context via block-32 Q8_0 KV +
indexer caches (`rows = 4`, `context_capacity = 1048576`)**, **hybrid 6-gram +
MTP speculative drafting (`draft_depth = 7`)**, and **in-place coalesced MXFP4
MoE packing (31 files, 65.5 GiB)**.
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
- **1M-context block-32 Q8_0 KV + indexer caches (`rows = 4`,
  `context_capacity = 1,048,576`)**: Each sparse attention layer stores
  symmetric block-32 Q8_0 planes (`i8` data + `f16` scales: 272 B/tok K,
  272 B/tok V, 136 B/tok indexer = 680 B/tok/layer vs 2,560 B/tok FP32, a
  3.76× compression), fitting all 4 × 1M trunk + MTP carry lanes (`21.4 GiB`
  arena + `2.66 GiB` carry) plus 65.5 GiB weights comfortably in **~79–91 GiB**
  on a 125 GiB UMA host. All 8 decode/verify score kernels (`dsa*_score*`) and
  prefill `dsa64_score_m` use dynamic-bound strided loops (`blk_lim =
  min((max_pos >> 2) + 1, 262144)` with `max_pos >= 2048` zero-iteration short-
  circuit), paired with exact 4-pass streaming 8-bit MSB radix top-2048
  selection (`dsa*_select_k`) over up to 1M keys. Linear-attention states and
  attention accumulators remain FP32.
- **Prefill (4,096-token chunks, multi-span aware)**: Register-B BF16 WMMA
  routed experts (`pp_moe_w1` / `pp_moe_w2`) reading in-place coalesced MXFP4
  weights with 2-half L2 swizzle, 4,096-token FP16-WMMA sparse attention with
  Q8_0 dequantizing pack (`dsa2048_wmma_pack_m`), 8-wave shared-K LDS strided
  Q8_0 sparse indexer (`dsa64_score_m`), FP16 GDP Q/K/V intermediates with
  64-row/WG multi-span depthwise conv (`batch_gdp_conv_{q,k,v}_m`), 2-Stage
  FP16-WMMA Chunkwise Parallel WY linear attention (`wy_wmma_stage{1,2}_m`),
  DRAM-fusing prefill kernels, and un-sliced zero-LDS WMMA GEMMs.
- **Hybrid 6-gram + MTP speculative drafting (`draft_depth = 7`, `rows = 4`)**:
  Per-lane 65,536-token rolling ring history buffer in `%carry`
  (`hist_append_multi`, `hist[pos & 65535]`) feeds a 512-thread GPU
  longest-match suffix matcher (`ngram_propose_{1,2,4}`) before the MTP pass:
  on an exact 6-gram+ hit it drafts up to 7 continuation tokens (`sc == 1`) or
  3 per lane (`sc == 2`) and skips the S=1 MTP neural pass via gated kernels
  (`*_g` + `mtp_short_head_{1,2,4}` early exit); on a miss it falls back to
  1-token MTP drafting with zero prose regression.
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

It supports up to **4 concurrent requests**, a **1,048,576-token (1M)** context
per lane, 4,096-token prefill chunks, and up to 128 default output tokens
(overridable via `HALOGEN_MAX_TOKENS_CAP`). Prefix and session caches are off.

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
(~80–91 GiB total for 65.5 GiB weights + 4 active 1M-context Q8_0 lanes;
measured at 79 GiB used / 45 GiB available on a 125 GiB UMA host with
`--pool_backing=elastic`).
These settings target Halogen 0.23.8 (required for `draft_depth = 7`). The root
tokenizer is for Loom. Point Halogen at `tekken/` for the original digit
grouping and the Mistral chat template. Use token mode with
`HALOGEN_TEMPLATE_UNCHECKED=1` because the template probe expects `<think>`
instead of Mistral's `[THINK]`. Pass `HALOGEN_ROPE_YARN=4` alongside
`HALOGEN_CTX=1048576` to satisfy Halogen 0.23.8's entrypoint context guard
(`flash_serve-loom` ignores it and uses the package's native context).

```bash
podman run --rm --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt seccomp=unconfined -p 127.0.0.1:8731:8731 \
  -v "$PACKAGE:/models/nemochonk:ro" \
  -e HALOGEN_CHECKPOINT=/models/nemochonk \
  -e HALOGEN_TOKENIZER=/models/nemochonk/tekken \
  -e HALOGEN_LOOM_PRESET=chat -e HALOGEN_LOOM_MODE=token \
  -e HALOGEN_LOOM_SAMPLER=1 -e HALOGEN_ENABLE_THINKING=0 \
  -e HALOGEN_TEMPLATE_UNCHECKED=1 \
  -e HALOGEN_CTX=1048576 -e HALOGEN_ROPE_YARN=4 -e HALOGEN_KV_SLOTS=4 \
  -e HALOGEN_MAX_TOKENS_DEFAULT=8192 -e HALOGEN_MAX_TOKENS_CAP=65536 \
  ghcr.io/peonist-ai/halogen-flash-server:0.23.8
```

Check a real completion, not just `/health`:

```bash
curl -fsS http://127.0.0.1:8731/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Quat3rnion/nemochonk","messages":[{"role":"user","content":"What is the capital of France?"}],"temperature":0,"max_tokens":64}'
```

## Evidence

Halogen 0.23.8, Radeon 8060S (gfx1151, 125 GiB UMA), greedy (`temperature = 0`)
and sampling (`--sampler=1`), uncached requests, `rows = 4`,
`context_capacity = 1,048,576`, `draft_depth = 7` (hybrid 6-gram + MTP),
31-file in-place coalesced weights (`65.5 GiB`, **79 GiB total memory used /
45 GiB available** after load).

### 1M Q8_0 Hybrid 6-gram + MTP vs 32K FP32 (`draft_depth = 1` & `7`)

| Workload | 32K FP32 `draft_depth = 1` | 32K FP32 `draft_depth = 7` | Current 1M Q8_0 `draft_depth = 7` |
| --- | ---: | ---: | ---: |
| 1-lane novel prose (172 tok) | 66.11 tok/s | 66.63 tok/s | **66.83 tok/s** |
| 1-lane JSON config edit (222 tok) | 88.54 tok/s | 147.35 tok/s | **146.24 tok/s** |
| 1-lane verbatim quote copy (95 tok) | 87.87 tok/s | 166.21 tok/s | **165.55 tok/s** |
| 2-lane concurrent prose (320 tok agg, wall) | — | 95.90 tok/s | **87.77 tok/s** |
| 4-lane concurrent prose (640 tok agg, wall) | — | 121.87 tok/s | **113.63 tok/s** |

### Single-lane long-context needle retrieval (8K to 619K tokens)

Each cell is **prefill / decode** in tokens/s on Halogen 0.23.8 (`rows = 4`,
`context_capacity = 1,048,576`).

| Prompt tokens | Current 1M Q8_0 (`draft_depth = 7`, 65.5 GiB) | Previous 32K FP32 (`draft_depth = 7`) | Needle retrieval |
| ---: | ---: | ---: | --- |
| 8,192 | **2,520.2** / **72.38** | 2,427.8 / 68.62 | PASS (`ORCHID-BDC2BDA0`) |
| 16,384 | **2,524.4** / **66.13** | 2,547.6 / 75.29 | PASS (`ORCHID-0E504089`) |
| 32,768 | **2,494.4** / **74.96** | 2,489.9 / 72.05 | PASS (`ORCHID-5E4E4D49`) |
| 154,798 (~151K) | **2,183.3** / **76.29** | N/A (>32K) | PASS (`COBALT-64K-9182`) |
| 309,706 (~302K) | **1,787.4** / **78.27** | N/A (>32K) | PASS (`AMBER-128K-4729`) |
| 619,497 (~605K) | **1,314.5** / **58.86** | N/A (>32K) | PASS (`QUARTZ-256K-8351`) |

### Multi-lane concurrent & seam verification

- **4-lane concurrent needles (2× 8,192 + 2× 16,384 tokens):** 4/4 exact
  passkeys retrieved simultaneously in 21.0 s total wall time with zero
  cross-lane interference.
- **1,024-token prefill chunk seam:** 4/4 passkeys retrieved cleanly across
  multi-chunk boundaries (`1,466–1,496` tokens).
- **Sampling (`--sampler=1`):** Verified both greedy (`temperature = 0`) and
  sampled (`temperature = 0.7`) completions.

See [provenance](provenance.json) and
[attention credits](variants/wmma_attention_src/CREDITS.md).

With `hrx-loom==0.3.0` installed, run `python3 variants/check.py` and
`python3 packing/selftest.py` to verify the card, runtime files, packing
transforms, and program hash without a GPU or weights.
