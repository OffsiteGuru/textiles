# DeepSeek-V4.1-Flash-1214 (VQ13-INT8 + VQ12 + DSpark)

Loom 0.3.0 program package targeting [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522)
on AMD Strix Halo (`gfx1151`, Radeon 8060S, 128 GiB unified RAM), consuming the prepared mixed-precision checkpoint [`Quat3rnion/DeepSeek-V4.1-Flash-1214-VQ13-VQ12-Halogen-Loom`](https://huggingface.co/Quat3rnion/DeepSeek-V4.1-Flash-1214-VQ13-VQ12-Halogen-Loom).

## Architecture

- **Target trunk (40 layers, `hidden=5120`, 4-stream Hyper-Connections with 20-iter Sinkhorn):**
  - **Layers `0..13` routed MoE (`384` experts, top-6, `inter=2304`, SwiGLU clamp 10):** **VQ13-INT8** (`8192×8` shared INT8 codebook + 13-bit split-stream indices + F16 row gains, `ds41_vq13_i8_lds_{gate_up,down}_{dec,mt,wmma*}`).
  - **Layers `14..39` routed MoE (`384` experts, top-6):** **VQ12** (`4096×8` shared F16 codebook + 12-bit packed indices + F16 row gains, `ds41_vq12_{gate_up,down}_{dec,mt,wmma*}`).
  - **Attention (`64` Q heads, `head_dim=512`, Q-LoRA `1280`, 8-group Out-A/B `1024`, sliding window `128`, C2/C1 compressed KV in FP4-E4M3, 32-head top-512 DSA indexer in FP4-E8M0 + layer-20 top-2048×8 candidate blocks, sinks, forward + inverse YaRN RoPE), shared MoE, embedding, and LM head:** **Q4_K** (`ds41_gemv_q4k*`, `ds41_gemm_q4k_wmma*`, `ds41_embed_q4k_hc4`).
  - **Router:** wave32 `sqrtsoftplus` + bias (`ds41_router_sqrtsoftplus`, scale `1.5`).
  - **Prefill & decode optimizations:** Wave32 WMMA (`f16`/`bf16`), compact routed MoE buckets, Split-13 VQ13 unpack, multi-token decode/verify kernels (`T <= 4`), and Bounded Decoder Replay for chunked prefill up to `prefill_capacity=2048`.
- **DSpark / MTP drafter (`draft_depth=3`, 3 towers, 5-token draft block, noise token `128799`, `128` experts top-3):**
  - **FP8_32X32** attention, shared MoE, and `main_proj`, **VQ12** routed MoE, non-causal raw-KV attention, rank-256 Markov bigram chain + `5376`-dim confidence head.
- **Disk-backed Engram (layers `1` & `14`):**
  - On-demand file-indirect reads (`experimental.hal.file.read_indirect`) from `parameter/engram_1.safetensors` and `parameter/engram_14.safetensors` (`2 × 94.4 GiB` on disk, **not** loaded resident in RAM), 2-way overlapped `stage_rows_pair` I/O, FP8_32X32 `engram_wkv`, and RMS-normalized Q/K gated residual add.
- **Official DeepSeek-V4.1-Flash chat & DSML protocol (`program/control.loom`):**
  - Package-native chat rendering matching the upstream `chat_template.jinja`: `<｜System｜>Reasoning Effort: {50|75|100}` thinking toggle (`reasoning_effort: "none"` / `enable_thinking: false` for chat mode), streaming `<think>...</think>` separation, consecutive `user`/`tool` turn merging, and `<｜DSML｜ calls>` / `<｜DSML｜ invoke>` / `<｜DSML｜ parameter>` tool calling and parsing.

## Memory & Runtime Notes

- **Resident weights (`~105.3 GiB`):** `113,080,468,104` bytes across `io`, `dense`, `routed_1mad13_{00_06,07_13}`, `routed_vq12_{14_26,27_39}`, and `mtp` (`110,064,728,320` bytes without `mtp`). The two `94.4 GiB` Engram tables stay disk-backed.
- **Halogen memory pool note:** `halogen-flash-server:0.24.2` currently caps `--memory_bytes` at `110,000,000,000` (`102.45 GiB`) in its default entrypoint. On 128 GiB Strix Halo systems, raising `--memory_bytes` to `116,000,000,000` (`108.0 GiB`, leaving ~20 GiB system headroom) admits the full `105.3 GiB` resident weight set with `draft_depth=3`, `rows=4`, `max_sessions=4`, `context_capacity=65536`, `prefill_capacity=2048`, and `prefix_cache_capacity=2`.
- **Package-native mode:** Omit `tokenizer_config.json` from the served checkpoint directory (keep `tokenizer.json` from this folder) so `halogen-flash-server` delegates chat, reasoning, and DSML tool formatting to `program/control.loom`.

## Measured Performance (`gfx1151`, 128 GiB, Halogen Loom 0.3.0)

| Context / Workload | Preset | Prefill | Decode | Notes |
|---|---|---:|---:|---|
| Short (prose / code / math) | `d=0, p2048` | — | **27.11–27.17 tok/s** | Base target decode |
| 8K (8,066 tok) | `d=0, p2048` | **1,219.62 tok/s** (6.61 s) | **29.13 tok/s** | NIAH PASS |
| 16K (16,075 tok) | `d=0, p2048` | **1,226.07 tok/s** (13.11 s) | **29.12 tok/s** | NIAH PASS |
| 16K (16,075 tok) | `d=0, p4096` | **1,238.93 tok/s** (12.97 s) | **26.84 tok/s** | NIAH PASS |
| DSpark `d=3` (5 workloads, `0.24.2`) | `d=3, p2048` | — | **24.90–42.49 tok/s** (avg **35.48 tok/s**) | Prefix/disk cache & DSML tools PASS |

## Weight Preparation

Pre-packed weights are published at [`Quat3rnion/DeepSeek-V4.1-Flash-1214-VQ13-VQ12-Halogen-Loom`](https://huggingface.co/Quat3rnion/DeepSeek-V4.1-Flash-1214-VQ13-VQ12-Halogen-Loom).
To rebuild locally from GGUF + upstream Engram shards, first copy this package folder into a fresh destination directory so `model.json`, `llm_config.json`, `weights.loom`, `tokenizer.json`, and `program/` are present alongside `parameter/`:

```sh
cp -a programs/Quat3rnion/deepseek-v41-flash /path/to/served-copy
python3 /path/to/served-copy/packing/pack_v41.py \
  /path/to/DeepSeek-V4.1-Flash-1mad13-vq12-mtpnative.gguf \
  /path/to/served-copy --engram-source /path/to/deepseek-v4.1-flash-1214
```

Live evaluation scorecards are tracked at [bench.quaternion.sh/deepseek-v41-flash](https://bench.quaternion.sh/deepseek-v41-flash).
