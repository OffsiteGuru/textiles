# MOSS SoundEffect v2.0

Loom 0.3.0 `speech` v1 package for [OpenMOSS-Team/MOSS-SoundEffect-v2.0](https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect-v2.0) on AMD Strix Halo (gfx1151).

Generates **48 kHz mono** sound effects (0.5–30.0 s) using:
- **Qwen3-1.7B** BF16 text encoder (supports both positive and optional `negative_prompt` CFG conditioning)
- **WanAudioModel 1.3B** BF16 Flow-Matching DiT (64x128 K64 WMMA GEMM, channel-major V FlashAttention, fused norms, optional TeaCache step skipping, and multi-row GPU batching up to `B = 2` concurrent requests across 4 resident slots)
- **DAC 48 kHz** FP32 audio VAE decoder with bit-exact short-clip receptive-field cropping

## Prepare weights

Download the pinned upstream checkpoint (`517659da401f2702565ddafda9379efc7ccfc6ab`) and prepare the package into a working directory outside this repository:

```bash
hf download OpenMOSS-Team/MOSS-SoundEffect-v2.0   --revision 517659da401f2702565ddafda9379efc7ccfc6ab   --local-dir "$HOME/models/moss-sfx-hf"

cp -r programs/wenis/moss-soundeffect-v2 "$HOME/models/moss-sfx-pkg"
python3 "$HOME/models/moss-sfx-pkg/prepare_weights.py"   --hf-dir "$HOME/models/moss-sfx-hf"   --pkg-dir "$HOME/models/moss-sfx-pkg"
```

## Run on halogen

Mount the prepared package directory as `HALOGEN_CHECKPOINT`:

```bash
podman run --rm --device /dev/kfd --device /dev/dri --group-add keep-groups   --security-opt seccomp=unconfined -p 127.0.0.1:8731:8731   -v "$HOME/models/moss-sfx-pkg:/models/package:ro"   -e HALOGEN_CHECKPOINT=/models/package   ghcr.io/peonist-ai/halogen-flash-server:latest
```

## Request parameters (`/v1/audio/speech`)

Pass parameters as top-level JSON fields or inside a JSON `instructions` string:

| Field | Default | Notes |
| :--- | :--- | :--- |
| `input` | *(required)* | Sound effect prompt |
| `negative_prompt` | `""` | Optional CFG negative prompt (0 ms extra on DiT steps) |
| `seconds` / `duration` | `10.0` | Output length in seconds (`0.5`–`30.0`) |
| `steps` / `num_inference_steps` | `100` | Euler diffusion steps (`1`–`200`) |
| `cfg_scale` / `guidance_scale` | `4.0` | Classifier-free guidance weight |
| `sigma_shift` / `shift` | `5.0` | Flow-matching schedule shift |
| `append_duration_suffix` | `true` | Append `" duration: X.Xs"` to positive prompt |
| `tea_cache_l1_thresh` / `tea_cache` | `0.0` | Optional TeaCache threshold (e.g. `0.08` for ~1.5–2.6x speedup) |
| `seed` | random | 64-bit Philox RNG seed |
| `response_format` | `"wav"` | `"wav"` or `"pcm"` (`"stream": true` supported for `"pcm"`) |

## Measured performance (AMD Strix Halo, gfx1151)

- 5.0 s clip, 50 steps, lossless BF16: ~14.0 s wall (`~9.7 s` with `tea_cache_l1_thresh: 0.08`, cosine `0.9916` vs. uncached)
- 4.0 s clip, 100 steps, `tea_cache_l1_thresh: 0.08`, `B = 2` concurrent: ~10.2 s/clip
