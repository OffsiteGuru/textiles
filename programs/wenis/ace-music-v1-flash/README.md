# ACE Music V1 Flash

Loom 0.3.0 `speech` v1 package for [ACE-Music/ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) on AMD Strix Halo (gfx1151).

Generates full-length **48 kHz stereo** music (instrumental or vocal with lyrics) using a single self-contained streaming Loom pipeline:
- **Looped Qwen3.5-2B LM** (32 logical / 24 physical layers, FP32 Gated DeltaNet states + KV caches, 32,770-vocab music head, GPU frequency-penalized top-K/top-P sampler)
- **Dual Qwen3.5-0.8B text encoders + 2B Bidirectional Flow DiT** (64x128 BF16 WMMA, wave32 GDN scan, D=256 FlashAttention, layers 18–23 refiner slots, 16-NFE AB3 ODE solver with 256/+512 streaming windows)
- **EAR_VAE2 Spectral Audio Decoder** (FP16 WMMA 2D decoder + FP32 4096-point centered iSTFT overlap-add, 1.28 s window crossfade)

Review the upstream [ACE Music v1 Flash Community License Agreement](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) before using the weights.

## Prepare weights

Download the pinned upstream checkpoint (`24af681c6be59f85cca8213a898de2e0b854ea04`) and prepare the package into a working directory outside this repository:

```bash
hf download ACE-Music/ACE-Music-V1-Flash   --revision 24af681c6be59f85cca8213a898de2e0b854ea04   --local-dir "$HOME/models/ace-music-hf"

cp -r programs/wenis/ace-music-v1-flash "$HOME/models/ace-music-pkg"
python3 "$HOME/models/ace-music-pkg/prepare_weights.py"   --hf-dir "$HOME/models/ace-music-hf"   --pkg-dir "$HOME/models/ace-music-pkg"
```

## Run on halogen

Mount the prepared package directory as `HALOGEN_CHECKPOINT`:

```bash
podman run --rm --device /dev/kfd --device /dev/dri --group-add keep-groups   --security-opt seccomp=unconfined -p 127.0.0.1:8731:8731   -v "$HOME/models/ace-music-pkg:/models/package:ro"   -e HALOGEN_CHECKPOINT=/models/package   ghcr.io/peonist-ai/halogen-flash-server:latest
```

## Request parameters (`/v1/audio/speech`)

Pass parameters as top-level JSON fields or inside a JSON `instructions` string:

| Field | Default | Notes |
| :--- | :--- | :--- |
| `input` | *(required)* | Music style / caption prompt |
| `lyrics` | `"[Instrumental]"` | Section-tagged lyrics or `"[Instrumental]"` |
| `seconds` / `duration` | LM planned | Target duration in seconds |
| `bpm` | LM planned | Integer or string (e.g. `104`) |
| `timesignature` | LM planned | Time signature (e.g. `"4/4"`, `"3/4"`) |
| `keyscale` | LM planned | Musical key (e.g. `"D major"`, `"A minor"`) |
| `language` | `"en"` / `"zxx"` | Vocal language code |
| `steps` | `16` | DiT AB3 NFE steps |
| `temperature`, `top_k`, `top_p`, `penalty`, `window`, `repeat_limit` | model defaults | LM sampling controls |
| `seed` | random | 64-bit Threefry RNG seed |
| `response_format` | `"wav"` | `"wav"` or `"pcm"` (`"stream": true` supported for `"pcm"`) |

## Measured performance (AMD Strix Halo, gfx1151)

- SpecDecoder: ~338 ms per 5.12 s stereo chunk (~15.1x real-time, cosine `0.99997` vs. FP32)
- 2B Bidirectional DiT (256 frames, 16 NFE AB3): ~1.97 s warm (cosine `0.99985` vs. PyTorch reference)
- End-to-end streaming song generation: ~1.23–1.48x real-time wall (e.g. 25 s track in ~37 s; 158 s track in ~194 s)
