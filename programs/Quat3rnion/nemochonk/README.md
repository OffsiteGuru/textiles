# NemoChonk Nano 95B-A7B Preview

This text-only Loom 0.3.0 package for AMD Strix Halo (gfx1151) runs a
**mixed-precision conversion** of the [abliterated checkpoint](https://huggingface.co/Quat3rnion/NemoChonk-Nano-95B-A7B-Preview-abliterated/tree/945f590642a107e70afecc58303282876cf4a112).
That checkpoint is the conversion input, not a set of ready-to-load Loom weights.
The edit can reduce safeguards and affect accuracy. Review the
[Mistral license](MISTRAL-LICENSE.md) before use.

The conversion retains BF16 weights for dense prefill and the original MXFP4
codes and scales for routed experts. It also creates **lossy Q4_0 copies** of
selected BF16 matrices for target decode and verification, including the output
head, and three draft projections. Tiling BF16 weights and aligning the Q4_0
codes and scales change their layout, not their values.

The default graph proposes one draft token per step. The target checks the
full vocabulary. Here, **exact** means the reference arithmetic of this
converted package, not equivalence to the source checkpoint or Mistral's runtime.
It supports one request at a time, a 33,792-token context, 2,048-token
prefill chunks and up to 128 output tokens. Prefix and session caches are off.

## Prepare a local package

Run the commands from this folder with Python 3.11 or later and the Hugging
Face CLI (`hf`). Keep the checkpoint and output **outside the repository**.
The default package needs about 65.52 GiB of prepared weights. Use a fresh
output directory. Choose one of the two routes below.

### Download prepared weights (private access)

If you have access to the [private Halogen Loom conversion](https://huggingface.co/Quat3rnion/NemoChonk-Nano-95B-A7B-Preview-abliterated-Halogen-Loom/tree/a909b3601fb0acfe103c8e49c1dcc5a907a5197b),
sign in with `hf auth login`. Otherwise, use the public conversion route below.

```bash
export PACKAGE="$HOME/models/nemochonk-loom"
python3 variants/export.py "$PACKAGE"
hf download Quat3rnion/NemoChonk-Nano-95B-A7B-Preview-abliterated-Halogen-Loom \
  --revision a909b3601fb0acfe103c8e49c1dcc5a907a5197b \
  --include 'parameter/*' --exclude 'parameter/ppw2.safetensors' --local-dir "$PACKAGE"
```

For WMMA, omit `--exclude 'parameter/ppw2.safetensors'` to download W2 too.
In the optional variant instructions, skip the packing command but run
`--verify-only` after you link the files.

### Convert from the public source

This route also needs NumPy and space for the full source checkpoint.
Allow 140 GiB for the source and default output together, plus 23 GiB for WMMA.
The [packing guide](packing/README.md) describes the file groups and checks.

```bash
python3 -m pip install numpy
export CHECKPOINT="$HOME/models/nemochonk-source"
export PACKAGE="$HOME/models/nemochonk-loom"
hf download Quat3rnion/NemoChonk-Nano-95B-A7B-Preview-abliterated \
  --revision 945f590642a107e70afecc58303282876cf4a112 --local-dir "$CHECKPOINT"
python3 variants/export.py "$PACKAGE"
python3 packing/prep.py --checkpoint "$CHECKPOINT" --package "$PACKAGE"
```

The card pins the source checkpoint for provenance. Its four consolidated
shards are not the 31 parameter files the program reads. Halogen does not
convert the checkpoint at startup.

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

## Optional prefill variants

**Both experiments can change replies.** To use WMMA expert prefill, export
to another fresh directory with `--experimental-wmma`. Add
`--experimental-wmma-attention` only if you also want FP16 attention inputs.
The persistent KV cache remains FP32. Neither flag changes the exact package.

```bash
export FAST="$HOME/models/nemochonk-wmma"
python3 variants/export.py "$FAST" --experimental-wmma --experimental-wmma-attention
cp -al "$PACKAGE/parameter" "$FAST/parameter"
python3 variants/pack_wmma.py "$FAST"
python3 variants/pack_wmma.py "$FAST" --verify-only
```

The hard links require both directories on the same filesystem. Treat the
shared weights as read-only. The packer needs NumPy and writes one additional
W2 file of about 22.31 GiB. Use `FAST` instead of `PACKAGE` for the container
mount. To go back, mount the original `PACKAGE` again.

## Evidence

We rebuilt the default package from the pinned checkpoint. All 2,043 tensor
names, shapes, data types and payloads matched the benchmarked files. The
optional W2 file also matched byte-for-byte (SHA-256
`083fe31850b277b2b696a83f72218f416e12d96ca16638e09c55ab77047ae6dd`).

Halogen 0.23.4, Radeon 8060S, greedy streaming, one uncached request at a time,
64 output tokens, Q4 draft MTP. Each cell is **prefill / decode** in tokens/s.
Prefill is prompt tokens divided by time to first output. Decode is 63 divided
by seconds from first output to last. These are the runs for the shipped graphs.

| Prompt tokens | Exact | WMMA experts | WMMA experts and attention |
| ---: | ---: | ---: | ---: |
| 8,192 | 1061.30 / 68.32 | 1830.98 / 69.69 | 1912.32 / 65.48 |
| 16,384 | 1050.08 / 69.67 | 1797.97 / 70.89 | 1873.98 / 63.35 |
| 32,768 | 1032.37 / 68.67 | 1746.64 / 69.56 | 1805.42 / 65.76 |

All three retrieved every test label. Against the exact path, 11 of 18 replies
changed with WMMA experts and 15 of 18 changed with both flags. Neither
experiment establishes equivalent quality. See [provenance](provenance.json)
and [attention credits](variants/wmma_attention_src/CREDITS.md).

With `hrx-loom==0.3.0` installed, run `python3 variants/check.py` to verify the
card, runtime files and all three program hashes without a GPU or weights.
