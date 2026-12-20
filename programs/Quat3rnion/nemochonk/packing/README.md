# Prepare the 31 local parameter files

Use this converter only with the [pinned abliterated checkpoint](https://huggingface.co/Quat3rnion/NemoChonk-Nano-95B-A7B-Preview-abliterated/tree/945f590642a107e70afecc58303282876cf4a112).
It needs Python 3.11 or later and NumPy. It does not use the network, PyTorch or a GPU.
See the [package README](../README.md) for download and export instructions.

From `packing/`, run:

```bash
python3 selftest.py
python3 prep.py --list
python3 prep.py --checkpoint "$CHECKPOINT" --package "$PACKAGE"
```

`CHECKPOINT` must contain the four consolidated SafeTensors shards, their
`consolidated.safetensors.index.json` and `edits.json`. When present, the edit
manifest supplies the post-edit SHA-256 checksums. The converter checks these
values, **not the entire checkpoint**. It never applies the edits again.

`PACKAGE` must contain the exported `program/llm.loom`. The converter reads its
projection bindings and writes to `PACKAGE/parameter/`. Keep the source and
output directories separate. Use a fresh output directory. The default is to
refuse to replace existing files.

| Group | Output | Operation |
| --- | --- | --- |
| `trunk` | `io` and 12 `layers_*` files | Copy tensors, group each layer's 512 experts in numeric order, and pack MXFP4 `w1`/`w2` weights and scales in-place into coalesced `[ntiles, kblocks, 128, elem]` order. |
| `index` | `index` | Copy the sparse attention indexer weights. |
| `mtp` | `mtp` | Copy draft weights, group experts, and pack MXFP4 `w1`/`w2` weights and scales in-place. |
| `q4` | `q4_io` and 12 `q4_layers_*` files | Quantize selected BF16 matrices to Q4_0 in blocks of 32. |
| `n16` | `n16` | Tile BF16 projections without changing their values. |
| `draftq` | `draftq` | Quantize the draft query, attention output and shared-expert output projections. |
| `aq` | `aq` | Generate aligned Q4_0 codes and scales from the same source matrices. |

All output files have the `.safetensors` extension. The converter processes
large vocabulary projections in blocks of 4,096 rows. The N16 conversion holds
one projection at a time. File order and header padding can differ from the
prebuilt files. Compare individual tensors, not whole-file hashes.

Use `--only GROUP` or `--skip GROUP` repeatedly for a partial build. For
example, `--only aq` rebuilds the aligned file from the checkpoint, without
reading `q4_*`. `--force` replaces existing output files in the selected
groups. `--no-verify-edits` disables the edit checksum check.

The self-test runs on small synthetic inputs. It checks the quantizer,
layout conversions, expert grouping, binding names, shapes, block boundaries
and SafeTensors I/O. It does not download or evaluate the model.
