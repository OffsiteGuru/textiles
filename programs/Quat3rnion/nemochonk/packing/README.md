# Prepare the 32 local parameter files

Use the stock or abliterated source revision in `model.json`. Do not mix shards from different checkpoints.
It needs Python 3.11 or later and NumPy. It does not use the network, PyTorch or a GPU.
See the [package README](../README.md) for download and export instructions.

From `packing/`, run:

```bash
python3 selftest.py
python3 prep.py --list
python3 prep.py --checkpoint "$CHECKPOINT" --package "$PACKAGE"
```

`CHECKPOINT` must contain the four consolidated SafeTensors shards, their
`consolidated.safetensors.index.json` and, for the abliterated model, `edits.json`. When present, the edit
manifest supplies the post-edit SHA-256 checksums. The converter checks these
values, **not the entire checkpoint**. It never applies the edits again.

`PACKAGE` must contain the exported `program/llm.loom` and
`program/vision_encoder.loom`. The converter reads their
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
| `vision` | `vision` | Copy the 276 BF16 Pixtral tensors, including the patch merger and language adapter. Check each byte count against the encoder. |

All output files have the `.safetensors` extension. The converter processes
large vocabulary projections in blocks of 4,096 rows. The N16 conversion holds
one projection at a time. File order and header padding can differ from the
prebuilt files. Compare individual tensors, not whole-file hashes.

Use `--only GROUP` or `--skip GROUP` repeatedly for a partial build. For
example, `--only aq` rebuilds the aligned file from the checkpoint, without
reading `q4_*`. `--force` replaces existing output files in the selected
groups. `--no-verify-edits` disables the edit checksum check.

For an existing 31-file coalesced conversion, export the updated program to
a new folder and copy the 31 parameter files to its `parameter/` directory.
Run `python3 prep.py --only vision --checkpoint "$CHECKPOINT" --package "$PACKAGE"`
to add `vision.safetensors` without repacking the text weights.

For both pinned sources and this encoder binding order, the
converter writes 3,339,268,096 bytes. To check the file, run:

```bash
echo "34e86f28cc048c08b9fe419aefa10d4c42c7293bf2607f74c4edf6dcddc27e34  $PACKAGE/parameter/vision.safetensors" | sha256sum -c -
```

The self-test runs on small synthetic inputs. It checks the quantizer,
layout conversions, expert grouping, binding names, shapes, block boundaries
and SafeTensors I/O. It does not download or evaluate the model.
