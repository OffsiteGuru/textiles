# AGENTS.md

You are working in textiles: community Loom programs that run on halogen.
Read CONTRIBUTING.md before changing anything under `programs/`.

## A submission

- One program folder per pull request: `programs/<author>/<program>/`, a
  Loom text package (`model.json` + `program/*.loom`) and `provenance.json`.
- `model.id` in the card is `<author>/<program>`.
- `bash tools/check.sh` must pass before you open the pull request.
- To make an existing program faster, follow "Performance changes" in
  CONTRIBUTING.md and use `.github/PULL_REQUEST_TEMPLATE/performance.md`.

## Hard rules

- Never commit weights (`.gguf`, `.safetensors`, `.irpa`, `.hgn`, `.bin`,
  `.pt`, `.pth`, `.ckpt`, `.onnx`). Name them by upstream repository and a
  pinned revision in `model.json` and `provenance.json`.
- Never copy code from a source you cannot name. Every source you started
  from goes in `provenance.json` `derived_from` with its license. Only
  Apache-2.0 (with or without the LLVM exception), MIT, BSD-2-Clause,
  BSD-3-Clause and ISC sources are allowed. A source with no stated license
  is not allowed.
- Every file in the folder that the author did not write (a model's
  `tokenizer.json`, for example) goes in `third_party_files` with its source
  and license.
- Do not edit LICENSE, NOTICE or CONTRIBUTING.md in a program
  submission.
- Do not name a program "halogen" or "halogen-something".

## Checking a program on halogen

Mount the folder as `HALOGEN_CHECKPOINT` in the halogen image (see the
README). The server prints `serving the Loom program` when it opens it.
Follow docs/program-guide.md for setup, and run its tests on halogen. Do not
report a test you did not run.
Record the image version you tested in `provenance.json` `tested_with`.
