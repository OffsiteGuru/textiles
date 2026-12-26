# Contributing to textiles

Thank you for bringing a program. This page says what a submission holds
and the rules it must meet.

## License, in one paragraph

By opening a pull request, you license your submission under Apache-2.0,
the license of this repository, and you confirm you have the right to. You
keep the copyright. That is all a program needs to ship inside halogen,
with credit to you in halogen's notices. If your employer may own what you
write, get its OK before you submit.

## What a submission holds

New to this? The [program guide](docs/program-guide.md) covers setup, common
failures and testing, and [`template/`](template) has files to copy.

One pull request adds or updates one program folder:

```
programs/<author>/<program>/
  model.json         the Loom package card
  program/*.loom     the program source
  provenance.json    see below
  README.md          optional: what it is, how fast, what you tried
```

`<author>` is your GitHub handle. `<program>` is lowercase letters, digits
and hyphens. Set the card's `model.id` to `<author>/<program>`.

The program must open in halogen as a Loom package (mount the folder as
`HALOGEN_CHECKPOINT`, see the [README](README.md)), built for the Loom
version in the current halogen image.

## provenance.json

Every program folder carries one. The checks read it.

```json
{
  "schema": 1,
  "program": "<author>/<program>",
  "authors": [{"github": "<handle>", "name": "optional"}],
  "license": "Apache-2.0",
  "derived_from": [],
  "weights": [
    {"repository": "<org>/<model>", "revision": "<commit sha>", "license": "<the model's license>"}
  ],
  "third_party_files": [],
  "loom_version": "<the Loom version you built for>",
  "tested_with": "halogen-flash-server <version>"
}
```

- **license** is always `Apache-2.0`: the license of the work you wrote.
- **derived_from** lists every program, package or code you started from:
  `{"source": "<url>", "revision": "<commit or version>", "license": "<SPDX id>"}`.
  Empty means the work is your own from scratch.
- **weights** names each checkpoint the program loads, pinned to a commit.
- **third_party_files** lists every file in the folder you did not write,
  such as a model's `tokenizer.json`:
  `{"path": "tokenizer.json", "source": "<url>", "license": "<license>"}`.
- **contributors** (optional) lists people who improved the program after its
  authors wrote it: `{"github": "<handle>"}`. Add yourself in your own pull
  request. Do not repeat an author.
- **reported** (optional) holds speeds you measured yourself. Halogen Arena
  shows them as "Reported by author". They never rank. Give every field;
  only `decode_many` can be left out. `weights` names the weights you
  measured:

```json
"reported": {
  "commit": "<full textiles commit you measured>",
  "date": "YYYY-MM-DD",
  "halogen_version": "<version>",
  "machine": "<processor and memory>",
  "power_limit_w": 120,
  "method": "<benchmark and settings>",
  "weights": {
    "variant": "<lowercase name, such as stock>",
    "sources": [{"repository": "<org>/<model>", "revision": "<40-character commit sha>"}]
  },
  "prefill": {"prompt_tokens": 32768, "tokens_per_s": 1000.0},
  "decode": {"tokens_per_s": 50.0},
  "decode_many": {"streams": 4, "tokens_per_s": 100.0}
}
```

  `variant` uses lowercase letters, digits and hyphens. `sources` lists each
  repository and revision that the run loaded, one time each. Every source
  must also be in the `weights` list of this file. When you change `weights`,
  measure again or remove `reported`. If you cannot identify the weights,
  omit the report.

  `decode` is one stream. `decode_many` is the total for all streams. Commit
  the program first, measure it, then add the speeds in a later commit. Merge
  with a merge commit, so that the measured commit stays in `main`. When
  the program changes, the Arena marks them "Older version". Changes to
  `README.md` and `provenance.json` do not count.

## The program index

After a merge, CI builds an index of every program from `model.json` and
`provenance.json`. If the index changed, CI publishes it as `index.json` in a
new [release](https://github.com/peonist-ai/textiles/releases), tagged
`index-<commit>`. A published index is never replaced. To see it locally, run
`python3 tools/build-index.py` in a full clone.

## The rules

1. **No weights in the repository.** No `.gguf`, `.safetensors`, `.irpa`,
   `.hgn`, `.bin`, `.pt`, `.pth`, `.ckpt` or `.onnx` files. Name weights by
   their upstream origin, pinned to a revision.
2. **Only permissive sources.** You may start from work under Apache-2.0
   (with or without the LLVM exception), MIT, BSD-2-Clause, BSD-3-Clause or
   ISC, keeping its copyright notices. Not from GPL, LGPL, AGPL or other
   copyleft code, and not from a package or repository that states no
   license at all: with no license, nobody but its author may reuse it.
3. **Declare every file you did not write** in `third_party_files`. A
   model's tokenizer is under the model's license; include it only if that
   license allows redistribution.
4. **Agents are welcome; you answer for what they write.** A submission
   made with a coding agent is held to the same rules, and your license
   and your confirmation cover all of it. Do not submit code an agent copied from a
   source you cannot name.
5. **Do not use the halogen name for your program.** "Runs on halogen" is
   fine; a program called "halogen-something" is not. See halogen's
   trademark policy.
6. **Limit the sessions.** Every text preset in `model.json` sets
   `execution.max_sessions` to the most rows its kernels serve. It must be 2 or
   more, and so must `rows`. Without a limit, Loom can add rows until the
   program fails.

## Performance changes

To make an existing program faster, use the
[performance template](.github/PULL_REQUEST_TEMPLATE/performance.md). Add
`?template=performance.md` to the address of the new pull request page
(`&template=performance.md` if the address already has a `?`), or run
`gh pr create --template performance.md`.

- **Commits.** A pull request can hold many optimizations. Give each one its
  own commit, so that it can be measured and reverted alone.
- **Measurements.** Run the full matrix in the template on base and head, back
  to back, on one machine with the same settings. A quick run is enough for a
  draft. Before merge, use 20 passes for single-stream decode
  ([BetterBench](https://github.com/GGZ14/BetterBench) does this by default).
  BetterBench does not measure decode at long context: state your method.
- **Verdicts.** For single-stream decode, use the benchmark's significance
  verdict. For other speed rows, run each side at least three times. Report a
  change only if the ranges do not overlap. Otherwise, write "noise".
- **Small gains are welcome.** If the end-to-end result is noise, give the
  component gain and show that nothing got slower.
- **Slower rows.** List each real slowdown under "Trade-offs". The program
  owner must accept it before merge.
- **Output changes.** Give each optimization a class: bit-exact, numerically
  close or quality trade-off. The template lists the evidence for each. For a
  numerically close change, the IFEval score must stay within its run-to-run
  variation. State that variation.
- **New commits.** If a later commit changes program code that the matrix runs,
  measure head again. The base results stay valid if the machine and settings
  are the same. Changes to tests, documents and provenance need no new run.
- **Published speeds.** A text program must update `reported` in
  `provenance.json` in a last commit, after the measurement. Use the 32K
  prefill, weighted single-stream decode and max_sessions rows.

The author supplies the matrix. The reviewer runs a smoke check: startup, T=0
hashes, a long-context needle test and a few speeds.

## Before you open the pull request

```
bash tools/check.sh
```

It must pass. It needs `bash` and `jq`. The same check runs on every pull
request. It reads the files only and does not run the program, so also run the
[tests on halogen](docs/program-guide.md#test-it-on-halogen).

## Review

A maintainer reviews every pull request, reads the provenance, may run the
program on halogen, and may ask for changes. Merging is not a promise that a
program ships in a halogen release; that is decided separately.
