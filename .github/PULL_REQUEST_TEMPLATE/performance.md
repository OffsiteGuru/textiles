<!-- Title: perf(<program>): <main change>
     Rules: https://github.com/peonist-ai/textiles/blob/main/CONTRIBUTING.md#performance-changes
     Use one commit per optimization. In a draft, a quick run is enough. Before merge, run 20 passes. -->

## Result

<!-- 2-3 sentences: what is faster, by how much, on which workload, and what got worse. -->

## Setup

| | |
|---|---|
| Program | `<author>/<program>` |
| Base / head | `<sha>` / `<sha>` |
| Machine, power limit | |
| Halogen image | |
| Weights and revision | |
| Slots, context, variant | |
| Benchmark, version, passes | |

<!-- Run base and head back to back, on the same machine, with the same settings. -->

## Changes

| Commit | Optimization and kernels | Component gain | Output class | Evidence |
|---|---|---:|---|---|
| `<sha>` | | | A / B / C | |

<!-- A: bit-exact. Kernel outputs and T=0 hashes match.
     B: numerically close. Give an error bound, a long-context needle test and IFEval.
     C: quality trade-off. Give an eval score before and after. The program owner must approve it. -->

## End-to-end

<!-- Text programs. For audio and 3D, replace the rows: time per output, stage times, peak memory. -->

| Metric | Base | Head | Delta | Verdict |
|---|---:|---:|---:|---|
| Decode, 1 stream, weighted (t/s) | | | | faster / slower / noise |
| Decode, max_sessions streams, total (t/s) | | | | |
| Prefill 32K, cold (t/s) | | | | |
| Decode at 128K context (t/s) | | | | |
| Peak memory (GiB) | | | | |

<details><summary>Full matrix</summary>

<!-- Text: 8 decode categories; prefill 2K-64K; 1, 2, 4 and 8 streams, up to max_sessions;
     decode at 32K and 128K context; peak memory.
     Audio and 3D: 3 fixed inputs and seeds, cold and warm. Give the time per output, stage
     times and peak memory. For audio, also give the real-time factor. -->

</details>

Raw results: <!-- attach a zip with the raw base and head results -->

## Trade-offs

- Slower rows, and why they are worth it:
- Memory allocated (change):
- Memory read per token or round (change):
- New limits, such as slots, context or weights:

## Correctness

| Check | Command | Result |
|---|---|---|
| Changed kernels against base | | |
| T=0 output hashes | | |
| `HALOGEN_KV_SLOTS=2` and max_sessions | | |
| Highest slots and size boundaries | | |
| GPU faults in `dmesg` | | |

## Not tested

<!-- List every skipped check and empty row, with the reason. -->

## Sources

<!-- List borrowed code and ideas. Code must also be in provenance.json. -->

## Checklist

- [ ] I submit this under Apache-2.0 and have the right to (if my employer may own it, it has agreed).
- [ ] No weights are committed. New sources and third-party files are in `provenance.json`.
- [ ] `bash tools/check.sh` passes.
- [ ] Each optimization has its own commit.
- [ ] The parity tests run the new code path, and their outputs are not all zeros.
- [ ] The 20-pass run covers the last commit that changes measured program code.
- [ ] `tested_with` is current. For text programs, `reported` matches the table above.
