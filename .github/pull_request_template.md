<!-- Does this make an existing program faster? Use the performance template instead:
     add ?template=performance.md to the address of this page (&template=performance.md if it
     already has a ?), or run: gh pr create --template performance.md -->

## Program

- Folder: `programs/<author>/<program>/`
- Model and weights:
- What it does differently, and how fast (halogen version, workload):

## Checklist

- [ ] I submit this under Apache-2.0 and have the right to (if my employer may own it, it has agreed).
- [ ] `provenance.json` lists every source I started from, with its license.
- [ ] Every file I did not write is in `third_party_files`.
- [ ] No weights are committed; weights are pinned by repository and revision.
- [ ] `bash tools/check.sh` passes.
- [ ] The program opens in halogen as `HALOGEN_CHECKPOINT` (version in `tested_with`).
- [ ] I ran the [program guide's tests](https://github.com/peonist-ai/textiles/blob/main/docs/program-guide.md#test-it-on-halogen), or said above which ones I skipped.
