# textiles

Community [Loom](https://github.com/ROCm/hrx-system) programs that run on
[halogen](https://peonist.ai/halogen/), the local inference engine for AMD
Strix Halo (Ryzen AI Max, gfx1151) made by Peonist.

textiles is the program library for Halogen Arena. Each folder under
`programs/` is one Loom text package that halogen can serve as is.

## Run a program on halogen

A program folder is a Loom package: a `model.json` and the files it names.
Mount the folder and name it as the checkpoint:

```
podman run --rm --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt seccomp=unconfined -p 8731:8731 \
  -v "$PWD/programs/<author>/<program>:/models/package:ro" \
  -e HALOGEN_CHECKPOINT=/models/package \
  ghcr.io/peonist-ai/halogen-flash-server:latest
```

halogen compiles the program at start and serves it on port 8731 behind its
own API. What works on a Loom program, what is refused and the Loom version
the image carries are on halogen's
[Loom page](https://github.com/peonist-ai/halogen-flash-server/blob/main/docs/loom.md).

## Layout

```
programs/<author>/<program>/   one Loom package per folder
  model.json                   the package card
  program/*.loom               the program source
  provenance.json              authors, license, sources, weights
tools/check.sh                 the checks every pull request runs
```

Weights are never stored here. A package names its weights by their upstream
repository, pinned to a revision, and they are fetched from there under their
own license.

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md). In short: open a pull request that
adds one program folder with its `provenance.json` and pass the checks.

## License

This repository is licensed under [Apache-2.0](LICENSE). Contributions come
in under the same license, so that programs can ship inside halogen with
credit to their authors. Authors keep the copyright in their work.

Model weights and the third-party files a program declares in its
`provenance.json` (a model's tokenizer, for example) keep their own licenses.

halogen is a separate product with its own license. halogen and Peonist are
trademarks of Peonist, LLC; see [NOTICE](NOTICE).
