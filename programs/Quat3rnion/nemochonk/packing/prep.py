#!/usr/bin/env python3
"""Reproduce the 32 external parameter files of the NemoChonk Nano package.

Usage:
    python prep.py --checkpoint DIR --package DIR [options]

``DIR`` for ``--checkpoint`` is a local directory that already holds the pinned
checkpoint: the four ``consolidated-*.safetensors`` shards,
``consolidated.safetensors.index.json``, and (for an edited checkpoint)
``edits.json``. Nothing is downloaded.

``DIR`` for ``--package`` is the Loom package directory.  The parameter files
are written to ``<package>/parameter/``.  The groups ``q4``, ``n16`` and ``aq``
are derived from the bindings in ``<package>/program/llm.loom``, so that file
and ``program/vision_encoder.loom`` must be present for the full build.

Groups (32 files)::

    trunk    io.safetensors, layers_00..66.safetensors        (13, BF16)
    index    index.safetensors                                  (1)
    mtp      mtp.safetensors                                    (1)
    q4       q4_io.safetensors, q4_layers_00..66.safetensors  (13, Q4_0)
    n16      n16.safetensors                                    (1, tiled BF16)
    draftq   draftq.safetensors                                 (1, Q4_0)
    aq       aq.safetensors                                     (1, aligned Q4)
    vision   vision.safetensors                                 (1, BF16 Pixtral)

Examples:
    python prep.py --checkpoint ~/ckpts/nemochonk --package pkg
    python prep.py --checkpoint DIR --package pkg --only trunk --only index
    python prep.py --checkpoint DIR --package pkg --list
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from loompack import build, checkpoint  # noqa: E402

#: group name -> (binding source, builder(ckpt, param_dir, source, force))
GROUPS = {
    "trunk":  (None, build.build_trunk),
    "index":  (None, build.build_index),
    "mtp":    (None, build.build_mtp),
    "q4":     ("llm.loom", build.build_q4),
    "n16":    ("llm.loom", build.build_n16),
    "draftq": (None, build.build_draftq),
    "aq":     ("llm.loom", build.build_aq),
    "vision": ("vision_encoder.loom", build.build_vision),
}

ALL_FILES = [
    "io.safetensors",
    *(f"layers_{i:02}.safetensors" for i in range(0, 72, 6)),
    "q4_io.safetensors",
    *(f"q4_layers_{i:02}.safetensors" for i in range(0, 72, 6)),
    "index.safetensors",
    "mtp.safetensors",
    "n16.safetensors",
    "draftq.safetensors",
    "aq.safetensors",
    "vision.safetensors",
]


def _parse_args(argv):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path,
                    help="directory with the pinned consolidated SafeTensors checkpoint")
    ap.add_argument("--package", type=Path,
                    help="Loom package directory; parameters go in <package>/parameter")
    ap.add_argument("--only", action="append", choices=sorted(GROUPS),
                    help="build only these groups (repeatable)")
    ap.add_argument("--skip", action="append", choices=sorted(GROUPS),
                    help="skip these groups (repeatable)")
    ap.add_argument("--force", action="store_true",
                    help="overwrite parameter files that already exist")
    ap.add_argument("--no-verify-edits", action="store_true",
                    help="skip the edits.json SHA-256 integrity check")
    ap.add_argument("--list", action="store_true",
                    help="print the parameter file names and exit")
    args = ap.parse_args(argv)
    if args.list:
        return args
    if not args.checkpoint or not args.package:
        ap.error("--checkpoint and --package are required (or use --list)")
    return args


def main(argv=None):
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    if args.list:
        for name in ALL_FILES:
            print(name)
        return 0

    selected = [g for g in GROUPS
                if (args.only is None or g in args.only) and g not in (args.skip or [])]
    if not selected:
        print("prep: nothing selected", file=sys.stderr)
        return 2

    param_dir = args.package / "parameter"
    param_dir.mkdir(parents=True, exist_ok=True)
    sources = {}
    for group in selected:
        name = GROUPS[group][0]
        if not name or name in sources:
            continue
        path = args.package / "program" / name
        if not path.is_file():
            print(f"prep: {path} is required for {group}", file=sys.stderr)
            return 2
        sources[name] = path.read_text()

    with checkpoint.Checkpoint(args.checkpoint) as ckpt:
        if not args.no_verify_edits and ckpt.edits:
            n = ckpt.verify_edits()
            print(f"prep: verified {n} edited tensors against edits.json", flush=True)
        total = 0
        for group in selected:
            name, builder = GROUPS[group]
            bindings = (sources[name],) if name else ()
            written = builder(ckpt, param_dir, *bindings, force=args.force)
            total += len(written)
            for path in written:
                print(f"prep: wrote {path.name} ({path.stat().st_size} bytes)", flush=True)
    print(f"prep: {total} file(s) in {param_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
