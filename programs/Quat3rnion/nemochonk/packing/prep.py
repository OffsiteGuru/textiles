#!/usr/bin/env python3
"""Reproduce the 31 external parameter files of the NemoChonk Nano package.

Usage:
    python prep.py --checkpoint DIR --package DIR [options]

``DIR`` for ``--checkpoint`` is a local directory that already holds the pinned
checkpoint: the four ``consolidated-*.safetensors`` shards,
``consolidated.safetensors.index.json``, and (for the edit-hash check)
``edits.json``.  Nothing is downloaded.

``DIR`` for ``--package`` is the Loom package directory.  The parameter files
are written to ``<package>/parameter/``.  The groups ``q4``, ``n16`` and ``aq``
are derived from the bindings in ``<package>/program/llm.loom``, so that file
must already be present for the full 31-file build.

Groups (31 files)::

    trunk    io.safetensors, layers_00..66.safetensors        (13, BF16)
    index    index.safetensors                                  (1)
    mtp      mtp.safetensors                                    (1)
    q4       q4_io.safetensors, q4_layers_00..66.safetensors  (13, Q4_0)
    n16      n16.safetensors                                    (1, tiled BF16)
    draftq   draftq.safetensors                                 (1, Q4_0)
    aq       aq.safetensors                                     (1, aligned Q4)

Examples:
    python prep.py --checkpoint ~/ckpts/nemochonk --package pkg
    python prep.py --checkpoint DIR --package pkg --only trunk --only index
    python prep.py --checkpoint DIR --package pkg --list
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from loompack import build, checkpoint, stio  # noqa: E402

#: group name -> (needs llm.loom?, builder(ckpt, param_dir, llm_src, force))
GROUPS = {
    "trunk":  (False, lambda c, p, l, f: build.build_trunk(c, p, force=f)),
    "index":  (False, lambda c, p, l, f: build.build_index(c, p, force=f)),
    "mtp":    (False, lambda c, p, l, f: build.build_mtp(c, p, force=f)),
    "q4":     (True,  lambda c, p, l, f: build.build_q4(c, p, l, force=f)),
    "n16":    (True,  lambda c, p, l, f: build.build_n16(c, p, l, force=f)),
    "draftq": (False, lambda c, p, l, f: build.build_draftq(c, p, force=f)),
    "aq":     (True,  lambda c, p, l, f: build.build_aq(c, p, l, force=f)),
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
                    help="print the 31 file names and exit")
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
    llm_path = args.package / "program" / "llm.loom"

    need_llm = any(GROUPS[g][0] for g in selected)
    llm_src = None
    if need_llm:
        if not llm_path.is_file():
            print(f"prep: {llm_path} is required for groups "
                  f"{[g for g in selected if GROUPS[g][0]]}", file=sys.stderr)
            return 2
        llm_src = llm_path.read_text()

    with checkpoint.Checkpoint(args.checkpoint) as ckpt:
        if not args.no_verify_edits and ckpt.edits:
            n = ckpt.verify_edits()
            print(f"prep: verified {n} edited tensors against edits.json", flush=True)
        total = 0
        for group in selected:
            _needs, builder = GROUPS[group]
            written = builder(ckpt, param_dir, llm_src, args.force)
            total += len(written)
            for path in written:
                print(f"prep: wrote {path.name} ({path.stat().st_size} bytes)", flush=True)
    print(f"prep: {total} file(s) in {param_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
