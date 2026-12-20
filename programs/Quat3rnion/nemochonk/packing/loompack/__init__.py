"""Portable weight preparation for the NemoChonk Nano Loom package.

Every module here is dependency-light on purpose: the Python standard library
plus NumPy.  No torch, no safetensors package, no network access.  The
checkpoint is read straight from a local directory that already holds the four
consolidated SafeTensors shards and their index.
"""

__all__ = ["stio", "checkpoint", "numeric", "build"]
