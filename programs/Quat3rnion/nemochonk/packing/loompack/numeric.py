"""Numeric weight transforms, NumPy only.

Two families live here:

* quantisation — BF16 projections to Q4_0 / Q8_0 block scales (the ``q4_*``
  and ``draftq`` files).  The Q4_0/Q8_0 code is a faithful re-expression of the
  reference packer and reproduces its known-answer checks exactly.
* lossless re-indexing — the ``n16`` tile order for packed prefill projections
  and the ``aq`` aligned-pair order for the large Q4 decode projections.  Both
  move bytes without changing a single value.
"""

import numpy as np

#: BF16 element size, for the bit-level conversions below.
_BF16_ITEMSIZE = 2


def bf16_to_f32(raw):
    """Interpret little-endian BF16 bytes as float32.

    BF16 is the top half of an IEEE float32, so widening is exact: place the
    16-bit pattern in the high half and zero the low half.  Returns a
    contiguous float32 array.
    """
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = (u16.astype(np.uint32) << 16).astype("<u4")
    return u32.view(np.float32).astype(np.float32, copy=True)


def pack_q(x, bits):
    """Quantise float32 ``x`` of shape ``[rows, K]`` (K a multiple of 32).

    Returns ``uint8`` of shape ``[rows*K//32, 2 + (16 if bits==4 else 32)]``:
    per 32-value block an FP16 scale followed by the packed codes.  ``bits`` is
    4 for Q4_0 (symmetric, scale from max(|min|,|max|)/-8) or 8 for Q8_0.
    """
    x = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 32)
    if bits == 4:
        hi = x.max(axis=1, keepdims=True)
        lo = x.min(axis=1, keepdims=True)
        d = np.where(-lo > hi, lo, hi) / np.float32(-8.0)
    elif bits == 8:
        d = np.abs(x).max(axis=1, keepdims=True) / np.float32(127.0)
    else:
        raise ValueError(f"bits must be 4 or 8, got {bits}")
    q = np.round(x / np.where(d == 0, np.float32(1.0), d))
    if bits == 4:
        qc = np.clip(q, -8, 7).astype(np.uint8)
        qc = (qc + np.uint8(8)).astype(np.uint8)               # 0..15
        codes = (qc[:, :16] | (qc[:, 16:] << np.uint8(4))).astype(np.uint8)
    else:
        codes = np.clip(q, -127, 127).astype(np.int8).view(np.uint8)
    scales = d.astype(np.float16).view(np.uint8)                # [blocks, 2]
    return np.concatenate([scales, codes], axis=1)


def quantize_bf16(raw_bf16, n, k, bits):
    """Quantise one BF16 projection given its raw bytes and shape ``[n, k]``."""
    x = bf16_to_f32(raw_bf16).reshape(n, k)
    return pack_q(x, bits)


def wtile_n16(raw_bf16, n, k):
    """Re-index a BF16 projection into the ``n16`` packed-prefill tile order.

    Lossless: the output is a permutation of the input 16-bit words, so viewing
    it as BF16 again yields the same numbers.  Requires ``n % 16 == 0`` and
    ``k % 128 == 0``.
    """
    if n % 16 or k % 128:
        raise ValueError(f"n16 tile needs n%16==0 and k%128==0, got {n}x{k}")
    words = np.frombuffer(raw_bf16, dtype="<i2").reshape(n, k)
    tile = words.reshape(n // 16, 16, k // 16, 16).transpose(0, 2, 1, 3)
    return np.ascontiguousarray(tile).view("<i2").tobytes()


def q4_aligned_pack(raw, n, k):
    """Re-pack Q4_0 bytes of one ``[n, k]`` projection into aligned-pair order.

    ``raw`` is the Q4_0 output of :func:`pack_q` for a ``k == 3072``
    projection.  The result is a lossless rearrangement (codes first, then
    scales, in the two-strip-of-16-blocks layout the aligned kernel reads).
    """
    if k != 3072:
        raise ValueError(f"aligned Q4 expects k==3072, got {k}")
    blocks = np.frombuffer(raw, dtype="u1").reshape(n, 3, 2, 16, 18)
    codes = blocks[..., 2:].reshape(n, 3, 2, 16, 4, 4)
    out = np.empty(blocks.size, dtype="u1")
    boundary = n * k // 2
    out[:boundary].reshape(n, 3, 16, 4, 2, 4)[:] = codes.transpose(0, 1, 3, 4, 2, 5)
    out[boundary:].reshape(n, 3, 16, 2, 2)[:] = blocks[..., :2].transpose(0, 1, 3, 2, 4)
    return out.tobytes()
