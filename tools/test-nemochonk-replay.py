"""Run NemoChonk speculative kernels with the paged-KV CPU interpreter and NumPy.

No weights or GPU needed. Sample state rows and convolution channels across all
32 layers. This tests the state transition, not device floating-point order.
"""
import argparse
from pathlib import Path
import runpy

import numpy as np


TOOLS = Path(__file__).resolve().parent
KV = runpy.run_path(str(TOOLS / "test-nemochonk-paged-kv.py"))
LLM = TOOLS.parent / KV["PROGRAM"] / "llm.loom"


def launch(code, name, *args, groups=None):
    inputs = {}
    for (key, kind), arg in zip(code[name][0], args, strict=True):
        if kind == "buffer":
            assert arg.flags.c_contiguous
            arg = KV["Buffer"](arg.ravel().view("u1"))
        inputs[key] = arg
    KV["run"](code, name, inputs, groups=groups)


def next_draft(code):
    """The KV slot for drafter position p is p+1. Poison every other page."""
    # Give all 16 KV owners their own 64 KiB page table (header = 16 * 5 * 8 = 640 B).
    hdr_bytes = 16 * 5 * 8
    pt_bytes = 65536
    origins = np.zeros(hdr_bytes + 16 * pt_bytes, "u1")
    origin_rows = origins[:hdr_bytes].view("<i8").reshape(16, 5)
    for owner in range(16):
        origin_rows[owner, 4] = hdr_bytes + owner * pt_bytes
    all_pages = origins[hdr_bytes:].view("<i4").reshape(16, 16384)
    tokens = np.full(16, -1, "<i4")
    meta = np.zeros(40, "<i4")
    meta[:4] = 1, 2, 0, len(tokens)
    embedding = np.zeros((8, 3072), "<u2")
    embedding[7] = 0x4000  # BF16 2
    hidden = np.arange(3072, dtype="<f4")
    pos, row, go = np.empty((3, 1), "<i4")
    e, h = np.empty((2, 3072), "<f4")
    for step in range(1, 5):
        for slot, page, confidence, credit, token, active in (
                (63, 0, 1, 5, 7, True), (64, 3, 1, 5, 7, True), (64, -1, 1, 5, 7, False),
                (64, KV["POOL"] // 64, 1, 5, 7, False), (64, 3, 0, 5, 7, False),
                (64, 3, 1, step, 7, False), (64, 3, 1, 5, 2, False), (64, 3, 1, 5, -1, False),
                (1048575, 3, 1, 5, 7, True), (1048576, 3, 1, 5, 7, False)):
            meta[4:11] = 6, slot - step, 0, 3, 7, 0, 5
            all_pages.fill(-1)
            if slot < 1048576:
                all_pages[3, slot // 64] = page
            tokens.fill(-1)
            tokens[7 + step] = token
            go.fill(-1)
            launch(code, "mtp_next_1", step, origins, meta, np.array([credit], "<i4"), tokens, embedding,
                   hidden, pos, row, e, h, go, np.array([confidence], "<i4"), groups=[(0, 0, 0), (23, 0, 0)])
            assert (go[0], pos[0], row[0]) == ((1, slot - 1, 3) if active else (0, -1, -1)), (step, slot, page)
            for tile in (slice(128), slice(-128, None)):
                np.testing.assert_array_equal(e[tile], 2 if active else 0)
                np.testing.assert_array_equal(h[tile], hidden[tile] if active else 0)

    # Boundary check across all 16 KV owners (0..15), invalid owners (-1, 16),
    # and the speculation flag bitmask (4 must remain distinct from owner bound 16).
    for owner, flags, active in (
            (0, 5, True), (3, 5, True), (4, 5, True), (7, 5, True),
            (8, 5, True), (15, 5, True), (-1, 5, False), (16, 5, False),
            (4, 1, False), (15, 16, False)):
        slot, step, page = 63, 1, 0
        meta[4:11] = 6, slot - step, 0, owner, 7, 0, flags
        all_pages.fill(-1)
        if 0 <= owner < 16:
            all_pages[owner, slot // 64] = page
        tokens.fill(-1)
        tokens[7 + step] = 7
        go.fill(-1)
        launch(code, "mtp_next_1", step, origins, meta, np.array([5], "<i4"), tokens, embedding,
               hidden, pos, row, e, h, go, np.array([1], "<i4"), groups=[(0, 0, 0), (23, 0, 0)])
        assert (go[0], pos[0], row[0]) == ((1, slot - 1, owner) if active else (0, -1, -1)), (owner, flags)
        for tile in (slice(128), slice(-128, None)):
            np.testing.assert_array_equal(e[tile], 2 if active else 0)
            np.testing.assert_array_equal(h[tile], hidden[tile] if active else 0)


def replay(code):
    rng = np.random.default_rng(27)
    # A rejected draft still commits the input token. The unused fourth slot
    # of span 0 puts span 1 at packed position 3, not its packet position 4.
    tokens = np.array([9, 10, 11, -1, 19, 20, 21, 22], "<i4")
    meta = np.zeros(40, "<i4")
    meta[:4] = 2, 2, 0, 8
    records = meta[4:].reshape(4, 9)
    records[:2, 0] = 4
    records[:2, 3] = 3, 1
    records[1, 4] = 4
    records[:2, 6] = 5 | (4 << 8)
    pm, committed, results = np.zeros(16, "<i4"), meta.copy(), np.zeros((4, 10), "<i4")
    origins = np.zeros((4, 5), "<i8")
    origins[3, 1], origins[1, 1] = 8704, 8704 + (40 << 20)
    arena = np.zeros(80 << 20, "u1")
    pairs = np.zeros(32 * 986112, "u1")
    query = rng.normal(size=(8, 24, 128)).astype("<f4")
    output = np.empty((8, 24, 16, 4), "<f4")

    for layer in range(32):
        keep = (1 + layer % 3, 4 - layer % 4)
        records[:2, 1] = (0 if layer % 2 else 84), (43 if layer % 2 else 0)
        preds = np.array([10, 11, 12, 20, 21, 22, 23, -1], "<i4")
        for first, count in zip((0, 3), keep):
            preds[first + count - 1] = 99
        launch(code, "map_tokens_c8", meta, tokens, *[np.empty(8, "<i4") for _ in range(3)], pm)
        launch(code, "g_spec_accept_c8", meta, pm, tokens, preds, committed, results)
        np.testing.assert_array_equal(results[:2, 0], keep)
        np.testing.assert_array_equal(committed[4::9][:2], keep)

        # Recurrent layers have three raw convolution histories, then a
        # 24-head state. Attention layers between them each occupy 1 MiB.
        gaps = sum(layer >= cut for cut in (3, 6, 10, 14, 18, 22, 26, 29))
        offset = layer * 966 * 1024 + gaps * (1 << 20)
        packet = layer * 986112
        head, block = layer % 24, layer % 16
        keys = np.ndarray((8, 24, 3, 128), "<f4", pairs, packet + 540672)
        values = np.ndarray((8, 24, 3, 64), "<f4", pairs, packet + 835584)
        gates = np.ndarray((8, 24, 4), "<f4", pairs, packet + 983040)
        keys[:] = rng.normal(0, 0.08, keys.shape)
        values[:] = rng.normal(size=values.shape)
        gates[:] = rng.uniform(0.2, 0.95, gates.shape)
        for s, (first, length) in enumerate(((0, 3), (3, 4))):
            base = origins[records[s, 3], 1] + offset
            reset = records[s, 1] == 0
            state = np.ndarray((24, 16, 4, 128), "<f4", arena, base + 202752)[head, block]
            state[:] = rng.normal(size=state.shape)
            initial = state.copy()
            launch(code, "v8c_gdp_step", origins, meta, pm, arena, pairs, 8704 + offset + 202752,
                   packet, query, output, groups=[(block, head, s)])
            np.testing.assert_array_equal(state, initial)
            # Independent matrix recurrence. Save a snapshot after every input,
            # including the rejected suffix that the verifier had to evaluate.
            matrix = np.zeros_like(initial) if reset else initial
            snapshots = []
            for t in range(first, first + length):
                decay, *rates = gates[t, head]
                matrix = matrix * decay
                for k, v, rate in zip(keys[t, head], values[t, head], rates):
                    error = v[4 * block:4 * block + 4] - matrix @ k
                    matrix += np.outer(rate * error, k)
                snapshots.append(matrix.copy())
                prediction = matrix @ query[t, head] / np.sqrt(128)
                np.testing.assert_allclose(output[t, head, block], prediction, atol=3e-6)

            groups = [(16 * head + block, layer, s)]
            histories = []
            for start, width in ((0, 24), (24, 72), (96, 36)):
                channel = (layer * 7 + s) % width
                groups.append((384 + start + channel, layer, s))
                taps = np.ndarray((3, width, 128), "<f4", arena, base + 3 * start * 512)[:, channel]
                raw = np.ndarray((8, width, 128), "<f4", pairs, packet + 8 * start * 512)[:, channel]
                taps[:] = rng.normal(size=taps.shape)
                raw[:] = rng.normal(size=raw.shape)
                before = np.zeros_like(taps) if reset else taps
                histories.append((taps, np.vstack((before, raw[first:first + keep[s]]))[-3:]))
            launch(code, "spec_commit_replay", origins, meta, pm, committed, pairs, arena, 8704, groups=groups)
            np.testing.assert_allclose(state, snapshots[keep[s] - 1], atol=3e-6)
            for taps, expected in histories:
                np.testing.assert_array_equal(taps, expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=LLM)
    args = parser.parse_args()
    kernels = KV["functions"](args.source.read_text())
    next_draft(kernels)
    replay(kernels)
    print("OK: draft stops and page boundaries; 32 GDP layers, two spans, forward outputs, committed state and Q/K/V histories")
