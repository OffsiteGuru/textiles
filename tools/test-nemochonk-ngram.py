"""Exercise the 6-gram and 4-gram proposal kernels without weights or a GPU."""
from pathlib import Path
import runpy

import numpy as np


def check(kv, code, lanes, history, anchor, continuation):
    width = 8 // lanes
    meta = np.zeros(40, "<i4")
    meta[:4] = lanes, 2, 0, 8
    tokens = np.zeros((lanes, width), "<i4")
    carry = np.zeros((4, 332032 // 4), "<i4")
    need = np.full(lanes, -1, "<i4")
    for s in range(lanes):
        # Put the request in a different physical row and use distinct IDs.
        row = 3 - s
        start = 69632 // 4
        carry[row, start:start + len(history)] = np.array(history) + s * 100
        tokens[s, 0] = anchor + s * 100
        meta[4 + 9*s:11 + 9*s] = width, len(history), 0, row, s * width, 0, 5 | (width << 8)
    args = {"%meta": meta, "%tokens": tokens, "%carry": carry, "%need_mtp": need}
    kv["run"](code, f"ngram_propose_{lanes}", {k: kv["Buffer"](v.ravel().view("u1")) for k, v in args.items()}, lanes)
    if continuation:
        np.testing.assert_array_equal(need, 0, err_msg=f"{lanes} lane(s), history {history}")
        expected = np.full_like(tokens, -1)
        draft = [anchor, *continuation[:width - 1]]
        expected[:, :len(draft)] = np.array(draft) + 100 * np.arange(lanes)[:, None]
        np.testing.assert_array_equal(tokens, expected)
    else:
        np.testing.assert_array_equal(need, 5 if lanes == 1 else 1)


if __name__ == "__main__":
    kv = runpy.run_path(str(Path(__file__).with_name("test-nemochonk-paged-kv.py")))
    code = kv["functions"]((kv["ROOT"] / kv["PROGRAM"] / "llm.loom").read_text())
    for lanes in (1, 2, 4):
        # ABABA + B matches ABAB with one continuation. Four history tokens
        # cannot provide both a 4-gram and a continuation.
        check(kv, code, lanes, [3, 4, 3, 4, 3], 4, [3])
        check(kv, code, lanes, [3, 3, 3, 3], 3, [])
        check(kv, code, lanes, [3, 4, 3, 4, 3], 5, [])
        check(kv, code, lanes, [3, 4, 5, 6, 8, 9, 10, 11, 3, 4, 5], 6, [8, 9, 10])
        # The older 6-gram beats a more recent 4-gram.
        check(kv, code, lanes, [7, 8, 3, 4, 5, 6, 9, 3, 4, 5, 6, 10, 7, 8, 3, 4, 5], 6, [9, 3, 4, 5, 6, 10, 7])
    print("OK: 4-gram minimum, misses, draft cap and 6-gram precedence for 1, 2 and 4 lanes")
