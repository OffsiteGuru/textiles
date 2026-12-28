#!/usr/bin/env python3
"""Extract the 2.65 MiB rank-3 left-projection LoRA adapter (parameter/ablit_r3.safetensors)
for Quat3rnion/nemochonk directly from the stock and abliterated Hugging Face checkpoints
pinned in programs/Quat3rnion/nemochonk/model.json.

Only the 100 edited BF16 output projections (layers.*.attention.wo, layers.*.ffn.ffn.w2,
layers.*.routed_expert_up_proj, layers.*.shared_experts.w2) are fetched via HTTP Range
requests (~1.6 GiB total instead of downloading full 65.5 GiB shards). Each sublayer's
weight delta dW = W_ablit - W_stock is factored into an exact rank-3 left-projection
operator y <- y + U3 (M3 (U3^T y)) where U3 in R^{3 x 3072} and M3 in R^{3 x 3} (FP32),
producing a 256-byte-aligned 2,657,024-byte safetensors sidecar with tensors:
  - ablit.u3 : float32 [72, 3, 3072] (2,654,208 B)
  - ablit.m3 : float32 [72, 3, 3]    (2,592 B)

Usage:
  python3 tools/extract-nemochonk-ablit-adapter.py \
      --out /path/to/nemochonk/parameter/ablit_r3.safetensors
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import struct
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PKG = REPO_ROOT / "programs/Quat3rnion/nemochonk"
NUM_SITES = 72
HIDDEN = 3072
RANK = 3


def extract_site_order(llm_path: Path) -> List[str]:
    lines = llm_path.read_text().splitlines()
    adv_idx = next(i for i, l in enumerate(lines) if l.startswith("command.def public @llm_advance()"))
    adv_end = next(i for i in range(adv_idx + 1, len(lines)) if lines[i].startswith("command.def "))
    params: Dict[str, str] = {}
    for i in range(adv_idx, adv_end):
        m = re.search(r"(%w\d+)\s*=\s*command\.parameter %weights,\s*\"([^\"]+)\"", lines[i])
        if m:
            params[m.group(1)] = m.group(2)
    adv1_start = next(i for i in range(adv_idx, adv_end) if "scf.if %adv_is1 {" in lines[i])
    adv4_start = next(i for i in range(adv1_start + 1, adv_end) if "scf.if %adv_is4 {" in lines[i])
    sites: List[str] = []
    for i in range(adv1_start, adv4_start):
        m = re.search(r"kernel\.launch @nemo_write\([^,]+,[^,]+,\s*(%w\d+),", lines[i])
        if m:
            sites.append(params[m.group(1)])
    assert len(sites) == NUM_SITES, f"Expected {NUM_SITES} sites, got {len(sites)}"
    return sites


def write_safetensors_aligned(path: Path, tensors: Dict[str, np.ndarray], align: int = 256) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header: Dict[str, dict] = {}
    blobs: List[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        arr_c = np.ascontiguousarray(arr, dtype=np.float32)
        raw = arr_c.tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(arr_c.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
        pad = (-offset) % align
        if pad:
            blobs.append(b"\x00" * pad)
            offset += pad
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hdr_pad = (-(8 + len(hdr_bytes))) % align
    hdr_bytes += b" " * hdr_pad
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)


def _fetch_range(repo: str, rev: str, rel_path: str, start: int, end: int, retries: int = 5) -> bytes:
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{rel_path}"
    headers = {"Range": f"bytes={start}-{end}"}
    token = os.environ.get("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=90) as resp:
                return resp.read()
        except Exception:
            if attempt == retries - 1:
                raise
    raise RuntimeError("unreachable")


def _get_header(repo: str, rev: str, rel_path: str) -> Tuple[int, dict]:
    buf = _fetch_range(repo, rev, rel_path, 0, 65535)
    (hlen,) = struct.unpack("<Q", buf[:8])
    if 8 + hlen > len(buf):
        buf += _fetch_range(repo, rev, rel_path, len(buf), 8 + hlen - 1)
    return 8 + hlen, json.loads(buf[8 : 8 + hlen].decode("utf-8"))


def _load_bf16(repo: str, rev: str, rel_path: str, base: int, info: dict) -> np.ndarray:
    lo, hi = info["data_offsets"]
    raw = _fetch_range(repo, rev, rel_path, base + lo, base + hi - 1)
    arr = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    return arr.reshape(info["shape"])


def _extract_rank3_op(ws: np.ndarray, wa: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Computes rank-3 left-projection (U3 [3072,3], M3 [3,3]) such that
    U3 @ (M3 @ (U3^T @ ws)) approximates dw = wa - ws."""
    ws2 = ws.reshape(HIDDEN, -1)
    dw = wa.reshape(HIDDEN, -1) - ws2
    frob = float(np.linalg.norm(dw))
    if frob == 0.0:
        return np.zeros((HIDDEN, RANK), dtype=np.float64), np.zeros((RANK, RANK), dtype=np.float64), 0.0
    rng = np.random.default_rng(42)
    om = rng.standard_normal((dw.shape[1], 12), dtype=np.float32)
    Q, _ = np.linalg.qr(dw @ om)
    for _ in range(2):
        Q, _ = np.linalg.qr(dw @ (dw.T @ Q))
    Ub, _S, _ = np.linalg.svd(Q.T @ dw, full_matrices=False)
    U3 = (Q @ Ub[:, :RANK]).astype(np.float64)
    Z = U3.T @ ws2.astype(np.float64)
    Y3 = U3.T @ dw.astype(np.float64)
    M3 = Y3 @ np.linalg.pinv(Z)
    err = float(np.linalg.norm(dw - (U3 @ (M3 @ Z)).astype(np.float32)) / frob)
    return U3, M3, err


def _merge_ops(ops: List[Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
    if len(ops) == 1:
        return ops[0]
    U0, M0 = ops[0]
    U1, M1 = ops[1]
    Q, R = np.linalg.qr(np.concatenate([U0, U1], axis=1))
    R0, R1 = R[:, :RANK], R[:, RANK:]
    core = 0.5 * (R0 @ M0 @ R0.T + R1 @ M1 @ R1.T)
    uc, _sc, _vtc = np.linalg.svd(core)
    Q3 = uc[:, :RANK]
    return Q @ Q3, Q3.T @ core @ Q3


def build_from_hf(
    sites: List[str],
    stock_repo: str,
    stock_rev: str,
    ablit_repo: str,
    ablit_rev: str,
    workers: int,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    shards = [f"parameter/layers_{L:02d}.safetensors" for L in range(0, 72, 6)]
    print(f"Fetching {len(shards)} safetensors headers from stock + abliterated HF origins...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        s_hdrs = dict(zip(shards, ex.map(lambda fn: _get_header(stock_repo, stock_rev, fn), shards)))
        a_hdrs = dict(zip(shards, ex.map(lambda fn: _get_header(ablit_repo, ablit_rev, fn), shards)))

    # Map each of the 72 residual-write sites to its 1 or 2 BF16 projection tensors.
    site_keys: List[List[str]] = []
    all_keys: List[str] = []
    for param_name in sites:
        m = re.match(r"layers\.(\d+)\.(attention|ffn)_connection\.writer\.write_logit", param_name)
        assert m, f"Unexpected site name: {param_name}"
        L, kind = int(m.group(1)), m.group(2)
        fn = f"parameter/layers_{(L // 6) * 6:02d}.safetensors"
        hdr = s_hdrs[fn][1]
        if kind == "attention":
            keys = [f"layers.{L}.attention.wo.weight"]
        elif f"layers.{L}.ffn.ffn.w2.weight" in hdr:
            keys = [f"layers.{L}.ffn.ffn.w2.weight"]
        else:
            keys = [
                f"layers.{L}.routed_expert_up_proj.weight",
                f"layers.{L}.shared_experts.w2.weight",
            ]
        site_keys.append(keys)
        all_keys.extend(keys)

    print(f"Extracting rank-{RANK} operators for {len(all_keys)} projections across {NUM_SITES} sites...", flush=True)

    def fetch_one(key: str) -> Tuple[str, np.ndarray, np.ndarray, float]:
        L = int(key.split(".")[1])
        fn = f"parameter/layers_{(L // 6) * 6:02d}.safetensors"
        bs, hs = s_hdrs[fn]
        ba, ha = a_hdrs[fn]
        ws = _load_bf16(stock_repo, stock_rev, fn, bs, hs[key])
        wa = _load_bf16(ablit_repo, ablit_rev, fn, ba, ha[key])
        U3, M3, err = _extract_rank3_op(ws, wa)
        return key, U3, M3, err

    ops_by_key: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    max_fit_err = 0.0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for done, (key, U3, M3, err) in enumerate(ex.map(fetch_one, all_keys), 1):
            ops_by_key[key] = (U3, M3)
            max_fit_err = max(max_fit_err, err)
            if done % 20 == 0 or done == len(all_keys):
                print(f"  [{done:3d}/{len(all_keys)}] max_r3_fit_err={max_fit_err:.5f}", flush=True)

    u3_all = np.zeros((NUM_SITES, RANK, HIDDEN), dtype=np.float32)
    m3_all = np.zeros((NUM_SITES, RANK, RANK), dtype=np.float32)
    max_merge_err = 0.0
    for idx, keys in enumerate(site_keys):
        ops = [ops_by_key[k] for k in keys]
        U3, M3 = _merge_ops(ops)
        u3_f32 = U3.T.astype(np.float32)
        m3_f32 = M3.astype(np.float32)
        assert np.isfinite(u3_f32).all() and np.isfinite(m3_f32).all()
        u3_all[idx] = u3_f32
        m3_all[idx] = m3_f32
        U_chk = u3_f32.T.astype(np.float64)
        M_chk = m3_f32.astype(np.float64)
        for Ui, Mi in ops:
            Q, R = np.linalg.qr(np.concatenate([U_chk, Ui], axis=1))
            Ra, Ri = R[:, :RANK], R[:, RANK:]
            ref = Ri @ Mi @ Ri.T
            nref = float(np.linalg.norm(ref))
            if nref > 0.0:
                rel = float(np.linalg.norm(Ra @ M_chk @ Ra.T - ref) / nref)
                max_merge_err = max(max_merge_err, rel)
    return u3_all, m3_all, max_fit_err, max_merge_err


def build_from_npz(sites: List[str], npz_path: Path) -> Tuple[np.ndarray, np.ndarray, float]:
    npz = np.load(npz_path)
    avail = {k[: -len("__U3")].replace("__", ".") for k in npz.files if k.endswith("__U3")}
    u3_all = np.zeros((NUM_SITES, RANK, HIDDEN), dtype=np.float32)
    m3_all = np.zeros((NUM_SITES, RANK, RANK), dtype=np.float32)
    max_merge_err = 0.0
    for idx, param_name in enumerate(sites):
        m = re.match(r"layers\.(\d+)\.(attention|ffn)_connection\.writer\.write_logit", param_name)
        assert m
        L, kind = int(m.group(1)), m.group(2)
        if kind == "attention":
            keys = [f"layers.{L}.attention.wo.weight"]
        elif f"layers.{L}.ffn.ffn.w2.weight" in avail:
            keys = [f"layers.{L}.ffn.ffn.w2.weight"]
        else:
            keys = [
                f"layers.{L}.routed_expert_up_proj.weight",
                f"layers.{L}.shared_experts.w2.weight",
            ]
        ops = []
        for k in keys:
            pk = k.replace(".", "__")
            ops.append((np.asarray(npz[pk + "__U3"], dtype=np.float64), np.asarray(npz[pk + "__M3"], dtype=np.float64)))
        U3, M3 = _merge_ops(ops)
        u3_all[idx] = U3.T.astype(np.float32)
        m3_all[idx] = M3.astype(np.float32)
        U_chk = u3_all[idx].T.astype(np.float64)
        M_chk = m3_all[idx].astype(np.float64)
        for Ui, Mi in ops:
            Q, R = np.linalg.qr(np.concatenate([U_chk, Ui], axis=1))
            Ra, Ri = R[:, :RANK], R[:, RANK:]
            ref = Ri @ Mi @ Ri.T
            nref = float(np.linalg.norm(ref))
            if nref > 0.0:
                max_merge_err = max(max_merge_err, float(np.linalg.norm(Ra @ M_chk @ Ra.T - ref) / nref))
    return u3_all, m3_all, max_merge_err


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pkg-dir", type=Path, default=DEFAULT_PKG, help="Path to nemochonk package directory")
    ap.add_argument("--out", type=Path, required=True, help="Output path for ablit_r3.safetensors")
    ap.add_argument("--stock-repo", default=None)
    ap.add_argument("--stock-rev", default=None)
    ap.add_argument("--ablit-repo", default=None)
    ap.add_argument("--ablit-rev", default=None)
    ap.add_argument("--from-npz", type=Path, default=None, help="Build offline from pre-extracted rank-3 NPZ")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    sites = extract_site_order(args.pkg_dir / "program/llm.loom")
    if args.from_npz is not None:
        u3, m3, merge_err = build_from_npz(sites, args.from_npz)
        fit_err = 0.0
    else:
        card = json.loads((args.pkg_dir / "model.json").read_text())
        s_ori = card["origins"]["prepared"]
        a_ori = card["origins"]["prepared_abliterated"]
        u3, m3, fit_err, merge_err = build_from_hf(
            sites,
            stock_repo=args.stock_repo or s_ori["repository"],
            stock_rev=args.stock_rev or s_ori["revision"],
            ablit_repo=args.ablit_repo or a_ori["repository"],
            ablit_rev=args.ablit_rev or a_ori["revision"],
            workers=args.workers,
        )

    write_safetensors_aligned(args.out, {"ablit.u3": u3, "ablit.m3": m3}, align=256)
    print(
        f"Wrote {args.out} ({args.out.stat().st_size:,} B, 256B-aligned): "
        f"ablit.u3={list(u3.shape)} ablit.m3={list(m3.shape)}, "
        f"max_fit_err={fit_err:.5f}, max_merge_err={merge_err:.5f}"
    )


if __name__ == "__main__":
    main()
