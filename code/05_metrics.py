"""R002 - cross-modal retrieval metrics (gate G1).

Implements the Hamming-ranking MAP of the cross-modal hashing literature exactly
as used by DCMH (Jiang & Li, "Deep Cross-Modal Hashing", CVPR 2017, Sec. 4.2):

    For a query with R relevant database points, rank the whole database by
    Hamming distance and compute
        AP = (1/R) * sum_k P(k) * rel(k)
    where P(k) is precision at cut-off k (k = 1..N). MAP is the mean AP over
    queries. Two points are relevant when they share >= 1 label (multi-label).

`map_at_all`  ranks the full database (N = database size). This is the "mAP@all"
              figure in DCMH Table 3/4, i.e. the gate-G1 target.
`map_at_k`    truncates at K, the "mAP@5000" convention used for large databases
              (NUS-WIDE, COCO).

Bit packing: codes are (n, K) with values in {0,1} or {-1,+1}; they get packed
into uint64 words so a Hamming distance is one XOR + popcount.

Tie handling: binary codes produce many equal distances. We use a *stable* sort
so equal-distance items keep ascending database-index order, which makes results
bit-for-bit reproducible regardless of numpy version. This is documented because
the tie policy can shift AP by a few thousandths and DCMH-style numbers are
compared to +-1.

Usage
-----
    python code/05_metrics.py --self-test
"""
from __future__ import annotations

import argparse

import numpy as np


def pack_bits(codes: np.ndarray) -> np.ndarray:
    """(n, K) values in {0,1} or {-1,+1} -> (n, ceil(K/64)) uint64."""
    b = (np.asarray(codes) > 0).astype(np.uint8)
    if b.ndim != 2:
        raise ValueError("codes must be 2-D (n, K)")
    n, k = b.shape
    words = (k + 63) // 64
    pad = words * 64 - k
    if pad:
        b = np.pad(b, ((0, 0), (0, pad)))
    packed = np.packbits(b, axis=1, bitorder="big")      # (n, words*8) uint8
    return np.ascontiguousarray(packed).view(np.uint64).reshape(n, words)


def _popcount(x: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x).sum(axis=-1, dtype=np.int32)
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)
    v = x.view(np.uint8).reshape(x.shape + (8,))
    return lut[v].sum(axis=-1, dtype=np.int32)


def hamming(qcodes: np.ndarray, dcodes: np.ndarray, batch: int = 128):
    """Yield (start, end, dist_block) for the query block [start:end].

    Yields instead of returning the full (n_query, n_db) matrix: on COCO that
    matrix alone is 2.2 GB and OOMs, even though the computation is batched.
    """
    q = qcodes.shape[0]
    for s in range(0, q, batch):
        e = min(s + batch, q)
        block = _popcount(np.bitwise_xor(dcodes[None, :, :], qcodes[s:e, None, :]))
        yield s, e, block


def average_precision(order: np.ndarray, relevant: np.ndarray,
                      k: int | None = None) -> float:
    """AP for a single query. `order` ranks database indices by ascending distance."""
    if k is not None:
        order = order[:k]
    r = int(relevant.sum())
    if r == 0:
        return float("nan")
    rel = relevant[order].astype(np.float64)
    c = np.cumsum(rel)
    ranks = np.arange(1, rel.size + 1, dtype=np.float64)
    return float((c / ranks * rel).sum() / r)


def _map_at_gpu(query_codes, query_labels, db_codes, db_labels,
                k: int | None, chunk: int = 128):
    """GPU path: Hamming ranking on +/-1 codes equals ranking by inner product.

    Sorting by distance is O(N log N) popcounts; sorting by `Q @ D.T` is one
    matmul, so COCO's 5000 x 117218 evaluation drops from minutes to seconds.

    Ties are broken by ascending database index to match the CPU path: the sort
    key is `sim * n_db - index` in int64, which is exact for integer-valued sim.
    """
    import torch

    device = "cuda"
    Q = torch.as_tensor(np.asarray(query_codes), dtype=torch.float32, device=device)
    D = torch.as_tensor(np.asarray(db_codes), dtype=torch.float32, device=device)
    Q = torch.where(Q > 0, 1.0, -1.0)
    D = torch.where(D > 0, 1.0, -1.0)
    QL = torch.as_tensor(np.asarray(query_labels) > 0, dtype=torch.float32, device=device)
    DL = torch.as_tensor(np.asarray(db_labels) > 0, dtype=torch.float32, device=device)
    n_q, n_d = Q.shape[0], D.shape[0]
    ranks_ar = torch.arange(n_d, device=device, dtype=torch.int64)
    aps = torch.full((n_q,), float("nan"), dtype=torch.float64, device=device)

    for s in range(0, n_q, chunk):
        e = min(s + chunk, n_q)
        sim = Q[s:e] @ D.t()                                  # integer-valued
        key = sim.to(torch.int64) * n_d - ranks_ar
        order = torch.argsort(key, dim=1, descending=True)
        rel = ((QL[s:e] @ DL.t()) > 0).to(torch.float32)
        rel_all = rel.gather(1, order)
        # AP@K = (1/R) * sum_{k<=K} P(k) rel(k) with R = *all* relevant in the
        # database, so the denominator must be taken before truncation.
        r = rel_all.sum(dim=1)
        rel = rel_all
        if k is not None and k < rel.shape[1]:
            rel = rel[:, :k]
        csum = torch.cumsum(rel, dim=1)
        ranks = torch.arange(1, rel.shape[1] + 1, device=device, dtype=torch.float32)
        ap = (csum / ranks * rel).sum(dim=1) / r.clamp_min(1.0)
        aps[s:e] = torch.where(r > 0, ap.double(), torch.full_like(ap, float("nan")).double())
    return aps.cpu().numpy()


def map_at(query_codes: np.ndarray, query_labels: np.ndarray,
           db_codes: np.ndarray, db_labels: np.ndarray,
           k: int | None = None, batch: int = 128,
           use_gpu: bool | None = None) -> dict:
    """MAP over queries. Returns {'map', 'ap', 'n_query', 'n_valid'}."""
    if use_gpu is None:
        try:
            import torch
            use_gpu = torch.cuda.is_available()
        except Exception:                                     # noqa: BLE001
            use_gpu = False

    if use_gpu:
        aps = _map_at_gpu(query_codes, query_labels, db_codes, db_labels, k)
    else:
        qc, dc = pack_bits(query_codes), pack_bits(db_codes)
        ql = np.asarray(query_labels) > 0
        dl = np.asarray(db_labels) > 0
        aps = np.empty(qc.shape[0], dtype=np.float64)
        for s, e, dist in hamming(qc, dc, batch=batch):
            for i in range(e - s):
                order = np.argsort(dist[i], kind="stable")
                aps[s + i] = average_precision(order, (ql[s + i] @ dl.T) > 0, k)

    valid = ~np.isnan(aps)
    return {"map": float(aps[valid].mean()) if valid.any() else float("nan"),
            "ap": aps, "n_query": int(len(aps)), "n_valid": int(valid.sum())}


def map_at_all(query_codes, query_labels, db_codes, db_labels, **kw) -> dict:
    return map_at(query_codes, query_labels, db_codes, db_labels, k=None, **kw)


def map_at_k(k: int, query_codes, query_labels, db_codes, db_labels, **kw) -> dict:
    return map_at(query_codes, query_labels, db_codes, db_labels, k=k, **kw)


def _self_test() -> int:
    rng = np.random.default_rng(0)
    n_q, n_d, n_c, k = 30, 250, 20, 32

    # single-label items -> expected relevance density ~1/n_c, which makes the
    # "random codes are weak" bound meaningful.
    q_lab = rng.integers(0, n_c, size=n_q)
    d_lab = rng.integers(0, n_c, size=n_d)
    ql = np.eye(n_c, dtype=np.uint8)[q_lab]
    dl = np.eye(n_c, dtype=np.uint8)[d_lab]

    def brute_force(qcode, dcode, qi, kk=None):
        order = np.argsort((qcode[None, :] != dcode).sum(axis=1), kind="stable")
        return average_precision(order, (ql[qi] @ dl.T) > 0, kk)

    qc = (rng.random((n_q, k)) < 0.5).astype(np.uint8)
    dc = (rng.random((n_d, k)) < 0.5).astype(np.uint8)

    got = map_at_all(qc, ql, dc, dl)
    want = np.mean([brute_force(qc[i], dc, i) for i in range(n_q)])
    assert abs(got["map"] - want) < 1e-9, (got["map"], want)
    assert got["map"] < 0.25, got["map"]         # random codes must be weak
    print(f"[ok] mAP@all matches a brute-force reference  ({got['map']:.6f})")

    got50 = map_at_k(50, qc, ql, dc, dl)
    want50 = np.mean([brute_force(qc[i], dc, i, 50) for i in range(n_q)])
    assert abs(got50["map"] - want50) < 1e-9, (got50["map"], want50)
    assert got50["map"] <= got["map"] + 1e-12
    print(f"[ok] mAP@50 matches reference and <= mAP@all  ({got50['map']:.6f})")

    # {-1,+1} codes must give identical results to their {0,1} equivalent
    # (cast to signed first: uint8 * 2 - 1 wraps and would silently corrupt this)
    alt = map_at_all(np.where(qc > 0, 1, -1), ql, np.where(dc > 0, 1, -1), dl)
    assert abs(alt["map"] - got["map"]) < 1e-12
    print("[ok] {-1,+1} and {0,1} encodings agree")

    # codes that encode the label must beat random codes
    def enc(labels):
        bits = ((labels[:, None] >> np.arange(8)) & 1).astype(np.uint8)
        noise = (rng.random((labels.size, k - 8)) < 0.5).astype(np.uint8)
        return np.concatenate([bits, noise], axis=1)

    r3 = map_at_all(enc(q_lab), ql, enc(d_lab), dl)
    assert r3["map"] > got["map"] + 0.05, (r3["map"], got["map"])
    print(f"[ok] label-encoding codes beat random  ({r3['map']:.6f} > {got['map']:.6f})")

    print("all metric self-tests passed")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return _self_test()
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
