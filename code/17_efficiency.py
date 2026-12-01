"""R022 - efficiency table: parameters, peak memory, time, latency, storage.

For each (benchmark, code length, head) we report:
    trainable params      adapter parameters only (the teacher is frozen)
    peak GPU memory       torch.cuda.max_memory_allocated during training
    train time            wall clock for the full schedule
    encode latency        ms per 1,000 items (one forward pass over the adapter)
    query latency         ms per query to Hamming-rank the whole gallery
    storage / item        K bits, plus the prototype memory for replay

All measured on the same laptop (RTX 3070 Ti Laptop, 8 GB).

Usage
-----
    python code/17_efficiency.py
"""
from __future__ import annotations

import json
import time
from importlib import import_module

import numpy as np

import common as C

BENCH = C.PROCESSED / "bench"
RESULTS = C.LOGS / "efficiency.jsonl"

CONFIGS = [
    # dataset, encoder, bits, head, sem_loss, rank_loss, lam_rank, epochs, rr
    ("mir", "clip_vitb16", 16, "mlp", "bce", "mse", 1.0, 300, 2.0),
    ("mir", "clip_vitb16", 64, "mlp", "bce", "mse", 1.0, 300, 2.0),
    ("mir", "clip_vitb16", 128, "mlp", "bce", "mse", 1.0, 300, 2.0),
    ("coco", "clip_vitb16", 64, "mlp", "bce", "mse", 1.0, 300, 2.0),
    ("coco", "clip_vitb16", 128, "mlp", "bce", "mse", 1.0, 300, 2.0),
    ("ecom", "chineseclip", 200, "logits", "bce", "mse", 0.0, 300, 4.0),
]


def main() -> int:
    import torch
    import torch.nn.functional as F

    sh = import_module("07_static_hash")
    metrics = import_module("05_metrics")
    C.set_utf8_stdout()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    for (ds, enc, bits, head, sl, rl, lr_, epochs, rr) in CONFIGS:
        vi, vt, labels, split = sh.load_bench(ds, enc,
                                              "cn_name" if enc == "chineseclip" else None)
        tr = np.array(split["train"], dtype=np.int64)
        q = np.array(split["query"], dtype=np.int64)
        db = np.array(split["database"], dtype=np.int64)
        VI = torch.from_numpy(vi).to(device)
        VT = torch.from_numpy(vt).to(device)
        Y = torch.from_numpy(labels).to(device)

        if head == "logits":
            bits = labels.shape[1]
            av = torch.nn.Linear(vi.shape[1], bits).to(device)
            at = torch.nn.Linear(vt.shape[1], bits).to(device)
        else:
            av = sh.build_adapter(vi.shape[1], 2048, bits).to(device)
            at = sh.build_adapter(vt.shape[1], 2048, bits).to(device)
        n_params = sum(p.numel() for p in av.parameters()) + \
            sum(p.numel() for p in at.parameters())

        opt = torch.optim.AdamW(list(av.parameters()) + list(at.parameters()),
                                lr=1e-3, weight_decay=1e-4)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        n = len(tr)
        t0 = time.time()
        for _ in range(min(epochs, 30)):            # short run: latency/memory only
            perm = np.random.permutation(n)
            for s in range(0, n, 512):
                bi = torch.from_numpy(tr[perm[s:s + 512]]).to(device)
                iv, tv, y = VI[bi], VT[bi], Y[bi]
                hv, ht = torch.tanh(av(iv)), torch.tanh(at(tv))
                if head == "logits":
                    loss = (F.binary_cross_entropy_with_logits(av(iv), y) +
                            F.binary_cross_entropy_with_logits(at(tv), y))
                else:
                    same = ((y @ y.t()) > 0).float()
                    S = same * 2.0 - 1.0
                    loss = ((hv @ hv.t() / bits - S).pow(2).mean() +
                            (ht @ ht.t() / bits - S).pow(2).mean() +
                            (hv @ ht.t() / bits - S).pow(2).mean())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        train_s = time.time() - t0
        peak = (torch.cuda.max_memory_allocated() / 1024 ** 3) if device == "cuda" else 0.0

        # encode latency: ms per 1,000 items
        av.eval(); at.eval()
        with torch.no_grad():
            _ = torch.sign(torch.tanh(av(VI[:256])))          # warm-up
            t1 = time.time()
            hv = torch.sign(torch.tanh(av(VI))).cpu().numpy()
            ht = torch.sign(torch.tanh(at(VT))).cpu().numpy()
            enc_ms = (time.time() - t1) / len(VI) * 1000 * 1000

        # query latency: Hamming-rank the whole gallery for one query
        qc, dc = metrics.pack_bits(hv[q]), metrics.pack_bits(ht[db])
        with torch.no_grad():
            t2 = time.time()
            for _ in range(20):
                _ = metrics._map_at_gpu(hv[q][:1], labels[q][:1],
                                        ht[db], labels[db], None, chunk=1)
            q_ms = (time.time() - t2) / 20 * 1000

        row = {
            "dataset": ds, "bits": int(bits), "head": head,
            "trainable_params": int(n_params),
            "peak_gpu_gb": round(peak, 2),
            "train_seconds_30ep": round(train_s, 1),
            "encode_ms_per_1k": round(enc_ms, 2),
            "query_ms_full_gallery": round(q_ms, 2),
            "storage_bits_per_item": int(bits),
            "prototype_memory_mb": round((labels.shape[1] * 2 * 512 * 4) / 1024 ** 2, 2),
            "gallery_size": int(len(db)),
        }
        C.log(f"{ds} {bits}b {head}: params={n_params/1e6:.2f}M peak={peak:.2f}GB "
              f"encode={enc_ms:.1f}ms/1k query={q_ms:.1f}ms")
        rows.append(row)

    RESULTS.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows),
                       encoding="utf-8")
    C.log(f"wrote {RESULTS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
