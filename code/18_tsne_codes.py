"""Figure 5 - t-SNE of the hash-code space, seqft vs ours, under ECOM CI.

Trains the two CI runners on ECom-Stream-CN just far enough to expose the
difference, encodes the held-out queries with the final model, runs t-SNE and
writes a tidy CSV. Plotting is done in R (`plot_tsne.R`) to match the rest of
the figures.

Output: refine-logs/tsne_codes.csv  (method, class, x, y)
"""
from __future__ import annotations

import csv
import random
from importlib import import_module

import numpy as np

import common as C

BENCH = C.PROCESSED / "bench"
OUT = C.LOGS / "tsne_codes.csv"


def run_ci(method: str, seed: int = 0, n_tasks: int = 20, epochs: int = 300,
           rr: float = 4.0):
    import torch
    import torch.nn.functional as F

    sh = import_module("07_static_hash")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    vi, vt, labels, split = sh.load_bench("ecom", "chineseclip", "cn_name")
    q = np.array(split["query"])
    tr = np.array(split["train"])
    primary = labels.argmax(axis=1)
    VI = torch.from_numpy(vi).to(device)
    VT = torch.from_numpy(vt).to(device)
    Y = torch.from_numpy(labels).to(device)
    bits = labels.shape[1]

    # class partition identical to 13_continual.build_ci_classes
    present = sorted(set(primary.tolist()))
    rng2 = random.Random(seed)
    rng2.shuffle(present)
    base, extra = divmod(len(present), n_tasks)
    tasks, start = [], 0
    for i in range(n_tasks):
        size = base + (1 if i < extra else 0)
        tasks.append(sorted(present[start:start + size]))
        start += size

    av = torch.nn.Linear(vi.shape[1], bits).to(device)
    at = torch.nn.Linear(vt.shape[1], bits).to(device)
    opt = torch.optim.AdamW(list(av.parameters()) + list(at.parameters()), lr=1e-3)
    protos_v, protos_t = {}, {}

    for t, new_classes in enumerate(tasks):
        idx = np.array([i for i in tr if primary[i] in set(new_classes)])
        if not len(idx):
            continue
        n = len(idx)
        for _ in range(epochs):
            perm = rng.permutation(n)
            for s in range(0, n, 512):
                bi = torch.from_numpy(idx[perm[s:s + 512]]).to(device)
                iv, tv, y = VI[bi], VT[bi], Y[bi]
                if method == "ours" and protos_v:
                    n_rep = max(1, int(len(bi) * rr))
                    rc = rng.choice(np.array(sorted(protos_v)), size=n_rep, replace=True)
                    pv = np.stack([protos_v[int(c)] for c in rc])
                    pt = np.stack([protos_t[int(c)] for c in rc])
                    py = np.zeros((n_rep, bits), dtype=np.float32)
                    py[np.arange(n_rep), rc.astype(int)] = 1.0
                    iv = torch.cat([iv, torch.from_numpy(pv.astype(np.float32)).to(device)], 0)
                    tv = torch.cat([tv, torch.from_numpy(pt.astype(np.float32)).to(device)], 0)
                    y = torch.cat([y, torch.from_numpy(py).to(device)], 0)
                loss = (F.binary_cross_entropy_with_logits(av(iv), y) +
                        F.binary_cross_entropy_with_logits(at(tv), y))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        if method == "ours":
            for c in new_classes:
                sel = idx[primary[idx] == c]
                if len(sel):
                    protos_v[int(c)] = vi[sel].mean(0)
                    protos_t[int(c)] = vt[sel].mean(0)
        print(f"  {method}: task {t} done", flush=True)

    with torch.no_grad():
        hv = torch.sign(torch.tanh(av(VI))).cpu().numpy()
    return hv[q], primary[q]


def main() -> int:
    from sklearn.manifold import TSNE

    C.set_utf8_stdout()
    all_rows = []
    for method in ("seqft", "ours"):
        codes, cls = run_ci(method)
        print(f"{method}: encoding {codes.shape}, running t-SNE", flush=True)
        emb = TSNE(n_components=2, perplexity=30, init="pca",
                   random_state=0).fit_transform(codes.astype(np.float32))
        for (x, y), c in zip(emb, cls):
            all_rows.append((method, int(c), float(x), float(y)))

    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "class", "x", "y"])
        w.writerows(all_rows)
    C.log(f"wrote {OUT} ({len(all_rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
