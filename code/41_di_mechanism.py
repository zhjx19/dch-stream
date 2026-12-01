"""M11 (review v2, R2-M5): does the domain-incremental inversion of the
multi-prototype bank have a compositional mechanism?

Claim under test (paper, DI paragraph): the k=10 bank fails on the checkout
stream because its ten dispersed centroids per class encode studio-specific
visual modes that the checkout domain does not share, whereas the single class
mean is a lower-variance, domain-agnostic anchor.

Probe: build, from the *studio* training chunk only, the class mean and the k=10
k-means centroids per class (exactly as the paper and code/13_continual.py do).
Then measure how well each prototype set aligns with (a) held-out studio items of
the class and (b) checkout items of the class:

    S_c = mean_{x in studio held-out, label c} cos(x, proto_c)      (mean: proto = mean; centroids: max over centroids)
    K_c = mean_{y in checkout,        label c} cos(y, proto_c)
    Delta_c = S_c - K_c

Calibrated prediction: Delta for the centroid bank is *larger* than for the class
mean, i.e. the centroids are more studio-specific than the mean. A null result
(equal Delta) would leave the compositional account unsupported.

Output: refine-logs/di_mechanism.json + a printed table.
Usage:  python code/41_di_mechanism.py
"""
from __future__ import annotations

import json
from importlib import import_module

import numpy as np

import common as C

R = C.LOGS
BENCH = C.PROCESSED / "bench" / "ecom_di"
K = 10
MIN_S = 5
MIN_K = 5
SEED = 0


def main() -> int:
    cont = import_module("13_continual")
    rng = np.random.default_rng(SEED)

    vi = np.load(BENCH / "feat_chineseclip_image.npy").astype(np.float32)
    labels = np.load(BENCH / "labels.npy")
    split = json.loads((BENCH / "split.json").read_text(encoding="utf-8"))

    domain = np.asarray(split["domain"])
    di_tasks = split["di_tasks"]
    studio_train = np.asarray(di_tasks[0])
    eval_idx = np.asarray(split["query"] + split["database"])
    is_studio = domain[eval_idx] == 0
    studio_eval = eval_idx[is_studio]
    checkout_eval = eval_idx[~is_studio]
    print(f"studio train {len(studio_train)} | studio held-out {len(studio_eval)} "
          f"| checkout held-out {len(checkout_eval)}")

    norm = lambda X: X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    Vi = norm(vi)

    n_cls = labels.shape[1]
    rows = []
    for c in range(n_cls):
        tr = studio_train[labels[studio_train, c] > 0]
        if len(tr) < MIN_S:
            continue
        so = studio_eval[labels[studio_eval, c] > 0]
        ck = checkout_eval[labels[checkout_eval, c] > 0]
        if len(so) < MIN_K or len(ck) < MIN_K:
            continue
        proto_mean = Vi[tr].mean(0)
        proto_mean /= max(np.linalg.norm(proto_mean), 1e-8)
        cents = cont.kmeans(Vi[tr], K, rng).astype(np.float32)
        cents = cents / np.maximum(np.linalg.norm(cents, axis=1, keepdims=True), 1e-8)

        s_mean = float((Vi[so] @ proto_mean).mean())
        k_mean = float((Vi[ck] @ proto_mean).mean())
        s_cent = float((Vi[so] @ cents.T).max(1).mean())
        k_cent = float((Vi[ck] @ cents.T).max(1).mean())
        rows.append({"class": c, "n_studio_train": int(len(tr)),
                     "n_studio_eval": int(len(so)), "n_checkout": int(len(ck)),
                     "s_mean": s_mean, "k_mean": k_mean, "d_mean": s_mean - k_mean,
                     "s_cent": s_cent, "k_cent": k_cent, "d_cent": s_cent - k_cent})

    d_mean = np.array([r["d_mean"] for r in rows])
    d_cent = np.array([r["d_cent"] for r in rows])
    s_mean = np.array([r["s_mean"] for r in rows])
    k_mean = np.array([r["k_mean"] for r in rows])
    s_cent = np.array([r["s_cent"] for r in rows])
    k_cent = np.array([r["k_cent"] for r in rows])

    out = {
        "n_classes_used": len(rows),
        "k": K,
        "class_mean": {"studio": round(float(s_mean.mean()), 4),
                       "checkout": round(float(k_mean.mean()), 4),
                       "gap": round(float(d_mean.mean()), 4)},
        "centroids_k10": {"studio": round(float(s_cent.mean()), 4),
                          "checkout": round(float(k_cent.mean()), 4),
                          "gap": round(float(d_cent.mean()), 4)},
        "gap_difference_cent_minus_mean": round(float(d_cent.mean() - d_mean.mean()), 4),
        "n_classes_cent_more_studio_specific": int((d_cent > d_mean).sum()),
        "per_class": rows,
    }
    (R / "di_mechanism.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                         encoding="utf-8")

    print(f"classes used: {len(rows)}   k={K}")
    print(f"class mean : studio {out['class_mean']['studio']:.4f}  "
          f"checkout {out['class_mean']['checkout']:.4f}  gap {out['class_mean']['gap']:+.4f}")
    print(f"centroids  : studio {out['centroids_k10']['studio']:.4f}  "
          f"checkout {out['centroids_k10']['checkout']:.4f}  gap {out['centroids_k10']['gap']:+.4f}")
    print(f"gap(centroids) - gap(mean) = {out['gap_difference_cent_minus_mean']:+.4f}   "
          f"classes where centroids are more studio-specific: "
          f"{out['n_classes_cent_more_studio_specific']}/{len(rows)}")
    print(f"-> {R / 'di_mechanism.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
