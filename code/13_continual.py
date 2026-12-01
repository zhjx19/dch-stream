"""R007 / R013 - class-incremental (CI) protocol and continual hashing runners.

Protocol
--------
The classes are split into T tasks. The model is trained on task 0, then task 1,
... and may never revisit earlier data. After finishing task t we evaluate on the
**cumulative** set of classes seen so far (query and gallery restricted to classes
whose *primary* label is already seen; relevance still uses the full label set, so
multi-label overlap is respected).

Reported per run:
    A[t][s]   mAP on task s's classes after training through task t
    Avg mAP   mean_s A[T-1][s]        (final performance)
    F         mean_{s<T-1} ( max_{t>=s} A[t][s] - A[T-1][s] )   (forgetting)

Methods
-------
    seqft   Sequential fine-tuning: the naive lower bound. One model, fine-tuned on
            each task's data only - this is what exposes catastrophic forgetting.
    ours    (R013, later) frozen teacher + prototype replay

Frozen teacher features are reused from the caches built by 06/11; only the light
adapter is trained, so a full CI sweep is minutes, not hours.

Usage
-----
    python code/13_continual.py --dataset mir --method seqft --bits 64 --n-tasks 6
    python code/13_continual.py --dataset coco --method seqft --bits 128 --n-tasks 10
    python code/13_continual.py --dataset ecom --encoder chineseclip --method seqft \\
        --bits 200 --hash-head logits --n-tasks 20
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from importlib import import_module
from pathlib import Path

import numpy as np

import common as C

BENCH = C.PROCESSED / "bench"
RESULTS = Path(os.environ.get("DCH_RESULTS", str(C.LOGS / "continual.jsonl")))


def build_ci_classes(labels: np.ndarray, n_tasks: int, seed: int) -> list[list[int]]:
    """Partition classes into n_tasks chunks (each chunk = a task's new classes)."""
    primary = labels.argmax(axis=1)
    present = sorted(set(primary.tolist()))
    rng = random.Random(seed)
    rng.shuffle(present)
    base, extra = divmod(len(present), n_tasks)
    out, start = [], 0
    for i in range(n_tasks):
        size = base + (1 if i < extra else 0)
        out.append(sorted(present[start:start + size]))
        start += size
    return out


def kmeans(X: np.ndarray, k: int, rng, iters: int = 25) -> np.ndarray:
    """Tiny deterministic k-means (no sklearn dependency); returns k centroids."""
    n = len(X)
    k = max(1, min(k, n))
    if k == 1:
        return X.mean(axis=0, keepdims=True)
    C = X[rng.choice(n, size=k, replace=False)].copy()
    for _ in range(iters):
        d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)
        a = d.argmin(1)
        for j in range(k):
            m = a == j
            if m.any():
                C[j] = X[m].mean(0)
    return C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mir")
    ap.add_argument("--encoder", default=None)
    ap.add_argument("--text-field", default=None)
    ap.add_argument("--method",
                    choices=["seqft", "ours", "ewc", "lwf", "er", "der", "icarl"],
                    default="seqft",
                    help="ours = class-prototype replay; ewc/lwf = regularisation "
                         "baselines; er = raw cached-feature replay; "
                         "der = er + dark-logit matching (buzzega2020der); "
                         "icarl = reservoir exemplar-feature replay + per-task means")
    ap.add_argument("--protocol", choices=["ci", "di"], default="ci",
                    help="ci = class-incremental (new classes); di = domain-incremental")
    ap.add_argument("--n-tasks", type=int, default=6)
    ap.add_argument("--bits", type=int, default=64)
    ap.add_argument("--epochs-per-task", type=int, default=100)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--lam-rank", type=float, default=1.0)
    ap.add_argument("--lam-sem", type=float, default=1.0)
    ap.add_argument("--lam-quant", type=float, default=0.0)
    ap.add_argument("--lam-bal", type=float, default=0.0)
    ap.add_argument("--rank-loss", choices=["kl", "mse"], default="mse")
    ap.add_argument("--freeze-bits", choices=["off", "auto", "class", "block"],
                    default="off",
                    help="DLCH/MCDLCH-style code freezing: keep the codes of "
                         "earlier increments fixed and train only the current "
                         "block. 'class' freezes the bits of previously seen "
                         "classes (class code); 'block' freezes contiguous K/T "
                         "blocks; 'auto' = class for the logits head else block.")
    ap.add_argument("--cross-modal", choices=["on", "off"], default="on",
                    help="off = drop the image-text pair term (ablation)")
    ap.add_argument("--pair-pos-weight", type=float, default=1.0,
                    help="positive/negative pair reweighting for L_pair (review-v4 "
                         "M2 control): positive pairs (S=+1) are multiplied by this "
                         "factor, so >1 counters the negative-pair dominance on a "
                         "single-label catalogue (~1/|C| positive). Applied to the "
                         "MSE rank loss only; default 1.0 = published loss.")
    ap.add_argument("--pair-normalize", action="store_true",
                    help="normalize the positive and negative pair terms separately "
                         "before combining them (mean over positive pairs plus "
                         "--pair-neg-weight times the mean over negative pairs). "
                         "This isolates negative-term mass from the overall loss "
                         "scale; MSE rank loss only.")
    ap.add_argument("--pair-neg-weight", type=float, default=1.0,
                    help="with --pair-normalize, coefficient on the negative-pair "
                         "term (default 1.0). Sweep it below 1 to down-weight the "
                         "negative term at a fixed positive-term scale.")
    ap.add_argument("--sem-loss", choices=["bce", "ce"], default="bce")
    ap.add_argument("--hash-head", choices=["mlp", "logits"], default="mlp")
    ap.add_argument("--replay-ratio", type=float, default=1.0,
                    help="prototype pseudo-samples per current sample (method=ours)")
    ap.add_argument("--replay-noise", type=float, default=0.0,
                    help="gaussian noise added to replayed prototypes")
    ap.add_argument("--replay-dist", choices=["none", "diag", "multi"],
                    default="none",
                    help="method=ours: 'diag' samples each pseudo-sample from "
                         "N(class_mean, class_std^2); 'multi' stores --n-proto "
                         "k-means centroids per class and replays a random "
                         "centroid. Both restore within-class diversity at "
                         "2|C|d / n_proto|C|d floats.")
    ap.add_argument("--n-proto", type=int, default=5,
                    help="replay_dist=multi: centroids stored per class")
    ap.add_argument("--ewc-lambda", type=float, default=5000.0,
                    help="method=ewc: Fisher penalty strength")
    ap.add_argument("--der-beta", type=float, default=0.5,
                    help="method=der: weight of the dark-logit MSE term")
    ap.add_argument("--diag", action="store_true",
                    help="ewc: log the per-task penalty/loss ratio and relative "
                         "parameter drift (logging only; results unchanged)")
    ap.add_argument("--lwf-alpha", type=float, default=1.0,
                    help="method=lwf: distillation strength")
    ap.add_argument("--lwf-temp", type=float, default=2.0,
                    help="method=lwf: distillation temperature")
    ap.add_argument("--replay-buffer", type=int, default=20,
                    help="method=er/icarl: cached feature vectors kept per class")
    ap.add_argument("--export-codes", default=None, metavar="PATH",
                    help="save final cumulative +/-1 codes + labels + split to PATH.npz")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    enc = args.encoder or ("chineseclip" if args.dataset in ("ecom", "ecom_di")
                           else "clip_vitb16")
    args.encoder = enc
    C.set_utf8_stdout()

    import torch
    import torch.nn.functional as F

    sh = import_module("07_static_hash")
    metrics = import_module("05_metrics")

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    vi, vt, labels, split = sh.load_bench(args.dataset, enc, args.text_field)
    q = np.array(split["query"]); db = np.array(split["database"])
    tr = np.array(split["train"])
    primary = labels.argmax(axis=1)

    VI = torch.from_numpy(vi).to(device)
    VT = torch.from_numpy(vt).to(device)
    Y = torch.from_numpy(labels).to(device)

    if args.protocol == "di":
        # domain-incremental: tasks are sample index lists (task0 = studio, then
        # checkout chunks); forgetting is measured per *domain*, not per class.
        tasks = [list(map(int, t)) for t in split["di_tasks"]]
        dom = np.array(split["domain"], dtype=np.int64)
        di_series: dict[int, list] = {0: [], 1: []}  # per-domain mAP after each task
        units_of = lambda t: ({0} if t == 0 else {0, 1})     # noqa: E731

        def score(units) -> float:
            """Rank each seen domain's queries against the *studio* catalogue.

            Gallery is fixed to the studio database (never trained on), so the
            checkout domain is scored as a genuine cross-domain query: a shelf
            photo must retrieve the right product from a studio-shot catalogue.
            Scoring checkout against checkout (same domain) saturates - studio
            shots of one SKU are near-identical - and hides the domain shift.
            """
            hv, ht = encode()
            gal = np.array([i for i in db if dom[i] == 0], dtype=np.int64)
            vals = []
            for d in sorted(units):
                qi = np.array([i for i in q if dom[i] == d], dtype=np.int64)
                if len(qi) == 0 or len(gal) == 0:
                    continue
                r = metrics.map_at_all(hv[qi], labels[qi], ht[gal], labels[gal])
                r2 = metrics.map_at_all(ht[qi], labels[qi], hv[gal], labels[gal])
                vals.append(float((r["map"] + r2["map"]) / 2))
            return float(np.mean(vals)) if vals else float("nan")

        C.log(f"{args.dataset}: DI protocol, {len(tasks)} tasks "
              f"sizes {[len(t) for t in tasks][:4]}... domains studio/checkout")
        C.log(f"  studio gallery (fixed, never trained) = "
              f"{int((dom[np.array(db)] == 0).sum())} items; "
              f"checkout query = {int((dom[np.array(q)] == 1).sum())} items")
    else:
        tasks = build_ci_classes(labels, args.n_tasks, args.seed)
        primary_for_eval = labels.argmax(axis=1)
        units_of = lambda t: set(tasks[t])                   # noqa: E731

        def score(units) -> float:
            hv, ht = encode()
            qi = np.array([i for i in q if primary_for_eval[i] in units])
            di = np.array([i for i in db if primary_for_eval[i] in units])
            if len(qi) == 0 or len(di) == 0:
                return float("nan")
            r = metrics.map_at_all(hv[qi], labels[qi], ht[di], labels[di])
            r2 = metrics.map_at_all(ht[qi], labels[qi], hv[di], labels[di])
            return float((r["map"] + r2["map"]) / 2)

        C.log(f"{args.dataset}: {len(vi)} items, {labels.shape[1]} classes -> "
              f"{args.n_tasks} CI tasks, sizes {[len(t) for t in tasks]}")

    bits = labels.shape[1] if args.hash_head == "logits" else args.bits
    n_classes = labels.shape[1]

    def make_model():
        if args.hash_head == "logits":
            return (torch.nn.Linear(vi.shape[1], bits).to(device),
                    torch.nn.Linear(vt.shape[1], bits).to(device), None, None)
        return (sh.build_adapter(vi.shape[1], args.hidden, bits).to(device),
                sh.build_adapter(vt.shape[1], args.hidden, bits).to(device),
                torch.nn.Linear(bits, n_classes).to(device),
                torch.nn.Linear(bits, n_classes).to(device))

    av, at, cls_v, cls_t = make_model()
    params = list(av.parameters()) + list(at.parameters())
    if cls_v is not None:
        params += list(cls_v.parameters()) + list(cls_t.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)

    # code-freezing baseline: the output layer whose columns are the K bits
    n_tasks_total = len(tasks)
    out_layers = [av, at] if args.hash_head == "logits" else [av[-1], at[-1]]

    def encode():
        av.eval(); at.eval()
        with torch.no_grad():
            return (torch.sign(torch.tanh(av(VI))).cpu().numpy(),
                    torch.sign(torch.tanh(at(VT))).cpu().numpy())

    def score(seen: set[int]) -> float:
        hv, ht = encode()
        qi = np.array([i for i in q if primary[i] in seen])
        di = np.array([i for i in db if primary[i] in seen])
        if len(qi) == 0 or len(di) == 0:
            return float("nan")
        r = metrics.map_at_all(hv[qi], labels[qi], ht[di], labels[di])
        r2 = metrics.map_at_all(ht[qi], labels[qi], hv[di], labels[di])
        return float((r["map"] + r2["map"]) / 2)

    A: list[list[float]] = []
    # class -> prototype in the frozen teacher's feature space (image / text).
    # Memory is |C| * 2 * 512 floats and no raw image is ever retained.
    protos_v: dict[int, np.ndarray] = {}
    protos_t: dict[int, np.ndarray] = {}
    protos_sv: dict[int, np.ndarray] = {}         # replay_dist=diag: per-class std
    protos_st: dict[int, np.ndarray] = {}
    protos_mv: dict[int, np.ndarray] = {}         # replay_dist=multi: (k, d) centroids
    protos_mt: dict[int, np.ndarray] = {}
    # --- continual-learning baseline states (all in the frozen feature space) ---
    fisher: dict[str, torch.Tensor] = {}          # ewc: diagonal Fisher + anchor
    star: dict[str, torch.Tensor] = {}
    old_av = old_at = None                        # lwf: frozen previous model
    ex_v: dict[int, list] = {}                    # er/icarl: exemplar features
    ex_t: dict[int, list] = {}                    # (icarl = reservoir, capped; er uncapped)
    ex_count: dict[int, int] = {}                 # icarl reservoir: items seen per class
    ex_z_v: dict[int, list] = {}                  # der: dark logits at insertion time
    ex_z_t: dict[int, list] = {}
    diag_terms: list = []                         # diag: (base_loss, ewc_term) samples
    prev_par: torch.Tensor | None = None          # diag: parameter snapshot, last task
    def params_list():
        ps = list(av.parameters()) + list(at.parameters())
        if cls_v is not None:
            ps += list(cls_v.parameters()) + list(cls_t.parameters())
        return ps

    def named_all():
        mods = [("av", av), ("at", at)]
        if cls_v is not None:
            mods += [("cls_v", cls_v), ("cls_t", cls_t)]
        return [(f"{pre}.{n}", p) for pre, m in mods
                for n, p in m.named_parameters()]

    def dark_logits(v_rows, t_rows):
        """Outputs the current model produces for stored exemplars (method=der).

        Returns two lists of float32 arrays, one per stored row, to be matched
        by the dark-logit MSE term when the exemplar is replayed.
        """
        if len(v_rows) == 0:
            return [], []
        was_train = av.training
        av.eval(); at.eval()
        out_v, out_t = [], []
        with torch.no_grad():
            for s in range(0, len(v_rows), 1024):
                vb = torch.from_numpy(np.stack(v_rows[s:s + 1024])).to(device)
                tb = torch.from_numpy(np.stack(t_rows[s:s + 1024])).to(device)
                ub, us = av(vb), at(tb)
                lb = cls_v(torch.tanh(ub)) if cls_v is not None else ub
                ls = cls_t(torch.tanh(us)) if cls_t is not None else us
                out_v += list(lb.cpu().numpy())
                out_t += list(ls.cpu().numpy())
        if was_train:
            av.train(); at.train()
        return out_v, out_t

    t0 = time.time()
    for t, task_unit in enumerate(tasks):
        if args.protocol == "di":
            idx = np.array(sorted(set(int(x) for x in task_unit) &
                                   set(int(x) for x in tr)), dtype=np.int64)
            tag = f"domain chunk, {len(idx)} items"
        else:
            new_classes = task_unit
            idx = np.array([i for i in tr if primary[i] in set(new_classes)])
            tag = f"classes {new_classes}"
        if len(idx) == 0:
            C.log(f"task {t}: no training items, skipping")
            continue
        freeze_mask = None
        if args.freeze_bits != "off" and args.protocol == "ci":
            if args.freeze_bits == "class" or (args.freeze_bits == "auto"
                                               and args.hash_head == "logits"):
                allowed = np.array(sorted({int(c) for c in task_unit}), dtype=np.int64)
            else:
                b0 = int(round(t * bits / n_tasks_total))
                b1 = int(round((t + 1) * bits / n_tasks_total))
                allowed = np.arange(b0, b1, dtype=np.int64)
            m = np.zeros(bits, dtype=bool)
            m[allowed[allowed < bits]] = True
            freeze_mask = torch.from_numpy(m).to(device)
        av.train(); at.train()
        if cls_v is not None:
            cls_v.train(); cls_t.train()
        n = len(idx)
        for ep in range(args.epochs_per_task):
            perm = rng.permutation(n)
            for s in range(0, n, args.batch):
                bi = torch.from_numpy(idx[perm[s:s + args.batch]]).to(device)
                iv, tv, y = VI[bi], VT[bi], Y[bi]
                if args.method == "ours" and protos_v and args.replay_ratio > 0:
                    # replay class prototypes as pseudo-samples: keeps the old
                    # classes' code regions (and, for the logits head, their code
                    # bits) supervised, without ever storing raw images.
                    n_rep = max(1, int(len(bi) * args.replay_ratio))
                    keys = np.array(sorted(protos_v))
                    rc = rng.choice(keys, size=n_rep, replace=True)
                    if args.replay_dist == "multi":
                        pv = np.stack([
                            protos_mv[int(c)][int(rng.integers(len(protos_mv[int(c)])))]
                            for c in rc])
                        pt = np.stack([
                            protos_mt[int(c)][int(rng.integers(len(protos_mt[int(c)])))]
                            for c in rc])
                    else:
                        pv = np.stack([protos_v[int(c)] for c in rc])
                        pt = np.stack([protos_t[int(c)] for c in rc])
                    if args.replay_dist == "diag":
                        # moment-matched replay: sample from the class feature
                        # distribution instead of replaying its mean.
                        sv = np.stack([protos_sv[int(c)] for c in rc])
                        st = np.stack([protos_st[int(c)] for c in rc])
                        pv = pv + rng.normal(size=pv.shape) * sv
                        pt = pt + rng.normal(size=pt.shape) * st
                    if args.replay_noise > 0:
                        pv = pv + rng.normal(scale=args.replay_noise, size=pv.shape)
                        pt = pt + rng.normal(scale=args.replay_noise, size=pt.shape)
                    py = np.zeros((n_rep, n_classes), dtype=np.float32)
                    py[np.arange(n_rep), rc.astype(int)] = 1.0
                    iv = torch.cat([iv, torch.from_numpy(pv.astype(np.float32)).to(device)], 0)
                    tv = torch.cat([tv, torch.from_numpy(pt.astype(np.float32)).to(device)], 0)
                    y = torch.cat([y, torch.from_numpy(py).to(device)], 0)
                rz_v, rz_t = [], []
                if args.method in ("er", "der", "icarl") and ex_v and args.replay_ratio > 0:
                    # replay stored *feature* exemplars (never raw images). er/der keep
                    # every seen sample's features; icarl caps them at
                    # --replay-buffer per class via reservoir sampling.
                    n_rep = max(1, int(len(bi) * args.replay_ratio))
                    keys = np.array(sorted(ex_v))
                    rc = rng.choice(keys, size=n_rep, replace=True)
                    rv, rt_, ry = [], [], []
                    for c_ in rc:
                        c_ = int(c_)
                        j = int(rng.integers(len(ex_v[c_])))
                        rv.append(ex_v[c_][j]); rt_.append(ex_t[c_][j])
                        if args.method == "der":
                            rz_v.append(ex_z_v[c_][j]); rz_t.append(ex_z_t[c_][j])
                        row = np.zeros(n_classes, dtype=np.float32)
                        row[c_] = 1.0
                        ry.append(row)
                    iv = torch.cat([iv, torch.from_numpy(
                        np.stack(rv).astype(np.float32)).to(device)], 0)
                    tv = torch.cat([tv, torch.from_numpy(
                        np.stack(rt_).astype(np.float32)).to(device)], 0)
                    y = torch.cat([y, torch.from_numpy(
                        np.stack(ry)).to(device)], 0)
                uv, ut = av(iv), at(tv)
                hv, ht = torch.tanh(uv), torch.tanh(ut)
                loss = torch.zeros((), device=device)
                if args.lam_rank > 0:
                    same = ((y @ y.t()) > 0).float()
                    if args.rank_loss == "mse":
                        S = same * 2.0 - 1.0
                        pos = S > 0

                        def _pair(h1, h2):
                            r2 = (h1 @ h2.t() / bits - S).pow(2)
                            if args.pair_normalize:
                                p = r2[pos].mean() if pos.any() else r2.new_tensor(0.0)
                                neg = r2[~pos]
                                n = neg.mean() if neg.numel() else r2.new_tensor(0.0)
                                return p + args.pair_neg_weight * n
                            w = (torch.where(pos, args.pair_pos_weight,
                                             torch.ones_like(S))
                                 if args.pair_pos_weight != 1.0 else None)
                            return r2 if w is None else r2 * w

                        terms = _pair(hv, hv).mean() + _pair(ht, ht).mean()
                        if args.cross_modal == "on":
                            terms = terms + _pair(hv, ht).mean()
                        loss = loss + args.lam_rank * terms
                    else:
                        ss = F.normalize(hv) @ F.normalize(ht).t()
                        st = same
                        loss = loss + args.lam_rank * F.kl_div(
                            F.log_softmax(ss / 0.07, dim=1),
                            F.softmax(st / 0.07, dim=1), reduction="batchmean")
                if args.lam_sem > 0:
                    if cls_v is None:
                        loss = loss + args.lam_sem * (
                            F.binary_cross_entropy_with_logits(uv, y) +
                            F.binary_cross_entropy_with_logits(ut, y))
                    else:
                        loss = loss + args.lam_sem * (
                            F.binary_cross_entropy_with_logits(cls_v(hv), y) +
                            F.binary_cross_entropy_with_logits(cls_t(ht), y))
                if args.lam_quant > 0:
                    loss = loss + args.lam_quant * ((uv.abs() - 1).abs().mean() +
                                                    (ut.abs() - 1).abs().mean())
                if args.lam_bal > 0:
                    h = torch.cat([hv, ht], 0)
                    loss = loss + args.lam_bal * (
                        h.mean(0).pow(2).mean() +
                        ((h.t() @ h) / h.shape[0] -
                         torch.eye(bits, device=device)).pow(2).mean())
                if args.method == "lwf" and old_av is not None and args.lwf_alpha > 0:
                    # distil the previous model's hash space on current data
                    # (feature-space analogue of logits distillation: the model
                    # output here *is* the code).
                    T_ = args.lwf_temp
                    loss = loss + args.lwf_alpha * (T_ ** 2) * (
                        F.mse_loss(hv / T_, torch.tanh(old_av(iv)) / T_) +
                        F.mse_loss(ht / T_, torch.tanh(old_at(tv)) / T_))
                if args.method == "ewc" and fisher:
                    pen = torch.zeros((), device=device)
                    for n_, p_ in named_all():
                        if n_ in fisher:
                            pen = pen + (fisher[n_] * (p_ - star[n_]).pow(2)).sum()
                    if args.diag:
                        diag_terms.append((float(loss.detach()),
                                           float((args.ewc_lambda * pen).detach())))
                    loss = loss + args.ewc_lambda * pen
                if args.method == "der" and args.der_beta > 0 and rz_v:
                    # dark knowledge (buzzega2020der): match the outputs the model
                    # produced when each replayed exemplar was stored, on top of
                    # ER's label loss. current-batch rows are concatenated first.
                    n_cur = len(bi)
                    zv_ = cls_v(hv) if cls_v is not None else uv
                    zt_ = cls_t(ht) if cls_t is not None else ut
                    loss = loss + args.der_beta * (
                        F.mse_loss(zv_[n_cur:], torch.from_numpy(
                            np.stack(rz_v)).to(device)) +
                        F.mse_loss(zt_[n_cur:], torch.from_numpy(
                            np.stack(rz_t)).to(device)))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if freeze_mask is not None:
                    with torch.no_grad():
                        for lay in out_layers:
                            # output dim is dim 0 of the weight (bits, in_features)
                            if lay.weight.grad is not None:
                                lay.weight.grad[~freeze_mask, :] = 0.0
                            if lay.bias is not None and lay.bias.grad is not None:
                                lay.bias.grad[~freeze_mask] = 0.0
                        for cl in (cls_v, cls_t):
                            if cl is not None and cl.weight.grad is not None:
                                cl.weight.grad[:, ~freeze_mask] = 0.0
                opt.step()
        if args.diag:
            # ewc activity check: penalty vs task loss, and how far the parameters
            # actually moved this task. logging only, results unchanged.
            with torch.no_grad():
                cur_par = torch.cat([p.detach().float().reshape(-1)
                                     for p in params_list()])
                rel = (float((cur_par - prev_par).norm() / prev_par.norm())
                       if prev_par is not None else float("nan"))
                prev_par = cur_par.clone()
            if diag_terms:
                b_ = sum(x for x, _ in diag_terms) / len(diag_terms)
                p_ = sum(y for _, y in diag_terms) / len(diag_terms)
                C.log(f"diag t={t} base_loss={b_:.4f} ewc_term={p_:.4f} "
                      f"ratio={p_ / max(b_, 1e-12):.4f} rel_drift={rel:.5f}")
            else:
                C.log(f"diag t={t} rel_drift={rel:.5f}")
            diag_terms.clear()
        # store prototypes for what this task brought (features only, no raw data)
        if args.method == "ours":
            if args.protocol == "di":
                for c in range(n_classes):
                    sel = idx[labels[idx, c] > 0]
                    if len(sel):
                        protos_v[int(c)] = vi[sel].mean(axis=0)
                        protos_t[int(c)] = vt[sel].mean(axis=0)
                        if args.replay_dist == "diag":
                            protos_sv[int(c)] = vi[sel].std(axis=0)
                            protos_st[int(c)] = vt[sel].std(axis=0)
                        elif args.replay_dist == "multi":
                            protos_mv[int(c)] = kmeans(vi[sel], args.n_proto, rng)
                            protos_mt[int(c)] = kmeans(vt[sel], args.n_proto, rng)
            else:
                for c in new_classes:
                    sel = idx[primary[idx] == c]
                    if len(sel):
                        protos_v[int(c)] = vi[sel].mean(axis=0)
                        protos_t[int(c)] = vt[sel].mean(axis=0)
                        if args.replay_dist == "diag":
                            protos_sv[int(c)] = vi[sel].std(axis=0)
                            protos_st[int(c)] = vt[sel].std(axis=0)
                        elif args.replay_dist == "multi":
                            protos_mv[int(c)] = kmeans(vi[sel], args.n_proto, rng)
                            protos_mt[int(c)] = kmeans(vt[sel], args.n_proto, rng)
        if args.method in ("er", "der", "icarl"):
            # store feature exemplars of this task's classes (never raw images).
            # er/der keep them all; icarl reservoir-samples with a per-class cap.
            cap = max(1, args.replay_buffer)
            for c in np.unique(primary[idx]):
                c = int(c)
                sel = idx[primary[idx] == c]
                ex_v.setdefault(c, []); ex_t.setdefault(c, [])
                len0 = len(ex_v[c])
                for a, b in zip(vi[sel], vt[sel]):
                    if args.method in ("er", "der"):
                        ex_v[c].append(a); ex_t[c].append(b)
                    else:
                        ex_count[c] = ex_count.get(c, 0) + 1
                        if len(ex_v[c]) < cap:
                            ex_v[c].append(a); ex_t[c].append(b)
                        else:
                            j = int(rng.integers(0, ex_count[c]))
                            if j < cap:
                                ex_v[c][j] = a; ex_t[c][j] = b
                if args.method == "der":
                    # dark targets = the model's outputs at insertion time
                    ex_z_v.setdefault(c, []); ex_z_t.setdefault(c, [])
                    lv_, lt_ = dark_logits(ex_v[c][len0:], ex_t[c][len0:])
                    ex_z_v[c].extend(lv_); ex_z_t[c].extend(lt_)
        if args.method == "lwf":
            # freeze a snapshot of the current model as next task's teacher
            old_av = copy.deepcopy(av).eval()
            old_at = copy.deepcopy(at).eval()
            for p_ in old_av.parameters():
                p_.requires_grad_(False)
            for p_ in old_at.parameters():
                p_.requires_grad_(False)
        if args.method == "ewc":
            # diagonal Fisher of the task loss, one pass over this task's data
            f_acc = {n_: torch.zeros_like(p_) for n_, p_ in named_all()}
            n_pass = 0
            for s in range(0, n, args.batch):
                bi = torch.from_numpy(idx[s:s + args.batch]).to(device)
                iv_, tv_, y_ = VI[bi], VT[bi], Y[bi]
                uv_, ut_ = av(iv_), at(tv_)
                hv_, ht_ = torch.tanh(uv_), torch.tanh(ut_)
                l_ = torch.zeros((), device=device)
                if args.lam_rank > 0:
                    same_ = ((y_ @ y_.t()) > 0).float()
                    if args.rank_loss == "mse":
                        S_ = same_ * 2.0 - 1.0
                        terms_ = ((hv_ @ hv_.t() / bits - S_).pow(2).mean() +
                                  (ht_ @ ht_.t() / bits - S_).pow(2).mean())
                        if args.cross_modal == "on":
                            terms_ = terms_ + (hv_ @ ht_.t() / bits - S_).pow(2).mean()
                        l_ = l_ + args.lam_rank * terms_
                    else:
                        ss_ = F.normalize(hv_) @ F.normalize(ht_).t()
                        l_ = l_ + args.lam_rank * F.kl_div(
                            F.log_softmax(ss_ / 0.07, dim=1),
                            F.softmax(same_ / 0.07, dim=1), reduction="batchmean")
                if args.lam_sem > 0:
                    if cls_v is None:
                        l_ = l_ + args.lam_sem * (
                            F.binary_cross_entropy_with_logits(uv_, y_) +
                            F.binary_cross_entropy_with_logits(ut_, y_))
                    else:
                        l_ = l_ + args.lam_sem * (
                            F.binary_cross_entropy_with_logits(cls_v(hv_), y_) +
                            F.binary_cross_entropy_with_logits(cls_t(ht_), y_))
                opt.zero_grad(set_to_none=True)
                l_.backward()
                for n_, p_ in named_all():
                    f_acc[n_] += p_.grad.detach().pow(2)
                n_pass += 1
            for n_, p_ in named_all():
                fisher[n_] = fisher.get(n_, torch.zeros_like(p_)) + \
                    f_acc[n_] / max(1, n_pass)
                star[n_] = p_.detach().clone()
            av.train(); at.train()
        if args.protocol == "di":
            # per-domain trajectory (fills the per-domain cells of the DI table)
            hv_d, ht_d = encode()
            gal0 = np.array([i for i in db if dom[i] == 0], dtype=np.int64)
            for d in (0, 1):
                if d == 1 and t == 0:
                    continue
                qi_d = np.array([i for i in q if dom[i] == d], dtype=np.int64)
                if len(qi_d) == 0 or len(gal0) == 0:
                    continue
                r_ = metrics.map_at_all(hv_d[qi_d], labels[qi_d],
                                        ht_d[gal0], labels[gal0])
                r2_ = metrics.map_at_all(ht_d[qi_d], labels[qi_d],
                                         hv_d[gal0], labels[gal0])
                di_series[d].append(round(float((r_["map"] + r2_["map"]) / 2), 4))
        row = [score(units_of(s)) for s in range(t + 1)]
        A.append(row)
        C.log(f"  task {t} ({tag}) done  "
              f"per-unit mAP {[round(x,4) for x in row]}  "
              f"elapsed {(time.time()-t0)/60:.1f} min")

    # forgetting over tasks 0..T-2
    T = len(A)
    forget = []
    for s in range(T - 1):
        best = max(A[t][s] for t in range(s, T) if t < len(A) and s < len(A[t]))
        forget.append(best - A[T - 1][s])
    avg = float(np.mean(A[T - 1]))
    if args.export_codes:
        from pathlib import Path
        hv_f, ht_f = encode()
        out = Path(args.export_codes)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, hv=hv_f, ht=ht_f, labels=labels, q=q, db=db)
        C.log(f"exported final codes -> {out}")
    res = {
        "dataset": args.dataset, "method": args.method, "encoder": enc,
        "text_field": args.text_field, "protocol": args.protocol, "seed": args.seed,
        "bits": bits, "hash_head": args.hash_head, "n_tasks": args.n_tasks,
        "epochs_per_task": args.epochs_per_task, "replay_ratio": args.replay_ratio,
        "cross_modal": args.cross_modal,
        "lam_rank": args.lam_rank, "lam_sem": args.lam_sem,
        "lam_quant": args.lam_quant, "lam_bal": args.lam_bal,
        "rank_loss": args.rank_loss, "sem_loss": args.sem_loss,
        "ewc_lambda": args.ewc_lambda, "lwf_alpha": args.lwf_alpha,
        "lwf_temp": args.lwf_temp, "replay_buffer": args.replay_buffer,
        "der_beta": args.der_beta,
        "pair_pos_weight": args.pair_pos_weight,
        "pair_normalize": args.pair_normalize,
        "pair_neg_weight": args.pair_neg_weight,
        "replay_dist": args.replay_dist, "n_proto": args.n_proto,
        "freeze_bits": args.freeze_bits,
        "avg_map": round(avg, 4), "forgetting": round(float(np.mean(forget)), 4),
        "di_series": di_series if args.protocol == "di" else None,
        "A": [[round(x, 4) for x in row] for row in A],
        "seconds": round(time.time() - t0, 1),
    }
    with RESULTS.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(res, ensure_ascii=False) + "\n")
    C.log(f"{args.dataset}/{args.method}: Avg mAP = {avg:.4f}  "
          f"Forgetting F = {np.mean(forget):.4f}")
    C.log(f"appended to {RESULTS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
