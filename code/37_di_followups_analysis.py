"""M8 analysis: DI follow-ups (dilution test + per-sample replay baselines).

Prints, for every ecom_di group of interest: per-seed Avg/F, the checkout
per-unit mAP after chunk 1 and after chunk 11, and the 3-seed means, so the
"sampler dilution" prediction (recovery with per-anchor signal) and the
baseline ladder can be read off directly.
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "refine-logs"

rows = [json.loads(l) for l in (LOGS / "continual.jsonl").read_text(
    encoding="utf-8").splitlines() if l.strip()]

# (label, predicate) for the DI groups, in the ladder order used in tab:di.
GROUPS = [
    ("seqft", lambda r: r.get("method") == "seqft"),
    ("ours k=1 mean", lambda r: r.get("method") == "ours"
     and r.get("replay_dist", "none") in (None, "none")),
    ("ours k=10 multi r2", lambda r: r.get("method") == "ours"
     and r.get("replay_dist") == "multi" and r.get("n_proto") == 10
     and r.get("replay_ratio") == 2.0),
    ("ours k=10 multi r6", lambda r: r.get("method") == "ours"
     and r.get("replay_dist") == "multi" and r.get("replay_ratio") == 6.0),
    ("ours k=10 multi r20", lambda r: r.get("method") == "ours"
     and r.get("replay_dist") == "multi" and r.get("replay_ratio") == 20.0),
    ("iCaRL 10/class", lambda r: r.get("method") == "icarl"),
    ("ER uncapped", lambda r: r.get("method") == "er"),
]


def seed_of(r):
    return r.get("seed", 0)


def dedup(g):
    """Keep one row per seed (the log holds re-exported duplicates)."""
    best = {}
    for r in g:
        best.setdefault(seed_of(r), r)
    return [best[k] for k in sorted(best)]


print(f"{'group':22s} {'n':>2s} {'Avg mean':>9s} {'Avg sd':>7s} {'F mean':>7s} "
      f"{'F sd':>6s}  checkout t1->t11 (per seed)")
for label, pred in GROUPS:
    g = dedup([r for r in rows
               if r.get("dataset") == "ecom_di" and pred(r)])
    if not g:
        print(f"{label:22s}  -   (no rows)")
        continue
    avg = [r["avg_map"] for r in g]
    fgt = [r["forgetting"] for r in g]
    traj = [f"{r['A'][1][1]:.4f}->{st.mean(r['A'][-1][1:]):.4f}" for r in g]
    print(f"{label:22s} {len(g):>2d} {st.mean(avg):9.4f} "
          f"{(st.stdev(avg) if len(g) > 1 else 0):7.4f} {st.mean(fgt):7.4f} "
          f"{(st.stdev(fgt) if len(g) > 1 else 0):6.4f}  {' '.join(traj)}")

print("\nper-anchor replay signal (draws per class-anchor per step, ratio x "
      "batch / (classes x anchors)):")
for label, ratio, anchors in (("ours k=1 @ r2", 2.0, 1), ("ours k=10 @ r2", 2.0, 10),
                              ("ours k=10 @ r6", 6.0, 10), ("ours k=10 @ r20", 20.0, 10)):
    print(f"  {label:16s} {ratio * 256 / (200 * anchors):6.3f}")
