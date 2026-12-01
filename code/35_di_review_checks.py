"""M7 review checks for the DI subsection and tab:di.

Verifies every number quoted in the DI paragraph / table / abstract / conclusion
echo, and exposes the per-seed detail a reviewer will ask for.
Read-only: prints to stdout.
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "refine-logs"

rows = [json.loads(l) for l in (LOGS / "continual.jsonl").read_text(
    encoding="utf-8").splitlines() if l.strip()]

def group(dataset, method, replay_dist=None):
    out = []
    for r in rows:
        if r.get("dataset") != dataset or r.get("method") != method:
            continue
        if replay_dist == "none" and r.get("replay_dist", "none") not in (None, "none"):
            continue
        if replay_dist == "multi" and r.get("replay_dist") != "multi":
            continue
        out.append(r)
    return out

def stats(g, key):
    v = [r[key] for r in g if key in r]
    return (round(st.mean(v), 4), round(st.pstdev(v), 4), len(v)) if v else None

print("=== groups on ecom_di ===")
for name, g in (("ours k=1", group("ecom_di", "ours", "none")),
                ("ours k=10", group("ecom_di", "ours", "multi")),
                ("seqft", group("ecom_di", "seqft"))):
    g = [r for r in g if r.get("n_tasks") is None or True]
    g = sorted(g, key=lambda r: r.get("seed", 0))
    print(f"{name}: n={len(g)}")
    for r in g:
        A = r["A"]
        print(f"  seed={r.get('seed')} avg={r['avg_map']} F={r['forgetting']} "
              f"checkout@t1={round(A[1][1], 4)} "
              f"checkout@t10={round(st.mean(A[-1][1:]), 4)} "
              f"all11@t10={round(st.mean(A[-1]), 4)} "
              f"ratio={r.get('replay_ratio')} n_proto={r.get('n_proto')} "
              f"dist={r.get('replay_dist', 'none')}")
    print(f"  avg mean±sd = {stats(g, 'avg_map')}, F mean±sd = {stats(g, 'forgetting')}")
    t1 = [r["A"][1][1] for r in g]
    t10 = [st.mean(r["A"][-1][1:]) for r in g]
    print(f"  checkout arrow: {round(st.mean(t1), 4)} -> {round(st.mean(t10), 4)}")

print("\n=== do ER / iCaRL runs exist on ecom_di? ===")
found = sorted({(r.get("dataset"), r.get("method")) for r in rows
                if r.get("dataset") == "ecom_di"})
print(found)

print("\n=== memory accounting (floats/class, both modalities) ===")
d = 512
print(f"k=1 mean bank: 2*d = {2*d} floats/class; k=10: 10*2*d = {20*d} floats/class "
      f"-> ratio {20*d/(2*d):.0f}x")
