"""Phase-6 reconciliation: diff every decimal number in paper/main.tex against
the machine-readable results in refine-logs/.

Method
------
1. Strip comments and the preamble from main.tex, then extract every decimal
   literal with 2-4 fractional digits (the precision at which all metrics are
   reported). Integers (dataset sizes, years, bit widths) are out of scope.
2. Build a reference set of every numeric value found in refine-logs/*.jsonl,
   *.json, results_seeds.csv, results_summary.csv and forgetting_long.csv,
   each at three scales (x1, /1e3, /1e6) so parameter counts in millions and
   latencies in ms match their raw forms.
3. A tex number V shown with f decimals is reconciled iff some reference value
   rounds to V at f decimals (|r - V| <= 0.5 * 10^-f).
4. Unreconciled numbers are dumped with line number and context for manual
   review; many are legitimately *derived* (deltas, ratios) or *external*
   (published baselines), and are classified by hand in the report.

Usage
-----
    python code/32_reconcile_numbers.py
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEX = ROOT / "paper" / "main.tex"
LOGS = ROOT / "refine-logs"
REPORT = LOGS / "reconciliation_report.md"

DEC = re.compile(r"(?<![\d.])\d+\.\d{2,4}(?![\d.])")
COMMENT = re.compile(r"(?<!\\)%.*")
SCALES = (1.0, 1e-3, 1e-6)

# Hand-classified literals: every flagged number in the current draft was traced
# to its origin on 2026-09-23. Kept in the script so a regeneration of the report
# preserves the classification instead of losing it.
MANUAL = """## Manual classification of flagged literals (2026-09-23, all resolved)

| line | value | verdict |
|---|---|---|
| L210 | 1.75 | TikZ `minimum width` geometry, not a result. OK. |
| L723 | 3.13 / 7.81 | Prototype memory at k=10 = exactly 10x the logged k=1 `prototype_memory_mb` in `efficiency.jsonl` (0.31/0.78). 0.3125x10=3.125->3.13; 0.78125x10=7.8125->7.81. Consistent. |
| L726 | 7.81 | Same as above (budget-parity sentence in the Efficiency paragraph). Consistent. |
| L727 | 15.63 | 200 classes x 20 exemplars x 2 x 512 x 4 B = 15.625 MiB -> 15.63. Consistent; the ER reservoir figure in the same sentence was corrected from `~41 MB` to `~39 MB` (10,000 x 2 x 512 x 4 B = 39.06 MiB, same MiB convention). |
| L807 | -0.052 | Derived delta in `tab:noise`: shuffle 0.0629 - clean 0.1148 = -0.0519 -> -0.052 (`query_noise.jsonl`). Correct. |

Numbers added by M6 (DI multi-prototype replay, `tab:di` and the DI paragraph)
reconcile automatically at x1 against `continual.jsonl` /
`results_seeds.csv`: 0.615/0.001 (avg 0.6152+-0.0005), 0.063 (F 0.0631),
0.591/0.577 (checkout cumulative trajectory 0.5907 -> 0.5768).

### Derived values after the 2026-09-25 self-check pass

The `tab:di` trajectory column and the `F` dispersions are *derived*, so they are
listed here explicitly (all per-seed inputs are in `continual.jsonl`;
`code/35_di_review_checks.py` prints this table):

| printed | derivation |
|---|---|
| 0.582 -> 0.637 (seqft) | 3-seed mean of the checkout per-unit mAP after chunk 1 and chunk 11: 0.5768/0.5837/0.5846 -> 0.5817; 0.6369/0.6414/0.6331 -> 0.6371 |
| 0.591 -> 0.632 (ours k=1) | 0.5894/0.5959/0.5880 -> 0.5911; 0.6227/0.6417/0.6316 -> 0.6320 |
| 0.591 -> 0.577 (ours k=10) | 0.5868/0.5941/0.5912 -> 0.5907; 0.5774/0.5767/0.5763 -> 0.5768 |
| F = 0.014+-0.001 / 0.019+-0.003 / 0.063+-0.006 | `results_seeds.csv` (sample sd) for the three ecom_di groups |
| 3.3x | 0.0631 / 0.0187 (F ratio, k=10 vs k=1) |
| 0.670 / 0.665 / 0.615 | `results_seeds.csv` avg_map_mean of the three groups |

The earlier draft printed the *seed-0* trajectory for the seqft and k=1 rows
(0.577->0.637, 0.589->0.623); all three rows are now 3-seed means, matching the
`Avg`/`F` columns.

### M8 (2026-09-26): DI per-sample baselines and the replay-ratio sweep

The `tab:di` ER / iCaRL rows and the ratio 6 / ratio 20 rows, and the two
controls in the DI paragraph, reconcile at x1 against `results_seeds.csv`
(`avg_map_mean`, `forgetting_mean`) and `continual.jsonl`:

- 0.650 / 0.011 (ER avg 0.6505, F 0.0110), 0.647 / 0.010 (iCaRL 0.6472,
  F 0.0098), 0.616 (ratio 6 avg 0.6158; ratio 20 avg 0.6157),
  0.070 (F ratio 6), 0.051 (F ratio 20), 0.006/0.010/0.004/0.022 (their sds),
  0.6158 / 0.6157 / 0.6152 (the three Avg means of the sweep).
- 0.650 / 0.647 also appear in the abstract, Discussion, Conclusion and
  Limitations echoes of the same two means.

Derived values (inputs in `continual.jsonl`; `code/37_di_followups_analysis.py`
prints them):

| printed | derivation |
|---|---|
| 2.56 (class mean, ratio 2) | draws per class-anchor per optimisation step = ratio x batch / classes = 2 x 256 / 200 |
| 0.256 (bank, ratio 2) | 2 x 256 / (200 x 10) |
| 0.77 (bank, ratio 6) | 6 x 256 / 2000 = 0.768 -> 0.77 |
| 2.56 (bank, ratio 20) | 20 x 256 / 2000 = 2.56 (same as the class-mean rate) |
| +0.032 | iCaRL 0.6472 - bank 0.6152 = 0.0320 (equal-memory delta: both 7.81 MB) |
| 0.577 -> 0.596 (start band) | min/max chunk-1 checkout per-unit mAP over all M6+M8 runs: 0.5768 (seqft seed 0) .. 0.5959 (ours k=1 seed 1) |
| 0.588 -> 0.616 (ER) | 3-seed mean of checkout per-unit mAP after chunk 1 / 11: 0.5837/0.5928/0.5881 -> 0.5882; 0.6143/0.6224/0.6099 -> 0.6155 |
| 0.588 -> 0.612 (iCaRL) | 0.5844/0.5881/0.5905 -> 0.5877; 0.6027/0.6091/0.6241 -> 0.6120 |
| 0.588 -> 0.577 (ratio 6) | 0.5811/0.5909/0.5915 -> 0.5878; 0.5776/0.5772/0.5774 -> 0.5774 |
| 0.583 -> 0.577 (ratio 20) | 0.5782/0.5839/0.5861 -> 0.5827; 0.5774/0.5773/0.5771 -> 0.5773 |
| 7.81 (DI caption and DI paragraph) | same figure as L723/L726: 0.78125 MB x 10 = 7.8125 -> 7.81; the iCaRL 10/class buffer and the k=10 bank both store 20d floats per class, so the memory match is exact |

### M9 (2026-09-26): EWC lambda ladder and the penalty-activity diagnostic

`code/38_run_ewc_hilambda.ps1` extended the ECOM sweep to lambda = 5e5 / 5e6 /
5e7 / 5e8 (3 seeds each, canonical ECOM config of
`code/19_run_cl_baselines.ps1`) and re-ran the published lambdas
(500 / 5000 / 50000) plus seqft once with `--diag`, which logs, per task, the EWC
penalty term as a fraction of the task loss and the relative parameter drift.
Logs: `refine-logs/m9_ewc_lam*_s*.log`, `m9_diag_lam*_s0.log`,
`m9_diag_seqft_s0.log`; the duplicate published-lambda rows are dropped by the
aggregator's (config, seed) dedup, so no published number moved.

Sweep rows (these reconcile against `results_seeds.csv` groups carrying the
matching `ewc_lambda`): 0.3005 +- 0.0126 (5e5), 0.3729 +- 0.0285 (5e6),
0.4970 +- 0.0850 (5e7), 0.2691 +- 0.0306 (5e8); F 0.7144 / 0.6223 / 0.1569 /
0.0145.

Diagnostic values (medians over the 17-19 logged tasks per run; they live in the
m9 logs, not in jsonl/csv):

| printed | derivation |
|---|---|
| 10^-4 - 10^-2 of the task loss (lambda <= 5e4) | median lambda*pen/base_loss: 1.2e-4 (500), 8.8e-4 (5000), 7.3e-3 (50000) |
| 0.307 vs. 0.308 (drift) | median rel_drift per task: EWC lambda <= 5e5 = 0.3073 (0.307-0.308 at 500/5000/50000); seqft = 0.3076 |
| 0.24 - 0.36 of the task loss (lambda >= 5e6) | median share 0.2424 (5e6) and 0.3617 (5e7); 2.8286 at 5e8 |
| 0.305 -> 0.265 (drift) | median rel_drift 0.3049 (5e6) -> 0.2655 (5e7); 0.0929 at 5e8 |
| 0.40 / 0.42 (gap to replay) | 0.897 - 0.497 = 0.400 (ours k=10); 0.917 - 0.497 = 0.420 (ER) |

### M10 (2026-09-27): DER (ER + dark-logit matching) and its beta sweep

`code/39_run_der.ps1` ran DER at the published beta = 0.5 on all three
benchmarks; `code/40_run_der_beta.ps1` swept the dark-term weight on ECOM
(0.01 / 0.1) and added one smaller-beta point on MIR/COCO (0.1). Configs are the
canonical entries of `code/19_run_cl_baselines.ps1` (same frozen features, task
splits, 300-epoch budget, replay ratio; only `--der-beta` differs). Logs:
`m10_der_<ds>_s<seed>.log`, `m10b_der_<ds>_b<beta>_s<seed>.log`. The aggregator
groups on `der_beta` so the weight variants do not merge.

Sweep rows (reconcile at x1 against `results_seeds.csv`, method=der):
0.8888 +- 0.0154 / F 0.0195 (MIR, beta 0.5), 0.8112 +- 0.0051 / F 0.0530 (COCO,
beta 0.5), 0.2658 +- 0.0029 / F 0.0051 (ECOM, beta 0.5), 0.3279 +- 0.0019 /
F 0.0428 (ECOM, beta 0.1), 0.6798 +- 0.0047 / F 0.1234 (ECOM, beta 0.01).

Derived value:

| printed | derivation |
|---|---|
| 0.24 (gap to ER) | 0.917 (ER, `results_seeds.csv`) - 0.680 (DER beta 0.01) = 0.237 -> 0.24 |

### M11 (2026-09-27): review-v2 follow-ups (COCO bit series, ECOM 200-bit baselines, DI mechanism)

`code/42_run_phase5_followups.ps1`.

(i) COCO static 16/32/64 bits re-run under the *tabulated* config (hidden 2048,
batch 512, lr 1e-3, wd 1e-4, lam rank/sem 1, lam bal/quant 0, rank_loss mse, 300
epochs, 3 seeds) so the code-length trend matches the 0.690 of `tab:baselines`.
Rows reconcile against `results_seeds.csv`: 0.6255+-0.0062 / 0.6530+-0.0034 /
0.6766+-0.0009 for 16/32/64; the 128-bit endpoint stays the existing 0.689/0.690.

(ii) Unsupervised baselines on ECOM at 200 bits (`hash_baselines.jsonl`): random
0.0153, pca 0.0120, itq 0.0120, cca 0.8745. The class-code comparison is now
length-matched.

(iii) DI mechanism probe (`code/41_di_mechanism.py`, output
`refine-logs/di_mechanism.json`): class mean studio 0.9330 / checkout 0.7515;
k=10 centroids studio 0.9745 / checkout 0.7550; gap difference +0.0380; 184/200
classes have centroids more studio-specific than the mean.

Derived values:

| printed | derivation |
|---|---|
| +0.053 (class code vs length-matched CCA) | 0.928 - 0.875 = 0.053 |
| 184/200 | classes in `di_mechanism.json` with d_cent > d_mean |

### M18 (2026-10-11): review-v4 Phase D - balance study, gallery scope, teacher cost

Weight sweep (reconciles at x1 against `results_seeds.csv`, ECOM CI, lam_rank=1,
grouped by `pair_pos_weight`): 0.4673/0.0060 (w=1), 0.6581/0.0292 (w=5),
0.8233/0.0248 (w=20), 0.9126/0.0247 (w=50), 0.9415/0.0060 (w=200),
0.9179/0.0038 (w=500); quantisation-only 0.2079/0.0100. The abstract/contribution
"0.942" and tab:loss/tab:pairweight rows all reconcile against these groups.

Derived values:

| printed | derivation |
|---|---|
| 1.45 ($~1.45\\times10^4$ distinct codes) | `code_structure.json` distinct_codes at w=200: 14456/14531/14596 over seeds 0-2 |
| 3.13 (prototype MiB) | 10x the logged k=1 prototype memory 0.3125 MiB (`efficiency.jsonl`) |
| 15.63 (iCaRL 20/class MiB) | 200 x 20 exemplars x 2 x 512 x 4 B = 15.625 MiB |
| 0.098 (tab:replay "a single mean loses") | ER 0.9172 - mean 0.8189 = 0.0983 (the old 0.078 was k=10 0.8969 - mean 0.8189) |
| 3.3 / 5.1 (inter/intra Hamming) | `code_structure.json` inter_over_intra: w=200 3.34-3.48; class code 4.98-5.16 |
| 84% / 13% / 2% (predicted-code fill) | positive-bit share in `code_structure.json` at k=10 seed 0: 0.8447 / 0.1335 / 0.0219 |
| 0.685 / 0.827 / 0.868 (global-gallery re-score) | `gallery_scope.json` task_local vs global_gallery: 0.8189->0.6845, 0.8969->0.8272, 0.9172->0.8678 |
| 3.03 / 7.15 ms (teacher encode) | `teacher_cost.json` chineseclip_text/image_ms_per_item (batch 16, RTX 3070 Ti) |

"""


def collect_numbers(obj, out: list[float]) -> None:
    """Recursively collect every numeric leaf of a parsed JSON object."""
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            collect_numbers(v, out)
    elif isinstance(obj, list):
        for v in obj:
            collect_numbers(v, out)


def load_reference_values() -> list[float]:
    vals: list[float] = []
    for p in sorted(LOGS.glob("*.jsonl")):
        if p.stat().st_size > 5_000_000:          # skip raw dumps, none exist
            continue
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                collect_numbers(json.loads(line), vals)
            except json.JSONDecodeError:
                continue
    for p in sorted(LOGS.glob("*.json")):
        try:
            collect_numbers(json.loads(p.read_text(encoding="utf-8",
                                                    errors="replace")), vals)
        except json.JSONDecodeError:
            continue
    for name in ("results_seeds.csv", "results_summary.csv", "forgetting_long.csv"):
        p = LOGS / name
        if not p.exists():
            continue
        with p.open(newline="", encoding="utf-8", errors="replace") as fh:
            for row in csv.reader(fh):
                for cell in row:
                    try:
                        vals.append(float(cell))
                    except ValueError:
                        continue
    out: list[float] = []
    for v in vals:
        for s in SCALES:
            out.append(v * s)
    return out


def extract_tex_numbers() -> list[tuple[int, float, int, str]]:
    """Return (line_no, value, n_decimals, context) for each decimal literal."""
    rows = []
    in_doc = False
    for ln, raw in enumerate(TEX.read_text(encoding="utf-8").splitlines(), 1):
        line = COMMENT.sub("", raw)
        if r"\begin{document}" in line:
            in_doc = True
        if not in_doc:
            continue
        for m in DEC.finditer(line):
            tok = m.group(0)
            f = len(tok.split(".")[1])
            rows.append((ln, float(tok), f, line.strip()[:110]))
    return rows


def main() -> int:
    refs = load_reference_values()
    rows = extract_tex_numbers()
    missed = []
    for ln, v, f, ctx in rows:
        tol = 0.51 * 10 ** (-f)
        if not any(abs(r - v) <= tol for r in refs):
            missed.append((ln, v, f, ctx))
    lines = [
        "# Phase-6 reconciliation report",
        "",
        f"- tex file: `{TEX.relative_to(ROOT)}`",
        f"- decimal literals checked (2-4 frac digits, body only): **{len(rows)}**",
        f"- reconciled against refine-logs values: **{len(rows) - len(missed)}**",
        f"- flagged for manual review: **{len(missed)}**",
        "",
        "Flagged literals (expected: derived deltas/ratios, published-baseline",
        "numbers from cited papers, and dataset statistics computed upstream):",
        "",
        "| line | value | decimals | context |",
        "|---|---|---|---|",
    ]
    for ln, v, f, ctx in missed:
        ctx = ctx.replace("|", "\\|")
        lines.append(f"| {ln} | {v:.{f}f} | {f} | `{ctx}` |")
    if MANUAL:
        lines.append("")
        lines.append(MANUAL.rstrip())
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"checked {len(rows)} literals, {len(missed)} flagged -> {REPORT}")
    for ln, v, f, ctx in missed:
        print(f"  L{ln}: {v:.{f}f}  {ctx[:90]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
