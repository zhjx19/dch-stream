# `refine-logs/` evidence index

This index describes the original release; it is not a complete index of the
revised manuscript. Files under `review_probe/` in the companion supplement
support the revised evaluation tables, including Tables 5–8, 11–12 and A11.

Logs are append-only and were not rewritten; where a schema changed
mid-project, the affected rows are called out below.

**Superseded DI aggregates.** The `A` arrays stored with `protocol="di"` rows in
`continual.jsonl` are historical. The revised Table 12 uses `DI.csv`,
`DI_matrix.csv` and `DI_text.csv` in the supplement. The per-domain `di_series`
fields in `continual.jsonl` are the historical source for `DI_historical.csv`.

## Machine-readable results

| file | contents | used by |
|---|---|---|
| `r010_static.jsonl` | static hashing runs (MIR/COCO/ECOM), all seeds | `tab:gate`, `tab:baselines` |
| `continual.jsonl` | **original** CI/DI log (baselines, `ours`, ablations, multi-prototype); DI `A` arrays superseded (see note above) | `tab:ci`, `tab:replay`, `tab:textfield`, `tab:ablation`; historical DI source |
| `restart_probe.jsonl` | task-expert replay (`protocol=task_expert`), MIR/COCO/ECOM | `tab:ter` |
| `hash_baselines.jsonl` | random / PCA / ITQ / CCA on frozen features | `tab:baselines` |
| `tie_robustness.jsonl` | 10 random tie permutations per seed/direction | tie-sensitivity paragraph |
| `query_noise.jsonl` | query-text corruption curve (S2) | `tab:noise` |
| `efficiency.jsonl` | params / GPU / latency / storage | `tab:efficiency` |
| `results_seeds.csv` | `16_aggregate_seeds.py` output: mean±std grouped by config; grouping key includes `lam_rank`/`lam_sem`/`lam_bal`/`lam_quant`/`ewc_lambda`/`der_beta`/`freeze_bits`/`text_field`, and each row carries a self-describing `config_family` column (`normal` \| `loss_variant` \| `freeze`) | table values |
| `results_summary.csv`, `forgetting_long.csv` | exports for R plotting | `fig:forgetting` |
| `tsne_codes.csv` | hash-code embeddings | `fig:tsne` |
| `ceiling_probe.json`, `clip_zeroshot.json` | frozen-teacher ceilings | Sec. gate |
| `di_mechanism.json` | DI compositional-mechanism probe: per-class studio/checkout cosine alignment for the class mean vs the $k{=}10$ centroids (`code/41_di_mechanism.py`) | DI paragraph |
| `tsne_supercategory.csv` | class-index -> supercategory lookup dumped for the t-SNE figure (non-graphical conversion) | `code/plot_tsne.R` |
| `batch_losses.json`, `pair_stats.json`, `code_structure.json` | per-term loss on a real batch, positive-pair density, bit-usage / code-collapse statistics | `tab:batchloss`, §3 pair density, §3 code structure |
| `bootstrap.json` | paired cluster-bootstrap intervals for the headline ECOM gaps (20,000 resamples) | §5 bootstrap intervals |
| `teacher_cost.json` | end-to-end serving cost (cold vs cached query) | §5 efficiency |
| `tie_aware_ap.jsonl`, `tie_table.json`, `tie_ci.jsonl` | analytic tie-aware AP and fixed-vs-expected tie table | `tab:tie`, tie paragraph |
| `gallery_scope.jsonl` | task-local vs global gallery control | §5 gallery-scope paragraph |
| `repro/task_id_lists.json`, `repro/per_seed_matrix.csv` | reproduction manifests: task ID lists and per-seed $A_{t,s}$ matrices | Data Availability, appendix |
| `r4_codes/*.npz` | exported final $\pm1$ codes for the pair-weight sweep (fixed and tie-aware tables are computed from these, without retraining) | `tab:tie`, `tab:pairweight` |

## Log naming

| pattern | meaning |
|---|---|
| `m1_<ds>-<method>-s<seed>.log` | M1 continual-learning baselines (`19_run_cl_baselines.ps1`) |
| `m3_export_s<seed>.log`, `m3_tie.log` | M3 code export + tie robustness |
| `m4_*`, `m5_*` | M4 gap localisation, M5a DI trajectories |
| `m6_di_multi_s<seed>.log` | M6 DI multi-prototype replay (`33_run_di_multi.ps1`) |
| `m8_di_<mode>_s<seed>.log`, `m8_queue.log` | M8 DI dilution sweep (k=10 at ratio 6/20) + DI ER/iCaRL baselines (`36a_launch_di_queue.ps1` / `36b_run_di_one.ps1`, analysis in `37_di_followups_analysis.py`) |
| `m9_ewc_lam*_s<seed>.log`, `m9_diag_*.log`, `m9_queue.log` | M9 EWC lambda ladder (500 -> 5e8) + penalty-activity diagnostic (`38_run_ewc_hilambda.ps1`, `--diag`) |
| `m10_der_<ds>_s<seed>.log`, `m10_queue.log` | M10 DER (ER + dark-logit matching) on the same frozen features at the published $\beta{=}0.5$ (`39_run_der.ps1`) |
| `m10b_der_<ds>_b<beta>_s<seed>.log`, `m10b_queue.log` | M10b DER dark-term $\beta$ sensitivity: ECOM $\beta\in\{0.01,0.1\}$, MIR/COCO $\beta{=}0.1$ (`40_run_der_beta.ps1`) |
| `m11_coco_bits_s<seed>.log`, `m11_ecom_unsup200.log`, `m11_di_mechanism.log`, `m11_queue.log` | M11 review-v2 follow-ups: COCO 16/32/64 re-run, ECOM 200-bit unsupervised baselines, DI mechanism probe (`42_run_phase5_followups.ps1`) |
| `m15_k_<ds>_k<k>_s<seed>.log`, `m15b_coco_k20_s0.log`, `m15_queue.log` | M15 MIR/COCO prototype-count sweep (k=1/5/20; `44_run_k_sweep.ps1`) |
| `m16_ter_samples_<ds>.log`, `m16_queue.log` | M16 task-expert skeleton with a raw-sample memory instead of prototypes (`22_restart_probe.py --replay-dist samples`, `47_run_ter_samples.ps1`) |
| `p2b_ecom_k<k>_s<seed>.log` | multi-prototype replay sweep |
| `ter_<ds>_[multi\|norep]_s<seed>.log` | task-expert replay (P1/B) |
| `abl_crossmodal_off_s0.log` | ablation seed top-up |
| `verify_ecom_ours_s0.log` | reproduces the published ECOM number (`0.8250`) |
| `latex_v*_*.log` | xelatex/bibtex passes |

Rounds referenced in script docstrings: R001 (bench build/external splits),
R002 (metrics), R004/R005 (hash baselines), R007/R013 (CI protocol, `ours`),
R010 (static gate), R014 (DI), R022 (efficiency). M1–M5 are the review items in
`REVISION_STATUS.md`; S1–S5 are the review follow-ups.

## Known-invalid rows (do not use)

* `continual.jsonl` ECOM baseline rows from the **first** sweep (2026-09-20,
  22:56–23:20) were run with the wrong loss family for the class-code head
  (default `--lam-rank 1.0`). They were deleted and re-run; `m1_ecom-*.log` now
  holds the corrected runs.
* `ours` ECOM with `--replay-dist diag` or the text fields other than `cn_name`
  are ablations, not the headline configuration.
* Rows lacking `lam_rank`/`text_field`/`replay_dist`/`n_proto` predate those
  fields; the aggregator back-fills the actual per-dataset defaults  (`lam_rank` 0.0 for continual `ecom*`, else 1.0; `text_field` `cn_name`
  for `ecom*`) so they merge into the correct groups. Two confirmed-stale
  rows (a degenerate COCO full-config seed-0 re-run and a stale ECOM k=1
  cn_name seed-0 row) were deleted from `continual.jsonl` on 2026-09-22
  (backup: `continual.jsonl.bak`).
* `restart_probe.jsonl` gained one smoke-test row (`epochs_per_task=2`) on
  2026-09-28 while validating the new `--replay-dist samples` arm; it was deleted
  (backup: `restart_probe.jsonl.bak`). All reported task-expert rows use
  `epochs_per_task=300`; any analysis of this file should filter on that.

## Pointers

* `index.md` (this file) describes the original release result files.
* Internal planning documents and early review rounds were removed. Original DI
  rows, including superseded aggregate `A` arrays, are retained in
  `continual.jsonl` for historical traceability and are flagged above.
* Backups referenced under "Known-invalid rows" (`*.bak`) are not part of the
  release.
