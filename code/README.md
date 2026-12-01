# `code/` — reproduction pipeline for DCH-Stream

Every script can be run from anywhere; paths are resolved relative to the
repository (`common.py` derives the root from its own location, and the
PowerShell/R drivers do the same).
Python 3.12 + CUDA 12.6; see `../requirements.txt`.
All runs are single-GPU (RTX 3070 Ti Laptop, 8 GB) and take `--seed`.

This folder contains only the code that produces the **final** manuscript.
Development and one-off scripts are not part of the release.

---

## 1. Dataset construction (one-off)

| script | purpose |
|---|---|
| `00_probe_sources.py` | probe ModelScope for candidate sources |
| `01_download_sources.py` | download RPC / MIRFLICKR-25K / COCO 2014 |
| `03b_extract_coco.py` | extract the COCO archives |
| `02_caption_qwen.py` | Qwen2.5-VL-3B annotation (`caption_clean`, `title_seller`) |
| `run_caption_until_done.py` | resumable driver for the annotation job |
| `rpc_index.py` | RPC item index with Chinese metadata |
| `03_build_stream.py` | assemble ECom-Stream-CN |

## 2. Benchmarks, features and metrics

| script | purpose |
|---|---|
| `04_bench_data.py` | external benchmark splits (MIR, COCO) |
| `10_build_ecom_bench.py` | ECom-Stream-CN static / CI split |
| `14_build_ecom_di.py` | ECom-Stream-CN domain-incremental stream |
| `06_extract_features.py` | cache frozen CLIP features (MIR, COCO) |
| `11_extract_ecom_features.py` | cache frozen Chinese-CLIP features (ECOM) |
| `05_metrics.py` | mAP@all, brute-force self-test |

## 3. Static results

| script | purpose |
|---|---|
| `07_static_hash.py` | frozen-feature gate and static hash head (`tab:gate`) |
| `12_hash_baselines.py` | random / PCA / ITQ / CCA baselines (`tab:baselines`) |
| `08_clip_zeroshot.py` | frozen-CLIP zero-shot retrieval (`tab:gate` rows) |
| `09_ceiling_probe.py` | continuous-probe ceiling (`tab:gate` rows) |
| `17_efficiency.py` | parameters, memory, latency, storage (`tab:efficiency`) |

## 4. Streaming: class-incremental and domain-incremental

| script | purpose |
|---|---|
| `13_continual.py` | **core runner**: CI/DI protocols, all methods, `--export-codes`; `--pair-normalize` + `--pair-neg-weight` isolate negative-term mass |
| `19_run_cl_baselines.ps1` | seqft / EWC / LwF / ER / iCaRL, 3 seeds × 3 benchmarks |
| `21_run_m4_static.ps1` | static joint controls |
| `23_run_m4_m5.ps1` | step-parity control (observation v) |
| `22_restart_probe.py` | restart probe + task-expert replay (`tab:ter`) |
| `33_run_di_multi.ps1` | DI multi-prototype bank (`tab:di`) |
| `36_run_di_followups.ps1` | DI dilution sweep and per-sample baselines |
| `37_di_followups_analysis.py` | analysis for the DI follow-ups |
| `35_di_review_checks.py` | re-derives the `tab:di` numbers |
| `38_run_ewc_hilambda.ps1` | EWC λ ladder over six orders of magnitude |
| `39_run_der.ps1` | DER baseline |
| `40_run_der_beta.ps1` | DER β sweep |
| `41_di_mechanism.py` | DI alignment probe (compositional account in §DI) |
| `42_run_phase5_followups.ps1` | COCO bit series, ECOM 200-bit baselines, DI probe |
| `44_run_k_sweep.ps1` | prototype-count sweep (`tab:k`) |
| `47_run_ter_samples.ps1` | sample buffer vs prototype bank at equal bytes |

## 5. Aggregation, figures and verification

| script | purpose |
|---|---|
| `15_export_tables.py` | long CSV of per-task matrices for plotting |
| `16_aggregate_seeds.py` | 3-seed mean ± std → `results_seeds.csv` |
| `18_tsne_codes.py` | code-space export for `fig:tsne` |
| `plot_tsne.R` | `fig:tsne` |
| `plot_forgetting.R` | `fig:forgetting` |
| `45_plot_objective.R` | `fig:objective` |
| `20_tie_robustness.py` | fixed vs random tie order |
| `31_tie_ci.py` | random-tie re-scoring of the CI protocol |
| `30_query_noise.py` | query-text corruption (`tab:noise`) |
| `32_reconcile_numbers.py` | diff every decimal in the manuscript against `refine-logs/` |
| `60_bootstrap.py` | paired cluster-bootstrap intervals for the headline ECOM gaps |

## 6. Final-paper follow-ups (review v4 / v5)

| script | purpose |
|---|---|
| `50_export_repro_materials.py` | task-ID lists + per-seed `A[t,s]` matrices |
| `51_tie_aware_ap.py` | analytic tie-aware expected AP |
| `52_run_phaseD.ps1` | loss variants (`tab:loss`) and pair-weight controls |
| `52c_run_phaseD_sweep.ps1` | positive-pair weight sweep + code export |
| `53_gallery_scope.py` | task-local vs global gallery |
| `54_teacher_cost.py` | end-to-end serving cost (cold/cached query) |
| `55_pair_stats.py` | positive-pair density actually seen by the loss (97/76/0.5/11%) |
| `56_code_structure.py` | bit usage, distinct codes, intra/inter Hamming for the reweighted code |
| `57_batch_losses.py` | per-term loss on one real batch (`tab:batchloss`) |
| `58_export_tie_codes.ps1` | export final ECOM codes for the tie table |
| `59b_export_tie_codes_sweeps.ps1` | export mechanism-sweep codes |
| `59_tie_table.py` | fixed vs tie-aware table (`tab:tie`) |

---

## Artifact map

| paper artifact | produced by |
|---|---|
| `tab:gate`, `tab:baselines` | `07_static_hash.py`, `08_clip_zeroshot.py`, `09_ceiling_probe.py`, `12_hash_baselines.py` |
| `tab:ci`, `tab:textfield`, `tab:di`, `tab:ablation` | `13_continual.py` + `19`/`23`/`33`/`36` drivers |
| `tab:replay`, `tab:loss`, `tab:freeze` | `13_continual.py` |
| `tab:memory` | `13_continual.py --method icarl --replay-buffer 10` |
| `tab:k` | `44_run_k_sweep.ps1` → `13_continual.py` |
| `tab:ter` | `22_restart_probe.py`, `47_run_ter_samples.ps1` |
| `tab:efficiency` | `17_efficiency.py`, `54_teacher_cost.py` |
| `tab:noise` | `30_query_noise.py` |
| `tab:batchloss` | `57_batch_losses.py` |
| `tab:pairweight` | `52_run_phaseD.ps1`, `52c_run_phaseD_sweep.ps1` |
| `tab:tie` | `58`/`59b` (export) + `51_tie_aware_ap.py` + `59_tie_table.py` |
| `tab:sweeps` (appendix) | `13_continual.py` with `38`/`39`/`40` drivers + the pair-normalisation and replay-ratio runs |
| §3 pair density | `55_pair_stats.py` |
| §3 code structure | `56_code_structure.py` |
| bootstrap intervals | `60_bootstrap.py` |
| `tab:di` mechanism paragraph | `41_di_mechanism.py` |
| `fig:framework` | TikZ inside `main.tex` |
| `fig:forgetting` | `15_export_tables.py` → `plot_forgetting.R` |
| `fig:tsne` | `18_tsne_codes.py` → `plot_tsne.R` |
| `fig:objective` | `45_plot_objective.R` |
| tie sensitivity | `20_tie_robustness.py`, `31_tie_ci.py` |
| reproduction manifests | `50_export_repro_materials.py` |
| number reconciliation | `32_reconcile_numbers.py` |

## Notes

- `13_continual.py` is the only training entry point; every table row is a
  configuration of it. The exact commands are in `../README.md` §5 and in the
  `*.ps1` drivers.
- `--export-codes PATH` dumps the exact final ±1 codes; the tie-aware table is
  computed from those dumps, not from re-training.
- `32_reconcile_numbers.py` reports exact-literal misses; rounded or derived
  values (e.g. `1.45e4`, tie-column differences, MiB conversions) are expected
  flags and are backed by `55_pair_stats.py` / `56_code_structure.py`.
- `common.py` centralises paths and IO. Seeds are per-runner `--seed`
  arguments (not centralised).
- `refine-logs/` (released in this repository) holds the run logs and JSONL
  results that the aggregation, reconciliation and plotting scripts read.
