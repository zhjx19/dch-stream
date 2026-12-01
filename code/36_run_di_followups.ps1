# M8: DI follow-ups requested by the 2026-09-25 self-check
# (paper/review_di_section.md, findings MAJ-4 "mechanism untested" and MIN-1
# "no per-sample replay baseline on the DI stream").
#
# Every run mirrors the canonical DI `ours` configuration of 23_run_m4_m5.ps1
# (ecom_di, di protocol, 200-bit class code, logits head, 100 epochs/task,
# lam_rank 0, cn_name text cache, seeds 0-2) and changes exactly one knob:
#
#   multi-r6   : k=10 bank, replay ratio 6.0   -> 3x the per-anchor signal of r2
#   multi-r20  : k=10 bank, replay ratio 20.0  -> per-anchor signal equal to k=1@2
#   er         : uncapped per-sample reservoir + episode replay (ratio 2.0)
#   icarl10    : iCaRL, reservoir capped at 10/class (= the 7.81 MB equal-memory
#                control of tab:memory), ratio 2.0
#
# Prediction under the "sampler dilution" account in the paper: accuracy
# recovers monotonically with the per-anchor signal, i.e. r20 >= r6 >= r2.
param([int[]]$Seeds = @(0,1,2))
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
$py   = "$root\.venv\Scripts\python.exe"
Set-Location $root

$common = @(
  "code\13_continual.py", "--dataset", "ecom_di", "--protocol", "di",
  "--bits", "200", "--hash-head", "logits", "--epochs-per-task", "100",
  "--lam-rank", "0.0", "--text-field", "cn_name"
)

foreach ($s in $Seeds) {
  $tag = "m8_di_multi-r6_s$s"
  Write-Host "=== $tag ==="
  & $py @common --method ours --replay-ratio 6.0 `
      --replay-dist multi --n-proto 10 --seed $s *> "refine-logs\$tag.log"
  Get-Content "refine-logs\$tag.log" -Tail 2 | Write-Host
}
Write-Host "--- pass 1 (multi r6) done ---"

foreach ($s in $Seeds) {
  $tag = "m8_di_er_s$s"
  Write-Host "=== $tag ==="
  & $py @common --method er --replay-ratio 2.0 --seed $s *> "refine-logs\$tag.log"
  Get-Content "refine-logs\$tag.log" -Tail 2 | Write-Host
}
Write-Host "--- pass 2 (er) done ---"

foreach ($s in $Seeds) {
  $tag = "m8_di_icarl10_s$s"
  Write-Host "=== $tag ==="
  & $py @common --method icarl --replay-ratio 2.0 --replay-buffer 10 `
      --seed $s *> "refine-logs\$tag.log"
  Get-Content "refine-logs\$tag.log" -Tail 2 | Write-Host
}
Write-Host "--- pass 3 (icarl10) done ---"

# Most expensive pass last: 10x the replay draws of the r2 runs, so it is timed
# on seed 0 first and the log's per-task elapsed line is printed for the record.
foreach ($s in $Seeds) {
  $tag = "m8_di_multi-r20_s$s"
  Write-Host "=== $tag ==="
  & $py @common --method ours --replay-ratio 20.0 `
      --replay-dist multi --n-proto 10 --seed $s *> "refine-logs\$tag.log"
  Get-Content "refine-logs\$tag.log" -Tail 2 | Write-Host
}
Write-Host "M8 DI follow-ups done"

