# M9 (Phase-5 item 1): extend the EWC lambda sweep past 5e4 and log the
# penalty-activity diagnostic (base_loss vs ewc_term vs per-task drift).
#
# Config is byte-identical to the ECOM entry of code/19_run_cl_baselines.ps1;
# only --ewc-lambda (and --diag, logging-only) differ, so the new rows group
# with the published sweep in results_seeds.csv via code/16_aggregate_seeds.py.
# The published lambdas (500/5000/50000) are re-run once with --diag purely to
# get their ratio/drift lines: those duplicate (config, seed) rows are dropped
# by the aggregator's dedup, so no paper number changes.
# Logs: refine-logs/m9_<tag>.log(.err), queue progress: m9_queue.log.
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
$py   = "$root\.venv\Scripts\python.exe"
Set-Location $root

$base = @("code\13_continual.py",
          "--dataset","ecom","--bits","200","--hash-head","logits","--n-tasks","20",
          "--epochs-per-task","300","--replay-ratio","4.0","--lam-rank","0.0",
          "--text-field","cn_name")

$jobs = @()
# (1) sweep extension: lambda = 5e5 / 5e6 x seeds 0,1,2  (500 -> 5e6 = 4 orders)
foreach ($lam in @(500000, 5000000)) {
  foreach ($s in @(0,1,2)) {
    $jobs += @{ tag = "ewc_lam$lam`_s$s"
                args = $base + @("--method","ewc","--ewc-lambda","$lam",
                                 "--seed","$s","--diag") }
  }
}
# (2) diagnostic ladder at the published lambdas (seed 0) ...
foreach ($lam in @(500, 5000, 50000)) {
  $jobs += @{ tag = "diag_lam$lam`_s0"
              args = $base + @("--method","ewc","--ewc-lambda","$lam",
                               "--seed","0","--diag") }
}
# ... plus the seqft drift reference (no penalty at all)
$jobs += @{ tag = "diag_seqft_s0"
            args = $base + @("--method","seqft","--seed","0","--diag") }

$qlog = "$root\refine-logs\m9_queue.log"
"queue starting at $(Get-Date -Format HH:mm:ss)" | Set-Content $qlog
$i = 0
while ($i -lt $jobs.Count) {
  $end = [Math]::Min($i + 2, $jobs.Count - 1)
  $batch = $jobs[$i..$end]
  $ids = @()
  foreach ($j in $batch) {
    $log = "$root\refine-logs\m9_$($j.tag).log"
    "start $($j.tag) at $(Get-Date -Format HH:mm:ss)" | Add-Content $qlog
    $ids += (Start-Process -FilePath $py -ArgumentList $j.args `
              -RedirectStandardOutput $log -RedirectStandardError "$log.err" `
              -NoNewWindow -PassThru).Id
  }
  foreach ($id in $ids) { Wait-Process -Id $id -ErrorAction SilentlyContinue }
  "batch done: $((($batch | ForEach-Object { $_.tag }) -join ', ')) at $(Get-Date -Format HH:mm:ss)" | Add-Content $qlog
  $i = $end + 1
}
"M9 queue done at $(Get-Date -Format HH:mm:ss)" | Add-Content $qlog
Write-Host "M9 queue done"