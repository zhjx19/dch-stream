# M16 (review v3, R2-M1/R3-M4): sample buffer versus prototype memory inside ONE
# common skeleton (the task-expert probe), at equal bytes.
#
# The paper already compares sample replay (ER) with prototypes inside the
# sequential skeleton, and tab:memory gives the equal-byte control. This adds the
# same differential inside the task-expert skeleton: `--replay-dist samples`
# stores up to --n-proto raw per-sample features per class (same bytes as the
# k=n_proto centroid bank) and replays them identically, so the only difference
# between the two arms is the memory representation.
#
# Logs: refine-logs/m16_ter_samples_<ds>.log; queue: m16_queue.log.
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
$py   = "$root\.venv\Scripts\python.exe"
Set-Location $root

$jobs = @(
  @{ tag = "ter_samples_mir";  arg = @("code\22_restart_probe.py", "--dataset", "mir",  "--bits", "64",  "--n-tasks", "6",  "--replay-dist", "samples", "--n-proto", "10", "--seeds", "0", "1", "2") },
  @{ tag = "ter_samples_coco"; arg = @("code\22_restart_probe.py", "--dataset", "coco", "--bits", "128", "--n-tasks", "10", "--replay-dist", "samples", "--n-proto", "10", "--seeds", "0", "1", "2") },
  @{ tag = "ter_samples_ecom"; arg = @("code\22_restart_probe.py", "--dataset", "ecom", "--hash-head", "logits", "--n-tasks", "20", "--epochs", "300", "--replay-ratio", "4.0", "--lam-rank", "0.0", "--text-field", "cn_name", "--replay-dist", "samples", "--n-proto", "10", "--seeds", "0", "1", "2") }
)

$qlog = "$root\refine-logs\m16_queue.log"
"queue starting at $(Get-Date -Format HH:mm:ss)" | Set-Content $qlog
foreach ($j in $jobs) {
  "start $($j.tag) at $(Get-Date -Format HH:mm:ss)" | Add-Content $qlog
  & $py @($j.arg) *> "$root\refine-logs\m16_$($j.tag).log"
  "done $($j.tag) at $(Get-Date -Format HH:mm:ss)" | Add-Content $qlog
}
"m16 queue done at $(Get-Date -Format HH:mm:ss)" | Add-Content $qlog
Write-Host "m16 queue done"
