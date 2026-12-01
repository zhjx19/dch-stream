# R5-03 (review v5, Phase B): export the exact final codes of the ECOM CI
# baselines / memory arms so every ECOM comparison can be re-scored under the
# tie-aware expected AP (He et al., CVPR 2018). Serial on one GPU.
#   ours k=10, k=1(mean) and ER are already exported (ecom_k10_*, ecom_*, ecom_er_*).
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
$py   = "$root\.venv\Scripts\python.exe"
Set-Location $root
$codes = "$root\data\processed\tie_codes"

$base = @("code\13_continual.py", "--dataset", "ecom", "--bits", "200",
          "--hash-head", "logits", "--n-tasks", "20", "--epochs-per-task", "300",
          "--replay-ratio", "4.0", "--lam-rank", "0.0", "--text-field", "cn_name")

$cfg = @(
  @{ tag = "ecom_seqft";   args = @("--method", "seqft") },
  @{ tag = "ecom_ewc";     args = @("--method", "ewc") },
  @{ tag = "ecom_lwf";     args = @("--method", "lwf") },
  @{ tag = "ecom_icarl10"; args = @("--method", "icarl", "--replay-buffer", "10") },
  @{ tag = "ecom_icarl20"; args = @("--method", "icarl", "--replay-buffer", "20") },
  @{ tag = "ecom_der";     args = @("--method", "der", "--der-beta", "0.5") },
  @{ tag = "ecom_k5";      args = @("--method", "ours", "--replay-dist", "multi", "--n-proto", "5") },
  @{ tag = "ecom_k20";     args = @("--method", "ours", "--replay-dist", "multi", "--n-proto", "20") },
  @{ tag = "ecom_diag";    args = @("--method", "ours", "--replay-dist", "diag") }
)

foreach ($c in $cfg) {
  foreach ($s in 0, 1, 2) {
    $exp = "$codes\$($c.tag)_seed$s.npz"
    if (Test-Path $exp) { Write-Host "skip $($c.tag) seed $s (exists)"; continue }
    $log = "$root\refine-logs\tie_export_$($c.tag)_s$s.log"
    Write-Host "=== $($c.tag) seed $s ==="
    & $py @base @($c.args) --seed $s --export-codes $exp *> $log
    Write-Host ((Get-Content $log -Tail 2) -join " | ")
  }
}
Write-Host "TIE EXPORT ALL DONE"
