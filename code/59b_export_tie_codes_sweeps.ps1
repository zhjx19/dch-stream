# R5-03 (review v5, Phase B) - wave 2 (corrected): export the ECOM CI
# mechanism-sweep codes so tab:loss / tab:pairweight / tab:freeze can be
# re-scored under the tie-aware expected AP.
#
# BUGFIX: the first version omitted `--method ours`, so runs silently used the
# `seqft` default. BASE now mirrors code/52_run_phaseD.ps1 exactly.
# w=5/50/200/500 pair-weight codes already exist (refine-logs/r4_codes) and are
# copied into tie_codes by the caller, so only the missing configs are run here.
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
$py   = "$root\.venv\Scripts\python.exe"
Set-Location $root
$codes = "$root\data\processed\tie_codes"

$base = @("code\13_continual.py", "--dataset", "ecom", "--encoder", "chineseclip",
          "--text-field", "cn_name", "--protocol", "ci", "--bits", "200",
          "--hash-head", "logits", "--n-tasks", "20", "--epochs-per-task", "300",
          "--replay-ratio", "4", "--sem-loss", "bce",
          "--method", "ours", "--replay-dist", "multi", "--n-proto", "10")

$cfg = @(
  @{ tag = "ecom_loss_pair";         args = @("--lam-rank", "1");                                 seeds = @(0,1,2) },
  @{ tag = "ecom_loss_quant";        args = @("--lam-rank", "0", "--lam-quant", "1");            seeds = @(0,1,2) },
  @{ tag = "ecom_loss_pairbal";      args = @("--lam-rank", "1", "--lam-bal", "1");              seeds = @(0) },
  @{ tag = "ecom_loss_balonly";      args = @("--lam-rank", "0", "--lam-bal", "1");              seeds = @(0) },
  @{ tag = "ecom_loss_pairbalquant"; args = @("--lam-rank", "1", "--lam-bal", "1", "--lam-quant", "1"); seeds = @(0) },
  @{ tag = "ecom_pw20";              args = @("--lam-rank", "1", "--pair-pos-weight", "20");     seeds = @(0,1,2) },
  @{ tag = "ecom_freeze";            args = @("--lam-rank", "0", "--freeze-bits", "class");      seeds = @(0,1,2) }
)

foreach ($c in $cfg) {
  foreach ($s in $c.seeds) {
    $exp = "$codes\$($c.tag)_seed$s.npz"
    if (Test-Path $exp) { Write-Host "skip $($c.tag) seed $s (exists)"; continue }
    $log = "$root\refine-logs\tie_export_$($c.tag)_s$s.log"
    Write-Host "=== $($c.tag) seed $s ==="
    & $py @base @($c.args) --seed $s --export-codes $exp *> $log
    Write-Host ((Get-Content $log -Tail 2) -join " | ")
  }
}
Write-Host "TIE EXPORT WAVE 2 (CORRECTED) ALL DONE"
