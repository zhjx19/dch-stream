# M1: continual-learning baselines on the frozen features (3 seeds x 3 benchmarks).
# All runs use the *same* task splits/hyperparameters as `ours` in Table CI so the
# comparison is apples-to-apples.  Logged to refine-logs/continual.jsonl.
param([int[]]$Seeds = @(0,1,2), [string[]]$Only = @(), [string[]]$Ds = @())
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
$py   = "$root\.venv\Scripts\python.exe"
Set-Location $root
$cfg = @(
  @{ ds = "mir";  bits = 64;  head = "mlp";    rr = 2.0; lr = 1.0; tf = $null },
  @{ ds = "coco"; bits = 128; head = "mlp";    rr = 2.0; lr = 1.0; tf = $null },
  @{ ds = "ecom"; bits = 200; head = "logits"; rr = 4.0; lr = 0.0; tf = "cn_name" }
)
# lr = lam_rank: the class-code head disables the pair loss (paper Sec. Method);
# multi-label heads keep the DCMH-style pair loss. Baselines must use the SAME
# loss family as `ours` on each benchmark so the comparison isolates the memory.
$methods = @("ewc", "lwf", "er", "icarl")
foreach ($c in $cfg) {
  if ($Ds.Count -gt 0 -and $Ds -notcontains $c.ds) { continue }
  foreach ($m in $methods) {
    if ($Only.Count -gt 0 -and $Only -notcontains $m) { continue }
    foreach ($s in $Seeds) {
      $tag = "{0}-{1}-s{2}" -f $c.ds, $m, $s
      $log = "$root\refine-logs\m1_$tag.log"
      # ECOM must use the class-code loss family + text cache (paper Sec. Method):
      # lam_rank 0 and text_field cn_name. Without them the code collapses.
      $tfarg = @()
      if ($c.tf) { $tfarg = @("--text-field", $c.tf) }
      Write-Host "=== $tag ==="
      & $py code\13_continual.py --dataset $c.ds --method $m `
        --bits $c.bits --hash-head $c.head --n-tasks $(if($c.ds -eq "mir"){6}elseif($c.ds -eq "coco"){10}else{20}) `
        --epochs-per-task 300 --replay-ratio $c.rr --lam-rank $c.lr $tfarg --seed $s *> $log
      $last = Get-Content $log -Tail 3
      Write-Host ($last -join " | ")
    }
  }
}
Write-Host "ALL DONE"
