# M6: ECOM DI multi-prototype replay (replay-dist multi, n-proto 10), 3 seeds.
# Same canonical config as 23_run_m4_m5.ps1 M5a ours row, plus multi-proto replay.
param()
$root = Split-Path -Parent $PSScriptRoot
$py   = "$root\.venv\Scripts\python.exe"
Set-Location $root
foreach ($s in 0,1,2) {
  & $py code\13_continual.py --dataset ecom_di --protocol di --method ours `
      --bits 200 --hash-head logits --epochs-per-task 100 --replay-ratio 2.0 `
      --lam-rank 0.0 --text-field cn_name `
      --replay-dist multi --n-proto 10 `
      --seed $s *> "refine-logs\m6_di_multi_s$s.log"
  Write-Host "seed $s done"
}
Write-Host "M6 DI multi-proto done"
