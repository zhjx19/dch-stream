# M11 (review v2, approved follow-ups): three cheap experiments.
#
# (1) COCO static 16/32/64 bits re-run under the *tabulated* static config
#     (hidden 2048, batch 512, lr 1e-3, wd 1e-4, lam_rank/sem 1, lam_bal/quant 0,
#     rank_loss mse, 300 epochs) so the code-length trend in Sec. "Are frozen
#     features enough?" is measured on the same recipe as the 0.690 in
#     tab:baselines / tab:ci (review R1-m3).
# (2) Unsupervised hashing baselines on ECOM at the class-code bit budget
#     (200 bits) so the supervised class code is length-matched (review R1-M4).
# (3) Domain-incremental mechanism probe (review R2-M5): are the k=10 centroids
#     more studio-specific than the class mean?
#
# Logs: refine-logs/m11_*.log, queue: refine-logs/m11_queue.log.
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
$py   = "$root\.venv\Scripts\python.exe"
Set-Location $root

$qlog = "$root\refine-logs\m11_queue.log"
"queue starting at $(Get-Date -Format HH:mm:ss)" | Set-Content $qlog

# (1) COCO 16/32/64 bits, 3 seeds (one invocation per seed, appends to r010_static.jsonl)
foreach ($s in 0, 1, 2) {
  "start coco_bits_s$s at $(Get-Date -Format HH:mm:ss)" | Add-Content $qlog
  & $py code\07_static_hash.py --dataset coco --encoder clip_vitb16 --bits 16 32 64 `
      --epochs 300 --hidden 2048 --batch 512 --lr 0.001 --wd 0.0001 `
      --lam-sem 1.0 --lam-rank 1.0 --lam-quant 0.0 --lam-bal 0.0 `
      --rank-loss mse --sem-loss bce --tau 0.07 --seed $s `
      *> "$root\refine-logs\m11_coco_bits_s$s.log"
}
"coco bits done at $(Get-Date -Format HH:mm:ss)" | Add-Content $qlog

# (2) ECOM unsupervised baselines at 200 bits
"start ecom_unsup200 at $(Get-Date -Format HH:mm:ss)" | Add-Content $qlog
& $py code\12_hash_baselines.py --dataset ecom --bits 200 `
    *> "$root\refine-logs\m11_ecom_unsup200.log"
"ecom unsup done at $(Get-Date -Format HH:mm:ss)" | Add-Content $qlog

# (3) DI inversion mechanism probe
"start di_mechanism at $(Get-Date -Format HH:mm:ss)" | Add-Content $qlog
& $py code\41_di_mechanism.py *> "$root\refine-logs\m11_di_mechanism.log"
"di mechanism done at $(Get-Date -Format HH:mm:ss)" | Add-Content $qlog

"m11 queue done at $(Get-Date -Format HH:mm:ss)" | Add-Content $qlog
Write-Host "m11 queue done"
