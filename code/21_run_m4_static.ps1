# M4: localise the "streaming beats joint training" gap on MIR/COCO.
# (a) retrain the static joint baseline with the *exact* streaming training
#     recipe (batch 512, hidden 2048, lam_quant=lam_bal=0) at 3 seeds, so the
#     only difference left vs `ours` is the task schedule;
# (b) step-count parity: joint at 300 and 600 epochs;
# (c) restart effect: replay-only fresh models, one per CI task boundary,
#     averaged afterwards (never trained sequentially) - if this matches the
#     streaming number, the gain is a restart/ensemble effect, not continual
#     learning.
# Appends to refine-logs/r010_static.jsonl (same schema as 07_static_hash).
param()
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
$py   = "$root\.venv\Scripts\python.exe"
Set-Location $root

# (a)+(b): static joint, streaming recipe, exact protocol epochs
foreach ($s in 0,1,2) {
  & $py code\07_static_hash.py --dataset mir  --bits 64  --epochs 300 --batch 512 --hidden 2048 --lam-quant 0 --lam-bal 0 --rank-loss mse --seed $s  *> "refine-logs\m4_mir_static_s$s.log"
  & $py code\07_static_hash.py --dataset coco --bits 128 --epochs 300 --batch 512 --hidden 2048 --lam-quant 0 --lam-bal 0 --rank-loss mse --seed $s  *> "refine-logs\m4_coco_static_s$s.log"
  & $py code\07_static_hash.py --dataset mir  --bits 64  --epochs 600 --batch 512 --hidden 2048 --lam-quant 0 --lam-bal 0 --rank-loss mse --seed $s  *> "refine-logs\m4_mir_static600_s$s.log"
  & $py code\07_static_hash.py --dataset coco --bits 128 --epochs 600 --batch 512 --hidden 2048 --lam-quant 0 --lam-bal 0 --rank-loss mse --seed $s  *> "refine-logs\m4_coco_static600_s$s.log"
}
Write-Host "static retrains done"
