# M4(b) step-parity: joint training with the streaming recipe at the *exact*
# epochs the streaming schedule spends, plus a 2x control. 3 seeds.
param()
$root = Split-Path -Parent $PSScriptRoot
$py   = "$root\.venv\Scripts\python.exe"
Set-Location $root
foreach ($s in 0,1,2) {
  & $py code\07_static_hash.py --dataset mir  --bits 64  --epochs 300 --batch 512 --hidden 2048 --lam-quant 0 --lam-bal 0 --rank-loss mse --seed $s *> "refine-logs\m4_mir_static_s$s.log"
  & $py code\07_static_hash.py --dataset coco --bits 128 --epochs 300 --batch 512 --hidden 2048 --lam-quant 0 --lam-bal 0 --rank-loss mse --seed $s *> "refine-logs\m4_coco_static_s$s.log"
  & $py code\07_static_hash.py --dataset mir  --bits 64  --epochs 600 --batch 512 --hidden 2048 --lam-quant 0 --lam-bal 0 --rank-loss mse --seed $s *> "refine-logs\m4_mir_static600_s$s.log"
  & $py code\07_static_hash.py --dataset coco --bits 128 --epochs 600 --batch 512 --hidden 2048 --lam-quant 0 --lam-bal 0 --rank-loss mse --seed $s *> "refine-logs\m4_coco_static600_s$s.log"
}
Write-Host "M4(b) static retrains done"

# M4(c) restart probe: task-local fresh models + replay (coco, mir)
foreach ($s in 0,1,2) {
  & $py code\22_restart_probe.py --dataset coco --bits 128 --n-tasks 10 --seeds $s *> "refine-logs\m4_restart_coco_s$s.log"
  & $py code\22_restart_probe.py --dataset mir  --bits 64  --n-tasks 6  --seeds $s *> "refine-logs\m4_restart_mir_s$s.log"
}
Write-Host "M4(c) restart probes done"

# M5a: ECOM DI ours with per-domain trajectories (fills the tab:di "---" cell)
foreach ($s in 0,1,2) {
  & $py code\13_continual.py --dataset ecom_di --protocol di --method ours `
      --bits 200 --hash-head logits --epochs-per-task 100 --replay-ratio 2.0 `
      --lam-rank 0.0 --text-field cn_name `
      --seed $s *> "refine-logs\m5_di_ours_s$s.log"
  & $py code\13_continual.py --dataset ecom_di --protocol di --method seqft `
      --bits 200 --hash-head logits --epochs-per-task 100 --replay-ratio 1.0 `
      --lam-rank 0.0 --text-field cn_name `
      --seed $s *> "refine-logs\m5_di_seqft_s$s.log"
}
Write-Host "M5a DI ours + seqft done"

# M5b: ablation seed top-up - variants already have seeds 0,1,2 in
# continual.jsonl; re-aggregation only (code/16_aggregate_seeds.py).
Write-Host "M5b: no extra runs needed; re-run 16_aggregate_seeds.py"

