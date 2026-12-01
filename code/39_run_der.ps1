# M10 (Phase-5 item 2): DER = ER + dark-logit matching (buzzega2020der) on the
# same frozen features, same protocol, same seeds as the ER column of tab:ci.
# Config is byte-identical to code/19_run_cl_baselines.ps1 (per-benchmark
# entry), only --method der differs; --der-beta keeps its default 0.5.
# Logs: refine-logs/m10_der_<ds>_s<seed>.log(.err), queue: m10_queue.log.
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
$py   = "$root\.venv\Scripts\python.exe"
Set-Location $root

$cfg = @(
  @{ ds = "mir";  bits = 64;  head = "mlp";    rr = 2.0; lr = 1.0; tf = $null; nt = 6 },
  @{ ds = "coco"; bits = 128; head = "mlp";    rr = 2.0; lr = 1.0; tf = $null; nt = 10 },
  @{ ds = "ecom"; bits = 200; head = "logits"; rr = 4.0; lr = 0.0; tf = "cn_name"; nt = 20 }
)

$qlog = "$root\refine-logs\m10_queue.log"
"queue starting at $(Get-Date -Format HH:mm:ss)" | Set-Content $qlog
foreach ($c in $cfg) {
  $ids = @()
  foreach ($s in @(0, 1, 2)) {
    $tfarg = @()
    if ($c.tf) { $tfarg = @("--text-field", $c.tf) }
    $tag = "der_$($c.ds)_s$s"
    $log = "$root\refine-logs\m10_$tag.log"
    "start $tag at $(Get-Date -Format HH:mm:ss)" | Add-Content $qlog
    $arg = @("code\13_continual.py", "--dataset", $c.ds, "--method", "der",
             "--bits", "$($c.bits)", "--hash-head", $c.head, "--n-tasks", "$($c.nt)",
             "--epochs-per-task", "300", "--replay-ratio", "$($c.rr)",
             "--lam-rank", "$($c.lr)") + $tfarg + @("--seed", "$s")
    $ids += (Start-Process -FilePath $py -ArgumentList $arg `
              -RedirectStandardOutput $log -RedirectStandardError "$log.err" `
              -NoNewWindow -PassThru).Id
  }
  foreach ($id in $ids) { Wait-Process -Id $id -ErrorAction SilentlyContinue }
  "batch done: $($c.ds) at $(Get-Date -Format HH:mm:ss)" | Add-Content $qlog
}
"M10 queue done at $(Get-Date -Format HH:mm:ss)" | Add-Content $qlog
Write-Host "M10 queue done"