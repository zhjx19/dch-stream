# M10b (Phase-5 item 2 follow-up): DER dark-term (beta) sensitivity.
#
# code/39_run_der.ps1 ran DER at the published beta = 0.5 on all three
# benchmarks. It collapsed ECOM to 0.266 (F 0.006) while staying within seed
# noise of ER on MIR/COCO. Before writing that up we apply the same standard the
# EWC lambda ladder applied to EWC ("the collapse is not under-tuning"): sweep
# the dark-term weight down on the class-code benchmark and add one smaller-beta
# point on the multi-label benchmarks.
#
# Configs are byte-identical to code/39_run_der.ps1 (same frozen features, same
# task splits, same 300-epoch budget, same replay ratio); only --der-beta
# differs. Logs: refine-logs/m10b_der_<ds>_b<beta>_s<seed>.log(.err), queue:
# refine-logs/m10b_queue.log.
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
$py   = "$root\.venv\Scripts\python.exe"
Set-Location $root

$cfg = @(
  @{ ds = "ecom"; bits = 200; head = "logits"; rr = 4.0; lr = 0.0; tf = "cn_name"; nt = 20; betas = @(0.01, 0.1) },
  @{ ds = "mir";  bits = 64;  head = "mlp";    rr = 2.0; lr = 1.0; tf = $null;     nt = 6;  betas = @(0.1) },
  @{ ds = "coco"; bits = 128; head = "mlp";    rr = 2.0; lr = 1.0; tf = $null;     nt = 10; betas = @(0.1) }
)

$jobs = @()
foreach ($c in $cfg) {
  foreach ($b in $c.betas) {
    foreach ($s in @(0, 1, 2)) {
      $tfarg = @()
      if ($c.tf) { $tfarg = @("--text-field", $c.tf) }
      $btag = ($b.ToString() -replace '\.', '')
      $tag = "der_$($c.ds)_b$($btag)_s$s"
      $arg = @("code\13_continual.py", "--dataset", $c.ds, "--method", "der",
               "--bits", "$($c.bits)", "--hash-head", $c.head,
               "--n-tasks", "$($c.nt)",
               "--epochs-per-task", "300", "--replay-ratio", "$($c.rr)",
               "--lam-rank", "$($c.lr)", "--der-beta", "$b") + $tfarg +
             @("--seed", "$s")
      $jobs += @{ tag = $tag; arg = $arg; log = "$root\refine-logs\m10b_$tag.log" }
    }
  }
}

$qlog = "$root\refine-logs\m10b_queue.log"
"queue starting at $(Get-Date -Format HH:mm:ss), $($jobs.Count) jobs" | Set-Content $qlog
$i = 0
while ($i -lt $jobs.Count) {
  $end = [Math]::Min($i + 2, $jobs.Count - 1)
  $batch = $jobs[$i..$end]
  $ids = @()
  foreach ($j in $batch) {
    "start $($j.tag) at $(Get-Date -Format HH:mm:ss)" | Add-Content $qlog
    $ids += (Start-Process -FilePath $py -ArgumentList $j.arg `
              -RedirectStandardOutput $j.log -RedirectStandardError "$($j.log).err" `
              -NoNewWindow -PassThru).Id
  }
  foreach ($id in $ids) { Wait-Process -Id $id -ErrorAction SilentlyContinue }
  "batch done at $(Get-Date -Format HH:mm:ss)" | Add-Content $qlog
  $i += 3
}
"m10b queue done at $(Get-Date -Format HH:mm:ss)" | Add-Content $qlog
Write-Host "m10b queue done"
