# M15 (review v3, R1-M3): complete the prototype-count sweep on the multi-label
# benchmarks. The k sweep in Table tab:replay is ECOM-only, yet the Method claims
# k=10 is "neutral" on MIR/COCO. This runs k = 1 (single mean), 5 and 20 at the
# headline configuration (mir 64-bit, coco 128-bit, mlp head, 300 epochs,
# replay ratio 2, lam_rank 1); k = 10 already exists for both benchmarks.
# Logs: refine-logs/m15_k_<ds>_k<k>_s<seed>.log, queue: m15_queue.log.
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
$py   = "$root\.venv\Scripts\python.exe"
Set-Location $root

$cfg = @(
  @{ ds = "mir";  bits = 64;  nt = 6;  ks = @(1, 5, 20) },
  @{ ds = "coco"; bits = 128; nt = 10; ks = @(1, 5, 20) }
)

$jobs = @()
foreach ($c in $cfg) {
  foreach ($k in $c.ks) {
    foreach ($s in @(0, 1, 2)) {
      if ($k -eq 1) {
        $rd = @("--replay-dist", "none")
      } else {
        $rd = @("--replay-dist", "multi", "--n-proto", "$k")
      }
      $tag = "k_$($c.ds)_k$k`_s$s"
      $arg = @("code\13_continual.py", "--dataset", $c.ds, "--method", "ours",
               "--bits", "$($c.bits)", "--hash-head", "mlp",
               "--n-tasks", "$($c.nt)", "--epochs-per-task", "300",
               "--replay-ratio", "2.0", "--lam-rank", "1.0") + $rd +
             @("--seed", "$s")
      $jobs += @{ tag = $tag; arg = $arg; log = "$root\refine-logs\m15_$tag.log" }
    }
  }
}

$qlog = "$root\refine-logs\m15_queue.log"
"queue starting at $(Get-Date -Format HH:mm:ss), $($jobs.Count) jobs" | Set-Content $qlog
$i = 0
while ($i -lt $jobs.Count) {
  $end = [Math]::Min($i + 3, $jobs.Count - 1)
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
  $i += 4
}
"m15 queue done at $(Get-Date -Format HH:mm:ss)" | Add-Content $qlog
Write-Host "m15 queue done"
