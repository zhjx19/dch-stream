# review-v4 Phase D2b - positive-pair weight sweep + code export (for the
# code-structure check). ECOM CI, canonical class-code config, pair loss on.
# w=200 re-run only to export codes (value dedups against the existing 3 rows).
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
$py   = "$root\.venv\Scripts\python.exe"
Set-Location $root
$LOG  = "refine-logs\r4_phaseD_sweep.log"
$CODES = "refine-logs\r4_codes"
New-Item -ItemType Directory -Force -Path $CODES | Out-Null
$BASE = @("--dataset","ecom","--encoder","chineseclip","--text-field","cn_name",
          "--protocol","ci","--bits","200","--hash-head","logits","--n-tasks","20",
          "--epochs-per-task","300","--replay-ratio","4","--sem-loss","bce",
          "--method","ours","--replay-dist","multi","--n-proto","10","--lam-rank","1")

$jobsr = @(
  @{ w=5;   seeds=@(0,1) },
  @{ w=50;  seeds=@(0,1) },
  @{ w=200; seeds=@(0,1,2) },
  @{ w=500; seeds=@(0,1) }
)

Add-Content $LOG ("[{0}] sweep start" -f (Get-Date -Format "HH:mm:ss"))
foreach ($j in $jobsr) {
  foreach ($s in $j.seeds) {
    $name = "pairpos$($j.w)_s$s"
    $out  = "refine-logs\r4_loss_$name.log"
    $npz  = "$CODES\pairpos$($j.w)_seed$s.npz"
    $ok = $false
    for ($try = 1; $try -le 2 -and -not $ok; $try++) {
      Add-Content $LOG ("[{0}] run {1} try {2}" -f (Get-Date -Format "HH:mm:ss"), $name, $try)
      & $py code\13_continual.py @BASE @("--pair-pos-weight", "$($j.w)") --seed $s --export-codes $npz *> $out
      $ok = ($LASTEXITCODE -eq 0)
      $last = (Get-Content $out -Tail 2) -join " | "
      Add-Content $LOG ("[{0}] done {1} try {2} exit={3} :: {4}" -f (Get-Date -Format "HH:mm:ss"), $name, $try, $LASTEXITCODE, $last)
      if (-not $ok) { Start-Sleep -Seconds 20 }
    }
  }
}
Add-Content $LOG ("[{0}] [ALL DONE]" -f (Get-Date -Format "HH:mm:ss"))
