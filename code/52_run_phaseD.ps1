# review-v4 Phase D experiments (all ECOM CI, canonical class-code config).
#  D1: "+ quantisation only" row for tab:loss (lam_rank 0, lam_bal 0, lam_quant 1)
#  D2: positive-pair reweighting control (M2) - does upweighting the ~1/|C| positive
#      pairs rescue the class code, or is the collapse structural?
# Appends to refine-logs/continual.jsonl; progress in refine-logs/r4_phaseD.log.
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
$py   = "$root\.venv\Scripts\python.exe"
Set-Location $root
$LOG  = "refine-logs\r4_phaseD.log"
$BASE = @("--dataset","ecom","--encoder","chineseclip","--text-field","cn_name",
          "--protocol","ci","--bits","200","--hash-head","logits","--n-tasks","20",
          "--epochs-per-task","300","--replay-ratio","4","--sem-loss","bce",
          "--method","ours","--replay-dist","multi","--n-proto","10")

$runs = @(
  # D1: quantisation term alone (pair/balance disabled)
  @{ name="quant";  extra=@("--lam-rank","0","--lam-quant","1"); seeds=@(0,1,2) },
  # D2: pair loss with positive-pair upweighting (baseline unweighted pair = 0.467)
  @{ name="pairpos20";  extra=@("--lam-rank","1","--pair-pos-weight","20");  seeds=@(0,1,2) },
  @{ name="pairpos200"; extra=@("--lam-rank","1","--pair-pos-weight","200"); seeds=@(0,1,2) }
)

Add-Content $LOG ("[{0}] Phase D start" -f (Get-Date -Format "HH:mm:ss"))
foreach ($r in $runs) {
  foreach ($s in $r.seeds) {
    $tag = "{0}_s{1}" -f $r.name, $s
    $out = "refine-logs\r4_loss_$tag.log"
    Add-Content $LOG ("[{0}] run {1}" -f (Get-Date -Format "HH:mm:ss"), $tag)
    & $py code\13_continual.py @BASE @($r.extra) --seed $s *> $out
    $last = (Get-Content $out -Tail 2) -join " | "
    Add-Content $LOG ("[{0}] done {1} exit={2} :: {3}" -f (Get-Date -Format "HH:mm:ss"), $tag, $LASTEXITCODE, $last)
  }
}
Add-Content $LOG ("[{0}] [ALL DONE]" -f (Get-Date -Format "HH:mm:ss"))
