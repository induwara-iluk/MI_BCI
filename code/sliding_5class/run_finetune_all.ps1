# Fine-tune the 5-class weights for all 9 subjects x 3 seeds: 3 parallel processes x 4 threads, 3 subjects each.
# Logs: MI_BCI/results/tcformer_5class/results/rest5/weights_ft/logs/job<k>.log
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$logs = Join-Path $here "..\..\results\tcformer_5class\results\rest5\weights_ft\logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$groups = @(@(1, 4, 7), @(2, 5, 8), @(3, 6, 9))
$k = 0
foreach ($g in $groups) {
    $k++
    $argList = @("finetune_5class.py", "--subject") + ($g | ForEach-Object { "$_" }) + @("--epochs", "8", "--per-class", "500", "--threads", "4")
    Start-Process -FilePath "python" -ArgumentList $argList -WorkingDirectory $here -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $logs "job$k.log") -RedirectStandardError (Join-Path $logs "job$k.err")
    Write-Host "started job $k : subjects $($g -join ' ')"
}
