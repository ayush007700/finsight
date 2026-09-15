# Tail a SageMaker training job: status changes + the log lines that matter.
# PowerShell, not Git Bash -- Git Bash rewrites the /aws/... log group name into a Windows path.
#   powershell -File scripts/aws/tail_training.ps1 -Job <job-name>
param([Parameter(Mandatory=$true)][string]$Job, [string]$Region = "ap-south-1")

# The log carries Unicode progress bars; without UTF-8 the AWS CLI (Python) dies with a charmap error.
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$lastStatus = ""; $seen = 0
$pattern = '^\[lengths\]|^\[params\]|''loss''|eval_loss|^\[train\]|^\[eval\]|^\[done\]|Traceback|Error|error:|CUDA out of memory|Successfully installed|exceed max_length'
while ($true) {
    $d = $null
    try { $d = aws sagemaker describe-training-job --training-job-name $Job --region $Region --output json 2>$null | ConvertFrom-Json } catch {}
    if (-not $d -or -not $d.TrainingJobStatus) { Start-Sleep -Seconds 30; continue }
    $st = "$($d.TrainingJobStatus)/$($d.SecondaryStatus)"
    if ($st -ne $lastStatus) { Write-Output "status: $st"; $lastStatus = $st }
    $ev = $null
    try { $ev = aws logs filter-log-events --log-group-name /aws/sagemaker/TrainingJobs --log-stream-name-prefix $Job --region $Region --output json 2>$null | ConvertFrom-Json } catch {}
    if ($ev -and $ev.events) {
        $lines = @($ev.events | ForEach-Object { $_.message } | Where-Object { $_ -match $pattern })
        if ($lines.Count -gt $seen) {
            $lines[$seen..($lines.Count - 1)] | ForEach-Object { Write-Output ($_.Substring(0, [Math]::Min(220, $_.Length))) }
            $seen = $lines.Count
        }
    }
    if ($d.TrainingJobStatus -in @("Completed", "Failed", "Stopped")) {
        Write-Output "failure: $($d.FailureReason)"
        Write-Output "billable seconds: $($d.BillableTimeInSeconds)"
        Write-Output "artifact: $($d.ModelArtifacts.S3ModelArtifacts)"
        break
    }
    Start-Sleep -Seconds 60
}
