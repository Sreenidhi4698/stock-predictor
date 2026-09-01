<#
    Corrects the Nexus Quant scheduled tasks.

    Run once, elevated. Modifying tasks in the Task Scheduler root folder
    requires administrator rights even when you own the task.

    What it changes and why
    ----------------------
    Nightly Update
      08:30 kept.         Verified empirically: at 02:05 IST the previous day's
                          NSE bar comes back from Yahoo with real volume but a
                          NULL close, and it was populated at 22:00 IST the
                          evening before. Yahoo nulls the bar during a settlement
                          pass around the US session boundary. 08:30 IST sits
                          safely past it.

                          Freshness buys nothing here anyway: the signal is 12-1
                          momentum over a 7-30 day horizon, so a bar landing 17
                          hours later does not change a ranking. Do not "improve"
                          this to an earlier time without re-testing the null.

      StartWhenAvailable  Was False: a run missed because the PC was off or
                          asleep was skipped entirely and never caught up. This
                          is the setting that lets data silently go stale.

      WakeToRun           Wake the machine for the run rather than skipping it.

      AllowStartIfOnBatteries / DontStopIfGoingOnBatteries
                          DisallowStartIfOnBatteries was True, another silent
                          skip on anything battery-powered.

      ExecutionTimeLimit  72h -> 4h. A hung job previously sat for three days.

    Weekly Optimizer
      Disabled.           optimize.py tunes XGBoost to minimise MAE on raw
                          returns, which drives the model toward predicting a
                          constant — and that model is no longer the ranking
                          engine. Re-enable only if the challenger model is
                          revived, and point it at rank IC first.
#>

$ErrorActionPreference = "Stop"

$principal = New-Object Security.Principal.WindowsPrincipal(
    [Security.Principal.WindowsIdentity]::GetCurrent())
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    Write-Warning "Not elevated. Right-click PowerShell and choose 'Run as administrator', then run this again."
    exit 1
}

Write-Host "`nUpdating 'Nexus Quant Nightly Update'..." -ForegroundColor Cyan
$trigger = New-ScheduledTaskTrigger -Daily -At "08:30"   # see header - do not change without testing
$settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -WakeToRun `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Hours 4) `
    -MultipleInstances IgnoreNew
Set-ScheduledTask -TaskName "Nexus Quant Nightly Update" -Trigger $trigger -Settings $settings | Out-Null
Write-Host "  done" -ForegroundColor Green

Write-Host "Disabling 'Nexus Quant Weekly Optimizer'..." -ForegroundColor Cyan
Disable-ScheduledTask -TaskName "Nexus Quant Weekly Optimizer" | Out-Null
Write-Host "  done" -ForegroundColor Green

# --- verify ---------------------------------------------------------------
Write-Host "`n--- Verification ---" -ForegroundColor Cyan
foreach ($name in @("Nexus Quant Nightly Update", "Nexus Quant Weekly Optimizer")) {
    $t  = Get-ScheduledTask -TaskName $name
    $ti = $t | Get-ScheduledTaskInfo
    $s  = $t.Settings
    Write-Host "`n$name"
    Write-Host ("  State            : " + $t.State)
    Write-Host ("  Next run         : " + $ti.NextRunTime)
    Write-Host ("  Start when avail : " + $s.StartWhenAvailable)
    Write-Host ("  Wake to run      : " + $s.WakeToRun)
    Write-Host ("  Skip on battery  : " + $s.DisallowStartIfOnBatteries)
    Write-Host ("  Time limit       : " + $s.ExecutionTimeLimit)
}
Write-Host "`nDone.`n" -ForegroundColor Green
