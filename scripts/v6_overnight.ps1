# Overnight run of the model v6 input test (model/run_v6_inputs.py) on a Windows PC.
#
#   powershell -ExecutionPolicy Bypass -File scripts\v6_overnight.ps1            # from a tandem-model clone
#   powershell -ExecutionPolicy Bypass -File v6_overnight.ps1 -Root C:\tandem      # or anywhere: clones into -Root
#
# What it does, in order (safe to run again; it resumes):
#   1. gets tandem-data and tandem-model (branch feat/v6-inputs) side by side under -Root, or updates them
#   2. makes tandem-model\.venv (Python 3.12, via uv if installed, else the py launcher) with requirements-v2.txt
#   3. runs the new tests, then the full test; the log goes to tandem-model\model\output\v6_overnight.log
#   4. keeps the PC awake while it runs (no setting is changed; Windows may sleep again once it ends)
#   5. at the end, commits the report (model/output/v6_inputs_report.md + summary json) to the branch and pushes
#      it, if this PC can push; otherwise the report stays in model\output
param([string]$Root = "")

$ErrorActionPreference = "Stop"
if (-not $Root) {
    $here = Split-Path -Parent $PSScriptRoot
    if (Test-Path (Join-Path $here "model\run_v6_inputs.py")) { $Root = Split-Path -Parent $here } else { $Root = (Get-Location).Path }
}
New-Item -ItemType Directory -Force $Root | Out-Null
Set-Location $Root
Write-Host "Working in $Root"

# 1. the two repos
if (Test-Path "tandem-data\.git") { git -C tandem-data pull --ff-only } else { git clone https://github.com/alexxu2027/tandem-data.git }
if (-not (Test-Path "tandem-model\.git")) { git clone https://github.com/alexxu2027/tandem-model.git }
git -C tandem-model fetch origin
git -C tandem-model switch feat/v6-inputs
git -C tandem-model pull --ff-only origin feat/v6-inputs
Set-Location tandem-model

# 2. Python
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    if (Get-Command uv -ErrorAction SilentlyContinue) { uv venv -p 3.12 .venv } else { py -3.12 -m venv .venv }
}
if (Get-Command uv -ErrorAction SilentlyContinue) { uv pip install -p .venv -r requirements-v2.txt }
else { .venv\Scripts\python.exe -m pip install -q -r requirements-v2.txt }

# 4. stay awake while this window runs (ES_CONTINUOUS | ES_SYSTEM_REQUIRED); ends with the script
Add-Type -Namespace Tandem -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[Tandem.Power]::SetThreadExecutionState(2147483649) | Out-Null   # 0x80000001, in decimal: PowerShell 5.1 reads the hex as negative

# 3. tests, then the run
New-Item -ItemType Directory -Force "model\output" | Out-Null
$log = "model\output\v6_overnight.log"
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests\test_v6_inputs.py tests\test_v4_gbt.py
if ($LASTEXITCODE -ne 0) { Write-Host "Tests failed; not starting the run."; exit 1 }
$start = Get-Date
Write-Host "Started $start. Progress: $log"
# through cmd, so Python's warnings on stderr can't stop Windows PowerShell 5.1
$ErrorActionPreference = "Continue"
cmd /c ".venv\Scripts\python.exe -u model\run_v6_inputs.py 2>&1" | Tee-Object -FilePath $log
$ok = $LASTEXITCODE -eq 0
Write-Host ("Finished after {0:N1} hours" -f ((Get-Date) - $start).TotalHours)

# 5. share the report
if ($ok -and (Test-Path "model\output\v6_inputs_report.md")) {
    git add -f model/output/v6_inputs_report.md model/output/v6_inputs_summary.json $log
    git commit -m "Model v6 input test: results from the overnight run"
    git push origin feat/v6-inputs
    if ($LASTEXITCODE -ne 0) { Write-Host "Couldn't push; the report is in model\output\v6_inputs_report.md" }
}
[Tandem.Power]::SetThreadExecutionState(2147483648) | Out-Null   # 0x80000000
