# ==================================================================================================
# Project : Seeing and Steering Stringing (FFF stringing: CNN, Double DQN, Q-learning and VISOR)
# File    : run_all.ps1
# Author  : Jaswanthi Vijayakumar
# Course  : ENGR_O 501 Deep and Reinforcement Learning, University of British Columbia Okanagan
# Purpose : Run the whole pipeline on Windows (CNN training on the GPU, then RL, VISOR, comparison, report, slides).
# Usage   : powershell -ExecutionPolicy Bypass -File run_all.ps1
# ==================================================================================================
# Runs the whole project on Windows. The GPU is used fully: three CNN training workers run at the same time.
# Usage (PowerShell, from this folder):  powershell -ExecutionPolicy Bypass -File run_all.ps1
# Takes about 50-60 min on an RTX 3060 (CNN repeat 0 ~16 min, repeat 1 ~13 min, leakage ~5, final models ~5, RL ~6,
# report and slides ~1). WARNING: it retrains everything and overwrites 03_Results, 04_Report, 05_Presentation and the
# README results; GPU training is not bit-for-bit reproducible, so the numbers will shift slightly.
param([string]$PythonEnv = '')
Set-Location $PSScriptRoot
if (-not $PythonEnv) { $PythonEnv = if ($env:STRINGING_PYTHON_ENV) { $env:STRINGING_PYTHON_ENV } else { Join-Path $env:USERPROFILE 'stringing_env' } }
$py = Join-Path $PythonEnv 'Scripts\python.exe'
if (-not (Test-Path $py)) { Write-Error "No Python at $py. Create a venv and: pip install -r requirements.txt"; exit 1 }
$env:PYTHONUTF8 = '1'
$logs = Join-Path (Split-Path $PSScriptRoot) '03_Results\cnn\logs'
New-Item -ItemType Directory -Force $logs | Out-Null
$parts = Join-Path (Split-Path $PSScriptRoot) '03_Results\cnn\parts'
if (Test-Path $parts) { Remove-Item $parts -Recurse -Force }      # fresh run: no stale CNN worker outputs to merge
& $py -c "import torch,sys; ok=torch.cuda.is_available(); print('CUDA GPU:', torch.cuda.get_device_name(0) if ok else 'NONE - install the CUDA build of torch (see requirements.txt)')"

function Invoke-Step($name, $argList) {
  Write-Host "== $name"
  & $py -u @argList
  if ($LASTEXITCODE) { Write-Error "$name failed (exit $LASTEXITCODE)"; exit 1 }
}

# Method 1, step 1: recipe-held-out cross-validation, three GPU workers at a time.
# Repeat 0 = the folds every other script uses; repeat 1 = a second shuffle (10 test folds in total for the CNN metrics).
foreach ($rep in 0, 1) {
  $sfx = if ($rep) { '_r1' } else { '' }
  $workers = @(
    @{ name = "sn$sfx";   args = "-u 1_cnn_predict.py --train --repeat $rep --models stringnet --part sn$sfx" },
    @{ name = "snc$sfx";  args = "-u 1_cnn_predict.py --train --repeat $rep --models stringnet_compact --part snc$sfx" },
    @{ name = "base$sfx"; args = "-u 1_cnn_predict.py --train --repeat $rep --models logreg,tinycnn,resnet18_imagenet --part base$sfx" })
  $procs = foreach ($w in $workers) {
    Start-Process $py -ArgumentList $w.args -NoNewWindow -PassThru `
      -RedirectStandardOutput (Join-Path $logs "worker_$($w.name).log") -RedirectStandardError (Join-Path $logs "worker_$($w.name).err")
  }
  Write-Host "== CNN workers, repeat $rep (logs in $logs)"; $procs | Wait-Process
  foreach ($p in $procs) { if ($p.ExitCode) { Write-Error "a CNN worker failed - see $logs"; exit 1 } }
}

Invoke-Step 'CNN leakage check (random photo split)' @('1_cnn_predict.py', '--leakage')
Invoke-Step 'CNN final models (99 + 25 prints)'      @('1_cnn_predict.py', '--final', '--models', 'stringnet,stringnet_compact')
Invoke-Step 'CNN merge + settings suggestions'      @('1_cnn_predict.py', '--merge')
Invoke-Step 'Method 2: Deep RL (Double DQN)'        @('2_reinforcement_dqn.py')
Invoke-Step 'Method 3: Q-learning'                  @('3_q_learning.py')
Invoke-Step 'Novel method: VISOR'                   @('4_novel_visor.py')
Invoke-Step 'Step-by-step comparison'               @('5_compare_all.py')
Invoke-Step 'README results section'                @('8_update_readme.py')
Invoke-Step 'Report, one-page summary, explainer'   @('6_make_report.py')
Invoke-Step 'Presentation (PDF + PPTX)'             @('7_make_presentation.py')
Write-Host 'Done. See 04_Report and 05_Presentation.'
