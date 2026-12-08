param([Parameter(Mandatory=$true)][ValidateSet('prepare','check','bpp-smoke','bpp','teco','fusion','videos')][string]$Stage)
$projectRoot=Split-Path $PSScriptRoot -Parent
$env:VSR_PROJECT_ROOT=$projectRoot
if (-not $env:VSR_DATA_ROOT) { $env:VSR_DATA_ROOT=Join-Path (Split-Path $projectRoot -Parent) 'project1_video_sr' }
$python=if($Stage -eq 'teco'){$env:VSR_TECOGAN_PYTHON}else{$env:VSR_TORCH_PYTHON}
if(-not $python){throw 'Set VSR_TORCH_PYTHON and VSR_TECOGAN_PYTHON, or use python run_native.py under the appropriate activated environment.'}
New-Item -ItemType Directory -Force "$PSScriptRoot/logs" | Out-Null
$env:PYTHONIOENCODING='utf-8'
& $python -X faulthandler -u "$PSScriptRoot/run_native.py" $Stage 2>&1 | Tee-Object "$PSScriptRoot/logs/$Stage.txt"
if($LASTEXITCODE -ne 0){throw "Stage failed: $Stage"}
