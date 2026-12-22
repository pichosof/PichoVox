param([switch]$Cuda, [string[]]$Models = @('all'))
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.tools\inference\Scripts\python.exe'
if (!(Test-Path $python)) {
    & py -3.12 -m venv (Join-Path $root '.tools\inference')
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:HF_HUB_DISABLE_XET = '1'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'
$constraints = Join-Path $root 'workers\inference-python\constraints.txt'
& $python -m pip install --disable-pip-version-check -r (Join-Path $root 'workers\inference-python\requirements.txt') -c $constraints
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $python -m pip install --disable-pip-version-check 'torch==2.9.1+cpu' --index-url 'https://download.pytorch.org/whl/cpu' -c $constraints
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
if ($Cuda) {
    & $python -m pip install --disable-pip-version-check --no-deps 'nvidia-cublas-cu12==12.9.2.10' 'nvidia-cudnn-cu12==9.29.0.40' 'nvidia-cuda-nvrtc-cu12==12.9.86'
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
& $python (Join-Path $root 'workers\inference-python\provision.py') --models @Models
exit $LASTEXITCODE
