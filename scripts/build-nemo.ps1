$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$spec = Get-Content -Raw -Encoding utf8 (Join-Path $root 'models\nemotron.json') | ConvertFrom-Json
$tools = Join-Path $root '.tools\nemo'
$zip = Join-Path $tools 'cuda.zip'
$model = Join-Path $root ("models\artifacts\" + $spec.file)
function Confirm-PichoHash([string]$File, [string]$Expected) {
    if (!(Test-Path -LiteralPath $File -PathType Leaf)) { throw "Arquivo ausente: $File" }
    if ((Get-FileHash -LiteralPath $File -Algorithm SHA256).Hash -ne $Expected) {
        throw "SHA-256 incorreto: $File"
    }
}
Write-Host 'Verificando Nemotron e SDK local...'
Confirm-PichoHash $model $spec.sha256
Confirm-PichoHash $zip $spec.archiveSha256
$bin = Join-Path $tools ($spec.sdk + '\bin')
if (!(Test-Path -LiteralPath (Join-Path $bin 'nemo_speech_asr_c.dll'))) {
    & tar.exe -xf $zip -C $tools
    if ($LASTEXITCODE -ne 0) { throw 'Falha ao extrair o SDK.' }
}
foreach ($item in $spec.libraries.PSObject.Properties) {
    Confirm-PichoHash (Join-Path $bin $item.Name) $item.Value
}
& cargo build --manifest-path (Join-Path $root 'workers\pichovox-core\Cargo.toml') --offline --locked --release
if ($LASTEXITCODE -ne 0) { throw 'Falha ao compilar o nucleo Rust.' }
