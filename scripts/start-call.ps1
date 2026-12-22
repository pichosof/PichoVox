param(
    [string]$Microphone,
    [string]$RemoteOutput,
    [string]$Headset,
    [ValidateSet('turbo','balanced','precision','speculative')][string]$Profile = 'balanced',
    [ValidateSet('small','base','tiny','nemotron')][string]$Model = 'small',
    [ValidateSet('auto','cpu','cuda')][string]$Device = 'auto',
    [ValidateRange(1,3600)][int]$Seconds = 1800,
    [string[]]$Names = @(),
    [switch]$Captions,
    [switch]$Check,
    [switch]$Standby,
    [switch]$NoWarmup
)
$ErrorActionPreference = 'Stop'
if (($Profile -eq 'speculative' -or $Names.Count) -and !$PSBoundParameters.ContainsKey('Model')) { $Model = 'nemotron' }
if ($Profile -eq 'speculative' -and $Model -ne 'nemotron') { throw 'O perfil speculative requer Nemotron.' }
$root = Split-Path -Parent $PSScriptRoot
$audioFile = Join-Path $PSScriptRoot 'audio.local.psd1'
if (Test-Path -LiteralPath $audioFile -PathType Leaf) {
    $audio = Import-PowerShellDataFile -LiteralPath $audioFile
    if (!$PSBoundParameters.ContainsKey('Microphone')) { $Microphone = $audio.Microphone }
    if (!$PSBoundParameters.ContainsKey('RemoteOutput')) { $RemoteOutput = $audio.RemoteOutput }
    if (!$PSBoundParameters.ContainsKey('Headset')) { $Headset = $audio.Headset }
}
if ([string]::IsNullOrWhiteSpace($Microphone) -or [string]::IsNullOrWhiteSpace($RemoteOutput) -or [string]::IsNullOrWhiteSpace($Headset)) {
    throw 'Copie scripts\audio.example.psd1 para scripts\audio.local.psd1 e preencha os nomes de devices, ou informe -Microphone, -RemoteOutput e -Headset.'
}
$dotnet = Join-Path $root '.tools\dotnet\dotnet.exe'
if (!(Test-Path -LiteralPath $dotnet)) { throw 'Execute scripts\bootstrap.ps1 para instalar o SDK .NET local.' }
$cli = Join-Path $root 'src\PichoVox.Cli\bin\Release\net10.0-windows\PichoVox.Cli.dll'
if (!(Test-Path $cli)) { throw 'Compile a solução Release antes de iniciar.' }
Write-Host 'PichoVox: verificando dispositivos de áudio...'
$diagnostic = & $dotnet $cli diagnose | ConvertFrom-Json
if ($LASTEXITCODE -ne 0) { throw 'Falha ao consultar dispositivos de áudio.' }
function Find-Endpoint([string]$Name,[string]$Flow) {
    $matches = @($diagnostic.Endpoints | Where-Object {$_.Name -eq $Name -and $_.Flow -eq $Flow})
    if ($matches.Count -ne 1) { throw "Dispositivo inválido ou ambíguo: $Name. Execute o comando devices." }
    return $matches[0].Id
}
$mic = Find-Endpoint $Microphone 'Capture'
$remote = Find-Endpoint $RemoteOutput 'Render'
$phones = Find-Endpoint $Headset 'Render'
$arguments = @('call','--mic',$mic,'--remote',$remote,'--headset',$phones,'--profile',$Profile,'--model',$Model,'--device',$Device,'--seconds',$Seconds)
if ($Captions) { $arguments += '--captions' }
if ($Names.Count) { $arguments += @('--names', ($Names -join ',')) }
if ($Check) { $arguments += '--check' }
if ($Standby) { $arguments += '--standby' }
if ($NoWarmup) { $arguments += '--no-warmup' }
Write-Host "PichoVox ($Model): $Microphone -> VB-CABLE | $RemoteOutput -> $Headset"
Write-Host 'A inicialização fria dos modelos pode levar alguns segundos. Aguarde os indicadores de progresso.'
& $dotnet $cli @arguments
exit $LASTEXITCODE
