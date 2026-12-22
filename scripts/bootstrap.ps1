$ErrorActionPreference = 'Stop'
$env:DOTNET_CLI_TELEMETRY_OPTOUT = '1'
$env:DOTNET_SKIP_FIRST_TIME_EXPERIENCE = '1'
$env:DOTNET_GENERATE_ASPNET_CERTIFICATE = 'false'
$root = Split-Path -Parent $PSScriptRoot
$version = (Get-Content (Join-Path $root 'global.json') -Raw | ConvertFrom-Json).sdk.version
$tools = Join-Path $root '.tools'
$sdkDir = Join-Path $tools 'dotnet'
$sdk = Join-Path $sdkDir 'dotnet.exe'
New-Item -ItemType Directory -Force $tools | Out-Null
if ((Test-Path $sdk) -and ((& $sdk --list-sdks) -match "^$([regex]::Escape($version))\s")) {
    Write-Host ".NET SDK $version já disponível em $sdkDir"
    exit 0
}
$installer = Join-Path $tools 'dotnet-install.ps1'
Invoke-WebRequest 'https://dot.net/v1/dotnet-install.ps1' -OutFile $installer
& powershell -NoProfile -ExecutionPolicy Bypass -File $installer -Version $version -Architecture x64 -InstallDir $sdkDir -NoPath
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $sdk --version
exit $LASTEXITCODE
