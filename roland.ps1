<#
.SYNOPSIS
    Roland Engine 1-command launcher for llama-server (Dense & MoE, any GPU VRAM tier).
.EXAMPLE
    .\roland.ps1 -Model .\model.gguf
.EXAMPLE
    .\roland.ps1 -Preset moe-cache -Model .\model-moe.gguf -MoeCacheMiB 7500
.EXAMPLE
    .\roland.ps1 -Preset emsmp -Model .\model-emeans.gguf
#>
[CmdletBinding()]
param(
    [ValidateSet('auto', 'standard', 'moe-cache', 'emsmp')]
    [string]$Preset = 'auto',

    [Parameter(Mandatory = $true)]
    [string]$Model,

    [int]$MoeCacheMiB = 7500,

    [int]$Port = 8080,

    [string]$ListenHost = '127.0.0.1',

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = 'Stop'

if (-not (Test-Path -LiteralPath $Model)) {
    throw "Model file not found: $Model"
}

$searchRoots = @($PSScriptRoot, (Get-Location).Path) | Select-Object -Unique
$serverExe = $null
foreach ($root in $searchRoots) {
    foreach ($rel in @('bin\llama-server.exe', 'llama-server.exe', 'bin/llama-server', 'llama-server')) {
        $candidate = Join-Path $root $rel
        if (Test-Path -LiteralPath $candidate) {
            $serverExe = (Resolve-Path -LiteralPath $candidate).Path
            break
        }
    }
    if ($serverExe) { break }
}

if (-not $serverExe) {
    throw 'Could not locate .\bin\llama-server.exe or .\llama-server.exe relative to script or working directory.'
}

$presetArgs = switch ($Preset) {
    'auto' {
        @(
            '-ngl', '99',
            '-fa', 'on',
            '-ctk', 'q8_0',
            '-ctv', 'q8_0',
            '-np', '1',
            '--fit', 'on',
            '--jinja'
        )
    }
    { $_ -in @('standard', 'moe-cache') } {
        @(
            '-lm', 'none',
            '-ot', '\.ffn_.*_exps\.=CPU',
            '--moe-cache-mib', "$MoeCacheMiB",
            '-fit', 'off',
            '-fa', 'on',
            '-ctk', 'q8_0',
            '-ctv', 'q8_0',
            '-np', '1',
            '-c', '32768'
        )
    }
    'emsmp' {
        @(
            '-c', '32768',
            '-ngl', '99',
            '-np', '1',
            '-fa', 'on',
            '-ctk', 'q8_0',
            '-ctv', 'q8_0',
            '--fit', 'off',
            '--jinja'
        )
    }
}

$launchArgs = @('-m', $Model) + $presetArgs + @('--host', $ListenHost, '--port', "$Port")
if ($ExtraArgs) {
    $launchArgs += $ExtraArgs
}

Write-Host "[Roland] Preset=$Preset Server=$serverExe"
Write-Host "[Roland] Launching: $serverExe $($launchArgs -join ' ')"
& $serverExe @launchArgs
exit $LASTEXITCODE
