# Stop the one-shot stack: STT bus, listen, and this project's llama-servers.
# A process is stopped only when its command line identifies it. Owning a port is not enough.

$ErrorActionPreference = "SilentlyContinue"
. (Join-Path $PSScriptRoot "stack-process.ps1")
Import-EnvFile (Join-Path (Split-Path -Parent $PSScriptRoot) ".env")
Write-Host "stopping Qwen stack..."

$AsrPort = if ($env:QWEN_ASR_PORT) { [int]$env:QWEN_ASR_PORT } else { 9999 }
$BrainPort = if ($env:QWEN_BRAIN_PORT) { [int]$env:QWEN_BRAIN_PORT } else { 8080 }
$ModelNames = @(
    "Qwen3-ASR-1.7B-Q4_K_M.gguf",
    "Qwen3-ASR-1.7B-Q4_0.gguf",
    "Qwen3.8-27B-Uncensored-YMQ-XS-TI.gguf"
)
foreach ($path in @($env:QWEN_ASR_MODEL, $env:QWEN_BRAIN_MODEL)) {
    if ($path) { $ModelNames += [System.IO.Path]::GetFileName($path) }
}

Get-CimInstance Win32_Process | ForEach-Object {
    $kind = Get-StackProcessKind -Name $_.Name -CommandLine $_.CommandLine -ServerPorts @($AsrPort, $BrainPort) -ModelNames $ModelNames
    if ($kind) {
        Write-Host ("  {0}  PID {1}" -f $kind, $_.ProcessId)
        Stop-Process -Id $_.ProcessId -Force
    }
}

Write-Host "done"
