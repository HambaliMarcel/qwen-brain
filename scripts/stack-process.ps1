# Shared by start-all.ps1 and stop-all.ps1. Defines functions only.

# Which part of this stack a process is, judged by its command line. $null = not ours.
function Get-StackProcessKind {
    param(
        [string]$Name,
        [string]$CommandLine,
        [int[]]$ServerPorts,
        [string[]]$ModelNames
    )
    if (-not $CommandLine) { return $null }
    if ($Name -match '^pythonw?\.exe$') {
        if ($CommandLine -match '\s-m\s+"?qwen3_asr_stream\.integrator\b') { return "integrator" }
        if ($CommandLine -match '\s-m\s+"?qwen_brain"?\s+(listen|serve|chat)\b') { return "brain" }
        return $null
    }
    if ($Name -eq "llama-server.exe") {
        # Both must match: another llama-server may share the port or the model.
        if ($CommandLine -notmatch '\s--port[\s=]+"?(\d+)') { return $null }
        if ($ServerPorts -notcontains [int]$Matches[1]) { return $null }
        foreach ($model in $ModelNames) {
            if ($model -and $CommandLine -match ('[\\/"\s]' + [regex]::Escape($model) + '("|\s|$)')) {
                return "llama-server"
            }
        }
        return $null
    }
    if ($Name -eq "cmd.exe" -and $CommandLine -match '\stitle Qwen (ASR server|brain server|ASR bus) &&') {
        return "window"
    }
    return $null
}

# Quote one argument for a `cmd /k` line so the program receives it unchanged.
function ConvertTo-CmdArg([string]$Value) {
    if ($Value -and $Value -notmatch '[\s&<>^|()"%!]') { return $Value }
    $quoted = $Value -replace '(\\*)"', '$1$1\"'
    $quoted = '"' + ($quoted -replace '(\\+)$', '$1$1') + '"'
    # Caret every metacharacter, quotes included, so cmd never enters quoted mode.
    return $quoted -replace '([()%!^"<>&|])', '^$1'
}

# The program path: plain quotes, because cmd needs them to find a path with spaces.
function ConvertTo-CmdProgram([string]$Path) {
    if ($Path -notmatch '[\s&<>^|()]') { return $Path }
    return '"' + $Path + '"'
}

# True for both `--hop 0.5` and `--hop=0.5`.
function Test-Flag([string[]]$Flags, [string]$Name) {
    foreach ($flag in $Flags) {
        if ($flag -eq $Name -or $flag -like "$Name=*") { return $true }
    }
    return $false
}
