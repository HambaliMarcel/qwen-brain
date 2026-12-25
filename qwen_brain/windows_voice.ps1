# Speech helper for Windows PowerShell 5.1.
# One JSON request per line on stdin: {"text": "...", "lang": "id", "voice": ""}.
# One line back: the WAV file in base64, or "ERR <message>".
# It ends when stdin closes, so it cannot outlive the program that started it.
$ErrorActionPreference = "Stop"
try {
    Add-Type -AssemblyName System.Runtime.WindowsRuntime
    $type = [Windows.Media.SpeechSynthesis.SpeechSynthesizer, Windows.Media.SpeechSynthesis, ContentType = WindowsRuntime]
    $asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
        $_.Name -eq "AsTask" -and $_.GetParameters().Count -eq 1 -and
        $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
    } | Select-Object -First 1
    $asTask = $asTask.MakeGenericMethod([Windows.Media.SpeechSynthesis.SpeechSynthesisStream])
    $synth = $type::new()
} catch {
    [Console]::Out.WriteLine("ERR $($_.Exception.Message -replace '\s+', ' ')")
    exit 1
}

while ($null -ne ($line = [Console]::In.ReadLine())) {
    try {
        $req = $line | ConvertFrom-Json
        $voice = $null
        if ($req.voice) {
            $voice = $type::AllVoices | Where-Object { $_.DisplayName -like "*$($req.voice)*" } | Select-Object -First 1
            if (-not $voice) {
                $names = ($type::AllVoices | ForEach-Object { $_.DisplayName }) -join ", "
                throw "no voice named '$($req.voice)'. Installed: $names"
            }
        } elseif ($req.lang) {
            $voice = $type::AllVoices | Where-Object { $_.Language -like "$($req.lang)-*" } | Select-Object -First 1
        }
        if (-not $voice) { $voice = $type::DefaultVoice }
        $synth.Voice = $voice
        $task = $asTask.Invoke($null, @($synth.SynthesizeTextToStreamAsync($req.text)))
        $task.Wait()
        $wav = New-Object System.IO.MemoryStream
        [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($task.Result).CopyTo($wav)
        [Console]::Out.WriteLine([Convert]::ToBase64String($wav.ToArray()))
    } catch {
        [Console]::Out.WriteLine("ERR $($_.Exception.Message -replace '\s+', ' ')")
    }
    [Console]::Out.Flush()
}
