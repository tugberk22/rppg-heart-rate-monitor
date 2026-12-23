# Sesli uyari.
# -AudioFile verilirse hazir Turkce erkek ses kaydini (assets/sounds) calar.
# Aksi halde Windows konusma motoruyla erkek sesi kullanir: Turkce erkek ses (Microsoft Tolga)
# yukluyse Turkce, degilse Ingilizce erkek ses (David/Mark) ile konusur.
param(
    [string]$TrText = "Dikkat",
    [string]$EnText = "Warning",
    [string]$AudioFile = ""
)

$ErrorActionPreference = "Stop"
if ($AudioFile -and (Test-Path -LiteralPath $AudioFile)) {
    try {
        Add-Type -AssemblyName PresentationCore
        $player = New-Object System.Windows.Media.MediaPlayer
        $player.Open([Uri]::new((Resolve-Path -LiteralPath $AudioFile).Path))
        $waited = 0
        while (-not $player.NaturalDuration.HasTimeSpan -and $waited -lt 50) { Start-Sleep -Milliseconds 100; $waited++ }
        $player.Play()
        $seconds = 8
        if ($player.NaturalDuration.HasTimeSpan) { $seconds = $player.NaturalDuration.TimeSpan.TotalSeconds }
        Start-Sleep -Milliseconds ([int](($seconds + 0.4) * 1000))
        $player.Close()
        exit 0
    }
    catch { }
}
try {
    Add-Type -AssemblyName System.Runtime.WindowsRuntime
    $asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
        $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
        $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
    function Wait-WinRT($op, [Type]$type) {
        $task = $asTaskGeneric.MakeGenericMethod($type).Invoke($null, @($op))
        $task.Wait(-1) | Out-Null
        $task.Result
    }
    [Windows.Media.SpeechSynthesis.SpeechSynthesizer, Windows.Media.SpeechSynthesis, ContentType = WindowsRuntime] | Out-Null
    $synth = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer
    $voices = [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices
    $voice = $voices | Where-Object { $_.Language -like 'tr*' -and $_.Gender -eq 'Male' } | Select-Object -First 1
    $text = $TrText
    if (-not $voice) {
        $voice = $voices | Where-Object { $_.Language -like 'en*' -and $_.Gender -eq 'Male' } | Select-Object -First 1
        $text = $EnText
    }
    if ($voice) { $synth.Voice = $voice }
    $stream = Wait-WinRT ($synth.SynthesizeTextToStreamAsync($text)) ([Windows.Media.SpeechSynthesis.SpeechSynthesisStream])
    $netStream = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($stream)
    $mem = New-Object System.IO.MemoryStream
    $netStream.CopyTo($mem)
    $mem.Position = 0
    (New-Object System.Media.SoundPlayer($mem)).PlaySync()
}
catch {
    # Yedek yol: klasik SAPI (System.Speech) erkek sesi
    Add-Type -AssemblyName System.Speech
    $s = New-Object System.Speech.Synthesis.SpeechSynthesizer
    try { $s.SelectVoiceByHints([System.Speech.Synthesis.VoiceGender]::Male) } catch {}
    $s.Speak($EnText)
}
