Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$voices = @($s.GetVoices())
Write-Output ("voices available: " + $voices.Count)
$en = $voices | Where-Object { $_.GetDescription() -match '(?i)english|david|zira|mark|guy|ana ' } | Select-Object -First 1
if ($en) {
    try { $s.SelectVoice($en); Write-Output ("using voice: " + $en.GetDescription()) }
    catch { Write-Output ("SelectVoice failed: " + $_.Exception.Message + " — falling back to default") }
} else {
    Write-Output ("no English voice matched; default: " + $voices[0].GetDescription())
}
$s.SetOutputToWaveFile('C:\Users\sherm\src\kami-subs\backend\test_e2e.wav')
$s.Speak('Hello everyone, and welcome to the live stream. Tonight we are testing real-time subtitles with a local AI model. The quick brown fox jumps over the lazy dog.')
$s.Dispose()
Write-Output 'wav written'
