$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$Runs = if ($env:RUNS) { [int]$env:RUNS } else { 3 }
$Rounds = if ($env:ROUNDS) { [int]$env:ROUNDS } else { 5 }
$Pause = if ($env:PAUSE) { [int]$env:PAUSE } else { 60 }
$Out = if ($env:OUT) { $env:OUT } else { "results_device" }
$Pkg = "kz.finbench"
$Dir = "/sdcard/Android/data/$Pkg/files"
$Apk = "app\build\outputs\apk\release\app-release.apk"

if (-not (Get-Command adb -ErrorAction SilentlyContinue)) {
    Write-Host "adb not found. Install Android SDK Platform-Tools and add it to PATH."
    exit 1
}
$devices = (adb devices) | Select-Object -Skip 1 | Where-Object { $_ -match "\tdevice$" }
if (@($devices).Count -ne 1) {
    adb devices
    Write-Host "Connect exactly one phone with USB debugging on and accept the prompt on the phone."
    exit 1
}

if ($env:SKIP_BUILD -ne "1") {
    .\gradlew.bat --no-daemon assembleRelease
    if ($LASTEXITCODE -ne 0) { exit 1 }
}

$model = (adb shell getprop ro.product.model).Trim()
$release = (adb shell getprop ro.build.version.release).Trim()
Write-Host "Device: $model, Android $release"
adb install -r $Apk
adb shell cmd package compile -m speed -f $Pkg
adb shell svc power stayon usb
adb shell input keyevent KEYCODE_WAKEUP
New-Item -ItemType Directory -Force -Path $Out | Out-Null

for ($i = 1; $i -le $Runs; $i++) {
    adb shell "rm -f $Dir/latest.txt"
    adb shell am force-stop $Pkg
    adb shell am start -n "$Pkg/.MainActivity" --ez autorun true --ei rounds $Rounds | Out-Null
    Write-Host "run $i/$Runs started"
    $deadline = (Get-Date).AddSeconds(900)
    $name = ""
    while (-not $name) {
        Start-Sleep -Seconds 5
        $name = (adb shell "cat $Dir/latest.txt 2>/dev/null" | Out-String).Trim()
        if ((Get-Date) -gt $deadline) {
            Write-Host "Timed out. Check the phone screen and: adb logcat -s FinBench"
            exit 1
        }
    }
    adb pull "$Dir/$name" "$Out/$name" | Out-Null
    Write-Host "run $i/$Runs saved $Out/$name"
    if ($i -lt $Runs) {
        Write-Host "cooling down ${Pause}s"
        Start-Sleep -Seconds $Pause
    }
}

adb shell am force-stop $Pkg
adb shell svc power stayon false
Write-Host "Done. Results are in android\$Out"
