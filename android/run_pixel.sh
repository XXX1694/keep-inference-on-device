#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

RUNS="${RUNS:-3}"
ROUNDS="${ROUNDS:-5}"
PAUSE="${PAUSE:-60}"
OUT="${OUT:-results_device}"
PKG=kz.finbench
DIR=/sdcard/Android/data/$PKG/files
APK=app/build/outputs/apk/release/app-release.apk

command -v adb >/dev/null || { echo "adb not found. Install Android SDK Platform-Tools and add it to PATH."; exit 1; }
count=$(adb devices | awk 'NR>1 && $2=="device"' | wc -l | tr -d ' ')
if [ "$count" != "1" ]; then
    adb devices
    echo "Connect exactly one phone with USB debugging on and accept the prompt on the phone."
    exit 1
fi

if [ "${SKIP_BUILD:-0}" != "1" ]; then
    ./gradlew --no-daemon assembleRelease
fi

echo "Device: $(adb shell getprop ro.product.manufacturer | tr -d '\r') $(adb shell getprop ro.product.model | tr -d '\r'), Android $(adb shell getprop ro.build.version.release | tr -d '\r')"
adb install -r "$APK"
adb shell cmd package compile -m speed -f "$PKG"
adb shell svc power stayon usb
adb shell input keyevent KEYCODE_WAKEUP
mkdir -p "$OUT"

for i in $(seq 1 "$RUNS"); do
    adb shell "rm -f $DIR/latest.txt"
    adb shell am force-stop "$PKG"
    adb shell am start -n "$PKG/.MainActivity" --ez autorun true --ei rounds "$ROUNDS" >/dev/null
    echo "run $i/$RUNS started"
    deadline=$((SECONDS + 900))
    name=""
    while [ -z "$name" ]; do
        sleep 5
        name=$(adb shell "cat $DIR/latest.txt 2>/dev/null" | tr -d '\r\n' || true)
        if [ "$SECONDS" -gt "$deadline" ]; then
            echo "Timed out. Check the phone screen and: adb logcat -s FinBench"
            exit 1
        fi
    done
    adb pull "$DIR/$name" "$OUT/$name" >/dev/null
    echo "run $i/$RUNS saved $OUT/$name"
    if [ "$i" -lt "$RUNS" ]; then
        echo "cooling down ${PAUSE}s"
        sleep "$PAUSE"
    fi
done

adb shell am force-stop "$PKG"
adb shell svc power stayon false
echo "Done. Results are in android/$OUT"
if command -v python3 >/dev/null; then
    python3 -c "import numpy" 2>/dev/null && python3 ../code/device_table.py "$OUT"/finbench_*.json || true
fi
