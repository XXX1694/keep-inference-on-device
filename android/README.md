# FinBench (Android)

The same benchmark as the iOS app, in plain Java with no ML runtime, for an Android phone such as the Pixel 8 Pro. It reads the same weights and test sets from `ios/FinBench/Resources`.

What it measures:

- Accuracy of the merchant categorizer on 1,000 seen-merchant and 1,000 unseen-merchant descriptors, FP32 and per-class INT8, and agreement with the Python predictions.
- Latency per call (mean, median, p90, p99, min) over 5 rounds x 2,000 descriptors for featurization, dense FP32, dense INT8, sparse FP32, sparse INT8 and end to end (featurize + sparse INT8), after 3 warm-up passes.
- Anomaly AUC on 200 users with 2% injected transactions against the Python reference, and the latency of building a user profile and of scoring one transaction.
- Latency and payload of one Laplace LDP release of a monthly 15-category vector at epsilon = 1.
- Process memory (PSS) before and after loading, and peak.
- Phone model, SoC, Android version, CPU core count and maximum frequencies, thermal status at start and end, power-save mode, battery level, charging state and battery temperature.

The model is a 61,455-parameter linear classifier, so it runs as plain loops on one CPU thread. Energy is not measured.

## Check the code without a phone

`./check_parity.sh` compiles the benchmark core with `javac` and runs it on the desktop JVM. Every prediction must match Python (`match python 1.0 1.0`) and the anomaly AUC must equal the Python reference. Desktop timings are not phone timings.

## What you need

- Android Studio (it brings the Android SDK and a JDK), or the Android SDK command-line tools with JDK 17 or newer.
- `adb` on PATH (Android SDK Platform-Tools).
- On the phone: Settings > About phone > tap Build number seven times, then Settings > System > Developer options > USB debugging on. Plug the phone in and accept the "Allow USB debugging" prompt.

If the build cannot find the SDK, create `android/local.properties` with `sdk.dir=/path/to/Android/Sdk` (Android Studio writes it when you open the `android` folder once).

## Run

macOS or Linux:

```
cd android
./run_pixel.sh
```

Windows (PowerShell):

```
cd android
powershell -ExecutionPolicy Bypass -File run_pixel.ps1
```

The script builds a release APK (not debuggable), installs it, compiles it ahead of time with the `speed` profile, keeps the screen on while plugged in, runs the benchmark 3 times with a 60-second pause between runs, and copies one JSON per run into `android/results_device/`. Leave the phone unlocked on a table and do not touch it while it runs. Close other apps first.

Options: `RUNS=3 ROUNDS=5 PAUSE=60 SKIP_BUILD=1 ./run_pixel.sh`.

The phone charges over USB during the run, and the JSON records this. To run on battery, pair the phone with `adb pair` and `adb connect` over Wi-Fi (Developer options > Wireless debugging), unplug it, then run the script.

You can also tap Run benchmark in the app and send the JSON with Share results JSON.

## Turn the results into the paper's table

```
python3 code/device_table.py "Pixel 8 Pro" android/results_device
```

Add `"iPhone 17" results/iphone17` to put both phones in one table.
