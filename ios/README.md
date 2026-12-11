# FinBench (iOS)

On-device benchmark for the paper's two local models:

1. Merchant-descriptor categorizer: hashed character 3-grams (4,096 buckets) into a 15-class linear softmax, run in FP32 and per-class INT8, dense (Accelerate `vDSP_mmul`) and sparse.
2. Personal anomaly score for card transactions, plus one Laplace LDP release of a monthly 15-category spend vector at epsilon = 1.

Weights and test sets in `FinBench/Resources` are exported by `code/export_ios_assets.py` from seed 0 of `code/experiments.py`, so on-device predictions can be checked against Python (`match_python_fp32`, `match_python_int8` in the output).

## What it measures

- Accuracy on 1,000 seen-merchant and 1,000 unseen-merchant descriptors, FP32 vs INT8, and agreement with the Python predictions.
- Latency per call (mean, median, p90, p99, min) over 5 rounds x 2,000 strings for: featurization, dense FP32, dense INT8, sparse FP32, sparse INT8, end-to-end (featurize + sparse INT8).
- Anomaly AUC on 200 users' last two months with 2% injected foreign transactions, against the Python reference, and latency of profile building and scoring.
- LDP release latency and payload size.
- Process memory footprint (`phys_footprint`) before and after loading, and peak.
- Device model identifier, iOS version, thermal state at start and end, Low Power Mode, battery level.

Energy is not measured; use Xcode Instruments (Energy Log) if needed.

## Requirements

- A Mac with Xcode 15 or newer.
- An iPhone with iOS 17 or newer, a USB cable, and Developer Mode on (Settings > Privacy & Security > Developer Mode).
- A free Apple ID is enough to run on your own phone.

## Build and run

Option A, with XcodeGen (`brew install xcodegen`):

```
cd ios
xcodegen generate
open FinBench.xcodeproj
```

Option B, by hand:

1. Xcode > File > New > Project > iOS App. Name `FinBench`, Interface SwiftUI, Language Swift.
2. Delete the generated `ContentView.swift` and `FinBenchApp.swift`.
3. Drag `FinBench/Bench.swift`, `FinBench/ContentView.swift`, `FinBench/FinBenchApp.swift` and the whole `FinBench/Resources` folder into the project. Tick "Copy items if needed" and the FinBench target.
4. Check Build Phases > Copy Bundle Resources lists the five `.bin` files and three `.json` files.

Then, in both cases:

1. Select your Apple ID team under Signing & Capabilities.
2. Product > Scheme > Edit Scheme > Run > Build Configuration: Release.
3. Plug in the iPhone, pick it as the run destination, press Run. On first launch, trust the developer in Settings > General > VPN & Device Management.
4. Unplug the phone, close other apps, let it sit for a minute, open FinBench, press Run benchmark. Keep the screen on.
5. Repeat three times with a minute's pause, and share each JSON (Share results JSON).

## Output

One JSON per run, named `finbench_<machine>_<timestamp>.json`. Fields are listed in `Report` in `Bench.swift`.
