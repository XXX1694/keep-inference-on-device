# Keep Personal Inference on the Device

Code, data and Android and iOS benchmarks for the preprint "Keep Personal Inference on the Device: An Empirical Study of Privacy Transformations for Hybrid On-Device/Cloud AI in Personal Finance".

## Layout

- `main.tex`, `refs.bib`: the paper. Figures are drawn with pgfplots from `figures/data/*.csv`.
- `sist/`: a 6-page version in the IEEE conference format for IEEE SIST 2027. Upload the folder to Overleaf as its own project. Set `\blindtrue` in `sist/main.tex` for an anonymous copy.
- `code/synth.py`: synthetic card-transaction generator.
- `code/experiments.py`: all experiments, one JSON per seed in `results/`.
- `code/aggregate.py`: mean and SD over seeds into `results/summary.json` and the figure CSVs.
- `code/export_ios_assets.py`: exports seed-0 model weights and test sets for the phone apps.
- `code/device_table.py`: turns the phone apps' JSON files into `device.tex` (Tables 5 and 6).
- `results/pixel8pro/`, `results/iphone17/`: raw measurement files from the two phones in the paper.
- `android/`: FinBench for Android, with a script that builds, installs and runs it over adb. See `android/README.md`.
- `ios/`: FinBench for iOS. See `ios/README.md`.

## Reproduce

Requires Python 3.10+, NumPy and pandas.

```
python3 code/experiments.py 0 1 2
python3 code/aggregate.py
python3 code/export_ios_assets.py
```

## Build the PDF

Upload the folder to Overleaf, or run `latexmk -pdf main.tex` with a TeX Live that has pgfplots and siunitx.

## Real-data check on the Berka bank dataset

`code/berka.py` loads the PKDD'99 Czech financial dataset (Berka), either the original `data_berka.zip` or the tab-separated Teradata copy at github.com/dnoeth/1999_Czech_financial_dataset_Teradata (dates shifted back by 20 years and amounts multiplied by 10 to undo that copy's changes). `code/real_experiments.py` runs unicity, attribute inference with real labels (owner's gender, age 60+, bad loan), forecasting, the LDP population benchmark, anomaly detection and k-anonymity on calendar year 1998.

```
python3 code/real_experiments.py path/to/data_berka.zip 0 1 2
python3 code/real_experiments.py path/to/1999_Czech_financial_dataset_Teradata 0 1 2
```

Results go to `results/berka/run_seed*.json`. The data itself is not in this repository.

## Real-data check on TTRS

TTRS holds anonymized bank customer transactions released by Kolesnikov et al., 2021 (arXiv 2110.05589), licensed CC BY-NC-SA 4.0. The data is not included in this repository. The script uses March 2019 to February 2020 and users with at least 20 transactions in that window.

```
python3 code/ttrs_experiments.py path/to/ttrs.csv.gz 0 1 2
```

Results go to `results/ttrs/run_seed*.json`. TTRS has no user attributes, so attribute inference is not run on it.

## Rebuild the phone tables

```
python3 code/device_table.py "Pixel 8 Pro" results/pixel8pro "iPhone 17" results/iphone17
```

Each pair is a device name and a folder of FinBench JSON files. Pass one pair for a single phone.
