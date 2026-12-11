# Keep Personal Inference on the Device

**An empirical study of privacy transformations for hybrid on-device/cloud AI in personal finance**

Abzal Serikbay, Kazakh-British Technical University, Almaty

Preprint: arXiv link coming soon

Banking apps run machine-learning features such as transaction categorization, spending forecasts and fraud alerts. A common design sends transactions to the cloud after coarsening the merchant, time and amount. This repository tests whether that protects users and whether personal features still work. It contains a card-transaction simulator, all experiments, a check on two public datasets of real bank transactions, and Android and iOS apps that measure the on-device models on real phones.

## Main results

| | Simulation | Berka (real) | TTRS (real) |
|---|---:|---:|---:|
| Users | 4,000 | 4,433 | 48,944 |
| Re-identified from 8 category–week–bucket records | 38.0% | 62.4% | 75.2% |
| Re-identified from 16 such records | 92.5% | 95.4% | 98.7% |
| Sensitive attribute from those records, AUC | 0.999 | 0.925 | n/a |
| Same attribute from LDP at ε = 1, AUC | 0.51 | 0.53 | n/a |
| Spend forecast error (WAPE), on the device | 0.23 | 0.53 | 0.70 |
| Spend forecast error (WAPE), cloud with LDP at ε = 1 | 15.4 | 22.4 | 32.4 |
| Anomaly detection AUC, on the device | 0.72 | 0.81 | 0.69 |
| Same, with the user's merchant history | 0.84 | 0.86 | 0.76 |
| Anomaly detection AUC, cloud with LDP at ε = 1 | 0.51 | 0.49 | 0.50 |

Means over three seeds. The sensitive attribute is being among the top 10% of healthcare spenders in simulation and being aged 60 or over on Berka; TTRS has no user attributes. The score with merchant history adds the user's merchant frequency, whether the merchant is new to the user, weekday and overall amounts, combines seven features with weights fitted on earlier months, and is compared on its own draw of injected transactions, where the three-feature score gets 0.72, 0.82 and 0.69.

![Users re-identified from category–week–bucket records](figures/r3_unicity.svg)

- Coarsened records are still a fingerprint once an adversary links a handful of them under one pseudonym, and real data are easier to link than the simulation.
- Local differential privacy (LDP) stops attribute inference but leaves the cloud nothing useful for personal forecasts or fraud alerts.
- A 60 KB INT8 merchant categorizer runs in a median of 3.1 µs on a Pixel 8 Pro and 1.5 µs on an iPhone 17.
- Placement rule: personal inference stays on the device, and the cloud receives only LDP aggregates.

## Layout

- `main.tex`, `refs.bib`: the paper. Figures are drawn with pgfplots from `figures/data/*.csv`.
- `sist/`: a 6-page version in the IEEE conference format for IEEE SIST 2027. Upload the folder to Overleaf as its own project. Set `\blindtrue` in `sist/main.tex` for an anonymous copy.
- `code/synth.py`: synthetic card-transaction generator.
- `code/experiments.py`: all experiments, one JSON per seed in `results/`.
- `code/aggregate.py`: mean and SD over seeds into `results/summary.json` and the figure CSVs.
- `code/export_ios_assets.py`: exports seed-0 model weights and test sets for the phone apps.
- `code/device_table.py`: turns the phone apps' JSON files into `device.tex` (Tables 5 and 6).
- `code/berka.py`, `code/real_experiments.py`: the real-data check on Berka.
- `code/ttrs.py`, `code/ttrs_experiments.py`: the real-data check on TTRS.
- `code/anomaly_history.py`: the anomaly score with merchant history, in simulation and on both real datasets.
- `code/readme_figure.py`: draws `figures/r3_unicity.svg` from the results.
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

### Anomaly score with merchant history

```
python3 code/anomaly_history.py sim
python3 code/anomaly_history.py berka path/to/1999_Czech_financial_dataset_Teradata
python3 code/anomaly_history.py ttrs path/to/ttrs.csv.gz
```

Results go to `results/anomaly_history/{sim,berka,ttrs}.json`.

## Rebuild the phone tables

```
python3 code/device_table.py "Pixel 8 Pro" results/pixel8pro "iPhone 17" results/iphone17
```

Each pair is a device name and a folder of FinBench JSON files. Pass one pair for a single phone.

## Cite

```
@misc{serikbay2026keep,
  author = {Serikbay, Abzal},
  title  = {Keep Personal Inference on the Device: An Empirical Study of Privacy Transformations for Hybrid On-Device/Cloud AI in Personal Finance},
  year   = {2026},
  note   = {Preprint, arXiv identifier to follow}
}
```

## Data licenses

The simulated data are generated by the code here. TTRS (Kolesnikov et al., 2021, arXiv 2110.05589) is licensed CC BY-NC-SA 4.0. Berka is the PKDD'99 Discovery Challenge financial dataset. Neither real dataset is included in this repository.
