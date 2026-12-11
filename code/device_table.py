import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def load(paths):
    runs = [json.loads(Path(p).read_text()) for p in paths]
    if not runs:
        sys.exit("usage: device_table.py finbench_*.json")
    machines = {r["device"]["machine"] for r in runs}
    if len(machines) != 1:
        sys.exit(f"runs come from different devices: {machines}")
    return runs


def ms(runs, key, field="median_us"):
    v = np.array([r[key][field] for r in runs])
    return v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0


def main(paths):
    runs = load(paths)
    d = runs[0]["device"]
    rows = [("Featurize descriptor", "featurize"), ("Dense FP32 (vDSP)", "dense_fp32"), ("Dense INT8", "dense_int8"),
            ("Sparse FP32", "sparse_fp32"), ("Sparse INT8", "sparse_int8"),
            ("End to end, featurize + sparse INT8", "end_to_end_sparse_int8"),
            ("Anomaly profile build, per user", "anomaly_profile_build"),
            ("Anomaly score, per transaction", "anomaly_score"), ("LDP release, per month", "ldp_release")]
    body = []
    for label, key in rows:
        m, s = ms(runs, key)
        p90, _ = ms(runs, key, "p90_us")
        body.append(f"{label} & ${m:.2f} \\pm {s:.2f}$ & ${p90:.2f}$ \\\\")
    acc = {a["split"]: a for a in runs[0]["accuracy"]}
    auc = np.mean([r["anomaly_auc_device"] for r in runs])
    ref = runs[0].get("anomaly_auc_python_reference")
    peak = np.mean([r["footprint_peak_bytes"] for r in runs]) / 2 ** 20
    load_delta = np.mean([r["footprint_after_load_bytes"] - r["footprint_before_load_bytes"] for r in runs]) / 2 ** 20
    thermal = sorted({r["device"]["thermal_state_end"] for r in runs})
    match = min(min(a["match_python_fp32"], a["match_python_int8"]) for r in runs for a in r["accuracy"])
    tex = rf"""\subsection{{On-device cost}}
\label{{sec:device}}
We ran the iOS benchmark app on one phone (model identifier \texttt{{{d['machine']}}}, {d['system']}, {d['cpu_count']} cores), built in Release mode, unplugged, with other apps closed, {len(runs)} times. Each run times every call over {runs[0]['rounds']} rounds of 2{{,}}000 descriptors. Table~\ref{{tab:device}} reports the median latency per call, averaged over runs, and the 90th percentile. The thermal state at the end of the runs was {', '.join(thermal)}. Predictions on the device matched the Python reference for at least {100 * match:.1f}\% of test descriptors, and accuracy on the exported test set was {100 * acc['seen']['acc_int8']:.1f}\% on seen and {100 * acc['unseen']['acc_int8']:.1f}\% on unseen merchants with INT8. The anomaly score reached AUC {auc:.3f} on 200 users{'' if ref is None else f' (Python reference {ref:.3f})'}. Loading the model and test data raised the memory footprint by {load_delta:.1f}\,MB and the peak footprint was {peak:.1f}\,MB. These figures come from a single device and do not describe other phones.

\begin{{table}}[t]
\centering
\caption{{Latency on the phone in microseconds per call (median, mean $\pm$ SD over {len(runs)} runs; p90 averaged over runs).}}
\label{{tab:device}}
\begin{{tabular}}{{lrr}}
\toprule
Operation & Median ($\mu$s) & p90 ($\mu$s) \\
\midrule
{chr(10).join(body)}
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    (ROOT / "device.tex").write_text(tex)
    print(tex)
    print("Set \\devicetrue in main.tex to include it.")


if __name__ == "__main__":
    main(sys.argv[1:])
