import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TICK_US = 0.0417

ROWS = [("Featurize descriptor", "featurize"), ("Dense FP32", "dense_fp32"), ("Dense INT8", "dense_int8"),
        ("Sparse FP32", "sparse_fp32"), ("Sparse INT8", "sparse_int8"),
        ("End to end, featurize + sparse INT8", "end_to_end_sparse_int8"),
        ("Anomaly profile build, per user", "anomaly_profile_build"),
        ("Anomaly score, per transaction", "anomaly_score"), ("LDP release, per month", "ldp_release")]


def load(folder):
    runs = [json.loads(p.read_text()) for p in sorted(Path(folder).glob("finbench_*.json"))]
    runs = [r for r in runs if r["device"].get("machine") != "jvm"]
    if not runs:
        sys.exit(f"no finbench_*.json in {folder}")
    ids = {(r["device"]["machine"], r["device"].get("system")) for r in runs}
    if len(ids) != 1:
        sys.exit(f"{folder} mixes devices or OS versions: {ids}")
    return runs


def esc(s):
    return str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def cell(runs, key):
    med = np.array([r[key]["median_us"] for r in runs])
    p90 = np.mean([r[key]["p90_us"] for r in runs])
    if med.max() < TICK_US / 2:
        return f"$<{TICK_US:.3f}$\\textsuperscript{{a}} & ${p90:.2f}$"
    sd = med.std(ddof=1) if len(med) > 1 else 0.0
    return f"${med.mean():.2f} \\pm {sd:.2f}$ & ${p90:.2f}$"


def mb(runs, key):
    v = np.array([r[key] for r in runs]) / 2 ** 20
    return f"{v.min():.1f}--{v.max():.1f}"


def meta(runs, label):
    d = runs[0]["device"]
    android = str(d.get("system", "")).startswith("Android")
    impl = "Java, scalar loops" if android else "Swift, Accelerate for dense FP32"
    soc = d.get("soc") or "not reported"
    names = {"ac": "charging (wall adapter)", "usb": "charging (USB)", "wireless": "charging (wireless)",
             "unplugged": "on battery", "charging": "charging", "full": "full, plugged in"}
    power = sorted({names.get(r["device"].get("battery_state_start"), "unknown") for r in runs})
    t = sorted(datetime.fromisoformat(r["started_at"].replace("Z", "+00:00")).timestamp() for r in runs)
    dur = {datetime.fromisoformat(r["started_at"].replace("Z", "+00:00")).timestamp(): r["duration_s"] for r in runs}
    gaps = [t[i + 1] - t[i] - dur[t[i]] for i in range(len(t) - 1)]
    lo, hi = (round(min(gaps)), round(max(gaps))) if gaps else (None, None)
    pause = "--" if lo is None else (f"{lo} s" if lo == hi else f"{lo}--{hi} s")
    thermal = sorted({r["device"].get("thermal_state_start", "?") for r in runs} | {r["device"].get("thermal_state_end", "?") for r in runs})
    metric = "PSS" if android else "phys\\_footprint"
    match = min(min(a["match_python_fp32"], a["match_python_int8"]) for r in runs for a in r["accuracy"])
    auc = sorted({round(r["anomaly_auc_device"], 4) for r in runs})
    return {
        "Device": esc(label),
        "Model identifier": esc(d.get("model") if android else d["machine"]),
        "Operating system": esc(d["system"]),
        "SoC (as reported)": esc(soc),
        "CPU cores": str(d["cpu_count"]),
        "Implementation": impl,
        "Runs": str(len(runs)),
        "Pause between runs": pause,
        "Power during runs": esc(", ".join(power)),
        "Thermal state, start and end": esc(", ".join(thermal)),
        "Match with Python predictions": f"{100 * match:.1f}\\%",
        "Anomaly AUC on device": ", ".join(f"{a:.4f}" for a in auc),
        "Memory metric": metric,
        "Memory after loading (MB)": mb(runs, "footprint_after_load_bytes"),
        "Peak memory (MB)": mb(runs, "footprint_peak_bytes"),
    }


def main(args):
    if len(args) % 2:
        sys.exit("usage: device_table.py LABEL FOLDER [LABEL FOLDER ...]")
    groups = [(args[i], load(args[i + 1])) for i in range(0, len(args), 2)]
    n = len(groups)
    head = " & ".join(f"\\multicolumn{{2}}{{c}}{{{esc(lab)}}}" for lab, _ in groups)
    rule = " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(n))
    sub = " & ".join(["Median & p90"] * n)
    body = [f"{label} & " + " & ".join(cell(runs, key) for _, runs in groups) + " \\\\" for label, key in ROWS]
    metas = [meta(runs, lab) for lab, runs in groups]
    mrows = [f"{k} & " + " & ".join(m[k] for m in metas) + " \\\\" for k in metas[0] if k != "Device"]
    rounds = groups[0][1][0]["rounds"]
    tex = rf"""\begin{{table}}[t]
\centering
\small
\caption{{Latency on the phones in microseconds per call. Median: mean $\pm$ SD over runs of the per-run median; p90: mean over runs. Each run times every call over {rounds} rounds of 2{{,}}000 descriptors.}}
\label{{tab:device}}
\begin{{tabular}}{{l{'rr' * n}}}
\toprule
 & {head} \\
{rule}
Operation & {sub} \\
\midrule
{chr(10).join(body)}
\bottomrule
\end{{tabular}}

\smallskip
\footnotesize\textsuperscript{{a}}Below the clock resolution of about 0.042\,$\mu$s; every run reported a median of zero.
\end{{table}}

\begin{{table}}[t]
\centering
\small
\caption{{Devices and run conditions for Table~\ref{{tab:device}}. Memory covers the whole benchmark process, including parsed test data and timing buffers; the two metrics differ and are not comparable across platforms.}}
\label{{tab:devicemeta}}
\begin{{tabular}}{{l{'l' * n}}}
\toprule
 & {" & ".join(m["Device"] for m in metas)} \\
\midrule
{chr(10).join(mrows)}
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    (ROOT / "device.tex").write_text(tex)
    print(tex)


if __name__ == "__main__":
    main(sys.argv[1:])
