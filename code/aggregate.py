import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "figures" / "data"
EPS = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]


def flat(d, p=""):
    out = {}
    for k, v in d.items():
        key = f"{p}{k}"
        if isinstance(v, dict):
            out.update(flat(v, key + "."))
        elif isinstance(v, (int, float)):
            out[key] = float(v)
    return out


def main():
    runs = [json.loads(f.read_text()) for f in sorted(RES.glob("run_seed*.json"))]
    fl = [flat(r) for r in runs]
    keys = sorted(set.intersection(*[set(f) for f in fl]))
    summ = {k: {"mean": float(np.mean([f[k] for f in fl])), "sd": float(np.std([f[k] for f in fl], ddof=1)),
                "values": [f[k] for f in fl]} for k in keys}
    summ["_n_seeds"] = len(runs)
    (RES / "summary.json").write_text(json.dumps(summ, indent=1))
    m = lambda k: summ[k]["mean"]
    s = lambda k: summ[k]["sd"]

    reps = ["R0_raw", "R1_category", "R1b_merchant_day", "R2_cat_week", "R3_cat_week_bucket"]
    with open(FIG / "unicity.csv", "w") as f:
        f.write("p," + ",".join(r.replace("_", "") for r in reps) + "\n")
        for p in (1, 2, 4, 8, 16):
            f.write(f"{p}," + ",".join(f"{m(f'unicity.{r}.p{p}'):.4f}" for r in reps) + "\n")
    with open(FIG / "anomaly.csv", "w") as f:
        f.write("eps,cloud,cloudsd,local,population\n")
        for e in EPS:
            f.write(f"{e},{m(f'anomaly.auc_cloud_transformed_eps{e}'):.4f},{s(f'anomaly.auc_cloud_transformed_eps{e}'):.4f},"
                    f"{m('anomaly.auc_local_personal'):.4f},{m('anomaly.auc_population_only'):.4f}\n")
    with open(FIG / "attr.csv", "w") as f:
        f.write("eps,ldpauc,ldpaucsd,ldpbacc,r3auc\n")
        for e in EPS:
            f.write(f"{e},{m(f'attribute_inference.auc_ldp_eps{e}'):.4f},{s(f'attribute_inference.auc_ldp_eps{e}'):.4f},"
                    f"{m(f'attribute_inference.balanced_acc_ldp_eps{e}'):.4f},{m('attribute_inference.auc_transformed_records_R3'):.4f}\n")
    with open(FIG / "benchmark.csv", "w") as f:
        f.write("users," + ",".join(f"e{str(e).replace('.', 'p')}" for e in EPS) + "\n")
        for u in (10000, 100000, 1000000, 10000000):
            f.write(f"{u}," + ",".join(f"{m(f'benchmark.analytic_rel_err_eps{e}_users{u}'):.5f}" for e in EPS) + "\n")
    with open(FIG / "benchmark_empirical.csv", "w") as f:
        f.write("eps,relerr,relerrsd\n")
        for e in EPS:
            f.write(f"{e},{m(f'benchmark.rel_err_ldp_eps{e}'):.4f},{s(f'benchmark.rel_err_ldp_eps{e}'):.4f}\n")
    with open(FIG / "kanon.csv", "w") as f:
        f.write("k,citytopq,cityq,topq\n")
        for k in (5, 10, 25, 50, 100):
            f.write(f"{k},{m(f'k_anonymity.city_top_quintile_suppressed_k{k}'):.4f},"
                    f"{m(f'k_anonymity.city_quintile_suppressed_k{k}'):.4f},{m(f'k_anonymity.top_quintile_suppressed_k{k}'):.4f}\n")
    for k in keys:
        if any(t in k for t in ("acc_", "wape", "auc_local", "auc_population", "entropy", "distinct", "clip", "payload", "n_txn", "agree", "R3")):
            print(f"{k:70s} {m(k):.4f} ± {s(k):.4f}")


if __name__ == "__main__":
    main()
