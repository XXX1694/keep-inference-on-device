import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ttrs
import real_experiments as rx
from experiments import unicity, EPS_GRID

OUT = Path(__file__).resolve().parent.parent / "results" / "ttrs"


def representations(df, edges):
    amt_c = np.round(df.amount.to_numpy() * 100).astype(np.int64)
    amt_b = np.digitize(df.amount.to_numpy(), edges)
    cat = df.category.to_numpy().astype(np.int64)
    day = df.day.to_numpy().astype(np.int64)
    week = df.week.to_numpy().astype(np.int64)
    mer = pd.factorize(df.merchant)[0].astype(np.int64)
    return {
        "R0_raw_merchant_day_amount": ((mer * 400 + day) * 10**10 + amt_c),
        "R1_category_day_amount": (cat * 400 + day) * 10**10 + amt_c,
        "R2_category_week_amount": (cat * 60 + week) * 10**10 + amt_c,
        "R3_category_week_bucket": (cat * 60 + week) * 10 + amt_b,
        "R1b_category_day": cat * 400 + day,
        "merchant_day": mer * 400 + day,
        "merchant_week": mer * 60 + week,
        "day_amount_only": day * 10**10 + amt_c,
    }


def task_forecast(A, rng, B):
    out = A.sum(-1)
    y = out[:, 11]
    def wape(pred):
        return float(np.abs(pred - y).sum() / y.sum())
    res = {"wape_local_mean3": wape(out[:, 8:11].mean(1)), "wape_local_last": wape(out[:, 10])}
    res["wape_population_global_mean"] = wape(np.full(len(y), out[:, 8:11].mean()))
    top = A[:, :11].sum(1).argmax(1)
    q = np.digitize(out[:, :8].mean(1), np.quantile(out[:, :8].mean(1), [0.2, 0.4, 0.6, 0.8]))
    key = top * 10 + q
    coh = pd.Series(out[:, 8:11].mean(1)).groupby(key).transform("mean").to_numpy()
    res["wape_population_cohort_top_category_quintile"] = wape(coh)
    for eps in EPS_GRID:
        noisy, _ = rx.ldp_release(A[:, 8:11, :], eps, rng, B)
        res[f"wape_cloud_ldp_eps{eps}"] = wape(noisy.sum(-1).mean(1))
    return res


def k_anonymity(A):
    out = A.sum(-1).mean(1)
    q = np.digitize(out, np.quantile(out, [0.2, 0.4, 0.6, 0.8]))
    order = np.argsort(-A.sum(1), axis=1)
    top, second = order[:, 0], order[:, 1]
    res = {}
    profiles = {
        "top_quintile": top * 10 + q,
        "top_second_quintile": (top * 100 + second) * 10 + q,
    }
    for name, key in profiles.items():
        sizes = pd.Series(key).map(pd.Series(key).value_counts()).to_numpy()
        for k in (5, 10, 25, 50, 100):
            res[f"{name}_suppressed_k{k}"] = float((sizes < k).mean())
    return res


def describe(df, users, A, B, edges, cats):
    return {
        "n_users": int(len(users)),
        "n_txn": int(len(df)),
        "window": [str(ttrs.START.date()), str(ttrs.END.date())],
        "txn_per_user_month": float(len(df) / (len(users) * 12)),
        "n_categories": len(cats),
        "n_merchants": int(df.merchant.nunique()),
        "share_txn_merchant_known": float(df.merchant_known.mean()),
        "clip_B": B,
        "amount_bucket_edges": [float(e) for e in edges],
        "amount_median": float(df.amount.median()),
        "frac_user_months_empty": float((A.sum(-1) == 0).mean()),
    }


def run(src, seed):
    t0 = time.time()
    rng = np.random.default_rng(seed + 7)
    df, users, cats = ttrs.load(src)
    rx.C = len(cats)
    rx.OUT_IDX = np.arange(len(cats))
    A = rx.monthly_matrix(df, len(users))
    B = rx.round_sig(float(np.quantile(A.sum(-1), 0.95)), 1)
    edges = np.array([rx.round_sig(e) for e in np.quantile(df.amount.to_numpy(), [0.2, 0.4, 0.6, 0.8])])
    out = {"seed": seed, "data": describe(df, users, A, B, edges, cats)}
    out["unicity"] = {k: unicity(df, v, rng) for k, v in representations(df, edges).items()}
    out["forecast"] = task_forecast(A, rng, B)
    out["benchmark"] = rx.task_benchmark(A, rng, B)
    out["anomaly"] = rx.task_anomaly(df, A, edges, rng, B)
    out["k_anonymity"] = k_anonymity(A)
    out["runtime_s"] = time.time() - t0
    return out


if __name__ == "__main__":
    src = sys.argv[1]
    seeds = [int(s) for s in sys.argv[2:]] or [0, 1, 2]
    OUT.mkdir(parents=True, exist_ok=True)
    for s in seeds:
        out = run(src, s)
        (OUT / f"run_seed{s}.json").write_text(json.dumps(out, indent=1))
        print(json.dumps({k: out[k] for k in ("seed", "data", "runtime_s")}, indent=1), flush=True)
