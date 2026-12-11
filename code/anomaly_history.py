import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments import auc
from real_experiments import logreg_fit

OUT = Path(__file__).resolve().parent.parent / "results" / "anomaly_history"
FEATURES = ["category", "period", "weekday", "amount_category", "amount_user", "merchant", "merchant_new"]


def smoothed(hist_keys, test_keys, prior, user_total, alpha=5.0):
    keys, cnt = np.unique(hist_keys, return_counts=True)
    pos = np.minimum(np.searchsorted(keys, test_keys), len(keys) - 1)
    c = np.where(keys[pos] == test_keys, cnt[pos], 0)
    return (c + alpha * prior) / (user_total + alpha), c


def frequency_feature(hu, hv, u, v, k, user_total):
    pop = np.bincount(hv, minlength=k) + 1.0
    pop /= pop.sum()
    p, _ = smoothed(hu * k + hv, u * k + v, pop[v], user_total)
    return -np.log(p)


def features(hist, test, n_cat, n_users):
    hu, u = hist.user.to_numpy().astype(np.int64), test.user.to_numpy().astype(np.int64)
    hc, c = hist.category.to_numpy(), test.category.to_numpy()
    total = np.bincount(hu, minlength=n_users).astype(float)
    tot = total[u]
    F = {
        "category": frequency_feature(hu, hc, u, c, n_cat, tot),
        "period": frequency_feature(hu, hist.period.to_numpy(), u, test.period.to_numpy(), 31, tot),
        "weekday": frequency_feature(hu, hist.day.to_numpy() % 7, u, test.day.to_numpy() % 7, 7, tot),
    }
    la, lt = np.log(hist.amount.to_numpy() + 1), np.log(test.amount.to_numpy() + 1)
    key, k = hu * n_cat + hc, u * n_cat + c
    s1 = np.bincount(key, la, minlength=n_users * n_cat)
    s2 = np.bincount(key, la * la, minlength=n_users * n_cat)
    nn = np.bincount(key, minlength=n_users * n_cat)
    pc_mu = np.array([la[hc == j].mean() if (hc == j).any() else la.mean() for j in range(n_cat)])
    pc_sd = np.array([la[hc == j].std() + 0.1 if (hc == j).any() else la.std() for j in range(n_cat)])
    mu = np.where(nn >= 3, s1 / np.maximum(nn, 1), np.tile(pc_mu, n_users))
    sd = np.where(nn >= 3, np.sqrt(np.maximum(s2 / np.maximum(nn, 1) - mu ** 2, 0)) + 0.1, np.tile(pc_sd, n_users))
    F["amount_category"] = np.abs(lt - mu[k]) / sd[k]
    n = np.maximum(total, 1)
    gm = np.bincount(hu, la, minlength=n_users) / n
    gs = np.sqrt(np.maximum(np.bincount(hu, la * la, minlength=n_users) / n - gm ** 2, 0)) + 0.1
    F["amount_user"] = np.abs(lt - gm[u]) / gs[u]
    hm, m = hist.mid.to_numpy().astype(np.int64), test.mid.to_numpy().astype(np.int64)
    n_m = int(max(hm.max(), m.max())) + 1
    pop_m = np.bincount(hm, minlength=n_m) + 0.5
    pop_m /= pop_m.sum()
    p, cnt = smoothed(hu * n_m + hm, u * n_m + m, pop_m[m], tot)
    F["merchant"] = -np.log(p)
    F["merchant_new"] = (cnt == 0).astype(float)
    return F


def inject(test, n_users, rng, frac=0.02):
    test = test.copy()
    test["label"] = 0
    n_inj = int(frac * len(test))
    src = test.sample(n_inj, random_state=int(rng.integers(1 << 30)))
    inj = src.copy()
    inj["user"] = (src.user.to_numpy() + rng.integers(1, n_users, size=n_inj)) % n_users
    inj["label"] = 1
    return pd.concat([test, inj], ignore_index=True)


def standardize(F, names, ref=None):
    X = np.column_stack([F[n] for n in names])
    if ref is None:
        ref = (X.mean(0), X.std(0) + 1e-9)
    return (X - ref[0]) / ref[1], ref


def run(df, n_cat, seed):
    rng = np.random.default_rng(seed + 11)
    n_users = int(df.user.max()) + 1
    df = df.assign(mid=pd.factorize(df.merchant_key)[0])
    cal_hist, cal_test = df[df.month < 7], inject(df[(df.month >= 7) & (df.month < 10)], n_users, rng)
    hist, test = df[df.month < 10], inject(df[df.month >= 10], n_users, rng)
    Fc = features(cal_hist, cal_test, n_cat, n_users)
    Ft = features(hist, test, n_cat, n_users)
    y, yc = test.label.to_numpy(), cal_test.label.to_numpy()
    res = {"seed": seed, "n_test": int(len(test)), "n_injected": int(y.sum())}
    res["auc_baseline_3"] = auc(Ft["category"] + Ft["period"] + Ft["amount_category"], y)
    res["auc_single"] = {n: auc(Ft[n], y) for n in FEATURES}
    res["auc_sum_7"] = auc(sum(Ft[n] for n in FEATURES), y)
    Xc, ref = standardize(Fc, FEATURES)
    sub = rng.choice(len(yc), size=min(len(yc), 400000), replace=False)
    w, b = logreg_fit(Xc[sub], yc[sub], lam=1.0)
    Xt, _ = standardize(Ft, FEATURES, ref)
    res["auc_logreg_7"] = auc(Xt @ w, y)
    res["logreg_weights"] = dict(zip(FEATURES, [float(v) for v in w]))
    hist_m = hist.groupby("user").mid.nunique()
    res["merchants_per_user_median"] = float(hist_m.median())
    res["merchants_per_user_p95"] = float(hist_m.quantile(0.95))
    return res


def load(name, src):
    if name == "sim":
        import synth
        def make(seed):
            df, _, _, _ = synth.generate(seed=seed)
            return df.assign(period=df.hour, merchant_key=df.merchant), 15
        return make
    if name == "berka":
        import berka
        df, _ = berka.load(src)
        df = df.assign(period=df.dom, merchant_key=df.counterparty.astype(str))
        return lambda seed: (df, len(berka.CATEGORIES))
    import ttrs
    df, _, cats = ttrs.load(src)
    df = df.assign(period=df.dom, merchant_key=df.merchant)
    return lambda seed: (df, len(cats))


if __name__ == "__main__":
    name = sys.argv[1]
    src = sys.argv[2] if len(sys.argv) > 2 else None
    make = load(name, src)
    OUT.mkdir(parents=True, exist_ok=True)
    runs = []
    for seed in (0, 1, 2):
        t0 = time.time()
        df, n_cat = make(seed)
        r = run(df, n_cat, seed)
        r["runtime_s"] = time.time() - t0
        runs.append(r)
        print(name, seed, round(r["auc_baseline_3"], 4), round(r["auc_sum_7"], 4), round(r["auc_logreg_7"], 4), flush=True)
    (OUT / f"{name}.json").write_text(json.dumps(runs, indent=1))
