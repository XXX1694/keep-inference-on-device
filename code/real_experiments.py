import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import berka
from experiments import auc, unicity, EPS_GRID

OUT = Path(__file__).resolve().parent.parent / "results" / "berka"
C = len(berka.CATEGORIES)
OUT_IDX = np.array([i for i, c in enumerate(berka.CATEGORIES) if c in berka.OUTFLOW])


def round_sig(x, s=2):
    if x <= 0:
        return float(x)
    d = int(np.floor(np.log10(x))) - (s - 1)
    return float(np.round(x / 10 ** d) * 10 ** d)


def monthly_matrix(df, n_users):
    g = df.groupby(["user", "month", "category"]).amount.sum()
    A = np.zeros((n_users, 12, C))
    u, m, c = (g.index.get_level_values(i).to_numpy() for i in range(3))
    A[u, m, c] = g.to_numpy()
    return A


def ldp_release(A, eps, rng, B):
    tot = A.sum(-1, keepdims=True)
    f = np.minimum(1.0, B / np.maximum(tot, 1e-9))
    Ac = A * f
    return Ac + rng.laplace(0.0, 2 * B / eps, size=A.shape), Ac


def representations(df, edges):
    amt_c = np.round(df.amount.to_numpy() * 100).astype(np.int64)
    amt_b = np.digitize(df.amount.to_numpy(), edges)
    cat = df.category.to_numpy().astype(np.int64)
    day = df.day.to_numpy().astype(np.int64)
    week = df.week.to_numpy().astype(np.int64)
    cp = pd.factorize(df.counterparty)[0].astype(np.int64)
    return {
        "R0_raw": ((cat * 400 + day) * 10**9 + amt_c) * 10**6 + cp,
        "R1_category_day_amount": (cat * 400 + day) * 10**9 + amt_c,
        "R2_category_week_amount": (cat * 60 + week) * 10**9 + amt_c,
        "R3_category_week_bucket": (cat * 60 + week) * 10 + amt_b,
        "R1b_category_day": cat * 400 + day,
        "day_amount_only": day * 10**9 + amt_c,
    }


def logreg_fit(X, y, lam=1.0, iters=30):
    w = np.zeros(X.shape[1])
    b = 0.0
    for _ in range(iters):
        z = X @ w + b
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        r = p * (1 - p) + 1e-9
        g_w = X.T @ (p - y) + lam * w
        g_b = (p - y).sum()
        H = X.T @ (X * r[:, None]) + lam * np.eye(X.shape[1])
        Hb = r.sum()
        Hwb = X.T @ r
        Hfull = np.block([[H, Hwb[:, None]], [Hwb[None, :], np.array([[Hb]])]])
        step = np.linalg.solve(Hfull, np.concatenate([g_w, [g_b]]))
        w -= step[:-1]
        b -= step[-1]
    return w, b


def cv_auc(X, y, rng, folds=5):
    idx = rng.permutation(len(y))
    parts = np.array_split(idx, folds)
    scores = np.zeros(len(y))
    for k in range(folds):
        te = parts[k]
        tr = np.concatenate([parts[j] for j in range(folds) if j != k])
        mu = X[tr].mean(0)
        sd = X[tr].std(0) + 1e-9
        w, b = logreg_fit((X[tr] - mu) / sd, y[tr].astype(float))
        scores[te] = ((X[te] - mu) / sd) @ w + b
    return auc(scores, y.astype(int))


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def attribute_inference(df, users, A, edges, rng, B):
    n = len(users)
    cnt = np.zeros((n, C))
    np.add.at(cnt, (df.user.to_numpy(), df.category.to_numpy()), 1)
    raw = np.hstack([np.log1p(A.sum(1)), np.log1p(cnt)])
    nb = len(edges) + 1
    r3 = np.zeros((n, C * nb))
    np.add.at(r3, (df.user.to_numpy(), df.category.to_numpy() * nb + np.digitize(df.amount.to_numpy(), edges)), 1)
    r3 = np.log1p(r3)
    targets = {
        "female": (np.ones(n, bool), users.female.to_numpy()),
        "age_60_plus": (np.ones(n, bool), (users.age.to_numpy() >= 60).astype(int)),
        "bad_loan_among_borrowers": (users.has_loan.to_numpy() == 1, users.bad_loan.fillna(0).to_numpy().astype(int)),
    }
    ldp = {eps: slog(ldp_release(A, eps, rng, B)[0].sum(1) / B) for eps in EPS_GRID}
    res = {}
    for name, (mask, y) in targets.items():
        y = y[mask]
        r = {"n": int(mask.sum()), "positives": int(y.sum()), "base_rate": float(y.mean()) if mask.any() else None}
        if y.sum() >= 10 and (len(y) - y.sum()) >= 10:
            r["auc_cloud_raw"] = cv_auc(raw[mask], y, rng)
            r["auc_transformed_records_R3"] = cv_auc(r3[mask], y, rng)
            for eps in EPS_GRID:
                r[f"auc_ldp_eps{eps}"] = cv_auc(ldp[eps][mask], y, rng)
        res[name] = r
    return res


def task_forecast(A, users, rng, B):
    out = A[:, :, OUT_IDX].sum(-1)
    y = out[:, 11]
    def wape(pred):
        return float(np.abs(pred - y).sum() / y.sum())
    res = {"wape_local_mean3": wape(out[:, 8:11].mean(1))}
    dist = users.district_id.to_numpy()
    pop = np.zeros(len(y))
    for d in np.unique(dist):
        pop[dist == d] = out[dist == d, 8:11].mean()
    res["wape_population_district_mean"] = wape(pop)
    res["wape_population_global_mean"] = wape(np.full(len(y), out[:, 8:11].mean()))
    for eps in EPS_GRID:
        noisy, _ = ldp_release(A[:, 8:11, :], eps, rng, B)
        res[f"wape_cloud_ldp_eps{eps}"] = wape(noisy[:, :, OUT_IDX].sum(-1).mean(1))
    return res


def task_benchmark(A, rng, B):
    res = {}
    true = A.mean(axis=(0, 1))
    for eps in EPS_GRID:
        noisy, _ = ldp_release(A, eps, rng, B)
        res[f"rel_err_ldp_eps{eps}"] = float(np.abs(noisy.mean(axis=(0, 1)) - true).sum() / true.sum())
    res["frac_user_months_clipped"] = float((A.sum(-1) > B).mean())
    res["clip_bias"] = float(np.abs(ldp_release(A, 1.0, rng, B)[1].mean(axis=(0, 1)) - true).sum() / true.sum())
    res["n_reports"] = int(A.shape[0] * A.shape[1])
    for eps in EPS_GRID:
        for n in (10**4, 10**5, 10**6, 10**7):
            sd = np.sqrt(2) * 2 * B / eps / np.sqrt(n * 12)
            res[f"analytic_rel_err_eps{eps}_users{n}"] = float(C * sd * np.sqrt(2 / np.pi) / true.sum())
    return res


def task_anomaly(df, A, edges, rng, B, frac=0.02):
    hist = df[df.month < 10]
    test = df[df.month >= 10].copy()
    test["label"] = 0
    n_users = A.shape[0]
    n_inj = int(frac * len(test))
    src = test.sample(n_inj, random_state=int(rng.integers(1 << 30)))
    inj = src.copy()
    inj["user"] = (src.user.to_numpy() + rng.integers(1, n_users, size=n_inj)) % n_users
    inj["label"] = 1
    test = pd.concat([test, inj], ignore_index=True)
    hu, hc, hd = hist.user.to_numpy(), hist.category.to_numpy(), hist.dom.to_numpy()
    pop_c = np.bincount(hc, minlength=C) + 1.0
    pop_c /= pop_c.sum()
    cnt = np.zeros((n_users, C))
    np.add.at(cnt, (hu, hc), 1)
    p_uc = (cnt + 5 * pop_c) / (cnt.sum(1, keepdims=True) + 5)
    db = np.zeros((n_users, 31))
    np.add.at(db, (hu, hd), 1)
    pop_d = db.sum(0) + 1
    pop_d /= pop_d.sum()
    p_ud = (db + 5 * pop_d) / (db.sum(1, keepdims=True) + 5)
    la = np.log(hist.amount.to_numpy() + 1)
    key = hu * C + hc
    s1 = np.bincount(key, la, minlength=n_users * C)
    s2 = np.bincount(key, la * la, minlength=n_users * C)
    nn = np.bincount(key, minlength=n_users * C)
    pc_mu = np.array([la[hc == c].mean() if (hc == c).any() else la.mean() for c in range(C)])
    pc_sd = np.array([la[hc == c].std() + 0.1 if (hc == c).any() else la.std() for c in range(C)])
    mu = np.where(nn >= 3, s1 / np.maximum(nn, 1), np.tile(pc_mu, n_users))
    sd = np.where(nn >= 3, np.sqrt(np.maximum(s2 / np.maximum(nn, 1) - mu ** 2, 0)) + 0.1, np.tile(pc_sd, n_users))
    u, c, d = test.user.to_numpy(), test.category.to_numpy(), test.dom.to_numpy()
    lt = np.log(test.amount.to_numpy() + 1)
    k = u * C + c
    lab = test.label.to_numpy()
    res = {"n_test": int(len(test)), "n_injected": int(n_inj)}
    res["auc_local_personal"] = auc(-np.log(p_uc[u, c]) - np.log(p_ud[u, d]) + np.abs(lt - mu[k]) / sd[k], lab)
    res["auc_population_only"] = auc(-np.log(pop_c[c]) - np.log(pop_d[d]) + np.abs(lt - pc_mu[c]) / pc_sd[c], lab)
    bucket = np.digitize(test.amount.to_numpy(), edges)
    pb = np.zeros((C, len(edges) + 1))
    np.add.at(pb, (hc, np.digitize(hist.amount.to_numpy(), edges)), 1)
    pb = (pb + 1) / (pb + 1).sum(1, keepdims=True)
    for eps in EPS_GRID:
        noisy, _ = ldp_release(A[:, :10, :], eps, rng, B)
        prof = np.maximum(noisy.sum(1), 0) + 1e-9
        prof = prof / prof.sum(1, keepdims=True)
        prof = 0.5 * prof + 0.5 * pop_c
        res[f"auc_cloud_transformed_eps{eps}"] = auc(-np.log(prof[u, c]) - np.log(pb[c, bucket]), lab)
    return res


def k_anonymity(A, users):
    out = A[:, :, OUT_IDX].sum(-1).mean(1)
    q = np.digitize(out, np.quantile(out, [0.2, 0.4, 0.6, 0.8]))
    top = A.sum(1).argmax(1)
    dist = users.district_id.to_numpy().astype(np.int64)
    res = {}
    profiles = {
        "district_top_quintile": dist * 1000 + top * 10 + q,
        "district_quintile": dist * 10 + q,
        "top_quintile": top * 10 + q,
    }
    for name, key in profiles.items():
        sizes = pd.Series(key).map(pd.Series(key).value_counts()).to_numpy()
        for k in (5, 10, 25, 50, 100):
            res[f"{name}_suppressed_k{k}"] = float((sizes < k).mean())
    return res


def describe(df, users, A, B, edges):
    return {
        "n_accounts": int(len(users)),
        "n_txn": int(len(df)),
        "txn_per_account_month": float(len(df) / (len(users) * 12)),
        "category_share": {c: float((df.category == i).mean()) for i, c in enumerate(berka.CATEGORIES)},
        "clip_B_czk": B,
        "amount_bucket_edges_czk": [float(e) for e in edges],
        "female_share": float(users.female.mean()),
        "age_median": float(users.age.median()),
        "borrowers": int(users.has_loan.sum()),
        "bad_loans": int(users.bad_loan.fillna(0).sum()),
    }


def run(src, seed):
    t0 = time.time()
    rng = np.random.default_rng(seed + 7)
    df, users = berka.load(src)
    A = monthly_matrix(df, len(users))
    B = round_sig(float(np.quantile(A.sum(-1), 0.95)), 1)
    edges = np.array([round_sig(e) for e in np.quantile(df.amount.to_numpy(), [0.2, 0.4, 0.6, 0.8])])
    out = {"seed": seed, "data": describe(df, users, A, B, edges)}
    out["unicity"] = {k: unicity(df, v, rng) for k, v in representations(df, edges).items()}
    out["attribute_inference"] = attribute_inference(df, users, A, edges, rng, B)
    out["forecast"] = task_forecast(A, users, rng, B)
    out["benchmark"] = task_benchmark(A, rng, B)
    out["anomaly"] = task_anomaly(df, A, edges, rng, B)
    out["k_anonymity"] = k_anonymity(A, users)
    out["runtime_s"] = time.time() - t0
    return out


if __name__ == "__main__":
    src = sys.argv[1]
    seeds = [int(s) for s in sys.argv[2:]] or [0, 1, 2]
    OUT.mkdir(parents=True, exist_ok=True)
    for s in seeds:
        out = run(src, s)
        (OUT / f"run_seed{s}.json").write_text(json.dumps(out, indent=1))
        print(json.dumps({k: out[k] for k in ("seed", "data", "runtime_s")}, indent=1))
