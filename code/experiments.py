import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import synth

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(exist_ok=True)
D_HASH = 4096
EPS_GRID = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
CLIP_B = 1000000.0
AMOUNT_EDGES_KZT = np.array([1000, 5000, 20000, 100000])
C = len(synth.CATEGORIES)


def ngram_ids(s, n=3, d=D_HASH):
    s = f"^{s.lower()}$"
    return [zlib.crc32(s[i:i + n].encode()) % d for i in range(len(s) - n + 1)]


def featurize(strings, d=D_HASH):
    X = np.zeros((len(strings), d), dtype=np.float32)
    for i, s in enumerate(strings):
        for j in ngram_ids(s, d=d):
            X[i, j] += 1.0
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    return X


def train_softmax(X, y, k, epochs=12, lr=0.05, l2=1e-5, seed=0):
    rng = np.random.default_rng(seed)
    W = np.zeros((X.shape[1], k), dtype=np.float32)
    b = np.zeros(k, dtype=np.float32)
    m_w, v_w = np.zeros_like(W), np.zeros_like(W)
    m_b, v_b = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(epochs):
        idx = rng.permutation(len(X))
        for s in range(0, len(X), 256):
            bi = idx[s:s + 256]
            xb, yb = X[bi], y[bi]
            z = xb @ W + b
            z -= z.max(1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(1, keepdims=True)
            p[np.arange(len(bi)), yb] -= 1
            p /= len(bi)
            gW = xb.T @ p + l2 * W
            gb = p.sum(0)
            t += 1
            for g, m, v, prm in ((gW, m_w, v_w, W), (gb, m_b, v_b, b)):
                m *= 0.9
                m += 0.1 * g
                v *= 0.999
                v += 0.001 * g * g
                prm -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def quantize_int8(W):
    scale = np.abs(W).max(axis=0) / 127.0 + 1e-12
    q = np.clip(np.round(W / scale), -127, 127).astype(np.int8)
    return q, scale.astype(np.float32)


def auc(scores, labels):
    ranks = pd.Series(scores).rank(method="average").to_numpy()
    pos = labels == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def task_categorization(names, mcat, seed):
    rng = np.random.default_rng(seed + 100)
    M = len(names)
    perm = rng.permutation(M)
    tr_m, te_m = perm[: int(0.7 * M)], perm[int(0.7 * M):]
    def sample(ms, per):
        strs, ys = [], []
        for m in ms:
            for _ in range(per):
                strs.append(synth.noisy_descriptor(rng, names[m]))
                ys.append(mcat[m])
        return strs, np.array(ys)
    s_tr, y_tr = sample(tr_m, 10)
    s_seen, y_seen = sample(tr_m, 3)
    s_unseen, y_unseen = sample(te_m, 10)
    X_tr = featurize(s_tr)
    W, b = train_softmax(X_tr, y_tr, C, seed=seed)
    q, sc = quantize_int8(W)
    Wq = q.astype(np.float32) * sc
    res = {}
    for tag, s, y in (("seen", s_seen, y_seen), ("unseen", s_unseen, y_unseen)):
        X = featurize(s)
        res[f"acc_fp32_{tag}"] = float(((X @ W + b).argmax(1) == y).mean())
        res[f"acc_int8_{tag}"] = float(((X @ Wq + b).argmax(1) == y).mean())
        res[f"agree_fp32_int8_{tag}"] = float(((X @ W + b).argmax(1) == (X @ Wq + b).argmax(1)).mean())
    res["params"] = int(W.size + b.size)
    res["bytes_fp32"] = int(4 * (W.size + b.size))
    res["bytes_int8"] = int(W.size + 4 * sc.size + 4 * b.size)
    res["macs_per_inference_dense"] = int(W.size)
    res["n_train_strings"] = len(s_tr)
    res["n_unseen_merchants"] = int(len(te_m))
    return res, (W, b, q, sc)


def monthly_matrix(df, n_users):
    g = df.groupby(["user", "month", "category"]).amount.sum()
    A = np.zeros((n_users, 12, C))
    u, m, c = (g.index.get_level_values(i).to_numpy() for i in range(3))
    A[u, m, c] = g.to_numpy()
    return A


def ldp_release(A, eps, rng, B=CLIP_B):
    tot = A.sum(-1, keepdims=True)
    f = np.minimum(1.0, B / np.maximum(tot, 1e-9))
    Ac = A * f
    return Ac + rng.laplace(0.0, 2 * B / eps, size=A.shape), Ac


def task_forecast(A, users, rng):
    y = A[:, 11, :].sum(-1)
    res = {}
    def wape(pred):
        return float(np.abs(pred - y).sum() / y.sum())
    res["wape_local_mean3"] = wape(A[:, 8:11, :].sum(-1).mean(1))
    city = users.city.to_numpy()
    pop = np.zeros(len(y))
    for c in np.unique(city):
        pop[city == c] = A[city == c, 8:11, :].sum(-1).mean()
    res["wape_population_city_mean"] = wape(pop)
    for eps in EPS_GRID:
        noisy, _ = ldp_release(A[:, 8:11, :], eps, rng)
        res[f"wape_cloud_ldp_eps{eps}"] = wape(noisy.sum(-1).mean(1))
    return res


def task_benchmark(A, users, rng):
    res = {}
    true = A.mean(axis=(0, 1))
    for eps in EPS_GRID:
        noisy, clipped = ldp_release(A, eps, rng)
        est = noisy.mean(axis=(0, 1))
        res[f"rel_err_ldp_eps{eps}"] = float(np.abs(est - true).sum() / true.sum())
    res["frac_user_months_clipped"] = float((A.sum(-1) > CLIP_B).mean())
    res["clip_bias"] = float(np.abs(ldp_release(A, 1.0, rng)[1].mean(axis=(0, 1)) - true).sum() / true.sum())
    n_rep = A.shape[0] * A.shape[1]
    res["n_reports"] = int(n_rep)
    for eps in EPS_GRID:
        for n in (10**4, 10**5, 10**6, 10**7):
            sd = np.sqrt(2) * 2 * CLIP_B / eps / np.sqrt(n * 12)
            res[f"analytic_rel_err_eps{eps}_users{n}"] = float(C * sd * np.sqrt(2 / np.pi) / true.sum())
    return res


def task_anomaly(df, A, rng, frac=0.02):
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
    pop_c = np.bincount(hist.category, minlength=C) + 1.0
    pop_c /= pop_c.sum()
    cnt = np.zeros((n_users, C))
    np.add.at(cnt, (hist.user.to_numpy(), hist.category.to_numpy()), 1)
    p_uc = (cnt + 5 * pop_c) / (cnt.sum(1, keepdims=True) + 5)
    hb = np.zeros((n_users, 24))
    np.add.at(hb, (hist.user.to_numpy(), hist.hour.to_numpy()), 1)
    pop_h = hb.sum(0) + 1
    pop_h /= pop_h.sum()
    p_uh = (hb + 5 * pop_h) / (hb.sum(1, keepdims=True) + 5)
    la = np.log(hist.amount.to_numpy() + 1)
    key = hist.user.to_numpy() * C + hist.category.to_numpy()
    s1 = np.bincount(key, la, minlength=n_users * C)
    s2 = np.bincount(key, la * la, minlength=n_users * C)
    nn = np.bincount(key, minlength=n_users * C)
    pc_mu = np.array([la[hist.category.to_numpy() == c].mean() for c in range(C)])
    pc_sd = np.array([la[hist.category.to_numpy() == c].std() for c in range(C)])
    mu = np.where(nn >= 3, s1 / np.maximum(nn, 1), np.tile(pc_mu, n_users))
    sd = np.where(nn >= 3, np.sqrt(np.maximum(s2 / np.maximum(nn, 1) - mu ** 2, 0)) + 0.1, np.tile(pc_sd, n_users))
    u, c, h = test.user.to_numpy(), test.category.to_numpy(), test.hour.to_numpy()
    lt = np.log(test.amount.to_numpy() + 1)
    k = u * C + c
    lab = test.label.to_numpy()
    res = {"n_test": int(len(test)), "n_injected": int(n_inj)}
    personal = -np.log(p_uc[u, c]) - np.log(p_uh[u, h]) + np.abs(lt - mu[k]) / sd[k]
    res["auc_local_personal"] = auc(personal, lab)
    popscore = -np.log(pop_c[c]) - np.log(pop_h[h]) + np.abs(lt - pc_mu[c]) / pc_sd[c]
    res["auc_population_only"] = auc(popscore, lab)
    bucket = np.digitize(test.amount.to_numpy(), AMOUNT_EDGES_KZT)
    hist_b = np.digitize(hist.amount.to_numpy(), AMOUNT_EDGES_KZT)
    pb = np.zeros((C, len(AMOUNT_EDGES_KZT) + 1))
    np.add.at(pb, (hist.category.to_numpy(), hist_b), 1)
    pb = (pb + 1) / (pb + 1).sum(1, keepdims=True)
    for eps in EPS_GRID:
        noisy, _ = ldp_release(A[:, :10, :], eps, rng)
        prof = np.maximum(noisy.sum(1), 0) + 1e-9
        prof = prof / prof.sum(1, keepdims=True)
        prof = 0.5 * prof + 0.5 * pop_c
        sc = -np.log(prof[u, c]) - np.log(pb[c, bucket])
        res[f"auc_cloud_transformed_eps{eps}"] = auc(sc, lab)
    return res


def representations(df, names):
    amt_b = np.digitize(df.amount.to_numpy(), AMOUNT_EDGES_KZT)
    ts = df.day.to_numpy() * 1440 + df.hour.to_numpy() * 60 + df.minute.to_numpy()
    reps = {
        "R0_raw": (df.merchant.to_numpy().astype(np.int64) * 600000 + ts) * 100000 + (df.amount.to_numpy() // 10).astype(np.int64),
        "R1_category": (df.category.to_numpy().astype(np.int64) * 600000 + ts) * 100000 + (df.amount.to_numpy() // 10).astype(np.int64),
        "R2_cat_week": (df.category.to_numpy().astype(np.int64) * 60 + df.week.to_numpy()) * 100000 + (df.amount.to_numpy() // 10).astype(np.int64),
        "R3_cat_week_bucket": (df.category.to_numpy().astype(np.int64) * 60 + df.week.to_numpy()) * 10 + amt_b,
        "R1b_merchant_day": df.merchant.to_numpy().astype(np.int64) * 400 + df.day.to_numpy(),
    }
    return reps


def unicity(df, keys, rng, p_list=(1, 2, 4, 8, 16), n_targets=1000):
    pairs = pd.DataFrame({"user": df.user.to_numpy(), "key": keys}).drop_duplicates()
    sk = pairs.sort_values("key")
    k_sorted, u_by_k = sk.key.to_numpy(), sk.user.to_numpy()
    su = pairs.sort_values("user")
    u_sorted, k_by_u = su.user.to_numpy(), su.key.to_numpy()
    all_users = np.unique(u_sorted)
    targets = rng.choice(all_users, size=min(n_targets, len(all_users)), replace=False)
    res = {}
    for p in p_list:
        uniq = 0
        for t in targets:
            a, b2 = np.searchsorted(u_sorted, [t, t + 1])
            ks = k_by_u[a:b2]
            pick = rng.choice(ks, size=min(p, len(ks)), replace=False)
            cand = None
            for kk in pick:
                a2, b3 = np.searchsorted(k_sorted, [kk, kk + 1])
                us = np.unique(u_by_k[a2:b3])
                cand = us if cand is None else np.intersect1d(cand, us, assume_unique=True)
                if len(cand) == 1:
                    break
            uniq += int(len(cand) == 1)
        res[f"p{p}"] = uniq / len(targets)
    vc = pairs.key.value_counts()
    cnt = pd.Series(keys).value_counts().to_numpy().astype(float)
    pr = cnt / cnt.sum()
    res["entropy_bits"] = float(-(pr * np.log2(pr)).sum())
    res["distinct_values"] = int(len(cnt))
    res["frac_records_unique_value"] = float((pd.Series(keys).map(vc) == 1).mean())
    return res


def attribute_inference(A, rng, df):
    hc = synth.CATEGORIES.index("HEALTHCARE")
    tot = A[:, :, hc].sum(1)
    thr = np.quantile(tot, 0.9)
    lab = tot >= thr
    res = {"base_rate": float(lab.mean())}
    for eps in EPS_GRID:
        noisy, _ = ldp_release(A, eps, rng)
        est = noisy[:, :, hc].sum(1)
        pred = est >= np.quantile(est, 0.9)
        tpr = (pred & lab).sum() / lab.sum()
        tnr = (~pred & ~lab).sum() / (~lab).sum()
        res[f"balanced_acc_ldp_eps{eps}"] = float((tpr + tnr) / 2)
        res[f"auc_ldp_eps{eps}"] = auc(est, lab.astype(int))
    edges = np.concatenate([[100.0], AMOUNT_EDGES_KZT, [AMOUNT_EDGES_KZT[-1] * 5]])
    mids = np.sqrt(edges[:-1] * edges[1:])
    sub = df[df.category == hc]
    rep = mids[np.digitize(sub.amount.to_numpy(), AMOUNT_EDGES_KZT)]
    est = np.bincount(sub.user.to_numpy(), rep, minlength=A.shape[0])
    pred = est >= np.quantile(est, 0.9)
    tpr = (pred & lab).sum() / lab.sum()
    tnr = (~pred & ~lab).sum() / (~lab).sum()
    res["balanced_acc_transformed_records_R3"] = float((tpr + tnr) / 2)
    res["auc_transformed_records_R3"] = auc(est, lab.astype(int))
    return res


def k_anonymity(A, users):
    tot = A.sum(-1).mean(1)
    q = np.digitize(tot, np.quantile(tot, [0.2, 0.4, 0.6, 0.8]))
    top = A.sum(1).argmax(1)
    act = (A.sum(-1) > 0).sum(1)
    city = users.city.to_numpy()
    res = {}
    profiles = {
        "city_top_quintile": city * 1000 + top * 10 + q,
        "city_quintile": city * 10 + q,
        "top_quintile": top * 10 + q,
    }
    for name, key in profiles.items():
        sizes = pd.Series(key).map(pd.Series(key).value_counts()).to_numpy()
        for k in (5, 10, 25, 50, 100):
            res[f"{name}_suppressed_k{k}"] = float((sizes < k).mean())
    return res


def payload_bytes(df, names):
    lens = np.array([len(n) for n in names])
    per_txn = float(lens[df.merchant.to_numpy()].mean() + 8 + 8 + 8)
    txn_per_user_month = len(df) / (df.user.nunique() * 12)
    return {
        "cloud_only_bytes_per_user_month": per_txn * txn_per_user_month,
        "transformed_records_bytes_per_user_month": 4.0 * txn_per_user_month,
        "hybrid_ldp_bytes_per_user_month": 4.0 * C,
        "txn_per_user_month": txn_per_user_month,
    }


def run(seed):
    t0 = time.time()
    rng = np.random.default_rng(seed + 7)
    df, users, names, mcat = synth.generate(seed=seed)
    n_users = len(users)
    out = {"seed": seed, "n_users": n_users, "n_txn": int(len(df)), "n_merchants": int(len(names))}
    out["categorization"], model = task_categorization(names, mcat, seed)
    A = monthly_matrix(df, n_users)
    out["forecast"] = task_forecast(A, users, rng)
    out["benchmark"] = task_benchmark(A, users, rng)
    out["anomaly"] = task_anomaly(df, A, rng)
    reps = representations(df, names)
    out["unicity"] = {k: unicity(df, v, rng) for k, v in reps.items()}
    out["attribute_inference"] = attribute_inference(A, rng, df)
    out["k_anonymity"] = k_anonymity(A, users)
    out["payload"] = payload_bytes(df, names)
    out["runtime_s"] = time.time() - t0
    return out, model, df, names, mcat


if __name__ == "__main__":
    seeds = [int(s) for s in sys.argv[1:]] or [0]
    for s in seeds:
        out, model, df, names, mcat = run(s)
        (OUT / f"run_seed{s}.json").write_text(json.dumps(out, indent=1))
        if s == 0:
            W, b, q, sc = model
            np.save(OUT / "cat_W_fp32.npy", W)
            np.save(OUT / "cat_b.npy", b)
            np.save(OUT / "cat_W_int8.npy", q)
            np.save(OUT / "cat_scale.npy", sc)
        print(json.dumps(out, indent=1))
