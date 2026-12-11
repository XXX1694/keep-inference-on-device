import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import synth
import experiments as ex

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
DST = ROOT / "ios" / "FinBench" / "Resources"


def main(seed=0, n_strings=2000, n_users=200):
    DST.mkdir(parents=True, exist_ok=True)
    W = np.load(RES / "cat_W_fp32.npy").astype("<f4")
    b = np.load(RES / "cat_b.npy").astype("<f4")
    q = np.load(RES / "cat_W_int8.npy").astype(np.int8)
    sc = np.load(RES / "cat_scale.npy").astype("<f4")
    np.ascontiguousarray(W.T).tofile(DST / "cat_W_fp32_rowmajor_out_in.bin")
    np.ascontiguousarray(q.T).tofile(DST / "cat_W_int8_rowmajor_out_in.bin")
    b.tofile(DST / "cat_b.bin")
    sc.tofile(DST / "cat_scale.bin")

    rng = np.random.default_rng(seed + 100)
    df, users, names, mcat = synth.generate(seed=seed)
    M = len(names)
    perm = rng.permutation(M)
    tr_m, te_m = perm[: int(0.7 * M)], perm[int(0.7 * M):]
    r2 = np.random.default_rng(seed + 999)
    items = []
    for tag, pool in (("seen", tr_m), ("unseen", te_m)):
        for m in r2.choice(pool, size=n_strings // 2):
            s = synth.noisy_descriptor(r2, names[m])
            x = ex.featurize([s])
            items.append({"s": s, "y": int(mcat[m]), "split": tag,
                          "py_fp32": int((x @ W + b).argmax()),
                          "py_int8": int((x @ (q.astype(np.float32) * sc) + b).argmax())})
    (DST / "cat_test.json").write_text(json.dumps({"d_hash": ex.D_HASH, "n_classes": int(len(b)),
                                                   "classes": synth.CATEGORIES, "items": items}))

    hist = df[df.month < 10]
    test = df[df.month >= 10]
    C = len(synth.CATEGORIES)
    pop_c = np.bincount(hist.category, minlength=C) + 1.0
    pop_c /= pop_c.sum()
    pop_h = np.bincount(hist.hour, minlength=24) + 1.0
    pop_h /= pop_h.sum()
    sel = r2.choice(users.user.to_numpy(), size=n_users, replace=False)
    profiles = []
    for u in sel:
        h = hist[hist.user == u]
        t = test[test.user == u]
        other = test[test.user != u].sample(max(1, int(0.02 * len(t))), random_state=int(u))
        tx = [{"c": int(r.category), "h": int(r.hour), "a": float(r.amount), "y": 0} for r in t.itertuples()]
        tx += [{"c": int(r.category), "h": int(r.hour), "a": float(r.amount), "y": 1} for r in other.itertuples()]
        cnt = np.bincount(h.category, minlength=C).astype(float)
        hb = np.bincount(h.hour, minlength=24).astype(float)
        la = np.log(h.amount.to_numpy() + 1)
        mu, sd, n = [], [], []
        for c in range(C):
            v = la[h.category.to_numpy() == c]
            n.append(int(len(v)))
            mu.append(float(v.mean()) if len(v) else 0.0)
            sd.append(float(v.std()) if len(v) else 0.0)
        profiles.append({"user": int(u), "cat_counts": cnt.tolist(), "hour_counts": hb.tolist(),
                         "log_mu": mu, "log_sd": sd, "n": n,
                         "monthly": ex.monthly_matrix(df[df.user == u].assign(user=0), 1)[0].tolist(),
                         "tx": tx})
    pc_mu, pc_sd = [], []
    la_all = np.log(hist.amount.to_numpy() + 1)
    for c in range(C):
        v = la_all[hist.category.to_numpy() == c]
        pc_mu.append(float(v.mean()))
        pc_sd.append(float(v.std()))
    (DST / "anomaly_test.json").write_text(json.dumps({
        "pop_c": pop_c.tolist(), "pop_h": pop_h.tolist(), "pc_mu": pc_mu, "pc_sd": pc_sd,
        "prior_strength": 5.0, "min_n": 3, "clip_b": ex.CLIP_B,
        "amount_edges": ex.AMOUNT_EDGES_KZT.tolist(), "profiles": profiles}))
    print("exported to", DST)


if __name__ == "__main__":
    main()
