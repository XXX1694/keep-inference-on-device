import gzip
import io
from pathlib import Path

import numpy as np
import pandas as pd

START = pd.Timestamp("2019-03-01")
END = pd.Timestamp("2020-03-01")
DTYPES = {
    "party_rk": "int32",
    "financial_account_type_cd": "int8",
    "transaction_type_desc": "int8",
    "merchant_type": "int32",
    "merchant_group_rk": "int32",
    "category": "int16",
    "transaction_amt": "float64",
}


def _open(src):
    src = Path(src)
    if src.is_dir():
        parts = sorted(src.glob("ttrs.csv.gz.part-*"))
        if parts:
            return gzip.open(io.BytesIO(b"".join(p.read_bytes() for p in parts)), "rt")
        src = next(iter(sorted(src.glob("*.csv.gz"))))
    return src


def load(src, start=START, end=END, min_txn=20):
    raw = pd.read_csv(_open(src), dtype=DTYPES, parse_dates=["transaction_dttm"])
    raw = raw[(raw.transaction_dttm >= start) & (raw.transaction_dttm < end)]
    keep = raw.party_rk.value_counts()
    raw = raw[raw.party_rk.isin(keep[keep >= min_txn].index)]
    users = pd.DataFrame({"party_rk": np.sort(raw.party_rk.unique())})
    uid = pd.Series(np.arange(len(users)), index=users.party_rk)
    cats = np.sort(raw.category.unique())
    cid = pd.Series(np.arange(len(cats)), index=cats)
    t = raw.transaction_dttm
    day = (t - start).dt.days.to_numpy()
    df = pd.DataFrame({
        "user": uid.loc[raw.party_rk.to_numpy()].to_numpy(),
        "day": day,
        "week": day // 7,
        "month": ((t.dt.year - start.year) * 12 + t.dt.month - start.month).to_numpy(),
        "dom": (t.dt.day - 1).to_numpy(),
        "category": cid.loc[raw.category.to_numpy()].to_numpy(),
        "amount": raw.transaction_amt.to_numpy(),
        "merchant": raw.merchant_type.to_numpy().astype(np.int64) * 10000 + raw.merchant_group_rk.to_numpy(),
        "merchant_known": (raw.merchant_group_rk.to_numpy() > 0),
        "account_type": raw.financial_account_type_cd.to_numpy(),
        "txn_type": raw.transaction_type_desc.to_numpy(),
    })
    return df.reset_index(drop=True), users, [int(c) for c in cats]
