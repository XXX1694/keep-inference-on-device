import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

CATEGORIES = [
    "CARD", "CASH_OUT", "TRANSFER_OUT", "HOUSEHOLD", "INSURANCE", "LOAN",
    "FEES", "SANCTION_INTEREST", "OTHER_OUT",
    "PENSION_IN", "INTEREST_IN", "CASH_IN", "TRANSFER_IN",
]
SENSITIVE = {"SANCTION_INTEREST", "LOAN", "PENSION_IN"}
OUTFLOW = set(CATEGORIES[:9])
START = pd.Timestamp("1998-01-01")
DAYS = 365


TERADATA = {
    "trans": ["trans_id", "account_id", "date", "amount", "balance", "type", "operation", "k_symbol", "bank", "account"],
    "account": ["account_id", "district_id", "date", "frequency"],
    "client": ["client_id", "birth", "gender", "district_id"],
    "disp": ["disp_id", "client_id", "account_id", "type"],
    "loan": ["loan_id", "account_id", "date", "amount", "duration", "payments", "status"],
    "card": ["card_id", "disp_id", "type", "issued"],
    "district": ["district_id", "name", "region"] + [f"A{i}" for i in range(4, 17)],
}
TD_TYPE = {"C": "PRIJEM", "D": "VYDAJ", "P": "VYBER"}
TD_OP = {"CCW": "VYBER KARTOU", "CIC": "VKLAD", "COB": "PREVOD Z UCTU", "WIC": "VYBER", "ROB": "PREVOD NA UCET"}
TD_KS = {"IC": "UROK", "IO": "SANKC. UROK", "PE": "DUCHOD", "LO": "UVER", "HH": "SIPO", "ST": "SLUZBY", "IN": "POJISTNE"}
TD_SHIFT = pd.DateOffset(years=20)
TD_SCALE = 10.0


def _date(x):
    s = pd.Series(x).astype(str).str.strip().str.slice(0, 6)
    return pd.to_datetime("19" + s, format="%Y%m%d", errors="coerce")


def _from_original(out):
    t = out["trans"]
    t["date"] = _date(t["date"])
    cl = out["client"]
    bn = cl["birth_number"].astype(int)
    mm = (bn // 100) % 100
    cl["female"] = (mm > 50).astype(int)
    month = np.where(mm > 50, mm - 50, mm)
    cl["birth"] = pd.to_datetime(dict(year=1900 + bn // 10000, month=month, day=bn % 100), errors="coerce")
    out["disp"]["type"] = out["disp"]["type"].astype(str).str.strip()
    dist = out["district"]
    out["district"] = dist.rename(columns={dist.columns[0]: "district_id"})
    return out


def _from_teradata(out):
    t = out["trans"]
    t["date"] = pd.to_datetime(t["date"]) - TD_SHIFT
    t["amount"] = pd.to_numeric(t["amount"], errors="coerce") * TD_SCALE
    t["type"] = t["type"].astype(str).str.strip().map(TD_TYPE)
    t["operation"] = t["operation"].fillna("").astype(str).str.strip().map(TD_OP).fillna("")
    t["k_symbol"] = t["k_symbol"].fillna("").astype(str).str.strip().map(TD_KS).fillna("")
    t["bank"] = t["bank"].fillna("").astype(str).str.strip()
    cl = out["client"]
    cl["birth"] = pd.to_datetime(cl["birth"]) - TD_SHIFT
    cl["female"] = cl["gender"].astype(str).str.strip().eq("F").astype(int)
    out["disp"]["type"] = out["disp"]["type"].astype(str).str.strip().map({"O": "OWNER", "D": "DISPONENT"})
    return out


def _read_tables(src):
    src = Path(src)
    names = ["trans", "account", "client", "disp", "loan", "card", "district"]
    out = {}
    if src.is_dir() and (src / "fin_trans.tsv").exists():
        for n in names:
            p = src / f"fin_{n}.tsv"
            if p.exists():
                out[n] = pd.read_csv(p, sep="\t", header=None, names=TERADATA[n], low_memory=False, dtype={"operation": str, "k_symbol": str, "bank": str})
        conv = _from_teradata
    elif src.is_file() and zipfile.is_zipfile(src):
        with zipfile.ZipFile(src) as z:
            members = {Path(m).name.lower(): m for m in z.namelist()}
            for n in names:
                m = members.get(f"{n}.asc") or members.get(f"{n}.csv")
                if m is not None:
                    out[n] = pd.read_csv(io.BytesIO(z.read(m)), sep=";", low_memory=False)
        conv = _from_original
    else:
        for n in names:
            for ext in ("asc", "csv"):
                p = src / f"{n}.{ext}"
                if p.exists():
                    out[n] = pd.read_csv(p, sep=";", low_memory=False)
                    break
        conv = _from_original
    missing = [n for n in ("trans", "account", "client", "disp", "loan", "district") if n not in out]
    if missing:
        raise FileNotFoundError(f"missing Berka tables: {missing}")
    for t in out.values():
        t.columns = [str(c).strip().strip('"') for c in t.columns]
    return conv(out)


def _category(t):
    typ = t["type"].astype(str).str.strip()
    op = t["operation"].fillna("").astype(str).str.strip()
    ks = t["k_symbol"].fillna("").astype(str).str.strip()
    inflow = typ.eq("PRIJEM").to_numpy()
    cat = np.full(len(t), "OTHER_OUT", dtype=object)
    out_rules = [
        (ks.eq("SIPO"), "HOUSEHOLD"), (ks.eq("POJISTNE"), "INSURANCE"), (ks.eq("UVER"), "LOAN"),
        (ks.eq("SLUZBY"), "FEES"), (ks.str.startswith("SANKC"), "SANCTION_INTEREST"),
        (op.eq("VYBER KARTOU"), "CARD"), (op.eq("VYBER"), "CASH_OUT"), (op.eq("PREVOD NA UCET"), "TRANSFER_OUT"),
    ]
    in_rules = [
        (ks.eq("DUCHOD"), "PENSION_IN"), (ks.eq("UROK"), "INTEREST_IN"),
        (op.eq("VKLAD"), "CASH_IN"), (op.eq("PREVOD Z UCTU"), "TRANSFER_IN"),
    ]
    assigned = np.zeros(len(t), dtype=bool)
    for mask, name in out_rules:
        m = ~inflow & mask.to_numpy() & ~assigned
        cat[m] = name
        assigned |= m
    cat[inflow] = "TRANSFER_IN"
    assigned = np.zeros(len(t), dtype=bool)
    for mask, name in in_rules:
        m = inflow & mask.to_numpy() & ~assigned
        cat[m] = name
        assigned |= m
    return pd.Series(cat, index=t.index).map({c: i for i, c in enumerate(CATEGORIES)}).to_numpy()


def load(src, start=START, days=DAYS, min_txn=20):
    tb = _read_tables(src)
    t = tb["trans"].copy()
    end = start + pd.Timedelta(days=days)
    t = t[(t.date >= start) & (t.date < end)].copy()
    t["category"] = _category(t)
    t["amount"] = pd.to_numeric(t["amount"], errors="coerce").abs()
    t = t[t.amount > 0]
    cnt = t.account_id.value_counts()
    keep = cnt[cnt >= min_txn].index
    t = t[t.account_id.isin(keep)].copy()

    disp = tb["disp"]
    owners = disp[disp["type"].eq("OWNER")][["client_id", "account_id"]]
    cl = tb["client"].copy()
    cl["age"] = ((start - cl["birth"]).dt.days / 365.25).astype(float)
    acc = tb["account"][["account_id", "district_id"]].merge(owners, on="account_id", how="left")
    acc = acc.merge(cl[["client_id", "female", "age"]], on="client_id", how="left")
    ln = tb["loan"][["account_id", "status"]].copy()
    ln["bad_loan"] = ln["status"].astype(str).str.strip().isin(["B", "D"]).astype(int)
    acc = acc.merge(ln[["account_id", "bad_loan"]], on="account_id", how="left")
    acc["has_loan"] = acc["bad_loan"].notna().astype(int)
    dist = tb["district"].copy()
    sal_col = "A11" if "A11" in dist.columns else dist.columns[10]
    dist["avg_salary"] = pd.to_numeric(dist[sal_col], errors="coerce")
    acc = acc.merge(dist[["district_id", "avg_salary"]], on="district_id", how="left")
    acc = acc[acc.account_id.isin(keep)].sort_values("account_id").reset_index(drop=True)
    acc["user"] = np.arange(len(acc))

    uid = dict(zip(acc.account_id, acc.user))
    t["user"] = t.account_id.map(uid)
    t = t[t.user.notna()].copy()
    t["user"] = t.user.astype(int)
    t["day"] = (t.date - start).dt.days.astype(int)
    t["week"] = t.day // 7
    t["month"] = t.date.dt.month.astype(int) - 1
    t["dom"] = t.date.dt.day.astype(int) - 1
    t["counterparty"] = (t["bank"].fillna("").astype(str) + ":" + t["account"].fillna(0).astype(str))
    df = t[["user", "day", "week", "month", "dom", "category", "amount", "counterparty"]].sort_values(["user", "day"]).reset_index(drop=True)
    users = acc[["user", "account_id", "district_id", "female", "age", "has_loan", "bad_loan", "avg_salary"]]
    return df, users
