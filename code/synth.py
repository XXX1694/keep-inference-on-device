import numpy as np
import pandas as pd

CATEGORIES = [
    "GROCERY", "RESTAURANT", "TRANSPORT", "FUEL", "HEALTHCARE",
    "PHARMACY", "CLOTHING", "ELECTRONICS", "UTILITIES", "TELECOM",
    "ENTERTAINMENT", "EDUCATION", "TRAVEL", "HOME", "CHARITY",
]
SENSITIVE = {"HEALTHCARE", "PHARMACY", "CHARITY"}
CAT_FREQ = np.array([30, 14, 10, 6, 2, 4, 5, 2, 4, 4, 5, 1.5, 1.5, 4, 1.0])
CAT_MEDIAN_KZT = 0.5 * np.array([4500, 6500, 900, 12000, 15000, 4000, 18000, 60000,
                                 14000, 5000, 7000, 30000, 80000, 15000, 5000], dtype=float)
CITIES = ["ALMATY", "ASTANA", "SHYMKENT", "KARAGANDA", "AKTOBE"]
CITY_P = np.array([0.35, 0.3, 0.15, 0.12, 0.08])

CAT_WORDS = {
    "GROCERY": ["MARKET", "MAGNUM", "SMALL", "GALMART", "PRODUKTY", "FRESH", "DUKEN", "AZYK"],
    "RESTAURANT": ["CAFE", "COFFEE", "BURGER", "PIZZA", "DONER", "KITCHEN", "BAR", "SUSHI"],
    "TRANSPORT": ["TAXI", "YANDEX GO", "ONAY", "BUS", "METRO", "INDRIVE", "PARKING", "SCOOTER"],
    "FUEL": ["QAZAQOIL", "HELIOS", "SINOIL", "GAZPROMNEFT", "AZS", "PETROL", "FUEL", "TOTAL"],
    "HEALTHCARE": ["CLINIC", "MEDICAL", "DENTAL", "LAB", "INVITRO", "OLYMP", "HOSPITAL", "MED"],
    "PHARMACY": ["APTEKA", "PHARMACY", "EUROPHARMA", "SADYKHAN", "BIOSFERA", "DARIGER", "FARM", "APTEKA PLUS"],
    "CLOTHING": ["ZARA", "LCWAIKIKI", "BERSHKA", "SHOES", "FASHION", "DENIM", "MANGO", "SPORTMASTER"],
    "ELECTRONICS": ["TECHNODOM", "SULPAK", "MECHTA", "ALSER", "WHITE WIND", "DIGITAL", "GADGET", "ISTORE"],
    "UTILITIES": ["ALSECO", "ENERGO", "VODOKANAL", "GORGAZ", "TEPLO", "KSK", "ERC", "UTIL"],
    "TELECOM": ["BEELINE", "KCELL", "TELE2", "ALTEL", "KAZAKHTELECOM", "ACTIV", "MOBILE", "IZI"],
    "ENTERTAINMENT": ["KINOPARK", "CHAPLIN", "STEAM", "NETFLIX", "SPOTIFY", "BOWLING", "GAMES", "THEATRE"],
    "EDUCATION": ["UNIVERSITY", "SCHOOL", "COURSES", "ACADEMY", "UDEMY", "COURSERA", "TUTOR", "BOOKS"],
    "TRAVEL": ["AIRASTANA", "SCAT", "HOTEL", "BOOKING", "AVIATA", "FLYARYSTAN", "HOSTEL", "TOURS"],
    "HOME": ["LEROY", "IKEA", "MEBEL", "HOMECENTER", "STROY", "DECOR", "KITCHEN", "HOZTOVARY"],
    "CHARITY": ["FUND", "QAIYRYMDY", "DONATE", "CHARITY", "MECHET", "CHURCH", "ZHARDEM", "VOLUNTEER"],
}
GENERIC = ["TOO", "IP", "LLP", "KZ", "STORE", "SHOP", "CENTER", "PLUS", "CITY", "MEGA", "DOSTYK", "ABAI", "ONLINE", "NO"]
PREFIX = ["POS ", "PURCHASE ", "", "", "", "CARD ", "QR "]


def _merchant_names(rng, n_per_cat):
    names, cats = [], []
    for c, cat in enumerate(CATEGORIES):
        own = CAT_WORDS[cat]
        for _ in range(n_per_cat):
            toks = []
            if rng.random() < 0.75:
                toks.append(own[rng.integers(len(own))])
            else:
                other = CATEGORIES[rng.integers(len(CATEGORIES))]
                toks.append(CAT_WORDS[other][rng.integers(8)])
            for _ in range(rng.integers(1, 3)):
                toks.append(GENERIC[rng.integers(len(GENERIC))])
            if rng.random() < 0.5:
                toks.append(CITIES[rng.choice(len(CITIES), p=CITY_P)])
            toks.append(str(rng.integers(1, 999)))
            tail = toks[1:]
            rng.shuffle(tail)
            names.append(" ".join([toks[0]] + tail))
            cats.append(c)
    return np.array(names), np.array(cats)


def noisy_descriptor(rng, name):
    s = PREFIX[rng.integers(len(PREFIX))] + name
    if rng.random() < 0.3:
        i = rng.integers(len(s))
        s = s[:i] + s[i + 1:]
    if rng.random() < 0.2:
        s = s[: max(8, len(s) - rng.integers(1, 6))]
    return s


def generate(n_users=4000, days=360, rate_mean=1.5, n_merch_per_cat=200, seed=0):
    rng = np.random.default_rng(seed)
    names, mcat = _merchant_names(rng, n_merch_per_cat)
    C = len(CATEGORIES)
    M = len(names)
    zipf_w = 1.0 / np.arange(1, n_merch_per_cat + 1) ** 1.1
    cat_merchants = [np.where(mcat == c)[0] for c in range(C)]
    base = CAT_FREQ / CAT_FREQ.sum()

    user_city = rng.choice(len(CITIES), size=n_users, p=CITY_P)
    user_rate = rng.lognormal(np.log(rate_mean), 0.5, size=n_users)
    user_income = rng.lognormal(0.0, 0.45, size=n_users)
    user_pref = np.vstack([rng.dirichlet(base * 25) for _ in range(n_users)])
    user_peak = rng.normal(14, 3, size=n_users).clip(8, 21)
    user_spread = rng.uniform(2, 5, size=n_users)

    rows = []
    for u in range(n_users):
        n = rng.poisson(user_rate[u] * days)
        if n == 0:
            continue
        day = rng.integers(0, days, size=n)
        cat = rng.choice(C, size=n, p=user_pref[u])
        favs = {}
        merch = np.empty(n, dtype=np.int64)
        for c in np.unique(cat):
            idx = np.where(cat == c)[0]
            pool = cat_merchants[c]
            w = zipf_w[: len(pool)] / zipf_w[: len(pool)].sum()
            k = rng.integers(2, 6)
            favs[c] = rng.choice(pool, size=k, replace=False, p=w)
            use_fav = rng.random(len(idx)) < 0.8
            merch[idx[use_fav]] = rng.choice(favs[c], size=use_fav.sum())
            merch[idx[~use_fav]] = rng.choice(pool, size=(~use_fav).sum(), p=w)
        hour = np.clip(np.round(rng.normal(user_peak[u], user_spread[u], size=n)), 0, 23).astype(int)
        minute = rng.integers(0, 60, size=n)
        amt = rng.lognormal(np.log(CAT_MEDIAN_KZT[cat] * user_income[u]), 0.6)
        amt = np.round(amt, -1)
        rows.append(pd.DataFrame({
            "user": u, "day": day, "hour": hour, "minute": minute,
            "merchant": merch, "category": cat, "amount": amt,
        }))
    df = pd.concat(rows, ignore_index=True)
    df.sort_values(["user", "day", "hour", "minute"], inplace=True, ignore_index=True)
    df["week"] = df["day"] // 7
    df["month"] = df["day"] // 30
    users = pd.DataFrame({"user": np.arange(n_users), "city": user_city,
                          "income": user_income, "rate": user_rate})
    return df, users, names, mcat
