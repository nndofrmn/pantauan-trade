"""Generator data candle sintetis untuk menguji logika riset_wf.py (bukan data pasar)."""

import math
import random

STEP_MS = 4 * 3600 * 1000


def _candles(closes_ret, start_ms, rnd, start_price=100.0, wick=0.002):
    data, prev = [], start_price
    for k, r in enumerate(closes_ret):
        o = prev
        c = o * math.exp(r)
        hi = max(o, c) * math.exp(abs(rnd.gauss(0, wick)))
        lo = min(o, c) * math.exp(-abs(rnd.gauss(0, wick)))
        data.append((float(start_ms + k * STEP_MS), o, hi, lo, c, 1000.0))
        prev = c
    return data


def make_universe(n_assets=6, n_bars=6000, seed=1, kind="randomwalk",
                  start_ms=1_577_836_800_000, vol=0.008, common=0.7,
                  drift=0.0006, regime_len=300):
    """
    kind="randomwalk": tanpa edge (kontrol negatif). Aset berkorelasi lewat faktor bersama.
    kind="trend": faktor bersama punya drift dua rezim (naik/turun) yang bertahan
                  rata-rata `regime_len` candle (kontrol positif: trend-following seharusnya untung).
    """
    rnd = random.Random(seed)
    idio = math.sqrt(1 - common ** 2)
    state = 1 if rnd.random() < 0.5 else -1
    factor = []
    for _ in range(n_bars):
        if kind == "trend" and rnd.random() < 1.0 / regime_len:
            state = -state
        mu = state * drift if kind == "trend" else 0.0
        factor.append(mu + vol * rnd.gauss(0, 1))
    uni = {}
    for a in range(n_assets):
        rets = []
        for k in range(n_bars):
            e = rnd.gauss(0, 1)
            mu_f = factor[k]
            rets.append(common * mu_f + idio * vol * e)
        uni[f"A{a:02d}USDT"] = _candles(rets, start_ms, rnd)
    return uni
