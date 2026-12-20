#!/usr/bin/env python3
"""
Backtest strategi EMA cross + RSI + FILTER, memakai parameter dan aturan
SL/TP yang SAMA dengan pantauan_trade.py (taruh kedua file di folder yang sama).

Aturan simulasi (dibuat konservatif):
  - Sinyal dibaca dari candle yang sudah TUTUP, entry di OPEN candle berikutnya.
  - SL = ATR x ATR_SL_MULT, TP = jarak SL x RR.
  - Kalau SL dan TP kena di candle yang sama -> dianggap SL duluan.
  - Slippage dan fee dihitung di entry dan exit.
  - Satu posisi per aset pada satu waktu. Tanpa leverage (nilai posisi <= modal).
  - Posisi ditutup paksa di harga close setelah MAX_HOLD_BARS candle.
  - Filter tren 4 jam memakai candle 4 jam yang SUDAH lengkap (tanpa lookahead).

Output: tabel perbandingan tiap kombinasi filter, supaya terlihat filter mana
yang benar-benar membantu.

Jalankan:
  pip install requests
  python backtest.py
"""

import csv
import os
import time

import requests

import pantauan_trade as pt  # ambil parameter + fungsi indikator yang sama
from trade_simulation import exit_on_bar

# ===================== CONFIG BACKTEST =====================
SYMBOLS = pt.SYMBOLS
INTERVAL = pt.INTERVAL
DAYS = 365                 # panjang data historis (hari)
SIDES = "long"             # "long" (spot) atau "both" (long + short futures)
USE_EMA = True
USE_RSI = True
COMPOUND = True            # True: ukuran posisi ikut modal yang berkembang
MAX_HOLD_BARS = pt.PAPER_MAX_HOLD_BARS
SLIPPAGE_PCT = pt.PAPER_SLIPPAGE_PCT  # slippage per eksekusi (%)
WARMUP = 100               # candle minimum untuk "pemanasan" indikator
CACHE_DIR = "data_cache"
TRADES_CSV = "backtest_trades.csv"
MIN_TRADES = 30            # di bawah ini hasil ditandai * (belum bisa dipercaya)

# Kombinasi filter yang dibandingkan. None = pakai pengaturan di pantauan_trade.py
PRESETS = [
    ("Tanpa filter",     dict(trend=False, adx=False, htf=False, vol=False)),
    ("EMA200",           dict(trend=True,  adx=False, htf=False, vol=False)),
    ("ADX",              dict(trend=False, adx=True,  htf=False, vol=False)),
    ("Tren HTF",         dict(trend=False, adx=False, htf=True,  vol=False)),
    ("Volume",           dict(trend=False, adx=False, htf=False, vol=True)),
    ("EMA200+HTF",       dict(trend=True,  adx=False, htf=True,  vol=False)),
    ("EMA200+ADX+HTF",   dict(trend=True,  adx=True,  htf=True,  vol=False)),
    ("Semua filter",     dict(trend=True,  adx=True,  htf=True,  vol=True)),
    ("Config pantauan",  None),
]
# ===========================================================


# ---------------------- DATA ----------------------
def _fetch_page(symbol, interval, start_ms):
    last_err = None
    for base in pt.BASE_URLS:
        try:
            r = requests.get(
                f"{base}/api/v3/klines",
                params={"symbol": symbol, "interval": interval,
                        "startTime": start_ms, "limit": 1000},
                timeout=15,
            )
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            last_err = e
    raise RuntimeError(f"Gagal ambil data {symbol}: {last_err}")


def load_history(symbol, interval, days):
    """Return list of (open_time, open, high, low, close, volume). Pakai cache CSV."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"{symbol}_{interval}_{days}d_v2.csv")
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < 86_400:
        with open(path, newline="") as f:
            return [tuple(float(x) for x in row) for row in csv.reader(f)]

    step = pt.INTERVAL_MS[interval]
    now_ms = int(time.time() * 1000)
    cur = now_ms - days * 86_400_000
    seen, rows = set(), []
    while cur < now_ms:
        page = _fetch_page(symbol, interval, cur)
        if not page:
            break
        for k in page:
            if k[0] not in seen and k[6] < now_ms:  # buang candle yang belum tutup
                seen.add(k[0])
                rows.append((float(k[0]), float(k[1]), float(k[2]),
                             float(k[3]), float(k[4]), float(k[5])))
        cur = int(page[-1][0]) + step
        if len(page) < 1000:
            break
        time.sleep(0.2)
    rows.sort()
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    return rows


# ---------------------- INDIKATOR ----------------------
def atr_series(highs, lows, closes, period):
    """ATR Wilder per candle (None sampai cukup data). Sama dengan pt.atr."""
    n = len(closes)
    out = [None] * n
    if n <= period:
        return out
    trs = [max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]),
               abs(lows[i] - closes[i - 1])) for i in range(1, n)]
    a = sum(trs[:period]) / period
    out[period] = a
    for k in range(period, len(trs)):
        a = (a * (period - 1) + trs[k]) / period
        out[k + 1] = a
    return out


# ---------------------- BACKTEST ----------------------
def start_index():
    """Indeks awal yang sama untuk semua preset agar perbandingan adil."""
    base = pt.INTERVAL_MS[INTERVAL]
    need = [WARMUP, pt.TREND_EMA + 50, 2 * pt.ADX_PERIOD + 20, pt.VOL_MA + 5]
    htf = pt.INTERVAL_MS[pt.HTF_INTERVAL]
    if htf > base:
        need.append(int(pt.HTF_EMA * htf / base) + 50)
    return max(need)


def get_signal(i, fast, slow, rsi_v):
    """Sinyal dari candle tertutup i. Return (side, label) atau None."""
    longs, shorts = [], []
    if USE_EMA:
        if fast[i - 1] <= slow[i - 1] and fast[i] > slow[i]:
            longs.append("EMA")
        elif fast[i - 1] >= slow[i - 1] and fast[i] < slow[i]:
            shorts.append("EMA")
    if USE_RSI and rsi_v[i] is not None and rsi_v[i - 1] is not None:
        if rsi_v[i] <= pt.RSI_OVERSOLD < rsi_v[i - 1]:
            longs.append("RSI")
        elif rsi_v[i] >= pt.RSI_OVERBOUGHT > rsi_v[i - 1]:
            shorts.append("RSI")
    if longs:
        return "long", "+".join(longs)
    if shorts and SIDES == "both":
        return "short", "+".join(shorts)
    return None


def prepare(data):
    t = [d[0] for d in data]
    o = [d[1] for d in data]
    h = [d[2] for d in data]
    l = [d[3] for d in data]
    c = [d[4] for d in data]
    v = [d[5] for d in data]
    return {
        "t": t, "o": o, "h": h, "l": l, "c": c, "v": v,
        "fast": pt.ema(c, pt.EMA_FAST), "slow": pt.ema(c, pt.EMA_SLOW),
        "rsi": pt.rsi(c, pt.RSI_PERIOD),
        "atr": atr_series(h, l, c, pt.ATR_PERIOD),
        "flt": pt.build_filters(t, h, l, c, v, INTERVAL),
    }


def run_backtest(symbol, P, flags=None):
    t, o, h, l, c = P["t"], P["o"], P["h"], P["l"], P["c"]
    fast, slow, rsi_v, atr_v, flt = P["fast"], P["slow"], P["rsi"], P["atr"], P["flt"]
    n = len(c)
    slip = SLIPPAGE_PCT / 100

    equity = pt.MODAL
    trades = []
    start = start_index()
    i = start
    while i < n - 2:
        sig = get_signal(i, fast, slow, rsi_v)
        if not sig or atr_v[i] is None:
            i += 1
            continue
        side, label = sig
        ok, _ = pt.filters_pass(side, flt, i, flags)
        if not ok:
            i += 1
            continue

        ei = i + 1
        entry = o[ei] * (1 + slip) if side == "long" else o[ei] * (1 - slip)
        dist = atr_v[i] * pt.ATR_SL_MULT
        if side == "long":
            sl, tp = entry - dist, entry + dist * pt.RR
        else:
            sl, tp = entry + dist, entry - dist * pt.RR

        base = equity if COMPOUND else pt.MODAL
        if base <= 0:
            break
        qty = (base * pt.RISK_PCT / 100) / dist
        if qty * entry > base:                      # tanpa leverage
            qty = base / entry

        last_j = min(n - 1, ei + MAX_HOLD_BARS - 1)
        exit_price, reason, xj = None, "TIMEOUT", last_j
        for j in range(ei, last_j + 1):
            hit = exit_on_bar(side, o[j], h[j], l[j], sl, tp)
            if hit:
                exit_price, kind = hit
                reason, xj = ("SL" if kind == "stop" else "TP"), j
                break
        if exit_price is None:
            exit_price = c[xj]
        exit_price = exit_price * (1 - slip) if side == "long" else exit_price * (1 + slip)

        gross = (exit_price - entry) * qty if side == "long" else (entry - exit_price) * qty
        fee = (entry + exit_price) * qty * pt.FEE_PCT / 100
        net = gross - fee
        equity += net
        trades.append({
            "symbol": symbol, "side": side, "signal": label,
            "entry_time": time.strftime("%Y-%m-%d %H:%M", time.gmtime(t[ei] / 1000)),
            "entry": round(entry, 6), "exit": round(exit_price, 6),
            "reason": reason, "bars": xj - ei + 1,
            "net": round(net, 4), "R": round(net / (qty * dist), 3),
            "equity": round(equity, 4),
        })
        i = xj + 1

    buy_hold = (c[-1] / o[start] - 1) * 100
    return trades, buy_hold


# ---------------------- STATISTIK ----------------------
def stats(trades, start_equity, with_dd=True):
    if not trades:
        return None
    wins = [x for x in trades if x["net"] > 0]
    losses = [x for x in trades if x["net"] <= 0]
    gp = sum(x["net"] for x in wins)
    gl = -sum(x["net"] for x in losses)
    mdd, streak, max_streak = 0.0, 0, 0
    if with_dd:
        peak = start_equity
        for x in trades:
            peak = max(peak, x["equity"])
            mdd = max(mdd, (peak - x["equity"]) / peak * 100)
    for x in trades:
        streak = streak + 1 if x["net"] <= 0 else 0
        max_streak = max(max_streak, streak)
    return {
        "trades": len(trades),
        "winrate": len(wins) / len(trades) * 100,
        "pf": (gp / gl) if gl > 0 else float("inf"),
        "net": sum(x["net"] for x in trades),
        "ret": (trades[-1]["equity"] / start_equity - 1) * 100 if with_dd else None,
        "mdd": mdd,
        "avg_R": sum(x["R"] for x in trades) / len(trades),
        "max_streak": max_streak,
    }


HEADER = (f"{'Kombinasi filter':<18}{'Trade':>7}{'Win%':>7}{'PF':>7}"
          f"{'Return%':>10}{'MaxDD%':>8}{'AvgR':>7}")


def row(name, s, with_dd=True):
    if not s:
        return f"{name:<18}{0:>7}{'-':>7}{'-':>7}{'-':>10}{'-':>8}{'-':>7}"
    pf = "inf" if s["pf"] == float("inf") else f"{s['pf']:.2f}"
    flag = "*" if s["trades"] < MIN_TRADES else " "
    ret = f"{s['ret']:+.1f}" if with_dd else "-"
    dd = f"{s['mdd']:.1f}" if with_dd else "-"
    return (f"{name:<18}{str(s['trades']) + flag:>7}{s['winrate']:>7.1f}{pf:>7}"
            f"{ret:>10}{dd:>8}{s['avg_R']:>+7.2f}")


def main():
    flags_now = pt.default_flags()
    print(f"Backtest {INTERVAL}, {DAYS} hari, sisi={SIDES}, modal {pt.MODAL} USDT/aset, "
          f"risiko {pt.RISK_PCT}%/trade, RR 1:{pt.RR:g}, fee {pt.FEE_PCT}%")
    print(f"Config pantauan saat ini: {pt.filters_text(flags_now)}")
    print("Tanda * = kurang dari "
          f"{MIN_TRADES} trade, belum bisa dipercaya.\n")

    pooled = {name: [] for name, _ in PRESETS}
    save_trades = []
    for sym in SYMBOLS:
        try:
            data = load_history(sym, INTERVAL, DAYS)
        except Exception as e:
            print(f"{sym}: gagal ambil data ({e})\n")
            continue
        if len(data) < start_index() + 100:
            print(f"{sym}: data terlalu sedikit ({len(data)} candle)\n")
            continue
        P = prepare(data)
        print(f"=== {sym} ===")
        print(HEADER)
        bh = None
        for name, flags in PRESETS:
            trades, bh = run_backtest(sym, P, flags)
            pooled[name] += trades
            print(row(name, stats(trades, pt.MODAL)))
            if flags is None:
                save_trades += trades
        print(f"Buy & hold periode yang sama: {bh:+.1f}%\n")

    print("=== GABUNGAN SEMUA ASET (return/DD per aset tidak digabung) ===")
    print(HEADER)
    for name, _ in PRESETS:
        print(row(name, stats(pooled[name], pt.MODAL, with_dd=False), with_dd=False))

    if save_trades:
        with open(TRADES_CSV, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(save_trades[0].keys()))
            w.writeheader()
            w.writerows(save_trades)
        print(f"\nDetail trade untuk 'Config pantauan' disimpan di {TRADES_CSV}")
    print("\nCatatan: hasil historis tidak menjamin hasil ke depan. Membandingkan banyak "
          "kombinasi lalu memilih yang terbaik rawan overfitting; pilih filter yang masuk akal "
          "dan konsisten di banyak aset, bukan sekadar angka tertinggi. Max DD dihitung dari "
          "ekuitas setelah tiap trade selesai.")


if __name__ == "__main__":
    main()