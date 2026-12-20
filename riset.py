#!/usr/bin/env python3
"""
Riset strategi dengan metode yang lebih ketat (taruh di folder yang sama dengan
pantauan_trade.py dan backtest.py).

Kandidat:
  1. Donchian breakout + trailing stop (trend following)
  2. Bollinger mean-reversion (beli saat harga jatuh di bawah band bawah)

Metode:
  - Data 3 tahun dibagi: 2/3 pertama = LATIH, 1/3 terakhir = UJI.
  - Parameter dipilih HANYA dari data latih (PF tertinggi). Data uji baru dibuka
    sesudahnya, sekali, untuk parameter terpilih saja.
  - Biaya (fee + slippage) dan manajemen risiko sama dengan backtest sebelumnya.
  - Sinyal dari candle tertutup, entry di open candle berikutnya, tanpa lookahead.
  - Spot, long-only, tanpa leverage.

Syarat lolos (mekanis, ditampilkan di akhir):
  PF uji >= 1.2, minimal 30 trade di data uji, PF > 1 di minimal 2 dari 3 aset,
  dan batas bawah 95% (bootstrap) rata-rata R di data uji > 0.

Jalankan:  python riset.py
"""

import csv
import random
import time

import backtest as bt
import pantauan_trade as pt

# ===================== CONFIG =====================
INTERVAL = "4h"
DAYS = 1095
TRAIN_FRAC = 2 / 3
WARM = 120                      # candle awal untuk pemanasan indikator
MIN_TRAIN_TRADES = 30           # syarat minimal trade latih (gabungan aset) untuk dipilih
TRADES_CSV = "riset_trades_uji.csv"

DONCHIAN_GRID = [(n, m) for n in (20, 40, 55) for m in (2.0, 3.0, 4.0)]   # (n_entry, atr_mult)
BOLL_GRID = [(20, k, s) for k in (2.0, 2.5) for s in (2.0, 3.0)]          # (periode, k, stop_atr)
BOLL_MAX_HOLD = 30              # tutup paksa setelah N candle

PASS_PF = 1.2
PASS_MIN_TEST_TRADES = 30
PASS_MIN_ASSETS_PF1 = 2
# ==================================================


# ---------------------- INDIKATOR ----------------------
def rolling_prev_max(h, n):
    """Tertinggi n candle SEBELUM candle i (tidak termasuk i)."""
    out = [None] * len(h)
    for i in range(n, len(h)):
        out[i] = max(h[i - n:i])
    return out


def rolling_mean_std(c, period):
    n = len(c)
    sma, sd = [None] * n, [None] * n
    for i in range(period - 1, n):
        w = c[i - period + 1:i + 1]
        m = sum(w) / period
        sma[i] = m
        sd[i] = (sum((x - m) ** 2 for x in w) / period) ** 0.5
    return sma, sd


def prepare(data):
    t = [d[0] for d in data]
    o = [d[1] for d in data]
    h = [d[2] for d in data]
    l = [d[3] for d in data]
    c = [d[4] for d in data]
    P = {"t": t, "o": o, "h": h, "l": l, "c": c,
         "atr": bt.atr_series(h, l, c, pt.ATR_PERIOD)}
    P["hh"] = {n: rolling_prev_max(h, n) for n in sorted({g[0] for g in DONCHIAN_GRID})}
    P["boll"] = {p: rolling_mean_std(c, p) for p in sorted({g[0] for g in BOLL_GRID})}
    return P


# ---------------------- SIMULASI ----------------------
def _size(equity, entry, dist):
    base = equity if bt.COMPOUND else pt.MODAL
    if base <= 0:
        return 0.0
    qty = (base * pt.RISK_PCT / 100) / dist
    if qty * entry > base:                 # tanpa leverage
        qty = base / entry
    return qty


def _settle(entry, exit_raw, qty):
    slip = bt.SLIPPAGE_PCT / 100
    exit_p = exit_raw * (1 - slip)
    net = (exit_p - entry) * qty - (entry + exit_p) * qty * pt.FEE_PCT / 100
    return exit_p, net


def _record(sym, P, ei, xj, entry, exit_p, reason, net, qty, dist, equity):
    return {
        "symbol": sym,
        "entry_time": time.strftime("%Y-%m-%d %H:%M", time.gmtime(P["t"][ei] / 1000)),
        "entry": round(entry, 6), "exit": round(exit_p, 6), "reason": reason,
        "bars": xj - ei + 1, "net": round(net, 4),
        "R": round(net / (qty * dist), 3), "equity": round(equity, 4),
    }


def sim_donchian(sym, P, n_entry, atr_mult, lo, hi):
    o, h, l, c, atr = P["o"], P["h"], P["l"], P["c"], P["atr"]
    hh = P["hh"][n_entry]
    slip = bt.SLIPPAGE_PCT / 100
    equity, trades = pt.MODAL, []
    i = max(lo, n_entry + pt.ATR_PERIOD + 2)
    while i < hi - 1:
        if hh[i] is None or atr[i] is None or not c[i] > hh[i]:
            i += 1
            continue
        ei = i + 1
        entry = o[ei] * (1 + slip)
        dist = atr[i] * atr_mult
        qty = _size(equity, entry, dist)
        if qty <= 0:
            break
        stop, high_since = entry - dist, entry
        for j in range(ei, hi):
            if l[j] <= stop:                       # stop dicek sebelum diperbarui
                exit_raw, reason, xj = min(stop, o[j]), "STOP", j
                break
            high_since = max(high_since, h[j])
            if atr[j] is not None:                 # stop baru berlaku untuk candle berikutnya
                stop = max(stop, high_since - atr_mult * atr[j])
        else:
            exit_raw, reason, xj = c[hi - 1], "END", hi - 1
        exit_p, net = _settle(entry, exit_raw, qty)
        equity += net
        trades.append(_record(sym, P, ei, xj, entry, exit_p, reason, net, qty, dist, equity))
        i = xj + 1
    return trades


def sim_boll(sym, P, period, k, stop_atr, lo, hi):
    o, h, l, c, atr = P["o"], P["h"], P["l"], P["c"], P["atr"]
    sma, sd = P["boll"][period]
    slip = bt.SLIPPAGE_PCT / 100
    equity, trades = pt.MODAL, []
    i = max(lo, period + pt.ATR_PERIOD + 2)
    while i < hi - 1:
        if sma[i] is None or atr[i] is None or not c[i] < sma[i] - k * sd[i]:
            i += 1
            continue
        ei = i + 1
        entry = o[ei] * (1 + slip)
        dist = stop_atr * atr[i]
        stop, target = entry - dist, sma[i]
        if target <= entry:                        # target harus di atas harga masuk
            i += 1
            continue
        qty = _size(equity, entry, dist)
        if qty <= 0:
            break
        last = min(hi - 1, ei + BOLL_MAX_HOLD)
        for j in range(ei, last + 1):
            hit = bt.exit_on_bar("long", o[j], h[j], l[j], stop, target)
            if hit:
                exit_raw, kind = hit
                reason, xj = ("STOP" if kind == "stop" else "TARGET"), j
                break
        else:
            exit_raw, reason, xj = c[last], "TIMEOUT", last
        exit_p, net = _settle(entry, exit_raw, qty)
        equity += net
        trades.append(_record(sym, P, ei, xj, entry, exit_p, reason, net, qty, dist, equity))
        i = xj + 1
    return trades


# ---------------------- EVALUASI ----------------------
def phase_range(P, phase):
    n = len(P["c"])
    split = int(n * TRAIN_FRAC)
    return (WARM, split) if phase == "train" else (split, n)


def run_phase(sim, params, assets, phase):
    out = {}
    for sym, P in assets.items():
        lo, hi = phase_range(P, phase)
        out[sym] = sim(sym, P, *params, lo, hi)
    return out


def pooled_stats(by_asset):
    pooled = [t for ts in by_asset.values() for t in ts]
    return bt.stats(pooled, pt.MODAL, with_dd=False)


def fmt_pf(s):
    if s["pf"] == float("inf"):
        return "inf"
    return ">99" if s["pf"] > 99 else f"{s['pf']:.2f}"


def bootstrap_lower(rs, n_boot=2000, seed=42):
    """Batas bawah 95% (satu sisi) untuk rata-rata R, lewat bootstrap."""
    if len(rs) < 2:
        return float("-inf")
    rnd = random.Random(seed)
    k = len(rs)
    means = sorted(sum(rnd.choice(rs) for _ in range(k)) / k for _ in range(n_boot))
    return means[int(0.05 * n_boot)]


def date_of(ms):
    return time.strftime("%Y-%m-%d", time.gmtime(ms / 1000))


def buy_hold(P, phase):
    lo, hi = phase_range(P, phase)
    return (P["c"][hi - 1] / P["o"][lo] - 1) * 100


def report_strategy(title, sim, grid, label, assets):
    print(f"\n==================== {title} ====================")
    print("Parameter dipilih HANYA dari data LATIH (gabungan semua aset):")
    print(f"{'Parameter':<34}{'Trade':>7}{'Win%':>7}{'PF':>8}{'AvgR':>8}")
    best, best_key = None, None
    for params in grid:
        s = pooled_stats(run_phase(sim, params, assets, "train"))
        if not s:
            print(f"{label(params):<34}{0:>7}")
            continue
        flag = "*" if s["trades"] < MIN_TRAIN_TRADES else " "
        print(f"{label(params):<34}{str(s['trades']) + flag:>7}{s['winrate']:>7.1f}"
              f"{fmt_pf(s):>8}{s['avg_R']:>+8.2f}")
        if s["trades"] >= MIN_TRAIN_TRADES:
            key = (s["pf"], s["trades"])
            if best_key is None or key > best_key:
                best, best_key = params, key
    if best is None:
        print(f"Tidak ada parameter dengan minimal {MIN_TRAIN_TRADES} trade latih. Berhenti.")
        return None

    print(f"\nTerpilih (PF latih tertinggi): {label(best)}")
    tr_s = pooled_stats(run_phase(sim, best, assets, "train"))
    print(f"  LATIH : {tr_s['trades']} trade, win {tr_s['winrate']:.1f}%, "
          f"PF {fmt_pf(tr_s)}, rata-rata {tr_s['avg_R']:+.2f}R")

    test = run_phase(sim, best, assets, "test")
    s = pooled_stats(test)
    print("\nUJI (data yang belum dilihat saat memilih parameter):")
    if not s:
        print("  tidak ada trade di data uji")
        return {"best": best, "test": test, "pass": False}
    print(f"  Gabungan: {s['trades']} trade, win {s['winrate']:.1f}%, "
          f"PF {fmt_pf(s)}, rata-rata {s['avg_R']:+.2f}R, rugi beruntun maks {s['max_streak']}")
    print(f"  {'Aset':<9}{'Trade':>7}{'PF':>8}{'Return%':>10}{'MaxDD%':>8}{'Buy&hold%':>11}")
    assets_pf1 = 0
    for sym, ts in test.items():
        a = bt.stats(ts, pt.MODAL)
        bh = buy_hold(assets[sym], "test")
        if not a:
            print(f"  {sym:<9}{0:>7}{'-':>8}{'-':>10}{'-':>8}{bh:>+11.1f}")
            continue
        if a["pf"] > 1:
            assets_pf1 += 1
        print(f"  {sym:<9}{a['trades']:>7}{fmt_pf(a):>8}{a['ret']:>+10.1f}"
              f"{a['mdd']:>8.1f}{bh:>+11.1f}")

    ok_pf = s["pf"] >= PASS_PF
    ok_n = s["trades"] >= PASS_MIN_TEST_TRADES
    ok_assets = assets_pf1 >= PASS_MIN_ASSETS_PF1
    lb = bootstrap_lower([t["R"] for ts in test.values() for t in ts])
    ok_boot = lb > 0
    mark = lambda ok: "OK   " if ok else "GAGAL"
    print("\n  Syarat lolos (di data uji):")
    print(f"   [{mark(ok_pf)}] PF >= {PASS_PF}  (hasil {fmt_pf(s)})")
    print(f"   [{mark(ok_n)}] minimal {PASS_MIN_TEST_TRADES} trade  (hasil {s['trades']})")
    print(f"   [{mark(ok_assets)}] PF > 1 di minimal {PASS_MIN_ASSETS_PF1} dari {len(test)} aset  "
          f"(hasil {assets_pf1})")
    print(f"   [{mark(ok_boot)}] batas bawah 95% rata-rata R > 0 (bootstrap)  "
          f"(hasil {lb:+.2f}R; kalau <= 0, untungnya masih bisa sekadar kebetulan)")
    passed = ok_pf and ok_n and ok_assets and ok_boot
    print("  KESIMPULAN: " + ("LOLOS semua syarat. Layak lanjut ke paper trading (ini BUKAN bukti "
                              "pasti untung)." if passed else "BELUM LOLOS."))
    return {"best": best, "test": test, "pass": passed}


def main():
    bt.INTERVAL = INTERVAL
    print(f"Riset {INTERVAL}, {DAYS} hari, latih {TRAIN_FRAC:.0%} / uji {1 - TRAIN_FRAC:.0%}, "
          f"modal {pt.MODAL} USDT/aset, risiko {pt.RISK_PCT}%/trade, "
          f"fee {pt.FEE_PCT}% + slippage {bt.SLIPPAGE_PCT}%")
    assets = {}
    for sym in bt.SYMBOLS:
        try:
            data = bt.load_history(sym, INTERVAL, DAYS)
        except Exception as e:
            print(f"{sym}: gagal ambil data ({e})")
            continue
        if len(data) < 600:
            print(f"{sym}: data terlalu sedikit ({len(data)} candle)")
            continue
        assets[sym] = prepare(data)
    if not assets:
        return
    P0 = next(iter(assets.values()))
    split = phase_range(P0, "test")[0]
    print(f"Periode latih: {date_of(P0['t'][WARM])} s/d {date_of(P0['t'][split - 1])} | "
          f"uji: {date_of(P0['t'][split])} s/d {date_of(P0['t'][-1])}")
    print(f"Tanda * = kurang dari {MIN_TRAIN_TRADES} trade latih (tidak dipilih)")

    strategies = [
        ("Donchian breakout + trailing stop", sim_donchian, DONCHIAN_GRID,
         lambda p: f"breakout {p[0]} candle, trailing ATR x{p[1]:g}"),
        ("Bollinger mean-reversion", sim_boll, BOLL_GRID,
         lambda p: f"periode {p[0]}, k={p[1]:g}, stop ATR x{p[2]:g}"),
    ]
    saved = []
    for title, sim, grid, label in strategies:
        res = report_strategy(title, sim, grid, label, assets)
        if res:
            for ts in res["test"].values():
                for t in ts:
                    saved.append({"strategy": title, **t})

    if saved:
        with open(TRADES_CSV, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(saved[0].keys()))
            w.writeheader()
            w.writerows(saved)
        print(f"\nDetail trade data uji disimpan di {TRADES_CSV}")
    print("\nCatatan: hanya 13 kombinasi yang diuji dan parameter dipilih tanpa melihat data uji, "
          "tapi hasil historis tetap tidak menjamin hasil ke depan. Satu periode uji hanyalah satu "
          "sampel dari kondisi pasar. Jangan ubah parameter setelah melihat hasil uji lalu menguji "
          "ulang di data yang sama, karena itu merusak pembagian latih/uji.")


if __name__ == "__main__":
    main()