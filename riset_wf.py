#!/usr/bin/env python3
"""
Riset walk-forward multi-aset (taruh di folder yang sama dengan riset.py dan
backtest.py).

Beda dengan riset.py:
  - Banyak aset (ASSETS) dan data lebih panjang (DAYS), bukan satu pembagian latih/uji.
  - Walk-forward: latih TRAIN_BARS candle, uji TEST_BARS candle berikutnya, geser
    sebesar TEST_BARS, ulangi. Parameter SELALU dipilih hanya dari jendela latih.
    Semua hasil uji (out-of-sample) digabung.
  - Tiga strategi dengan grid kecil (total kombinasi dicetak dan dicatat ke CSV).
  - Syarat lolos mekanis dinilai pada out-of-sample "segar", yaitu jendela uji yang
    berakhir sebelum FRESH_CUTOFF (periode sesudahnya sudah pernah dilihat di
    riset.py). Hasil seluruh out-of-sample tetap dicetak sebagai pembanding.
  - Bootstrap per klaster bulan (trade antar aset berkorelasi, bootstrap biasa terlalu
    optimis) dengan koreksi jumlah strategi (alpha 5% dibagi jumlah strategi).

Aturan simulasi sama dengan riset.py: sinyal dari candle tertutup, entry di open
candle berikutnya, stop dicek sebelum diperbarui, spot long-only tanpa leverage,
fee + slippage sama. Posisi yang masih terbuka di akhir jendela uji ditutup paksa
di close terakhir jendela (sedikit konservatif untuk trend-following).

Jalankan:  python riset_wf.py
"""

import bisect
import calendar
import csv
import math
import random
import sys
import time

import backtest as bt
import pantauan_trade as pt
import riset as rs

# ===================== CONFIG (tetapkan SEBELUM melihat hasil) =====================
INTERVAL = "4h"
DAYS = 2190                       # ~6 tahun
ASSETS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT",
          "DOGEUSDT", "AVAXUSDT", "LINKUSDT", "DOTUSDT", "LTCUSDT", "TRXUSDT"]
TRAIN_BARS = 4380                 # 2 tahun candle 4h
TEST_BARS = 547                   # ~3 bulan
WARM = 620                        # candle awal untuk pemanasan indikator (> SMA terpanjang)
MIN_TRAIN_TRADES = 30             # syarat minimal trade latih (gabungan aset) agar dipilih
FRESH_CUTOFF = "2025-12-20"       # uji sesudah tanggal ini sudah pernah dilihat di riset.py

PASS_PF = 1.2
PASS_MIN_TEST_TRADES = 30
PASS_ASSET_FRAC = 2 / 3           # PF > 1 di minimal 2/3 aset yang ikut
ALPHA = 0.05                      # tingkat kepercayaan satu sisi sebelum koreksi
N_BOOT = 2000
MIN_PARTICIPATION = 0.5           # aset ikut jendela kalau punya >= 50% candle jendela itu

LOG_CSV = "riset_wf_log.csv"
TRADES_CSV = "riset_wf_trades.csv"
# ==================================================================================


# ---------------------- INDIKATOR ----------------------
def sma_series(c, length):
    n = len(c)
    out = [None] * n
    if n < length:
        return out
    s = sum(c[:length])
    out[length - 1] = s / length
    for i in range(length, n):
        s += c[i] - c[i - length]
        out[i] = s / length
    return out


def mom_series(c, length):
    """Imbal hasil `length` candle terakhir, dihitung di close candle i."""
    return [None if i < length else c[i] / c[i - length] - 1 for i in range(len(c))]


def prepare(data):
    """data: list (open_time_ms, o, h, l, c, v). Indikator dihitung lazy dan di-cache."""
    h = [d[2] for d in data]
    l = [d[3] for d in data]
    c = [d[4] for d in data]
    return {
        "t": [d[0] for d in data], "o": [d[1] for d in data],
        "h": h, "l": l, "c": c,
        "atr": bt.atr_series(h, l, c, pt.ATR_PERIOD),
        "ind": {}, "sig": {},
    }


def _ind(P, kind, n):
    key = (kind, n)
    if key not in P["ind"]:
        if kind == "hh":
            P["ind"][key] = rs.rolling_prev_max(P["h"], n)
        elif kind == "sma":
            P["ind"][key] = sma_series(P["c"], n)
        else:
            P["ind"][key] = mom_series(P["c"], n)
    return P["ind"][key]


# ---------------------- STRATEGI ----------------------
# build(P, params) -> (entry, exit_sig, atr_mult)
#   entry[i]    : True kalau sinyal beli muncul di close candle i (entry di open i+1)
#   exit_sig[i] : True kalau posisi harus ditutup di close i (keluar di open i+1); boleh None
#   atr_mult    : jarak trailing stop = atr_mult x ATR
def build_donchian(P, p):
    n, m = p
    hh, c = _ind(P, "hh", n), P["c"]
    return [hh[i] is not None and c[i] > hh[i] for i in range(len(c))], None, m


def build_regime(P, p):
    n, m, length = p
    hh, sm, c = _ind(P, "hh", n), _ind(P, "sma", length), P["c"]
    entry = [hh[i] is not None and sm[i] is not None and c[i] > hh[i] and c[i] > sm[i]
             for i in range(len(c))]
    return entry, None, m


def build_momentum(P, p):
    length, m = p
    mo = _ind(P, "mom", length)
    n = len(mo)
    entry = [i >= 1 and mo[i] is not None and mo[i - 1] is not None
             and mo[i] > 0 and mo[i - 1] <= 0 for i in range(n)]      # baru saja berbalik positif
    exit_sig = [mo[i] is not None and mo[i] <= 0 for i in range(n)]
    return entry, exit_sig, m


STRATEGIES = [
    {"name": "Donchian",
     "grid": [(n, m) for n in (20, 40, 55) for m in (2.0, 3.0, 4.0)],
     "label": lambda p: f"breakout {p[0]}, trailing ATR x{p[1]:g}",
     "build": build_donchian},
    {"name": "Donchian + filter rezim",
     "grid": [(n, m, L) for n in (40, 55) for m in (3.0, 4.0) for L in (300, 600)],
     "label": lambda p: f"breakout {p[0]}, trailing ATR x{p[1]:g}, di atas SMA{p[2]}",
     "build": build_regime},
    {"name": "Momentum (time-series)",
     "grid": [(L, m) for L in (180, 360, 540) for m in (3.0, 4.0)],
     "label": lambda p: f"momentum {p[0]} candle, trailing ATR x{p[1]:g}",
     "build": build_momentum},
]


def get_signals(P, strat, params):
    key = (strat["name"], params)
    if key not in P["sig"]:
        P["sig"][key] = strat["build"](P, params)
    return P["sig"][key]


# ---------------------- SIMULASI ----------------------
def simulate(sym, P, sig, lo, hi):
    """Long-only pada candle [lo, hi). Posisi terbuka di akhir ditutup di close hi-1."""
    entry_sig, exit_sig, atr_mult = sig
    o, h, l, c, atr = P["o"], P["h"], P["l"], P["c"], P["atr"]
    slip = bt.SLIPPAGE_PCT / 100
    equity, trades = pt.MODAL, []
    i = max(lo, 1)
    while i < hi - 1:
        if not entry_sig[i] or atr[i] is None:
            i += 1
            continue
        ei = i + 1
        entry = o[ei] * (1 + slip)
        dist = atr[i] * atr_mult
        qty = rs._size(equity, entry, dist)
        if qty <= 0:
            break
        stop, high_since = entry - dist, entry
        for j in range(ei, hi):
            if l[j] <= stop:                           # stop dicek sebelum diperbarui
                exit_raw, reason, xj = min(stop, o[j]), "STOP", j
                break
            high_since = max(high_since, h[j])
            if atr[j] is not None:                     # stop baru berlaku untuk candle berikutnya
                stop = max(stop, high_since - atr_mult * atr[j])
            if exit_sig is not None and exit_sig[j] and j + 1 < hi:
                exit_raw, reason, xj = o[j + 1], "MOM", j + 1
                break
        else:
            exit_raw, reason, xj = c[hi - 1], "END", hi - 1
        exit_p, net = rs._settle(entry, exit_raw, qty)
        equity += net
        rec = rs._record(sym, P, ei, xj, entry, exit_p, reason, net, qty, dist, equity)
        rec["t_ms"] = int(P["t"][ei])
        trades.append(rec)
        i = xj + 1
    return trades


# ---------------------- JENDELA ----------------------
def make_windows(assets, step_ms, train_bars=None, test_bars=None, warm=None):
    train_bars = TRAIN_BARS if train_bars is None else train_bars
    test_bars = TEST_BARS if test_bars is None else test_bars
    warm = WARM if warm is None else warm
    first = min(P["t"][warm] for P in assets.values() if len(P["t"]) > warm)
    end = max(P["t"][-1] for P in assets.values()) + step_ms
    train_ms, test_ms = train_bars * step_ms, test_bars * step_ms
    windows, k = [], 0
    while True:
        tr0 = first + k * test_ms
        tr1 = tr0 + train_ms
        te1 = tr1 + test_ms
        if te1 > end:
            break
        windows.append((tr0, tr1, te1))
        k += 1
    return windows


def _participants(assets, win, train_bars, test_bars, warm):
    tr0, tr1, te1 = win
    out = {}
    for sym, P in assets.items():
        t = P["t"]
        a = max(bisect.bisect_left(t, tr0), warm)
        b = bisect.bisect_left(t, tr1)
        c = bisect.bisect_left(t, te1)
        if b - a >= MIN_PARTICIPATION * train_bars and c - b >= MIN_PARTICIPATION * test_bars:
            out[sym] = (a, b, c)
    return out


def walk_forward(assets, strategies=None, train_bars=None, test_bars=None, warm=None,
                 min_train_trades=None, step_ms=None):
    """Return {nama_strategi: {"trades": [...], "chosen": [...]}} dan baris log semua kombinasi."""
    strategies = STRATEGIES if strategies is None else strategies
    train_bars = TRAIN_BARS if train_bars is None else train_bars
    test_bars = TEST_BARS if test_bars is None else test_bars
    warm = WARM if warm is None else warm
    min_train_trades = MIN_TRAIN_TRADES if min_train_trades is None else min_train_trades
    step_ms = pt.INTERVAL_MS[INTERVAL] if step_ms is None else step_ms

    windows = make_windows(assets, step_ms, train_bars, test_bars, warm)
    results = {s["name"]: {"trades": [], "chosen": []} for s in strategies}
    log = []
    for w_idx, win in enumerate(windows):
        part = _participants(assets, win, train_bars, test_bars, warm)
        if not part:
            continue
        for strat in strategies:
            best, best_key = None, None
            for params in strat["grid"]:
                train_trades = []
                for sym, (a, b, _c) in part.items():
                    sig = get_signals(assets[sym], strat, params)
                    train_trades += simulate(sym, assets[sym], sig, a, b)
                s = bt.stats(train_trades, pt.MODAL, with_dd=False)
                n_tr = s["trades"] if s else 0
                pf = s["pf"] if s else 0.0
                eligible = n_tr >= min_train_trades
                log.append({"window": w_idx, "strategy": strat["name"],
                            "params": strat["label"](params), "train_trades": n_tr,
                            "train_pf": round(pf, 4) if pf != float("inf") else "inf",
                            "eligible": int(eligible)})
                if eligible:
                    key = (pf, n_tr)
                    if best_key is None or key > best_key:
                        best, best_key = params, key
            if best is None:
                results[strat["name"]]["chosen"].append((w_idx, None))
                continue
            results[strat["name"]]["chosen"].append((w_idx, best))
            for sym, (_a, b, c) in part.items():
                sig = get_signals(assets[sym], strat, best)
                for t in simulate(sym, assets[sym], sig, b, c):
                    t.update({"window": w_idx, "strategy": strat["name"],
                              "params": strat["label"](best), "win_end": win[2]})
                    results[strat["name"]]["trades"].append(t)
    return results, log, windows


# ---------------------- STATISTIK ----------------------
def cluster_bootstrap_lowers(trades, alphas, n_boot=None, seed=42):
    """Batas bawah rata-rata R per alpha (satu sisi), resample per klaster bulan entry."""
    n_boot = N_BOOT if n_boot is None else n_boot
    groups = {}
    for t in trades:
        groups.setdefault(time.strftime("%Y-%m", time.gmtime(t["t_ms"] / 1000)), []).append(t["R"])
    if len(trades) < 2 or len(groups) < 2:
        return {a: float("-inf") for a in alphas}
    sums = [sum(g) for g in groups.values()]
    cnts = [len(g) for g in groups.values()]
    k = len(sums)
    rnd = random.Random(seed)
    means = []
    for _ in range(n_boot):
        tot = cnt = 0
        for _ in range(k):
            j = rnd.randrange(k)
            tot += sums[j]
            cnt += cnts[j]
        means.append(tot / cnt)
    means.sort()
    return {a: means[min(n_boot - 1, int(a * n_boot))] for a in alphas}


def evaluate(trades, universe, n_strategies):
    """Nilai syarat lolos untuk satu kumpulan trade out-of-sample."""
    s = bt.stats(trades, pt.MODAL, with_dd=False)
    if not s:
        return None
    by = {}
    for t in trades:
        by.setdefault(t["symbol"], []).append(t)
    per = {sym: bt.stats(by[sym], pt.MODAL, with_dd=False) if sym in by else None
           for sym in universe}
    pf1 = sum(1 for a in per.values() if a and a["pf"] > 1)
    need = math.ceil(PASS_ASSET_FRAC * len(universe))
    lows = cluster_bootstrap_lowers(trades, [ALPHA, ALPHA / n_strategies])
    checks = [
        (f"PF >= {PASS_PF}", s["pf"] >= PASS_PF, rs.fmt_pf(s)),
        (f"minimal {PASS_MIN_TEST_TRADES} trade", s["trades"] >= PASS_MIN_TEST_TRADES, str(s["trades"])),
        (f"PF > 1 di minimal {need} dari {len(universe)} aset", pf1 >= need, str(pf1)),
        (f"batas bawah bootstrap klaster > 0 (alpha {ALPHA / n_strategies:.3f}, koreksi {n_strategies} strategi)",
         lows[ALPHA / n_strategies] > 0, f"{lows[ALPHA / n_strategies]:+.2f}R"),
    ]
    return {"stats": s, "per_asset": per, "checks": checks, "lower_raw": lows[ALPHA],
            "lower_adj": lows[ALPHA / n_strategies], "passed": all(c[1] for c in checks)}


def date_of(ms):
    return time.strftime("%Y-%m-%d", time.gmtime(ms / 1000))


def cutoff_ms():
    return calendar.timegm(time.strptime(FRESH_CUTOFF, "%Y-%m-%d")) * 1000


# ---------------------- LAPORAN ----------------------
def print_eval(title, trades, universe, n_strategies):
    print(f"  {title}")
    ev = evaluate(trades, universe, n_strategies)
    if not ev:
        print("    tidak ada trade")
        return None
    s = ev["stats"]
    print(f"    {s['trades']} trade, win {s['winrate']:.1f}%, PF {rs.fmt_pf(s)}, "
          f"rata-rata {s['avg_R']:+.2f}R, rugi beruntun maks {s['max_streak']}")
    print(f"    batas bawah bootstrap klaster: {ev['lower_raw']:+.2f}R (alpha 5%), "
          f"{ev['lower_adj']:+.2f}R (terkoreksi)")
    pas = sorted(((a["pf"], sym) for sym, a in ev["per_asset"].items() if a), reverse=True)
    print("    PF per aset: " + ", ".join(f"{sym[:-4]} {rs.fmt_pf({'pf': pf})}" for pf, sym in pas))
    return ev


def report(results, log, windows, assets_used):
    n_strat = len(results)
    cut = cutoff_ms()
    print(f"\nWalk-forward: {len(windows)} jendela, latih {TRAIN_BARS} / uji {TEST_BARS} candle "
          f"({date_of(windows[0][0])} s/d {date_of(windows[-1][2])})")
    print(f"Total kombinasi parameter dicatat: {len(log)} baris di {LOG_CSV}")
    summary = []
    for strat in STRATEGIES:
        name = strat["name"]
        res = results[name]
        print(f"\n==================== {name} ====================")
        print(f"Kombinasi per jendela: {len(strat['grid'])}")
        chosen = [p for _w, p in res["chosen"]]
        picks = {}
        for p in chosen:
            name_p = strat["label"](p) if p else "(tidak ada yang memenuhi syarat latih)"
            picks[name_p] = picks.get(name_p, 0) + 1
        print("Parameter terpilih per jendela (makin tidak stabil, makin mencurigakan):")
        for label, cnt in sorted(picks.items(), key=lambda x: -x[1]):
            print(f"  {cnt:>2}x  {label}")
        fresh = [t for t in res["trades"] if t["win_end"] <= cut]
        fresh_win = {w for w, _p in res["chosen"] if windows[w][2] <= cut}
        fresh_univ = sorted({sym for w in fresh_win for sym in
                             _participants(assets_used, windows[w], TRAIN_BARS, TEST_BARS, WARM)})
        print("\nOut-of-sample:")
        ev_f = print_eval(f"SEGAR (jendela uji berakhir <= {FRESH_CUTOFF}) <- dasar penilaian",
                          fresh, fresh_univ, n_strat)
        universe_all = sorted(assets_used)
        print_eval("SEMUA out-of-sample (termasuk periode yang sudah pernah dilihat)",
                   res["trades"], universe_all, n_strat)
        print("\n  Syarat lolos (pada out-of-sample segar):")
        if ev_f:
            for label, ok, val in ev_f["checks"]:
                print(f"   [{'OK   ' if ok else 'GAGAL'}] {label}  (hasil {val})")
            verdict = "LOLOS semua syarat" if ev_f["passed"] else "BELUM LOLOS"
        else:
            verdict = "BELUM LOLOS (tidak ada trade segar)"
        print(f"  KESIMPULAN: {verdict}. (Bukan bukti pasti untung.)")
        summary.append((name, verdict))
    print("\n==================== RINGKASAN ====================")
    for name, verdict in summary:
        print(f"  {name:<28}{verdict}")
    print("\nCatatan: hasil historis tidak menjamin hasil ke depan. Jangan ubah grid atau parameter "
          "setelah melihat hasil ini lalu menjalankan ulang di data yang sama.")


def save_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    bt.INTERVAL = INTERVAL
    n_combo = sum(len(s["grid"]) for s in STRATEGIES)
    print(f"PRA-REGISTRASI: {len(STRATEGIES)} strategi, {n_combo} kombinasi parameter per jendela, "
          f"{len(ASSETS)} aset, {DAYS} hari {INTERVAL}.")
    print(f"Modal {pt.MODAL} USDT/aset, risiko {pt.RISK_PCT}%/trade, fee {pt.FEE_PCT}% + slippage "
          f"{bt.SLIPPAGE_PCT}%. Syarat lolos: PF>={PASS_PF}, >={PASS_MIN_TEST_TRADES} trade, "
          f"PF>1 di >=2/3 aset, bootstrap klaster terkoreksi > 0.")
    assets = {}
    for sym in ASSETS:
        try:
            data = bt.load_history(sym, INTERVAL, DAYS)
        except Exception as e:
            print(f"{sym}: gagal ambil data ({e})")
            continue
        if len(data) < WARM + TRAIN_BARS // 2 + TEST_BARS // 2:
            print(f"{sym}: data terlalu sedikit ({len(data)} candle), dilewati")
            continue
        assets[sym] = prepare(data)
        print(f"{sym}: {len(data)} candle ({date_of(data[0][0])} s/d {date_of(data[-1][0])})")
    if len(assets) < 3:
        print("Terlalu sedikit aset yang berhasil dimuat. Berhenti.")
        return 1
    results, log, windows = walk_forward(assets)
    if not windows:
        print("Data terlalu pendek untuk satu jendela walk-forward. Berhenti.")
        return 1
    report(results, log, windows, assets)
    save_csv(LOG_CSV, log)
    save_csv(TRADES_CSV, [t for r in results.values() for t in r["trades"]])
    print(f"\nLog kombinasi: {LOG_CSV} | trade out-of-sample: {TRADES_CSV}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
