#!/usr/bin/env python3
"""
Eksperimen diagnosis strategi (taruh di folder yang sama dengan
pantauan_trade.py dan backtest.py).

Menjawab dua pertanyaan:
  1. Apakah sinyal EMA+RSI punya keunggulan sama sekali? (bandingkan biaya normal vs TANPA biaya)
  2. Apakah timeframe lebih besar (1h, 4h) dan data lebih panjang (3 tahun) membantu?
     Juga bandingkan long-only vs long+short, supaya tidak tergantung arah pasar.

Cara baca:
  - PF tanpa biaya masih < 1  -> sinyalnya sendiri tidak punya keunggulan, ganti logika sinyal.
  - PF tanpa biaya > 1 tapi dengan biaya < 1 -> biaya memakan keuntungan, coba timeframe lebih besar
    atau target lebih lebar.

Jalankan:  python eksperimen.py
"""

import backtest as bt
import pantauan_trade as pt

# ===================== CONFIG =====================
INTERVALS = ["1h", "4h"]
DAYS = 1095                 # 3 tahun, mencakup fase naik dan turun
SIDES_LIST = ["long", "both"]
MIN_TRADES = 30

COSTS = [
    ("Biaya normal", pt.FEE_PCT, bt.SLIPPAGE_PCT),
    ("Tanpa biaya", 0.0, 0.0),
]
PRESETS = [
    ("Tanpa filter", dict(trend=False, adx=False, htf=False, vol=False)),
    ("EMA200",       dict(trend=True,  adx=False, htf=False, vol=False)),
    ("Config pantauan", None),
]
# ==================================================


def main():
    orig = (pt.FEE_PCT, bt.SLIPPAGE_PCT, bt.SIDES, bt.INTERVAL, bt.DAYS)
    print(f"Eksperimen: {DAYS} hari, aset {', '.join(bt.SYMBOLS)}, "
          f"risiko {pt.RISK_PCT}%/trade, RR 1:{pt.RR:g}")
    print(f"Config pantauan saat ini: {pt.filters_text()}")
    print(f"Tanda * = kurang dari {MIN_TRADES} trade (belum bisa dipercaya)\n")
    try:
        for iv in INTERVALS:
            bt.INTERVAL = iv
            prepared, bh = {}, {}
            for sym in bt.SYMBOLS:
                try:
                    data = bt.load_history(sym, iv, DAYS)
                except Exception as e:
                    print(f"[{iv}] {sym}: gagal ambil data ({e})")
                    continue
                if len(data) < bt.start_index() + 100:
                    print(f"[{iv}] {sym}: data terlalu sedikit ({len(data)} candle)")
                    continue
                prepared[sym] = bt.prepare(data)
            if not prepared:
                continue

            print(f"################ Timeframe {iv} ################")
            print(f"{'Sisi':<7}{'Biaya':<14}{'Filter':<17}{'Trade':>7}{'Win%':>7}"
                  f"{'PF':>7}{'AvgR':>7}")
            for sides in SIDES_LIST:
                bt.SIDES = sides
                for cname, fee, slip in COSTS:
                    pt.FEE_PCT, bt.SLIPPAGE_PCT = fee, slip
                    for pname, flags in PRESETS:
                        pooled = []
                        for sym, P in prepared.items():
                            trades, b = bt.run_backtest(sym, P, flags)
                            pooled += trades
                            bh[sym] = b
                        s = bt.stats(pooled, pt.MODAL, with_dd=False)
                        if not s:
                            print(f"{sides:<7}{cname:<14}{pname:<17}{0:>7}")
                            continue
                        pf = "inf" if s["pf"] == float("inf") else f"{s['pf']:.2f}"
                        flag = "*" if s["trades"] < MIN_TRADES else " "
                        print(f"{sides:<7}{cname:<14}{pname:<17}{str(s['trades']) + flag:>7}"
                              f"{s['winrate']:>7.1f}{pf:>7}{s['avg_R']:>+7.2f}")
                print()
            print("Buy & hold periode yang sama: " +
                  ", ".join(f"{k} {v:+.1f}%" for k, v in bh.items()) + "\n")
    finally:
        pt.FEE_PCT, bt.SLIPPAGE_PCT, bt.SIDES, bt.INTERVAL, bt.DAYS = orig

    print("Catatan: PF = profit factor (di atas 1 berarti untung). "
          "Hasil historis tidak menjamin hasil ke depan.")


if __name__ == "__main__":
    main()