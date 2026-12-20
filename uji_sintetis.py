#!/usr/bin/env python3
"""
Uji kontrol untuk riset_wf.py memakai data sintetis (bukan data pasar).

  - Kontrol NEGATIF (random walk, tanpa edge): pipeline seharusnya jarang meloloskan strategi.
    Tingkat lolos palsu yang tinggi berarti ada bug atau syaratnya terlalu longgar.
  - Kontrol POSITIF (tren dua rezim ditanam): pipeline seharusnya meloloskan trend-following.
    Kalau tidak, pipeline terlalu ketat atau ada bug.

Jalankan:  python uji_sintetis.py [jumlah_simulasi_negatif] [seed_awal]
"""

import sys
import time

import data_sintetis as ds
import riset_wf as wf


def run_universe(kind, seed, n_assets=12, n_bars=13140, **kw):
    uni = ds.make_universe(n_assets, n_bars, seed=seed, kind=kind, **kw)
    assets = {s: wf.prepare(d) for s, d in uni.items()}
    results, log, windows = wf.walk_forward(assets)
    cut = wf.cutoff_ms()
    out = {}
    for strat in wf.STRATEGIES:
        res = results[strat["name"]]
        fresh = [t for t in res["trades"] if t["win_end"] <= cut]
        univ = sorted({t["symbol"] for t in fresh}) or sorted(assets)
        out[strat["name"]] = wf.evaluate(fresh, sorted(assets), len(wf.STRATEGIES))
    return out, len(windows), len(log)


def main():
    n_neg = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    seed0 = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    print("== Kontrol NEGATIF (random walk) ==")
    false_pass = {s["name"]: 0 for s in wf.STRATEGIES}
    checks_fail = {s["name"]: [0, 0, 0, 0] for s in wf.STRATEGIES}
    t0 = time.time()
    for k in range(n_neg):
        out, nw, nlog = run_universe("randomwalk", seed0 + k)
        row = []
        for name, ev in out.items():
            if ev and ev["passed"]:
                false_pass[name] += 1
            if ev:
                for i, (_l, ok, _v) in enumerate(ev["checks"]):
                    checks_fail[name][i] += 0 if ok else 1
                s = ev["stats"]
                row.append(f"{name[:10]}: n={s['trades']} PF={wf.rs.fmt_pf(s)} lo={ev['lower_adj']:+.2f}")
        print(f"  sim {k + 1}/{n_neg} ({time.time() - t0:.0f}s, {nw} jendela): " + " | ".join(row), flush=True)
    for name, c in false_pass.items():
        print(f"  {name:<28} lolos palsu: {c}/{n_neg}")
    print("\n== Kontrol POSITIF (tren dua rezim ditanam) ==")
    out, nw, nlog = run_universe("trend", 7, regime_len=300, drift=0.0006)
    for name, ev in out.items():
        if not ev:
            print(f"  {name}: tidak ada trade")
            continue
        s = ev["stats"]
        print(f"  {name:<28} {s['trades']} trade, PF {wf.rs.fmt_pf(s)}, avg {s['avg_R']:+.2f}R, "
              f"bootstrap terkoreksi {ev['lower_adj']:+.2f}R -> {'LOLOS' if ev['passed'] else 'belum lolos'}")
        for label, ok, val in ev["checks"]:
            print(f"      [{'OK' if ok else 'GAGAL'}] {label} ({val})")


if __name__ == "__main__":
    main()
