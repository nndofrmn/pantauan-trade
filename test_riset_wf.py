import random
import unittest

import backtest as bt
import data_sintetis as ds
import pantauan_trade as pt
import riset_wf as wf

STEP = ds.STEP_MS


def hand_series(o, h, l, c, atr=1.0):
    n = len(o)
    return {"t": [1_600_000_000_000 + i * STEP for i in range(n)],
            "o": o, "h": h, "l": l, "c": c, "atr": [atr] * n, "ind": {}, "sig": {}}


class SimulateTests(unittest.TestCase):
    def setUp(self):
        self._slip = bt.SLIPPAGE_PCT
        bt.SLIPPAGE_PCT = 0.0           # hitung manual tanpa slippage

    def tearDown(self):
        bt.SLIPPAGE_PCT = self._slip

    def test_stop_hit_on_later_bar(self):
        o = [100, 100, 100, 100, 100, 100]
        h = [101, 101, 101, 101, 101, 101]
        l = [99, 99, 99, 96, 99, 99]       # bar 3 menembus stop
        # entry 100, stop awal 98; setelah bar entry (high 101) trailing stop naik ke 101 - 2 x 1 = 99
        c = [100] * 6
        P = hand_series(o, h, l, c)
        entry = [False, True, False, False, False, False]
        t = wf.simulate("X", P, (entry, None, 2.0), 0, 6)
        self.assertEqual(len(t), 1)
        self.assertEqual(t[0]["reason"], "STOP")
        self.assertEqual(t[0]["bars"], 2)                 # bar 2 (entry) dan bar 3
        self.assertAlmostEqual(t[0]["exit"], 99.0, places=3)

    def test_gap_down_exit_at_open_not_stop(self):
        o = [100, 100, 100, 90, 90, 90]
        h = [101, 101, 101, 91, 91, 91]
        l = [99, 99, 99, 89, 89, 89]
        c = [100, 100, 100, 90, 90, 90]
        P = hand_series(o, h, l, c)
        entry = [False, True, False, False, False, False]
        t = wf.simulate("X", P, (entry, None, 2.0), 0, 6)
        self.assertEqual(t[0]["reason"], "STOP")
        self.assertAlmostEqual(t[0]["exit"], 90.0, places=3)   # keluar di open gap, bukan di stop 98

    def test_forced_close_at_window_end(self):
        n = 8
        P = hand_series([100] * n, [101] * n, [99.5] * n, [100] * n)
        entry = [False, True] + [False] * 6
        t = wf.simulate("X", P, (entry, None, 2.0), 0, 6)       # jendela berakhir di indeks 6
        self.assertEqual(t[0]["reason"], "END")
        self.assertEqual(t[0]["bars"], 4)                       # bar 2..5

    def test_momentum_exit_next_open(self):
        o = [100, 100, 100, 100, 105, 106, 107, 108]
        h = [101] * 8
        l = [99.5] * 8
        c = [100] * 8
        P = hand_series(o, h, l, c)
        entry = [False, True] + [False] * 6
        exit_sig = [False, False, False, True, False, False, False, False]   # sinyal keluar di close bar 3
        t = wf.simulate("X", P, (entry, exit_sig, 3.0), 0, 8)
        self.assertEqual(t[0]["reason"], "MOM")
        self.assertAlmostEqual(t[0]["exit"], 105.0, places=3)    # open bar 4
        self.assertEqual(t[0]["bars"], 3)

    def test_no_trade_when_no_signal(self):
        P = hand_series([100] * 10, [101] * 10, [99] * 10, [100] * 10)
        self.assertEqual(wf.simulate("X", P, ([False] * 10, None, 3.0), 0, 10), [])

    def test_equity_compounds_and_R_sign(self):
        o = [100, 100, 100, 100, 100, 100, 100, 100]
        h = [101, 101, 101, 106, 101, 101, 101, 101]
        l = [99.5] * 8
        c = [100] * 8
        P = hand_series(o, h, l, c)
        sig = ([False, True] + [False] * 6, [False, False, False, True] + [False] * 4, 3.0)
        t = wf.simulate("X", P, sig, 0, 8)
        self.assertGreaterEqual(len(t), 1)
        for x in t:
            self.assertEqual(x["net"] > 0, x["R"] > 0)


class CrossCheckWithRisetTests(unittest.TestCase):
    def test_donchian_matches_original_riset_simulator(self):
        """riset_wf.simulate harus identik dengan riset.sim_donchian (kode lama) untuk Donchian."""
        import riset as rs
        data = ds.make_universe(1, 4000, seed=21, kind="trend", regime_len=250)["A00USDT"]
        P_old = rs.prepare(data)
        P_new = wf.prepare(data)
        for n, m in ((20, 3.0), (40, 4.0), (55, 2.0)):
            old = rs.sim_donchian("A", P_old, n, m, 700, 4000)
            new = wf.simulate("A", P_new, wf.get_signals(P_new, wf.STRATEGIES[0], (n, m)), 700, 4000)
            self.assertGreater(len(old), 5)
            self.assertEqual([(x["entry_time"], x["reason"], x["bars"], x["net"]) for x in old],
                             [(x["entry_time"], x["reason"], x["bars"], x["net"]) for x in new])


class IndicatorTests(unittest.TestCase):
    def test_sma_matches_naive(self):
        rnd = random.Random(3)
        c = [100 + rnd.gauss(0, 1) for _ in range(300)]
        out = wf.sma_series(c, 20)
        for i in (19, 20, 150, 299):
            self.assertAlmostEqual(out[i], sum(c[i - 19:i + 1]) / 20, places=9)
        self.assertIsNone(out[18])

    def test_momentum_uses_only_past(self):
        c = [float(i + 1) for i in range(50)]
        m = wf.mom_series(c, 10)
        self.assertIsNone(m[9])
        self.assertAlmostEqual(m[10], c[10] / c[0] - 1)


class NoLookaheadTests(unittest.TestCase):
    def test_future_changes_do_not_alter_past_trades(self):
        K, n = 2200, 3200
        base = ds.make_universe(1, n, seed=11, kind="trend", regime_len=200)["A00USDT"]
        alt_tail = ds.make_universe(1, n, seed=99, kind="randomwalk")["A00USDT"]
        scale = base[K - 1][4] / alt_tail[K - 1][4]
        mutated = base[:K] + [(d[0], d[1] * scale, d[2] * scale, d[3] * scale, d[4] * scale, d[5])
                              for d in alt_tail[K:]]
        for strat in wf.STRATEGIES:
            params = strat["grid"][0]
            res = []
            for data in (base, mutated):
                P = wf.prepare(data)
                sig = wf.get_signals(P, strat, params)
                tr = wf.simulate("A", P, sig, 700, n)
                keep = []
                t0 = data[0][0]
                for t in tr:
                    ei = int((t["t_ms"] - t0) // STEP)
                    if ei + t["bars"] - 1 < K - 1:
                        keep.append((t["t_ms"], t["entry"], t["exit"], t["reason"], t["bars"], t["net"]))
                res.append(keep)
            self.assertGreater(len(res[0]), 0, strat["name"])
            self.assertEqual(res[0], res[1], strat["name"])


class WindowTests(unittest.TestCase):
    def test_windows_are_sequential_and_inside_data(self):
        uni = ds.make_universe(3, 3000, seed=5)
        assets = {s: wf.prepare(d) for s, d in uni.items()}
        wins = wf.make_windows(assets, STEP, 800, 200, 100)
        self.assertGreater(len(wins), 3)
        end = max(P["t"][-1] for P in assets.values()) + STEP
        for k, (tr0, tr1, te1) in enumerate(wins):
            self.assertEqual(tr1 - tr0, 800 * STEP)
            self.assertEqual(te1 - tr1, 200 * STEP)
            self.assertLessEqual(te1, end)
            if k:
                self.assertEqual(tr0 - wins[k - 1][0], 200 * STEP)       # geser sebesar jendela uji
                self.assertEqual(te1 - wins[k - 1][2], 200 * STEP)       # uji tidak tumpang tindih

    def test_train_trades_never_use_test_period(self):
        uni = ds.make_universe(3, 3000, seed=5, kind="trend")
        assets = {s: wf.prepare(d) for s, d in uni.items()}
        small = [{"name": "Donchian", "grid": [(20, 3.0), (40, 3.0)],
                  "label": lambda p: str(p), "build": wf.build_donchian}]
        res, log, wins = wf.walk_forward(assets, small, 800, 200, 100, min_train_trades=5)
        for t in res["Donchian"]["trades"]:
            tr0, tr1, te1 = wins[t["window"]]
            self.assertGreaterEqual(t["t_ms"], tr1 - STEP)       # entry pertama di jendela uji
            self.assertLess(t["t_ms"], te1)


class StatsTests(unittest.TestCase):
    def mk(self, rs, months=None):
        out = []
        for k, r in enumerate(rs):
            m = (months[k] if months else k % 12) + 1
            out.append({"R": r, "t_ms": 1_600_000_000_000 + m * 31 * 86_400_000 + k,
                        "net": r, "symbol": "A", "equity": 0})
        return out

    def test_bootstrap_positive_edge_has_positive_bound(self):
        rnd = random.Random(1)
        tr = self.mk([abs(rnd.gauss(0.5, 0.3)) for _ in range(120)])
        self.assertGreater(wf.cluster_bootstrap_lowers(tr, [0.05])[0.05], 0)

    def test_bootstrap_zero_mean_noise_bound_is_negative(self):
        rnd = random.Random(2)
        tr = self.mk([rnd.gauss(0, 1) for _ in range(120)])
        self.assertLess(wf.cluster_bootstrap_lowers(tr, [0.05])[0.05], 0)

    def test_bootstrap_deterministic_and_handles_tiny_input(self):
        tr = self.mk([0.1, -0.2, 0.3, 0.1, 0.0, -0.1])
        a = wf.cluster_bootstrap_lowers(tr, [0.05])
        b = wf.cluster_bootstrap_lowers(tr, [0.05])
        self.assertEqual(a, b)
        self.assertEqual(wf.cluster_bootstrap_lowers(tr[:1], [0.05])[0.05], float("-inf"))
        self.assertEqual(wf.cluster_bootstrap_lowers([], [0.05])[0.05], float("-inf"))

    def test_evaluate_empty_returns_none(self):
        self.assertIsNone(wf.evaluate([], ["A"], 3))

    def test_adjusted_bound_is_not_looser_than_raw(self):
        rnd = random.Random(4)
        tr = self.mk([rnd.gauss(0.1, 1) for _ in range(200)], [rnd.randrange(24) for _ in range(200)])
        lows = wf.cluster_bootstrap_lowers(tr, [0.05, 0.05 / 3])
        self.assertLessEqual(lows[0.05 / 3], lows[0.05])


class PipelineTests(unittest.TestCase):
    def test_pipeline_runs_deterministically_and_logs_every_combo(self):
        uni = ds.make_universe(3, 3000, seed=8, kind="trend")
        small = [{"name": "Donchian", "grid": [(20, 3.0), (40, 3.0), (20, 4.0)],
                  "label": lambda p: str(p), "build": wf.build_donchian},
                 {"name": "Momentum", "grid": [(180, 3.0)],
                  "label": lambda p: str(p), "build": wf.build_momentum}]
        runs = []
        for _ in range(2):
            assets = {s: wf.prepare(d) for s, d in uni.items()}
            runs.append(wf.walk_forward(assets, small, 800, 200, 100, min_train_trades=5))
        (r1, log1, w1), (r2, log2, w2) = runs
        self.assertEqual(log1, log2)
        for name in ("Donchian", "Momentum"):
            self.assertEqual([t["net"] for t in r1[name]["trades"]],
                             [t["net"] for t in r2[name]["trades"]])
        expected = len(w1) * (3 + 1)
        self.assertEqual(len(log1), expected)                  # semua kombinasi tercatat, tiap jendela

    def test_flat_prices_give_no_trades_and_no_crash(self):
        flat = {f"F{i}USDT": [(1e12 + k * STEP, 100.0, 100.0, 100.0, 100.0, 1.0) for k in range(2500)]
                for i in range(3)}
        assets = {s: wf.prepare(d) for s, d in flat.items()}
        small = [{"name": "Donchian", "grid": [(20, 3.0)], "label": lambda p: str(p),
                  "build": wf.build_donchian}]
        res, log, wins = wf.walk_forward(assets, small, 800, 200, 100, min_train_trades=5)
        self.assertEqual(res["Donchian"]["trades"], [])
        self.assertTrue(all(p is None for _w, p in res["Donchian"]["chosen"]))


class ConfigSanityTests(unittest.TestCase):
    def test_warmup_covers_longest_indicator(self):
        longest = 0
        for s in wf.STRATEGIES:
            for p in s["grid"]:
                longest = max(longest, *(x for x in p if isinstance(x, int)))
        self.assertGreaterEqual(wf.WARM, longest)

    def test_interval_supported(self):
        self.assertIn(wf.INTERVAL, pt.INTERVAL_MS)


if __name__ == "__main__":
    unittest.main()
