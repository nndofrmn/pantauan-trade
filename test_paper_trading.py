import os
import tempfile
import unittest
from unittest.mock import Mock, patch
from datetime import datetime, timezone

import requests
import pantauan_trade
from paper_trading import PaperTrader


class PaperTraderTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.temp_dir.name, "paper.sqlite3")
        self.trader = PaperTrader(
            self.db_path,
            max_hold_bars=2,
            fee_pct=0,
            slippage_pct=0,
            modal=1000,
            risk_pct=1,
            atr_sl_mult=1,
            rr=2,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def record_signal(self, filter_pass=True):
        return self.trader.record_signal(
            symbol="BTCUSDT",
            interval="15m",
            signal_type="ema",
            side="long",
            signal_time=1000,
            signal_price=100,
            entry_time=2000,
            next_open=100,
            atr_value=1,
            filter_pass=filter_pass,
            filter_reason="" if filter_pass else "ADX rendah",
        )

    def test_signal_is_persisted_idempotently_across_restarts(self):
        self.assertEqual(self.record_signal(), "OPEN")
        restarted = PaperTrader(
            self.db_path, 2, 0, 0, 1000, 1, 1, 2
        )
        self.assertIsNone(restarted.record_signal(
            "BTCUSDT", "15m", "ema", "long", 1000, 100, 2000, 100, 1, True
        ))
        self.assertEqual(restarted.summary()["open"], 1)

    def test_alert_states_and_runtime_values_survive_restart(self):
        key = (("BTCUSDT", "rsi"), "ign")
        self.trader.set_alert_state(key, "oversold-1000")
        self.trader.set_runtime_state("heartbeat_date", "2026-12-19")
        restarted = PaperTrader(
            self.db_path, 2, 0, 0, 1000, 1, 1, 2
        )
        self.assertEqual(
            restarted.load_alert_states()[key],
            "oversold-1000",
        )
        self.assertEqual(
            restarted.get_runtime_state("heartbeat_date"),
            "2026-12-19",
        )

    def test_filtered_signal_is_logged_without_opening_a_trade(self):
        self.record_signal(filter_pass=False)
        summary = self.trader.summary()
        self.assertEqual(summary["signals"], 1)
        self.assertEqual(summary["filtered"], 1)
        self.assertEqual(summary["open"], 0)

    def test_intrabar_target_closes_at_the_target(self):
        self.record_signal()
        self.trader.process_closed_candles(
            "BTCUSDT", "15m", [[2000, 100, 103, 99.5, 102, 10]]
        )
        trade = self.trader.get_trade("BTCUSDT|15m|ema|long|1000")
        self.assertEqual(trade["status"], "TP")
        self.assertEqual(trade["exit_price"], 102)
        self.assertEqual(trade["net_pnl"], 20)

    def test_target_gap_fills_at_the_candle_open(self):
        self.record_signal()
        self.trader.process_closed_candles(
            "BTCUSDT", "15m", [[2000, 103, 105, 100, 104, 10]]
        )
        trade = self.trader.get_trade("BTCUSDT|15m|ema|long|1000")
        self.assertEqual(trade["exit_reason"], "TP")
        self.assertEqual(trade["exit_price"], 103)

    def test_stop_wins_when_both_levels_are_hit_intrabar(self):
        self.record_signal()
        self.trader.process_closed_candles(
            "BTCUSDT", "15m", [[2000, 100, 103, 98, 101, 10]]
        )
        trade = self.trader.get_trade("BTCUSDT|15m|ema|long|1000")
        self.assertEqual(trade["exit_reason"], "SL")
        self.assertEqual(trade["exit_price"], 99)

    def test_trade_times_out_after_configured_closed_bars(self):
        self.record_signal()
        self.trader.process_closed_candles(
            "BTCUSDT",
            "15m",
            [[2000, 100, 101, 99.5, 100.5, 10],
             [3000, 100.5, 101, 100, 100.8, 10]],
        )
        trade = self.trader.get_trade("BTCUSDT|15m|ema|long|1000")
        self.assertEqual(trade["status"], "TIMEOUT")
        self.assertEqual(trade["exit_price"], 100.8)

    def test_short_paper_results_are_reported_separately(self):
        self.trader.record_signal(
            "BTCUSDT", "15m", "ema", "short", 1000, 100, 2000, 100, 1, True
        )
        self.trader.process_closed_candles(
            "BTCUSDT", "15m", [[2000, 97, 99, 95, 96, 10]]
        )
        summary = self.trader.summary()
        self.assertEqual(summary["by_side"]["short"]["closed"], 1)
        self.assertEqual(summary["by_side"]["long"]["closed"], 0)

    def test_monitor_records_filter_approved_ema_signal(self):
        klines = [
            [1000, "100", "101", "99", "100", "10"],
            [2000, "100", "101", "99", "100", "10"],
            [3000, "101", "102", "100", "101", "10"],
        ]
        with patch.object(pantauan_trade, "get_klines", return_value=klines), \
                patch.object(pantauan_trade, "ema", side_effect=[[1, 3], [2, 2]]), \
                patch.object(pantauan_trade, "rsi", return_value=[None, 50]), \
                patch.object(pantauan_trade, "atr", return_value=1), \
                patch.object(pantauan_trade, "build_filters", return_value={}), \
                patch.object(pantauan_trade, "filters_pass", return_value=(True, [])), \
                patch.object(pantauan_trade, "notify"):
            pantauan_trade.check_symbol("TESTUSDT", self.trader)

        trade = self.trader.get_trade(
            f"TESTUSDT|{pantauan_trade.INTERVAL}|ema|long|2000"
        )
        self.assertEqual(trade["status"], "OPEN")
        self.assertEqual(trade["entry_time"], 3000)
        self.assertEqual(trade["entry_price"], 101)

    def test_monitor_logs_rsi_cross_into_oversold(self):
        klines = [
            [1000, "100", "101", "99", "100", "10"],
            [2000, "100", "101", "99", "100", "10"],
            [3000, "101", "102", "100", "101", "10"],
        ]
        with patch.object(pantauan_trade, "get_klines", return_value=klines), \
                patch.object(pantauan_trade, "ema", return_value=[1, 1]), \
                patch.object(pantauan_trade, "rsi", return_value=[31, 29]), \
                patch.object(pantauan_trade, "atr", return_value=1), \
                patch.object(pantauan_trade, "build_filters", return_value={}), \
                patch.object(pantauan_trade, "filters_pass", return_value=(True, [])), \
                patch.object(pantauan_trade, "notify"):
            pantauan_trade.check_symbol("TESTUSDT", self.trader)

        trade = self.trader.get_trade(
            f"TESTUSDT|{pantauan_trade.INTERVAL}|rsi|long|2000"
        )
        self.assertEqual(trade["status"], "OPEN")

    def test_klines_request_retries_transient_network_failure(self):
        response = Mock()
        response.json.return_value = [{"ok": True}]
        with patch.object(
            pantauan_trade.requests,
            "get",
            side_effect=[requests.ConnectionError("temporary"), response],
        ) as get, patch.object(pantauan_trade.time, "sleep") as sleep, \
                patch.object(pantauan_trade.LOGGER, "warning"):
            result = pantauan_trade.get_klines("BTCUSDT", "15m")
        self.assertEqual(result, [{"ok": True}])
        self.assertEqual(get.call_count, 2)
        sleep.assert_called_once_with(pantauan_trade.RETRY_BASE_DELAY_SEC)

    def test_klines_fall_back_to_okx_and_restore_chronological_order(self):
        primary_error = requests.ConnectionError("Binance unavailable")
        response = Mock()
        response.json.return_value = {
            "code": "0",
            "data": [
                ["2000", "2", "3", "1", "2.5", "20", "30", "50", "1"],
                ["1000", "1", "2", "0.5", "1.5", "10", "15", "15", "1"],
            ],
        }
        with patch.object(pantauan_trade, "BASE_URLS", ["https://api.binance.com"]), \
                patch.object(pantauan_trade, "RETRY_ATTEMPTS", 1), \
                patch.object(
                    pantauan_trade.requests,
                    "get",
                    side_effect=[primary_error, response],
                ) as get, \
                patch.object(pantauan_trade.LOGGER, "warning"):
            result = pantauan_trade.get_klines("BTCUSDT", "15m", limit=2)

        self.assertEqual(
            result,
            [
                [1000.0, 1.0, 2.0, 0.5, 1.5, 10.0],
                [2000.0, 2.0, 3.0, 1.0, 2.5, 20.0],
            ],
        )
        self.assertEqual(get.call_count, 2)
        self.assertEqual(
            get.call_args_list[1].kwargs["params"],
            {"instId": "BTC-USDT", "bar": "15m", "limit": 2},
        )

    def test_okx_fallback_paginates_when_request_exceeds_page_limit(self):
        first_page = [
            [
                str(open_time), "1", "2", "0.5", "1.5", "10",
                "15", "15", "1",
            ]
            for open_time in range(301000, 1000, -1000)
        ]
        second_page = [
            ["1000", "1", "2", "0.5", "1.5", "10", "15", "15", "1"]
        ]
        responses = []
        for candles in (first_page, second_page):
            response = Mock()
            response.json.return_value = {"code": "0", "data": candles}
            responses.append(response)

        with patch.object(
            pantauan_trade.requests, "get", side_effect=responses
        ) as get:
            result = pantauan_trade._get_okx_klines("BTCUSDT", "15m", 301)

        self.assertEqual(len(result), 301)
        self.assertEqual(result[0][0], 1000.0)
        self.assertEqual(result[-1][0], 301000.0)
        self.assertEqual(
            get.call_args_list[1].kwargs["params"]["after"],
            "1999",
        )

    def test_failed_notification_does_not_save_dedupe_state(self):
        key = ("TESTUSDT", "test-notify")
        pantauan_trade.last_state.pop(key, None)
        with patch.object(pantauan_trade, "notify", return_value=False):
            pantauan_trade.fire_once(key, "above", "test")
        self.assertNotIn(key, pantauan_trade.last_state)

        with patch.object(pantauan_trade, "notify", return_value=True):
            pantauan_trade.fire_once(key, "above", "test")
        self.assertEqual(pantauan_trade.last_state[key], "above")
        pantauan_trade.last_state.pop(key, None)

    def test_daily_heartbeat_retries_until_delivered_then_stops(self):
        with patch.object(
            pantauan_trade, "notify", side_effect=[False, True]
        ) as notify:
            pantauan_trade.maybe_send_daily_heartbeat(self.trader, {})
            pantauan_trade.maybe_send_daily_heartbeat(self.trader, {})
            pantauan_trade.maybe_send_daily_heartbeat(self.trader, {})
        self.assertEqual(notify.call_count, 2)
        self.assertEqual(
            self.trader.get_runtime_state("heartbeat_date"),
            datetime.now().date().isoformat(),
        )

    def test_open_position_and_position_limit_block_new_paper_trades(self):
        limited = PaperTrader(
            self.db_path, 2, 0, 0, 1000, 1, 1, 2,
            cooldown_bars=4, max_open_positions=1, interval_ms=1000,
        )
        limited.record_signal(
            "BTCUSDT", "15m", "ema", "long", 1000, 100, 2000, 100, 1, True
        )
        limited.record_signal(
            "ETHUSDT", "15m", "ema", "long", 2000, 100, 3000, 100, 1, True
        )
        limited.record_signal(
            "BTCUSDT", "15m", "rsi", "long", 2500, 100, 3000, 100, 1, True
        )
        self.assertEqual(
            limited.get_trade("ETHUSDT|15m|ema|long|2000")["status"],
            "MAX_OPEN_POSITIONS",
        )
        self.assertEqual(
            limited.get_trade("BTCUSDT|15m|rsi|long|2500")["status"],
            "POSITION_ALREADY_OPEN",
        )

        limited.process_closed_candles(
            "BTCUSDT", "15m", [[2000, 100, 103, 100, 102, 10]]
        )
        limited.record_signal(
            "BTCUSDT", "15m", "rsi", "long", 3000, 100, 4000, 100, 1, True
        )
        limited.record_signal(
            "ETHUSDT", "15m", "rsi", "long", 3000, 100, 4000, 100, 1, True
        )
        self.assertEqual(
            limited.get_trade("BTCUSDT|15m|rsi|long|3000")["status"],
            "COOLDOWN",
        )
        self.assertEqual(
            limited.get_trade("ETHUSDT|15m|rsi|long|3000")["status"],
            "OPEN",
        )

    def test_daily_loss_limit_blocks_additional_risk(self):
        limited = PaperTrader(
            self.db_path, 2, 0, 0, 1000, 1, 1, 2,
            max_daily_loss_pct=1,
            cooldown_bars=0,
            max_open_positions=3,
            interval_ms=1000,
        )
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        entry_time = now_ms - 1000
        limited.record_signal(
            "BTCUSDT", "15m", "ema", "long",
            entry_time - 1000, 100, entry_time, 100, 1, True,
        )
        limited.process_closed_candles(
            "BTCUSDT", "15m", [[entry_time, 100, 101, 98, 99, 10]]
        )
        limited.record_signal(
            "ETHUSDT", "15m", "ema", "long",
            now_ms, 100, now_ms + 1000, 100, 1, True,
        )
        trade = limited.get_trade(
            f"ETHUSDT|15m|ema|long|{now_ms}"
        )
        self.assertEqual(trade["status"], "DAILY_RISK_LIMIT")
        self.assertIn("DAILY_RISK_LIMIT", trade["filter_reason"])


class ConfigTests(unittest.TestCase):
    def test_live_interval_is_4h(self):
        self.assertEqual(pantauan_trade.INTERVAL, "4h")

    def test_live_interval_is_supported_by_both_data_sources(self):
        self.assertIn(pantauan_trade.INTERVAL, pantauan_trade.INTERVAL_MS)
        self.assertIn(pantauan_trade.INTERVAL, pantauan_trade.OKX_INTERVALS)

    def test_same_timeframe_htf_filter_is_not_reported_as_active(self):
        self.assertEqual(
            pantauan_trade.filters_text(),
            "EMA200, ADX>=20",
        )


if __name__ == "__main__":
    unittest.main()
