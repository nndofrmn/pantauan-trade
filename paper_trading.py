import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

from trade_simulation import exit_on_bar


class PaperTrader:
    def __init__(
        self,
        db_path,
        max_hold_bars,
        fee_pct,
        slippage_pct,
        modal,
        risk_pct,
        atr_sl_mult,
        rr,
        max_daily_loss_pct=3.0,
        cooldown_bars=4,
        max_open_positions=2,
        interval_ms=900_000,
    ):
        self.db_path = os.fspath(db_path)
        self.max_hold_bars = max_hold_bars
        self.fee_pct = fee_pct / 100
        self.slippage = slippage_pct / 100
        self.modal = modal
        self.risk_pct = risk_pct / 100
        self.atr_sl_mult = atr_sl_mult
        self.rr = rr
        self.daily_loss_limit = modal * max_daily_loss_pct / 100
        self.cooldown_ms = cooldown_bars * interval_ms
        self.max_open_positions = max_open_positions
        self.interval_ms = interval_ms
        if self.db_path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        with self._connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS paper_trades (
                    signal_id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    interval TEXT NOT NULL,
                    signal_type TEXT NOT NULL,
                    side TEXT NOT NULL,
                    signal_time INTEGER NOT NULL,
                    signal_price REAL NOT NULL,
                    filter_pass INTEGER NOT NULL,
                    filter_reason TEXT NOT NULL,
                    status TEXT NOT NULL,
                    entry_time INTEGER,
                    entry_price REAL,
                    stop_loss REAL,
                    take_profit REAL,
                    quantity REAL,
                    bars_held INTEGER NOT NULL DEFAULT 0,
                    last_processed_time INTEGER,
                    exit_time INTEGER,
                    exit_price REAL,
                    exit_reason TEXT,
                    net_pnl REAL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS paper_trades_open_idx
                ON paper_trades (status, symbol, interval)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS monitor_state (
                    state_key TEXT PRIMARY KEY,
                    state_value TEXT NOT NULL
                )
                """
            )

    @contextmanager
    def _connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def record_signal(
        self,
        symbol,
        interval,
        signal_type,
        side,
        signal_time,
        signal_price,
        entry_time,
        next_open,
        atr_value,
        filter_pass,
        filter_reason="",
    ):
        signal_id = f"{symbol}|{interval}|{signal_type}|{side}|{signal_time}"
        status = "FILTERED" if not filter_pass else "NO_ATR"
        stored_filter_reason = filter_reason
        entry_price = stop_loss = take_profit = quantity = None

        if filter_pass and atr_value is not None and atr_value > 0:
            status = "OPEN"
            entry_price = next_open * (
                1 + self.slippage if side == "long" else 1 - self.slippage
            )
            distance = atr_value * self.atr_sl_mult
            if side == "long":
                stop_loss = entry_price - distance
                take_profit = entry_price + distance * self.rr
            else:
                stop_loss = entry_price + distance
                take_profit = entry_price - distance * self.rr
            quantity = self.modal * self.risk_pct / distance
            if quantity * entry_price > self.modal:
                quantity = self.modal / entry_price

        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if status == "OPEN":
                rejection = self._risk_rejection(
                    conn, symbol, interval, signal_time, side,
                    entry_price, stop_loss, quantity,
                )
                if rejection:
                    status = rejection
                    stored_filter_reason = "; ".join(
                        part for part in (filter_reason, rejection) if part
                    )
            cursor = conn.execute(
                """
                INSERT OR IGNORE INTO paper_trades (
                    signal_id, symbol, interval, signal_type, side, signal_time,
                    signal_price, filter_pass, filter_reason, status, entry_time,
                    entry_price, stop_loss, take_profit, quantity
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    signal_id, symbol, interval, signal_type, side, signal_time,
                    signal_price, int(filter_pass), stored_filter_reason, status, entry_time,
                    entry_price, stop_loss, take_profit, quantity,
                ),
            )
            return status if cursor.rowcount == 1 else None

    def _stop_loss_risk(self, side, entry_price, stop_loss, quantity):
        stop_fill = stop_loss * (
            1 - self.slippage if side == "long" else 1 + self.slippage
        )
        if side == "long":
            gross = (stop_fill - entry_price) * quantity
        else:
            gross = (entry_price - stop_fill) * quantity
        fees = (entry_price + stop_fill) * quantity * self.fee_pct
        return max(0.0, fees - gross)

    def _daily_risk_metrics(self, conn):
        now = datetime.now(timezone.utc)
        day_start = int(
            now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp() * 1000
        )
        realized = conn.execute(
            """
            SELECT COALESCE(SUM(net_pnl), 0) AS total FROM paper_trades
            WHERE exit_time >= ? AND status IN ('SL', 'TP', 'TIMEOUT')
            """,
            (day_start,),
        ).fetchone()["total"]
        open_trades = conn.execute(
            """
            SELECT side, entry_price, stop_loss, quantity FROM paper_trades
            WHERE status = 'OPEN'
            """
        ).fetchall()
        open_risk = sum(
            self._stop_loss_risk(
                row["side"], row["entry_price"], row["stop_loss"], row["quantity"]
            )
            for row in open_trades
        )
        return realized, open_risk, max(0.0, open_risk - realized)

    def _risk_rejection(
        self, conn, symbol, interval, signal_time, side,
        entry_price, stop_loss, quantity,
    ):
        existing_for_symbol = conn.execute(
            "SELECT COUNT(*) AS count FROM paper_trades WHERE symbol = ? AND status = 'OPEN'",
            (symbol,),
        ).fetchone()["count"]
        if existing_for_symbol:
            return "POSITION_ALREADY_OPEN"

        open_count = conn.execute(
            "SELECT COUNT(*) AS count FROM paper_trades WHERE status = 'OPEN'"
        ).fetchone()["count"]
        if open_count >= self.max_open_positions:
            return "MAX_OPEN_POSITIONS"

        previous_signal = conn.execute(
            """
            SELECT MAX(signal_time) AS signal_time FROM paper_trades
            WHERE symbol = ? AND interval = ?
              AND status IN ('OPEN', 'SL', 'TP', 'TIMEOUT')
            """,
            (symbol, interval),
        ).fetchone()["signal_time"]
        if (
            previous_signal is not None
            and signal_time - previous_signal < self.cooldown_ms
        ):
            return "COOLDOWN"

        realized, open_risk, _ = self._daily_risk_metrics(conn)
        candidate_risk = self._stop_loss_risk(
            side, entry_price, stop_loss, quantity
        )
        if open_risk - realized + candidate_risk >= self.daily_loss_limit:
            return "DAILY_RISK_LIMIT"
        return None

    def process_closed_candles(self, symbol, interval, candles):
        with self._connection() as conn:
            open_trades = conn.execute(
                """
                SELECT * FROM paper_trades
                WHERE symbol = ? AND interval = ? AND status = 'OPEN'
                """,
                (symbol, interval),
            ).fetchall()
            for trade in open_trades:
                bars_held = trade["bars_held"]
                last_processed = trade["last_processed_time"]
                for candle in candles:
                    candle_time = int(float(candle[0]))
                    if candle_time < trade["entry_time"]:
                        continue
                    if last_processed is not None and candle_time <= last_processed:
                        continue

                    hit = exit_on_bar(
                        trade["side"],
                        float(candle[1]),
                        float(candle[2]),
                        float(candle[3]),
                        trade["stop_loss"],
                        trade["take_profit"],
                    )
                    bars_held += 1
                    if hit:
                        exit_raw, kind = hit
                        reason = "SL" if kind == "stop" else "TP"
                    elif bars_held >= self.max_hold_bars:
                        exit_raw, reason = float(candle[4]), "TIMEOUT"
                    else:
                        last_processed = candle_time
                        continue

                    exit_price = exit_raw * (
                        1 - self.slippage if trade["side"] == "long"
                        else 1 + self.slippage
                    )
                    if trade["side"] == "long":
                        gross = (exit_price - trade["entry_price"]) * trade["quantity"]
                    else:
                        gross = (trade["entry_price"] - exit_price) * trade["quantity"]
                    fees = (
                        trade["entry_price"] + exit_price
                    ) * trade["quantity"] * self.fee_pct
                    conn.execute(
                        """
                        UPDATE paper_trades
                        SET status = ?, bars_held = ?, last_processed_time = ?,
                            exit_time = ?, exit_price = ?, exit_reason = ?, net_pnl = ?
                        WHERE signal_id = ?
                        """,
                        (
                            reason, bars_held, candle_time,
                            candle_time + self.interval_ms,
                            exit_price, reason, gross - fees, trade["signal_id"],
                        ),
                    )
                    break
                else:
                    if last_processed != trade["last_processed_time"]:
                        conn.execute(
                            """
                            UPDATE paper_trades
                            SET bars_held = ?, last_processed_time = ?
                            WHERE signal_id = ?
                            """,
                            (bars_held, last_processed, trade["signal_id"]),
                        )

    def summary(self):
        with self._connection() as conn:
            counts = {
                row["status"]: row["count"]
                for row in conn.execute(
                    "SELECT status, COUNT(*) AS count FROM paper_trades GROUP BY status"
                )
            }
            closed = conn.execute(
                """
                SELECT side, net_pnl FROM paper_trades
                WHERE status IN ('SL', 'TP', 'TIMEOUT')
                """
            ).fetchall()
            realized_today, open_stop_risk, daily_risk_used = (
                self._daily_risk_metrics(conn)
            )

        by_side = {}
        for side in ("long", "short"):
            side_results = [row["net_pnl"] for row in closed if row["side"] == side]
            wins = [value for value in side_results if value > 0]
            losses = [value for value in side_results if value <= 0]
            gross_profit = sum(wins)
            gross_loss = -sum(losses)
            profit_factor = (
                gross_profit / gross_loss if gross_loss
                else float("inf") if gross_profit
                else None
            )
            by_side[side] = {
                "closed": len(side_results),
                "wins": len(wins),
                "net_pnl": sum(side_results),
                "profit_factor": profit_factor,
            }

        values = [row["net_pnl"] for row in closed]
        wins = [value for value in values if value > 0]
        losses = [value for value in values if value <= 0]
        gross_profit = sum(wins)
        gross_loss = -sum(losses)
        profit_factor = (
            gross_profit / gross_loss if gross_loss
            else float("inf") if gross_profit
            else None
        )
        return {
            "signals": sum(counts.values()),
            "open": counts.get("OPEN", 0),
            "filtered": counts.get("FILTERED", 0),
            "no_atr": counts.get("NO_ATR", 0),
            "blocked": sum(
                count for status, count in counts.items()
                if status in {
                    "POSITION_ALREADY_OPEN", "MAX_OPEN_POSITIONS",
                    "COOLDOWN", "DAILY_RISK_LIMIT",
                }
            ),
            "closed": len(closed),
            "wins": len(wins),
            "net_pnl": sum(values),
            "profit_factor": profit_factor,
            "by_side": by_side,
            "realized_today": realized_today,
            "open_stop_risk": open_stop_risk,
            "daily_risk_used": daily_risk_used,
            "daily_loss_limit": self.daily_loss_limit,
        }

    def get_trade(self, signal_id):
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM paper_trades WHERE signal_id = ?",
                (signal_id,),
            ).fetchone()
            return dict(row) if row is not None else None

    @staticmethod
    def _tuple_key(value):
        if isinstance(value, list):
            return tuple(PaperTrader._tuple_key(item) for item in value)
        return value

    def load_alert_states(self):
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT state_key, state_value FROM monitor_state
                WHERE state_key LIKE 'alert:%'
                """
            ).fetchall()
        return {
            self._tuple_key(json.loads(row["state_key"][6:])): row["state_value"]
            for row in rows
        }

    def set_alert_state(self, key, value):
        state_key = "alert:" + json.dumps(key, separators=(",", ":"))
        with self._connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO monitor_state (state_key, state_value)
                VALUES (?, ?)
                """,
                (state_key, value),
            )

    def delete_alert_state(self, key):
        state_key = "alert:" + json.dumps(key, separators=(",", ":"))
        with self._connection() as conn:
            conn.execute("DELETE FROM monitor_state WHERE state_key = ?", (state_key,))

    def get_runtime_state(self, key):
        with self._connection() as conn:
            row = conn.execute(
                "SELECT state_value FROM monitor_state WHERE state_key = ?",
                ("runtime:" + key,),
            ).fetchone()
            return row["state_value"] if row is not None else None

    def set_runtime_state(self, key, value):
        with self._connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO monitor_state (state_key, state_value)
                VALUES (?, ?)
                """,
                ("runtime:" + key, str(value)),
            )
