#!/usr/bin/env python3
"""
Pantauan otomatis untuk trade (kripto, data publik Binance).

Sinyal:
  1. EMA cross (cepat vs lambat)  -> bullish / bearish
  2. RSI oversold / overbought
  3. Alert harga (di atas / di bawah level tertentu)

Notifikasi: Telegram (kalau token diisi), kalau tidak -> print ke terminal.
Sinyal EMA/RSI dicatat ke SQLite; yang lolos filter menjadi paper trade dengan
entry pada open candle berikutnya. Short hanya simulasi dan tidak menghitung
funding. Tidak ada order yang dikirim ke exchange. Atur database dengan PAPER_DB_PATH.

Jalankan:
  pip install -r requirements.txt
  python pantauan_trade.py

Ini alat pemantau, BUKAN saran trading. Selalu uji dulu sebelum dipakai uang asli.
"""

import logging
import os
import smtplib
import sys
import time
from datetime import datetime
from logging.handlers import RotatingFileHandler

import requests
from paper_trading import PaperTrader

# ===================== CONFIG =====================
SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
INTERVAL = "4h"             # 1m, 5m, 15m, 1h, 4h, 1d
CHECK_EVERY_SEC = 60        # jeda antar pengecekan

EMA_FAST = 9
EMA_SLOW = 21
RSI_PERIOD = 14
RSI_OVERSOLD = 30
RSI_OVERBOUGHT = 70

# Manajemen risiko / rencana trade
MODAL = 1000          # modal dalam USDT
RISK_PCT = 1.0        # maksimal rugi per trade (% dari modal)
ATR_PERIOD = 14
ATR_SL_MULT = 1.5     # jarak stop loss = ATR x angka ini
RR = 2.0              # risk:reward, target profit = jarak SL x RR
FEE_PCT = 0.1         # fee per transaksi (%), Binance spot standar 0.1
PAPER_SLIPPAGE_PCT = 0.02
PAPER_MAX_HOLD_BARS = 96   # 96 candle 4h = 16 hari; sama dengan backtest
PAPER_MAX_DAILY_LOSS_PCT = 3.0
PAPER_COOLDOWN_BARS = 4
PAPER_MAX_OPEN_POSITIONS = 2
PAPER_DB = os.getenv(
    "PAPER_DB_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper_trades.sqlite3"),
)
LOG_PATH = os.getenv(
    "MONITOR_LOG_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "pantauan_trade.log"),
)
RETRY_ATTEMPTS = 3
RETRY_BASE_DELAY_SEC = 1
MAX_ERROR_BACKOFF_SEC = 15 * 60
ERROR_ALERT_THRESHOLD = 3

# Filter sinyal (True = aktif). Sinyal beli hanya lolos kalau semua filter aktif terpenuhi
USE_TREND_FILTER = True   # beli hanya jika harga di atas EMA TREND_EMA (jual: di bawah)
TREND_EMA = 200
USE_ADX_FILTER = True     # lewati pasar sideways: ADX harus >= ADX_MIN
ADX_PERIOD = 14
ADX_MIN = 20
USE_HTF_FILTER = True     # tren timeframe lebih besar harus searah (harga vs EMA HTF_EMA)
HTF_INTERVAL = "4h"
HTF_EMA = 50
USE_VOL_FILTER = False    # volume candle sinyal harus > VOL_MULT x rata-rata VOL_MA candle
VOL_MA = 20
VOL_MULT = 1.2

INTERVAL_MS = {
    "1m": 60_000, "5m": 300_000, "15m": 900_000, "30m": 1_800_000,
    "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000,
}

# Alert harga: {"SIMBOL": {"above": level, "below": level}}
PRICE_ALERTS = {
    # "BTCUSDT": {"above": 100000, "below": 80000},
}

# Telegram: isi lewat environment variable (disarankan) atau langsung di sini
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

# ntfy.sh: push ke HP tanpa akun. Pasang app "ntfy", subscribe ke topic rahasiamu
NTFY_TOPIC = os.getenv("NTFY_TOPIC", "")
# Discord: Server Settings > Integrations > Webhooks > Copy URL
DISCORD_WEBHOOK = os.getenv("DISCORD_WEBHOOK", "")
# Email (contoh Gmail: pakai App Password, bukan password biasa)
EMAIL_USER = os.getenv("EMAIL_USER", "")
EMAIL_PASS = os.getenv("EMAIL_PASS", "")
EMAIL_TO = os.getenv("EMAIL_TO", "")
SMTP_HOST = os.getenv("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", "465"))

BASE_URLS = [
    "https://api.binance.com",
    "https://data-api.binance.vision",  # cadangan kalau yang utama diblokir
]
OKX_BASE_URL = "https://www.okx.com"
OKX_INTERVALS = {
    "1m": "1m", "5m": "5m", "15m": "15m", "30m": "30m",
    "1h": "1H", "4h": "4H", "1d": "1D",
}
OKX_PAGE_LIMIT = 300
# ==================================================

LOGGER = logging.getLogger("pantauan_trade")
last_state = {}
last_state_store = None


def get_klines(symbol, interval, limit=200):
    last_err = None
    for base in BASE_URLS:
        for attempt in range(RETRY_ATTEMPTS):
            try:
                r = requests.get(
                    f"{base}/api/v3/klines",
                    params={"symbol": symbol, "interval": interval, "limit": limit},
                    timeout=10,
                )
                r.raise_for_status()
                return r.json()
            except requests.RequestException as e:
                last_err = e
                status = e.response.status_code if e.response is not None else None
                retryable = status is None or status == 429 or status >= 500
                if not retryable or attempt + 1 == RETRY_ATTEMPTS:
                    LOGGER.warning(
                        "Klines gagal (%s, percobaan %s/%s): %s",
                        symbol, attempt + 1, RETRY_ATTEMPTS, e,
                    )
                    break
                delay = RETRY_BASE_DELAY_SEC * (2 ** attempt)
                LOGGER.warning(
                    "Klines gagal (%s, percobaan %s/%s); mencoba lagi dalam %s detik: %s",
                    symbol, attempt + 1, RETRY_ATTEMPTS, delay, e,
                )
                time.sleep(delay)
    LOGGER.warning(
        "Semua endpoint Binance gagal untuk %s; mencoba fallback OKX: %s",
        symbol, last_err,
    )
    try:
        return _get_okx_klines(symbol, interval, limit)
    except (requests.RequestException, RuntimeError, ValueError) as e:
        LOGGER.error("Fallback OKX gagal untuk %s: %s", symbol, e)
        raise RuntimeError(
            f"Gagal ambil data {symbol} dari Binance dan OKX: {e}"
        ) from e


def _get_okx_klines(symbol, interval, limit):
    bar = OKX_INTERVALS.get(interval)
    if bar is None:
        raise ValueError(f"Interval {interval} tidak didukung OKX")
    if not symbol.endswith("USDT") or len(symbol) <= 4:
        raise ValueError(f"Simbol {symbol} tidak didukung OKX fallback")

    inst_id = f"{symbol[:-4]}-USDT"
    rows = {}
    cursor = None
    while len(rows) < limit:
        params = {
            "instId": inst_id,
            "bar": bar,
            "limit": min(OKX_PAGE_LIMIT, limit - len(rows)),
        }
        if cursor is not None:
            params["after"] = str(cursor)

        last_err = None
        for attempt in range(RETRY_ATTEMPTS):
            try:
                endpoint = (
                    "candles" if cursor is None else "history-candles"
                )
                response = requests.get(
                    f"{OKX_BASE_URL}/api/v5/market/{endpoint}",
                    params=params,
                    timeout=10,
                )
                response.raise_for_status()
                payload = response.json()
                if payload.get("code") != "0":
                    raise RuntimeError(
                        f"OKX API error {payload.get('code')}: "
                        f"{payload.get('msg', 'unknown error')}"
                    )
                candles = payload.get("data", [])
                break
            except requests.RequestException as e:
                last_err = e
                status = e.response.status_code if e.response is not None else None
                retryable = status is None or status == 429 or status >= 500
                if not retryable or attempt + 1 == RETRY_ATTEMPTS:
                    raise
                delay = RETRY_BASE_DELAY_SEC * (2 ** attempt)
                LOGGER.warning(
                    "OKX klines gagal (%s, percobaan %s/%s); mencoba lagi "
                    "dalam %s detik: %s",
                    symbol, attempt + 1, RETRY_ATTEMPTS, delay, e,
                )
                time.sleep(delay)
        else:
            raise RuntimeError(f"Gagal ambil data dari OKX: {last_err}")

        if not candles:
            break
        page_times = []
        for candle in candles:
            if len(candle) < 6:
                raise RuntimeError(f"Format candle OKX tidak valid untuk {symbol}")
            open_time = int(candle[0])
            page_times.append(open_time)
            rows[open_time] = [
                float(candle[0]), float(candle[1]), float(candle[2]),
                float(candle[3]), float(candle[4]), float(candle[5]),
            ]

        oldest = min(page_times)
        if cursor is not None and oldest >= cursor:
            raise RuntimeError(f"Pagination OKX tidak maju untuk {symbol}")
        cursor = oldest - 1

    result = [rows[t] for t in sorted(rows)[-limit:]]
    if len(result) < limit:
        raise RuntimeError(
            f"Data OKX tidak cukup untuk {symbol}: "
            f"{len(result)} dari {limit} candle diminta"
        )
    LOGGER.warning(
        "Feed fallback OKX aktif untuk %s [%s] (%s candle)",
        symbol, interval, len(result),
    )
    return result


def configure_logging():
    if LOGGER.handlers:
        return
    handler = RotatingFileHandler(
        LOG_PATH, maxBytes=2 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    handler.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)s %(message)s"
    ))
    LOGGER.addHandler(handler)
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False


def configure_console_encoding():
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")


def set_last_state(key, state):
    if last_state.get(key) == state:
        return
    last_state[key] = state
    if last_state_store is not None:
        last_state_store.set_alert_state(key, state)


def delete_last_state(key):
    if key not in last_state:
        return
    last_state.pop(key)
    if last_state_store is not None:
        last_state_store.delete_alert_state(key)


def ema(values, period):
    k = 2 / (period + 1)
    out = [values[0]]
    for v in values[1:]:
        out.append(v * k + out[-1] * (1 - k))
    return out


def rsi(values, period=14):
    """RSI metode Wilder. Return list sepanjang values (awal = None)."""
    if len(values) <= period:
        return [None] * len(values)
    gains, losses = [], []
    for i in range(1, len(values)):
        d = values[i] - values[i - 1]
        gains.append(max(d, 0))
        losses.append(max(-d, 0))
    avg_g = sum(gains[:period]) / period
    avg_l = sum(losses[:period]) / period
    out = [None] * period

    def calc(g, l):
        return 100.0 if l == 0 else 100 - 100 / (1 + g / l)

    out.append(calc(avg_g, avg_l))
    for i in range(period, len(gains)):
        avg_g = (avg_g * (period - 1) + gains[i]) / period
        avg_l = (avg_l * (period - 1) + losses[i]) / period
        out.append(calc(avg_g, avg_l))
    return out


def atr(highs, lows, closes, period=14):
    """Average True Range (Wilder). Return nilai ATR terakhir."""
    if len(closes) <= period:
        return None
    trs = []
    for i in range(1, len(closes)):
        trs.append(max(highs[i] - lows[i],
                       abs(highs[i] - closes[i - 1]),
                       abs(lows[i] - closes[i - 1])))
    a = sum(trs[:period]) / period
    for t in trs[period:]:
        a = (a * (period - 1) + t) / period
    return a


def trade_levels(side, price, atr_val):
    if atr_val is None or atr_val <= 0:
        return None
    dist = atr_val * ATR_SL_MULT
    if side == "long":
        sl, tp = price - dist, price + dist * RR
    else:
        sl, tp = price + dist, price - dist * RR

    qty = (MODAL * RISK_PCT / 100) / dist
    if qty * price > MODAL:
        qty = MODAL / price
    return sl, tp, qty, dist


def trade_plan(side, price, atr_val):
    """Hitung entry, stop loss, take profit, dan ukuran posisi."""
    levels = trade_levels(side, price, atr_val)
    if levels is None:
        return ""
    sl, tp, qty, dist = levels
    nominal = qty * price
    fee = nominal * FEE_PCT / 100 * 2           # beli + jual
    rugi = qty * dist + fee
    untung = qty * dist * RR - fee
    judul = "BELI (long)" if side == "long" else "JUAL/SHORT (futures)"
    return (
        f"\n--- Rencana {judul} ---"
        f"\nEntry : {price:,.4f}"
        f"\nSL    : {sl:,.4f}"
        f"\nTP    : {tp:,.4f}  (RR 1:{RR:g})"
        f"\nJumlah: {qty:.6f} (~{nominal:,.2f} USDT)"
        f"\nPotensi untung ~{untung:,.2f} | rugi ~{rugi:,.2f} USDT (sudah termasuk fee)"
        f"\nJumlah indikatif; aturan lot/minimum exchange belum diterapkan."
    )


def adx_series(highs, lows, closes, period=14):
    """ADX Wilder per candle (None sampai cukup data)."""
    n = len(closes)
    out = [None] * n
    if n < 2 * period + 1:
        return out
    tr, pdm, mdm = [], [], []
    for i in range(1, n):
        up = highs[i] - highs[i - 1]
        dn = lows[i - 1] - lows[i]
        pdm.append(up if (up > dn and up > 0) else 0.0)
        mdm.append(dn if (dn > up and dn > 0) else 0.0)
        tr.append(max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]),
                      abs(lows[i] - closes[i - 1])))

    def dx_val(s_tr, s_p, s_m):
        if s_tr == 0:
            return 0.0
        pdi, mdi = 100 * s_p / s_tr, 100 * s_m / s_tr
        tot = pdi + mdi
        return 0.0 if tot == 0 else 100 * abs(pdi - mdi) / tot

    s_tr, s_p, s_m = sum(tr[:period]), sum(pdm[:period]), sum(mdm[:period])
    dx = [dx_val(s_tr, s_p, s_m)]                 # dx[m] <-> candle period+m
    for k in range(period, len(tr)):
        s_tr = s_tr - s_tr / period + tr[k]
        s_p = s_p - s_p / period + pdm[k]
        s_m = s_m - s_m / period + mdm[k]
        dx.append(dx_val(s_tr, s_p, s_m))
    if len(dx) < period:
        return out
    a = sum(dx[:period]) / period
    out[2 * period - 1] = a
    for m in range(period, len(dx)):
        a = (a * (period - 1) + dx[m]) / period
        out[period + m] = a
    return out


def build_filters(times, highs, lows, closes, vols, interval):
    """Hitung semua filter per candle tertutup. Tanpa lookahead."""
    n = len(closes)
    trend_ema = ema(closes, TREND_EMA)
    adx = adx_series(highs, lows, closes, ADX_PERIOD)

    vol_ok = [False] * n
    run = sum(vols[:VOL_MA])
    for i in range(VOL_MA, n):
        vol_ok[i] = vols[i] > VOL_MULT * (run / VOL_MA)
        run += vols[i] - vols[i - VOL_MA]

    base_ms, htf_ms = INTERVAL_MS[interval], INTERVAL_MS[HTF_INTERVAL]
    if base_ms >= htf_ms:                  # HTF tidak relevan -> selalu lolos
        htf_up = [True] * n
        htf_dn = [True] * n
    else:
        buckets, bidx = [], [0] * n
        for i, t in enumerate(times):
            b = int(t // htf_ms)
            if not buckets or buckets[-1][0] != b:
                buckets.append([b, closes[i]])
            else:
                buckets[-1][1] = closes[i]
            bidx[i] = len(buckets) - 1
        hc = [b[1] for b in buckets]
        he = ema(hc, HTF_EMA)
        htf_up, htf_dn = [False] * n, [False] * n
        for i in range(n):
            p = bidx[i] - 1                # candle HTF terakhir yang sudah lengkap
            if p >= HTF_EMA:
                htf_up[i] = hc[p] > he[p]
                htf_dn[i] = hc[p] < he[p]

    return {
        "trend_up": [closes[i] > trend_ema[i] for i in range(n)],
        "trend_dn": [closes[i] < trend_ema[i] for i in range(n)],
        "adx_ok": [a is not None and a >= ADX_MIN for a in adx],
        "htf_up": htf_up, "htf_dn": htf_dn, "vol_ok": vol_ok,
    }


def default_flags():
    return {"trend": USE_TREND_FILTER, "adx": USE_ADX_FILTER,
            "htf": USE_HTF_FILTER, "vol": USE_VOL_FILTER}


def filters_text(flags=None):
    flags = flags or default_flags()
    names = []
    if flags["trend"]:
        names.append(f"EMA{TREND_EMA}")
    if flags["adx"]:
        names.append(f"ADX>={ADX_MIN}")
    if flags["htf"] and INTERVAL_MS[INTERVAL] < INTERVAL_MS[HTF_INTERVAL]:
        names.append(f"tren {HTF_INTERVAL}")
    if flags["vol"]:
        names.append("volume")
    return ", ".join(names) if names else "tanpa filter"


def filters_pass(side, flt, i, flags=None):
    """Return (lolos, daftar_alasan_gagal) untuk sinyal side di candle i."""
    flags = flags or default_flags()
    long_ = side == "long"
    fails = []
    if flags["trend"] and not flt["trend_up" if long_ else "trend_dn"][i]:
        fails.append(f"harga {'di bawah' if long_ else 'di atas'} EMA{TREND_EMA}")
    if flags["adx"] and not flt["adx_ok"][i]:
        fails.append(f"ADX < {ADX_MIN} (sideways)")
    if flags["htf"] and not flt["htf_up" if long_ else "htf_dn"][i]:
        fails.append(f"tren {HTF_INTERVAL} tidak searah")
    if flags["vol"] and not flt["vol_ok"][i]:
        fails.append("volume rendah")
    return (not fails), fails


def notify(msg):
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{stamp}] {msg}")
    LOGGER.info(msg)
    senders = []
    delivered = True
    if TELEGRAM_TOKEN and TELEGRAM_CHAT_ID:
        senders.append(("Telegram", lambda: requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
            data={"chat_id": TELEGRAM_CHAT_ID, "text": msg}, timeout=10)))
    if NTFY_TOPIC:
        senders.append(("ntfy", lambda: requests.post(
            f"https://ntfy.sh/{NTFY_TOPIC}",
            data=msg.encode("utf-8"), timeout=10)))
    if DISCORD_WEBHOOK:
        senders.append(("Discord", lambda: requests.post(
            DISCORD_WEBHOOK, json={"content": msg}, timeout=10)))
    if EMAIL_USER and EMAIL_PASS and EMAIL_TO:
        senders.append(("Email", lambda: send_email(msg)))

    for name, fn in senders:
        try:
            response = fn()
            if isinstance(response, requests.Response):
                response.raise_for_status()
        except (requests.RequestException, OSError, smtplib.SMTPException) as e:
            delivered = False
            status = e.response.status_code if isinstance(e, requests.RequestException) and e.response else ""
            detail = f" HTTP {status}" if status else ""
            print(f"  ({name} gagal:{detail} {type(e).__name__})")
            LOGGER.warning("Notifikasi %s gagal:%s %s", name, detail, type(e).__name__)
    return delivered


def send_email(msg):
    from email.message import EmailMessage
    m = EmailMessage()
    m["Subject"] = "Alert Trade: " + msg[:60]
    m["From"] = EMAIL_USER
    m["To"] = EMAIL_TO
    m.set_content(msg)
    with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, timeout=15) as s:
        s.login(EMAIL_USER, EMAIL_PASS)
        s.send_message(m)


def fire_once(key, state, msg):
    if last_state.get(key) != state:
        if notify(msg):
            set_last_state(key, state)


def check_symbol(symbol, paper_trader=None):
    klines = get_klines(symbol, INTERVAL, 1000)
    closed = klines[:-1]          # buang candle terakhir (belum tutup)
    times = [float(k[0]) for k in closed]
    closes = [float(k[4]) for k in closed]
    highs = [float(k[2]) for k in closed]
    lows = [float(k[3]) for k in closed]
    vols = [float(k[5]) for k in closed]
    live_price = float(klines[-1][4])
    if paper_trader is not None:
        paper_trader.process_closed_candles(symbol, INTERVAL, closed)

    atr_val = atr(highs, lows, closes, ATR_PERIOD)
    buy_plan = trade_plan("long", live_price, atr_val)
    sell_plan = trade_plan("short", live_price, atr_val)

    fast = ema(closes, EMA_FAST)
    slow = ema(closes, EMA_SLOW)
    rsi_vals = rsi(closes, RSI_PERIOD)
    cur_rsi = rsi_vals[-1]

    flt = build_filters(times, highs, lows, closes, vols, INTERVAL)
    last = len(closes) - 1
    verdict = {s: filters_pass(s, flt, last) for s in ("long", "short")}

    def emit(key, state, side, text, plan, signal_type):
        ok, why = verdict[side]
        paper_status = None
        if paper_trader is not None:
            paper_status = paper_trader.record_signal(
                symbol=symbol,
                interval=INTERVAL,
                signal_type=signal_type,
                side=side,
                signal_time=int(times[last]),
                signal_price=closes[last],
                entry_time=int(klines[-1][0]),
                next_open=float(klines[-1][1]),
                atr_value=atr_val,
                filter_pass=ok,
                filter_reason="; ".join(why),
            )
        if ok:
            paper_note = (
                f"\nPaper tidak dibuka: {paper_status}"
                if paper_status and paper_status != "OPEN"
                else ""
            )
            fire_once(
                key, state,
                text + plan + "\nFilter lolos: " + filters_text() + paper_note,
            )
        elif last_state.get((key, "ign")) != state:
            set_last_state((key, "ign"), state)
            print(f"  {symbol}: sinyal {side} {key[1].upper()} diabaikan filter "
                  f"({'; '.join(why)})")

    # 1) EMA cross (bandingkan candle tertutup terakhir dengan sebelumnya)
    if fast[-2] <= slow[-2] and fast[-1] > slow[-1]:
        emit((symbol, "ema"), f"bull-{len(closes)}", "long",
             f"\U0001F7E2 {symbol} [{INTERVAL}] EMA{EMA_FAST} cross ATAS EMA{EMA_SLOW} "
             f"(bullish). Harga {live_price:,.4f}", buy_plan, "ema")
    elif fast[-2] >= slow[-2] and fast[-1] < slow[-1]:
        emit((symbol, "ema"), f"bear-{len(closes)}", "short",
             f"\U0001F534 {symbol} [{INTERVAL}] EMA{EMA_FAST} cross BAWAH EMA{EMA_SLOW} "
             f"(bearish). Harga {live_price:,.4f}", sell_plan, "ema")

    # 2) RSI
    if cur_rsi is not None:
        previous_rsi = rsi_vals[-2]
        if previous_rsi is not None and cur_rsi <= RSI_OVERSOLD < previous_rsi:
            emit((symbol, "rsi"), f"oversold-{int(times[last])}", "long",
                 f"\U0001F4C9 {symbol} [{INTERVAL}] RSI {cur_rsi:.1f} (oversold). "
                 f"Harga {live_price:,.4f}", buy_plan, "rsi")
        elif previous_rsi is not None and cur_rsi >= RSI_OVERBOUGHT > previous_rsi:
            emit((symbol, "rsi"), f"overbought-{int(times[last])}", "short",
                 f"\U0001F4C8 {symbol} [{INTERVAL}] RSI {cur_rsi:.1f} (overbought). "
                 f"Harga {live_price:,.4f}", sell_plan, "rsi")
        else:
            set_last_state((symbol, "rsi"), "normal")
            delete_last_state(((symbol, "rsi"), "ign"))

    # 3) Alert harga
    lv = PRICE_ALERTS.get(symbol, {})
    if "above" in lv and live_price >= lv["above"]:
        fire_once((symbol, "pa"), "above",
                  f"\U0001F514 {symbol} menembus {lv['above']:,} ke atas. Harga {live_price:,.4f}")
    elif "below" in lv and live_price <= lv["below"]:
        fire_once((symbol, "pa"), "below",
                  f"\U0001F514 {symbol} turun di bawah {lv['below']:,}. Harga {live_price:,.4f}")
    else:
        set_last_state((symbol, "pa"), "inside")

    rsi_txt = f" | RSI {cur_rsi:.1f}" if cur_rsi is not None else ""
    print(f"  {symbol}: harga {live_price:,.4f}{rsi_txt}")


def maybe_send_daily_heartbeat(paper_trader, error_counts):
    today = datetime.now().date().isoformat()
    if paper_trader.get_runtime_state("heartbeat_date") == today:
        return
    summary = paper_trader.summary()
    persistent_errors = sum(error_counts.values())
    delivered = notify(
        f"Heartbeat harian: pantauan aktif [{INTERVAL}], "
        f"paper open={summary['open']}, closed={summary['closed']}, "
        f"error beruntun={persistent_errors}."
    )
    if delivered:
        paper_trader.set_runtime_state("heartbeat_date", today)


def main():
    configure_console_encoding()
    configure_logging()
    paper_trader = PaperTrader(
        PAPER_DB,
        PAPER_MAX_HOLD_BARS,
        FEE_PCT,
        PAPER_SLIPPAGE_PCT,
        MODAL,
        RISK_PCT,
        ATR_SL_MULT,
        RR,
        max_daily_loss_pct=PAPER_MAX_DAILY_LOSS_PCT,
        cooldown_bars=PAPER_COOLDOWN_BARS,
        max_open_positions=PAPER_MAX_OPEN_POSITIONS,
        interval_ms=INTERVAL_MS[INTERVAL],
    )
    global last_state_store
    last_state.clear()
    last_state.update(paper_trader.load_alert_states())
    last_state_store = paper_trader
    LOGGER.info("Monitor dimulai untuk %s [%s]", ", ".join(SYMBOLS), INTERVAL)
    notify(f"✅ Pantauan trade aktif: {', '.join(SYMBOLS)} [{INTERVAL}]")
    print(f"Paper trading aktif (simulasi saja). Database: {PAPER_DB}")
    print("Short hanya simulasi; biaya funding exchange tidak dihitung.")
    print(
        f"Paper guard: batas risiko harian {PAPER_MAX_DAILY_LOSS_PCT:.1f}% "
        f"(termasuk risiko stop posisi terbuka), cooldown {PAPER_COOLDOWN_BARS} candle, "
        f"maksimum {PAPER_MAX_OPEN_POSITIONS} posisi."
    )
    error_counts = {symbol: 0 for symbol in SYMBOLS}
    retry_after = {}
    while True:
        for s in SYMBOLS:
            if time.monotonic() < retry_after.get(s, 0):
                continue
            try:
                check_symbol(s, paper_trader)
            except Exception as e:
                error_counts[s] += 1
                LOGGER.exception(
                    "Pengecekan %s gagal (%s kali berturut-turut)",
                    s, error_counts[s],
                )
                print(f"  Error {s}: {e}")
                if (
                    error_counts[s] >= ERROR_ALERT_THRESHOLD
                    and (error_counts[s] - ERROR_ALERT_THRESHOLD) % 10 == 0
                ):
                    notify(
                        f"⚠️ Error berulang saat memantau {s}: "
                        f"{error_counts[s]} kali berturut-turut ({type(e).__name__})."
                    )
                exponent = min(error_counts[s] - 1, 10)
                backoff = min(
                    CHECK_EVERY_SEC * (2 ** exponent),
                    MAX_ERROR_BACKOFF_SEC,
                )
                retry_after[s] = time.monotonic() + backoff
            else:
                error_counts[s] = 0
                retry_after.pop(s, None)
        maybe_send_daily_heartbeat(paper_trader, error_counts)
        summary = paper_trader.summary()
        pf = summary["profit_factor"]
        pf_text = "-" if pf is None else "inf" if pf == float("inf") else f"{pf:.2f}"
        side_summaries = []
        for side, values in summary["by_side"].items():
            side_pf = values["profit_factor"]
            side_pf_text = (
                "-" if side_pf is None
                else "inf" if side_pf == float("inf")
                else f"{side_pf:.2f}"
            )
            side_summaries.append(
                f"{side} {values['closed']} trade PF={side_pf_text} "
                f"net={values['net_pnl']:+.2f}"
            )
        sides = " | ".join(side_summaries)
        print(
            f"Paper: signals={summary['signals']} open={summary['open']} "
            f"blocked={summary['blocked']} filtered={summary['filtered']} "
            f"closed={summary['closed']} "
            f"win={summary['wins']} PF={pf_text} net={summary['net_pnl']:+.2f} USDT "
            f"| risiko harian={summary['daily_risk_used']:.2f}/"
            f"{summary['daily_loss_limit']:.2f} USDT "
            f"| {sides}"
        )
        LOGGER.info(
            "Paper summary signals=%s open=%s blocked=%s filtered=%s closed=%s "
            "wins=%s PF=%s net=%.2f USDT daily_risk=%.2f/%.2f",
            summary["signals"], summary["open"], summary["blocked"], summary["filtered"],
            summary["closed"], summary["wins"], pf_text, summary["net_pnl"],
            summary["daily_risk_used"], summary["daily_loss_limit"],
        )
        time.sleep(CHECK_EVERY_SEC)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nBerhenti.")