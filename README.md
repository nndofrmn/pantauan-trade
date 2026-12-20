# Pantauan Trade

Monitor sinyal dan simulasi paper trade menggunakan data candle publik. Program
ini tidak mengirim order ke exchange.

## Menjalankan

```powershell
python -m pip install -r requirements.txt
python pantauan_trade.py
```

Jalankan pengujian dengan:

```powershell
python -m unittest
```

## Feed data

Binance adalah sumber utama. Jika kedua endpoint Binance gagal, monitor
mencoba candle OKX dan mencatat perpindahan feed di log. Harga antar-exchange
dapat berbeda; hasil paper trade dari fallback bukan eksekusi Binance.

## Tujuan paper trading

Paper trading hanya untuk latihan operasional: memeriksa monitor, notifikasi,
feed cadangan, dan pencatatan trade. Hasilnya bukan uji edge strategi dan
bukan dasar untuk memakai uang asli. Backtest yang ada belum menunjukkan edge.

Jika menguji ide strategi baru, gunakan metode `riset.py`: pilih parameter
hanya dari data latih, buka data uji sekali, catat semua kombinasi, dan jangan
mengubah parameter setelah melihat hasil uji.

## Status riset

**Belum lolos uji.** Live sekarang disetel ke 4h setelah backtest 15m
menunjukkan PF 0.39. Perpindahan timeframe ini bukan bukti edge; jangan
mengubah parameter berdasarkan data uji yang sama.

- Backtest 15m, 365 hari, konfigurasi pantauan
  (EMA200 + ADX>=20 + tren 4h): 284 trade, win 25.0%, PF 0.39, rata-rata
  -0.77R. PF per aset: BTC 0.31, ETH 0.36, SOL 0.48; tidak ada aset dengan
  PF > 1. Hasil ini tidak menghitung bootstrap CI.
- Backtest 4h, 365 hari, konfigurasi pantauan (EMA200 + ADX>=20): 35 trade,
  win 17.1%, PF 0.34, rata-rata -0.61R. PF per aset: BTC 0.32 (18 trade),
  ETH 0.25 (8), SOL 0.48 (9); tidak ada aset dengan PF > 1. Backtest ini
  long-only, sementara monitor juga membuat simulasi short; HTF 4h filter
  tidak berlaku ketika candle dasar juga 4h. Bootstrap CI tidak dihitung.
- Uji `riset.py` 4h, 1095 hari dengan pemisahan latih/uji 67/33:
  Donchian 40 candle + trailing stop ATR x4 terpilih dari data latih.
  Data uji: 52 trade, PF 1.14, rata-rata +0.05R, PF > 1 pada 2 dari 3 aset,
  tetapi batas bawah bootstrap 95% untuk rata-rata R adalah -0.23R.
  Gagal syarat PF >= 1.2 dan batas bawah bootstrap > 0.

Data lokal, database paper trade, log, dan cache tidak disertakan di Git.
Backtest historis dan paper trade bukan jaminan hasil mendatang atau saran
investasi.
