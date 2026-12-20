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

Data lokal, database paper trade, log, dan cache tidak disertakan di Git.
Backtest historis dan paper trade bukan jaminan hasil mendatang atau saran
investasi.
