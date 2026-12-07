# Dataset

This project uses **public** market and macro data only. No paid vendor feeds.

## Included in this repository

Binance Vision monthly candle archives under `raw/monthly/`:

| Interval | Path | Typical coverage |
|----------|------|------------------|
| 1h | `raw/monthly/1h/` | 2020-01 → recent |
| 4h | `raw/monthly/4h/` | 2020-01 → recent |
| 15m | `raw/monthly/15m/` | recent year window |
| 30m | `raw/monthly/30m/` | recent year window |

After download/import, candles are stored in SQLite at `processed/btc_futures.db` (generated locally; not committed).

## How to (re)build the local database

```bash
# Classic 1h history → SQLite
python scripts/download_history.py

# Multi-timeframe candles used by the $100 paper study
python scripts/download_multitf.py

# Optional context layers (DXY, Fear & Greed, FRED if key set)
python scripts/download_context_data.py
```

## External references (sources)

1. **Binance Vision** — USD-M futures public monthly klines  
   https://data.binance.vision/?prefix=data/futures/um/monthly/klines/BTCUSDT/
2. **Binance Futures API** — REST for recent / gap fill candles  
   https://binance-docs.github.io/apidocs/futures/en/
3. **Yahoo Finance (DXY)** — ticker `DX-Y.NYB` via `yfinance`  
   https://finance.yahoo.com/quote/DX-Y.NYB/
4. **alternative.me Fear & Greed Index** — crypto psychology  
   https://api.alternative.me/fng/
5. **FRED (optional)** — CPI / PPI / NFP / UNRATE with a free API key  
   https://fred.stlouisfed.org/
6. **MetaTrader 5 / Exness demo (optional)** — demo broker terminal for educational live wiring only  
   https://www.metatrader5.com/

## License note

Market data remains subject to each provider’s terms of use. This repository redistributes **public Binance Vision zip archives** for academic reproducibility of the semester project.
