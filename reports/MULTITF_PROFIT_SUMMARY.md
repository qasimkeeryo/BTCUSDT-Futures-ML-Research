# Multi-Timeframe Profit Summary ($100 capital)

Fees=0, slippage=0. Compounding paper broker. **No real exchange orders.**

Starting capital: **$100 USD** on each timeframe independently (not shared).

**Best TF:** `1h` → **$762.99** profit (final equity **$862.99**)

| TF | Test profit USD | Final equity | Trades | Win rate | Family | History used |
|----|-----------------|--------------|--------|----------|--------|--------------|
| 1m | $45.80 | $145.80 | 2514 | 0.401 | ict | ~60d |
| 5m | $53.07 | $153.07 | 1354 | 0.447 | ml | ~120d |
| 15m | $87.37 | $187.37 | 1584 | 0.384 | momentum | ~1y |
| 30m | $103.20 | $203.20 | 1364 | 0.377 | momentum | ~1.5y |
| 1h | $762.99 | $862.99 | 3343 | 0.436 | ml | 2020→now |
| 4h | $121.38 | $221.38 | 806 | 0.398 | ml | 2020→now |

Notes:
- Chronological 70/15/15 train/val/test split per TF; strategy selected on validation, scored once on test.
- Lower TFs use shorter windows (speed/size), so absolute USD is not directly comparable across TFs.
- Artifacts: `models/multitf/<tf>/`, `reports/multitf_profit_summary.json`, `reports/multitf_<tf>_orders.json`.
- Re-run: `python scripts/download_multitf.py` then `python scripts/run_multitf_profit.py`.
