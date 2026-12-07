# Advanced Expansion Summary

ICT structure features, DXY, macro event proximity, Fear & Greed psychology, and numeric multi-horizon price forecasts — layered on the original BTCUSDT research pipeline.

## What was added

| Layer | Source | Role |
|-------|--------|------|
| ICT structure | OHLC approximations | Liquidity sweeps, order blocks, FVG, BOS/CHOCH, equal H/L, premium/discount |
| DXY | Yahoo Finance `DX-Y.NYB` | Dollar strength returns, z-score, BTC–DXY correlation |
| Macro calendar | Deterministic US rules | Hours to/since CPI, PPI, NFP, FOMC + release windows |
| FRED levels | Optional `FRED_API_KEY` | CPI/PPI/NFP/UNRATE MoM/YoY when key is set |
| Psychology | alternative.me Fear & Greed | Level, z-score, 7d change, risk-on score |
| Decision engine | Fused model outputs | LONG/SHORT/NO_TRADE + numeric price card |

## Data loaded this run

- DXY rows: **1743**
- Fear & Greed rows: **3225**
- Econ events: **312**
- FRED series: **loaded** — CPIAUCSL (81), PPIACO (82), PAYEMS (82), UNRATE (81) via API key in local `.env`

## Leakage checks

- Classic features: **PASSED**
- ICT features: **PASSED**

## Direction ablation (test 2026, after FRED)

| Feature set | macro-F1 | Accuracy |
|-------------|----------|----------|
| classic | 0.512 | 0.526 |
| **classic + ICT** | **0.524** | **0.525** |
| full (ICT+DXY+FRED+macro+psych+regime) | 0.520 | 0.526 |

Best direction set this run: **classic_ict**. Absolute edge remains small (near 50%). Adding FRED levels did not improve hourly direction over ICT alone in this evaluation.

## Numeric price models (test)

- Next-hour return MAE ≈ **0.00294** (~0.29%)
- Predicted high/low band coverage of next close ≈ **50%**

These are research baselines, not trading guarantees.

## Forecast card

Run:

```bash
python scripts/predict_next.py
```

Example fields: `bias`, `conviction`, `prob_up`, `pred_close_1h`, `pred_high_1h`, `pred_low_1h`, `pred_ret_1h_pct`, `pred_close_4h`, `pred_close_24h`, `invalidation`, `risk_notes`, `ict_context`.

## How to refresh

```bash
python scripts/download_context_data.py   # optional: set FRED_API_KEY first
python scripts/run_advanced_pipeline.py
python scripts/predict_next.py
python scripts/run_dashboard.py
```

## Limits (read carefully)

- ICT features are **OHLC approximations**, not Level-2 / footprint order flow.
- Macro timestamps are **approximate calendar rules** for proximity risk, not official Bloomberg timestamps.
- No live orders. Educational research only — not financial advice.
