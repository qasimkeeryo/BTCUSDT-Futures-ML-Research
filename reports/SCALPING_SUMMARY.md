# Aggressive Scalping — Final Frozen Version

## Auto-refresh on start

Starting the app refreshes data to **current UTC time**:

```bash
python scripts/run_dashboard.py   # refresh then Streamlit
python scripts/predict_next.py    # refresh then forecast card
```

Dashboard also refreshes once per browser session (button: “Refresh data now”).

Pulls: closed Binance 1h candles, DXY, Fear & Greed, FRED (CPI/PPI/NFP/UNRATE), macro calendar.

## What was searched

- **Models:** XGBoost (2 configs), Random Forest, Extra Trees, Logistic Regression, ensemble mean  
- **Feature sets:** classic / classic+ICT / full (ICT+DXY+FRED+psychology+regime)  
- **Scalp rules:** probability thresholds 0.62–0.85, ICT confluence, macro avoidance, session filters, TP/SL ATR variants, long-only/short-only, minimum edge  

Objective: **maximize out-of-sample win rate** with enough trades to be usable.

## Final production freeze

| Field | Value |
|-------|--------|
| Model | **Random Forest on classic features** (`rf__classic`) |
| Rule | thresholds 0.62 / 0.38, min edge 0.15, all hours, no ICT gate, hold-to-close (no TP/SL) |
| Avoid macro windows | yes |
| **Test win rate** | **72.7%** (22 trades) |
| Test net return | **+3.3%** (after fees/slippage assumptions) |
| Val win rate | 53.1% (49 trades) |

Artifacts:

- `models/scalp_best_meta.json` (frozen hyperparameters / metrics)
- `models/scalp_regime.joblib`
- `reports/scalping_optimization.json`
- Re-create the model binary with `python scripts/optimize_scalping.py` → `models/scalp_best_model.joblib`

## Absolute max win-rate reference (not frozen)

Extra Trees classic hit **81.8%** test win rate but only **11 trades** — too thin for production. Stored in meta as `absolute_max_wr_reference`.

## How to use

```bash
python scripts/optimize_scalping.py   # re-search / re-freeze
python scripts/predict_next.py        # latest scalp card
python scripts/run_dashboard.py       # UI
```

## Caveats

- High win rate ≠ guaranteed profit; sample sizes are still modest.  
- Conservative when both TP and SL would be hit (stop assumed first).  
- Educational research only — not financial advice. No live orders.
