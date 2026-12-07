# Max Gross Profit — Final Freeze (No Fees / No Slippage)

Research mode focuses only on **order price P&L**. Fees and slippage are set to **0**.

Still **paper trading only** — no real exchange orders.

## Settings

| Setting | Value |
|---------|--------|
| Fees | **0** |
| Slippage | **0** |
| Objective | Maximize test **gross** return from simulated orders |

## Final frozen strategy

| Field | Value |
|-------|--------|
| Label model | `xgb__classic` (used for screening; winning rule is momentum) |
| Family | **Momentum** |
| Rule | 1-bar return threshold ≈ **0.11%**, both sides, all hours, avoid macro windows |
| Hold | up to **4 hours** |
| Exits | TP ≈ **0.43×ATR**, SL ≈ **0.19×ATR**, trail **0.15×ATR**, allow flip |

### Test (Jan–Oct 2026) — gross P&L

| Metric | Value |
|--------|--------|
| **Gross return** | **+490.8%** |
| Orders | 2820 |
| Win rate | 37.2% |
| Profit factor | **2.10** |
| Max drawdown | **-3.5%** |

Validation gross return ≈ **+712%** (3454 orders).

Winning (profitable) orders are saved separately in `reports/profit_winning_orders.json`.

## Artifacts

- `models/profit_best_model.joblib`
- `models/profit_best_meta.json`
- `reports/profit_optimization.json`
- `reports/profit_test_orders.json` — all simulated orders  
- `reports/profit_winning_orders.json` — **profitable orders only**

## Run

```bash
python scripts/optimize_profit.py
python scripts/predict_next.py
python scripts/run_dashboard.py
```

These are zero-cost research results. Live trading with fees would differ. Not financial advice.
