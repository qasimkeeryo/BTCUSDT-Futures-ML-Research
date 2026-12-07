# Teacher Demo — BTCUSDT Futures Research Project

**Student deliverable:** end-to-end research system for Binance BTCUSDT perpetual futures, with multi-timeframe paper trading from a **$100** virtual account.

**Critical honesty statement (say this first):**  
This project **does not** place real exchange orders. “Live profit proof” means a **live-like paper broker** on real public OHLC: every fill is logged with entry/exit price, size, PnL, and equity. Under **zero fees** (research mode) the best 1h strategy compounds **$100 → ~$863** on the held-out test window. Under **realistic fees**, the classic pipeline was **not** profitable (−21%). That contrast is an intentional research finding.

---

## 1. What the system does (2-minute overview)

| Stage | What happens | Proof |
|-------|----------------|-------|
| Ingest | Binance Vision archives + REST → SQLite | `data/processed/btc_futures.db` |
| Features | Causal TA + ICT + DXY + FRED + Fear&Greed | leakage tests **PASSED** |
| Regimes | K-Means on train-only diagnostics | k=2 frozen |
| Models | LR / RF / XGB / ensemble | `reports/RESULTS_SUMMARY.md` |
| Scalping | Maximize win rate | **72.7%** test WR (22 trades) |
| Profit | Paper broker, TP/SL/trail, compound equity | order JSON audit trails |
| Multi-TF | 1m / 5m / 15m / 30m / 1h / 4h @ $100 | `reports/MULTITF_PROFIT_SUMMARY.md` |
| Live feed | Auto-refresh to current UTC candle | `predict_next.py` / dashboard |

---

## 2. Demo script (run live in front of teacher)

```bash
# A) Prove data exists for all TFs
python -c "from btc_futures.data.store import CandleStore; s=CandleStore();
import pandas as pd
for iv in ['1m','5m','15m','30m','1h','4h']:
 c=s.load_candles(interval=iv); print(iv, len(c), c.open_time.min(), '->', c.open_time.max())"

# B) Re-show multi-TF $100 results (or open the report)
# python scripts/run_multitf_profit.py
# type reports\MULTITF_PROFIT_SUMMARY.md

# C) Live forecast card (refreshes market data)
python scripts/predict_next.py

# D) Dashboard
python scripts/run_dashboard.py

# E) Unit tests
pytest -q
```

Open order proof:

- `reports/multitf_1h_orders.json` — first orders start at **$100.00** equity and compound  
- Example win: LONG entry 91,938.20 → exit 92,134.62 → **+$0.21** → equity **$100.21**  
- Example larger win: SHORT 92,393.00 → 89,982.49 → **+$3.08** → equity **$121.28**  
- Losing fills are also logged (e.g. −$0.14) — the path is not fabricated as only winners

---

## 3. Headline results to present

### A. Classic research (fees on)

- Direction accuracy ≈ **52.5%** (edge is small)
- Volatility predictability much stronger (ROC-AUC ≈ **0.84**)
- Cost-aware backtest: **≈ −21%** net → profitability **not** supported under 0.05%/side fees

### B. High win-rate scalp freeze

- Random Forest classic: **72.7%** test win rate, **+3.3%** net after fee assumptions  
- Caveat: only **22** test trades — high WR ≠ large sample

### C. Max gross profit freeze (fees = 0)

- Momentum paper strategy: **+490.8%** gross on 1h test window  
- 2,820 orders, profit factor **2.10**, max DD **−3.5%**

### D. Multi-timeframe @ $100 (fees = 0) — main demo

| TF | Test profit | Final equity | Trades | Family |
|----|-------------|--------------|--------|--------|
| 1m | +$45.80 | $145.80 | 2514 | ICT |
| 5m | +$53.07 | $153.07 | 1354 | ML |
| 15m | +$87.37 | $187.37 | 1584 | Momentum |
| 30m | +$103.20 | $203.20 | 1364 | Momentum |
| **1h** | **+$762.99** | **$862.99** | **3343** | **ML** |
| 4h | +$121.38 | $221.38 | 806 | ML |

**Best answer for “did you make profit?”:**  
On paper, yes — with $100 starting capital, zero fees, and the frozen 1h ML strategy, the held-out test equity reaches **$862.99** with **3,343** audited simulated orders (profit factor **2.33**, max DD ≈ **−1.8%**).

---

## 4. How the paper broker proves “live-like” profits

1. Wait until candle `t` is closed (no peek into unfinished bars).  
2. Compute signal from features available at close(`t`).  
3. Fill entry at **open(`t+1`)** (cannot fill at the same close you just saw).  
4. Size position from **current USD equity** (starts at $100, compounds).  
5. Exit with TP / SL / trailing stop / max hold; if both TP and SL could hit, **assume SL first** (conservative).  
6. Append `OrderFill` with `net_pnl` and `equity_after`.

Code: `src/btc_futures/trading/paper_broker.py`  
Search: `src/btc_futures/trading/profit_optimizer.py`  
Runner: `scripts/run_multitf_profit.py`

---

## 5. Anticipated teacher questions

| Question | Answer |
|----------|--------|
| Did you trade real money? | No. Paper broker only. |
| Then how is this “live”? | Live **market data** + live-like **fill rules**; not a funded account. |
| Why fees = 0? | Isolates gross order edge; fee-aware run already showed −21%. |
| Why is 1h much higher $ than 1m? | Longer history + more compounding bars; windows differ — not apples-to-apples. |
| Is 43% win rate “good”? | Yes if winners are larger than losers (PF 2.33). |
| Overfitting? | Strategies chosen on validation only; test scored once. Still research, not a guarantee. |
| What would you do for real trading? | Re-enable fees/slippage, reduce trade frequency, paper-trade forward, then tiny size. |

---

## 6. One-sentence thesis

I built a reproducible BTCUSDT research stack that honestly shows **weak raw direction skill**, **stronger volatility predictability**, and — under a zero-fee paper broker with $100 capital — **auditable simulated profits** that peak on the **1-hour** timeframe at roughly **$100 → $863** on the test set, while acknowledging that **realistic fees destroy that edge**.
