# BTCUSDT Perpetual Futures — Regime Detection, ML Signals & Paper Trading

**Semester project (team lead report lives in this README).**

| | |
|---|---|
| **Team lead** | Muhammad Qasim Keeryo (**26K-8039**) |
| **Members** | Dawood Bilal (**26K-8036**), Syed Bilal Gillani (**26K-8054**) |
| **Focus** | Reproducible ML research on Binance BTCUSDT USD-M perpetual futures |
| **Deliverable** | Code + public dataset archives + frozen models + audited paper-trade results |

**One-sentence thesis:** We built an end-to-end BTCUSDT research stack that honestly shows **weak raw direction skill** (~52.5%), **stronger volatility predictability** (ROC-AUC ≈ 0.84), and — under a zero-fee paper broker with **$100** capital — **auditable simulated profits** peaking on the **1-hour** timeframe at roughly **$100 → $863** on the held-out test set, while acknowledging that **realistic fees destroy that edge** (−21% cost-aware backtest).

> Educational research only. **Not financial advice.** No real-money exchange orders are required to reproduce the reported results. Optional MetaTrader 5 wiring is **demo-only**.

---

## Table of contents

1. [Methodology](#1-methodology)
2. [Process / system architecture](#2-process--system-architecture)
3. [How to run](#3-how-to-run)
4. [Results](#4-results)
5. [Dataset & references](#5-dataset--references)
6. [Repository layout](#6-repository-layout)
7. [Team & contribution documents](#7-team--contribution-documents)
8. [Disclaimer](#8-disclaimer)

---

## 1. Methodology

### 1.1 Research questions

- Can chronological ML models predict next-hour **direction** better than chance?
- Do **market regimes** (K-Means) improve classification macro-F1?
- Is **volatility** more predictable than direction?
- Do ICT / macro / psychology features help after leakage-safe engineering?
- Under a **live-like paper broker**, which timeframe / strategy family maximises simulated equity from a **$100** start?

### 1.2 Data & chronological splits

| Split | Period (classic 1h pipeline) |
|-------|------------------------------|
| Train | Jan 2020 – Dec 2024 |
| Validation | Jan – Dec 2025 |
| Test | Jan – Oct 2026 |
| Forward | After model freeze (live refresh) |

Multi-timeframe studies use a chronological **70 / 15 / 15** train / val / test split **per timeframe**. Strategies are selected on validation and scored **once** on test.

### 1.3 Feature engineering (causal)

- Returns, EMAs, ranges, volume / taker-buy ratios, time-of-day encodings
- Optional ICT structure approximations from OHLC (sweeps, FVG, BOS/CHOCH, premium/discount)
- Optional DXY, Fear & Greed, US macro proximity, FRED levels
- Automated **look-ahead leakage tests** (must PASS before modelling)

### 1.4 Models & evaluation

- Classifiers: Logistic Regression, Random Forest, XGBoost (± regime features)
- Regimes: K-Means fitted on **train-only** diagnostics (frozen **k = 2**)
- Metrics: accuracy, macro-F1, paired **block bootstrap** for regime lift
- Secondary task: next-hour high-range (volatility) classification
- Backtest: cost-aware fills (fees + slippage) vs research mode (fees = 0)

### 1.5 Paper broker fill rules (live-like)

1. Wait until candle `t` is **closed** (no peek into unfinished bars).
2. Build features / signal from information available at close(`t`).
3. Fill entry at **open(`t+1`)**.
4. Size from **current USD equity** (starts at $100; compounds).
5. Exit via TP / SL / trailing stop / max hold; if both TP and SL could hit, **assume SL first** (conservative).
6. Append an audited `OrderFill` with `net_pnl` and `equity_after`.

Implementation: `src/btc_futures/trading/paper_broker.py`.

---

## 2. Process / system architecture

```text
Binance Vision zips ──► validate ──► SQLite (CandleStore)
         │
         ▼
  causal features + leakage tests
         │
         ├──► K-Means regimes
         ├──► LR / RF / XGB (+ advanced ICT/macro stack)
         ├──► decision / forecast card
         ▼
  paper broker (TP/SL/trail, compound equity)
         │
         ├──► reports/*.json + *_orders.json  (audit trail)
         ├──► Streamlit dashboard (monitor + Live Replay)
         └──► optional MT5 DEMO worker (same frozen 1h rules)
```

| Stage | Module / script | Output |
|-------|-----------------|--------|
| Ingest | `scripts/download_history.py`, `download_multitf.py` | SQLite candles |
| Context | `scripts/download_context_data.py` | DXY / FNG / FRED |
| Classic ML | `scripts/run_pipeline.py` | `reports/pipeline_results.json` |
| Advanced | `scripts/run_advanced_pipeline.py` | `reports/advanced_results.json` |
| Scalping search | `scripts/optimize_scalping.py` | high WR freeze |
| Profit search | `scripts/optimize_profit.py` | gross P&L freeze |
| Multi-TF @$100 | `scripts/run_multitf_profit.py` | `MULTITF_PROFIT_SUMMARY.md` |
| UI | `scripts/run_dashboard.py` | Streamlit app |
| MT5 demo | Dashboard tab / `run_mt5_worker.py` | demo positions only |

---

## 3. How to run

### 3.1 Setup

```bash
cd Semester_Project
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -e .
# or: pip install -r requirements.txt
copy .env.example .env   # optional FRED / MT5 demo keys — never commit .env
```

Optional: set `FRED_API_KEY` in `.env` for FRED series.

### 3.2 Reproduce research

```bash
python scripts/download_history.py
python scripts/run_pipeline.py

python scripts/download_context_data.py
python scripts/run_advanced_pipeline.py

python scripts/download_multitf.py
python scripts/run_multitf_profit.py
```

### 3.3 Dashboard & paper tools

```bash
python scripts/predict_next.py
python scripts/run_dashboard.py
python scripts/run_live_replay.py
pytest -q
```

### 3.4 Optional MT5 demo bot

Requires MetaTrader 5 terminal logged into a **demo** account and `.env` fields from `.env.example` (`MT5_LOGIN`, `MT5_PASSWORD`, `MT5_SERVER`, `MT5_SYMBOL`).  
Open the dashboard → **MT5 Demo Bot** → **Start** (does not auto-start). Keep `MT5_ALLOW_REAL=0`.

---

## 4. Results

Full narratives: `reports/RESULTS_SUMMARY.md`, `ADVANCED_SUMMARY.md`, `SCALPING_SUMMARY.md`, `PROFIT_SUMMARY.md`, `MULTITF_PROFIT_SUMMARY.md`, `TEACHER_DEMO.md`.

### 4.1 Classic pipeline (fees on)

| Finding | Result |
|---------|--------|
| Hourly candles validated | **59,904** (2020-01 → 2026-10, 0 missing hours) |
| Leakage tests | **PASSED** |
| Best direction model | **xgboost_B** — accuracy ≈ **52.5%**, macro-F1 ≈ **0.524** |
| Volatility task | ROC-AUC ≈ **0.84** |
| Cost-aware backtest | **≈ −21%** net → profitability **not** supported under 0.05%/side fees |

### 4.2 Advanced ablation

Best direction feature set in the freeze run: **classic + ICT** (still near coin-flip absolute edge). Full macro stack did not beat ICT alone for hourly direction in that evaluation.

### 4.3 High win-rate scalp freeze

Random Forest classic: **72.7%** test win rate on **22** trades (+3.3% net under fee assumptions). High WR ≠ large sample — treat as a secondary experiment.

### 4.4 Max gross profit freeze (fees = 0)

Momentum paper strategy on 1h test window: **+490.8%** gross, 2,820 orders, profit factor **2.10**, max DD **−3.5%**.

### 4.5 Multi-timeframe @ $100 (fees = 0) — primary demo

Starting capital **$100** per timeframe (independent). Compounding paper broker. **No real exchange orders.**

| TF | Test profit | Final equity | Trades | Family |
|----|-------------|--------------|--------|--------|
| 1m | +$45.80 | $145.80 | 2514 | ICT |
| 5m | +$53.07 | $153.07 | 1354 | ML |
| 15m | +$87.37 | $187.37 | 1584 | Momentum |
| 30m | +$103.20 | $203.20 | 1364 | Momentum |
| **1h** | **+$762.99** | **$862.99** | **3343** | **ML** |
| 4h | +$121.38 | $221.38 | 806 | ML |

Order audit trail (starts at $100.00 equity): `reports/multitf_1h_orders.json`.

**Interpretation:** Paper profits under zero fees demonstrate an auditable **gross** edge and compounding path. The fee-aware classic backtest shows that **costs can eliminate** that edge — both findings are intentional outcomes of the project.

---

## 5. Dataset & references

Dataset documentation: [`data/README.md`](data/README.md).

| Source | Use |
|--------|-----|
| [Binance Vision](https://data.binance.vision/?prefix=data/futures/um/monthly/klines/BTCUSDT/) | Public monthly BTCUSDT futures klines (committed under `data/raw/monthly/`) |
| [Binance Futures API](https://binance-docs.github.io/apidocs/futures/en/) | Gap fill / live refresh |
| [Yahoo Finance DXY](https://finance.yahoo.com/quote/DX-Y.NYB/) | Dollar index context |
| [alternative.me Fear & Greed](https://api.alternative.me/fng/) | Market psychology |
| [FRED](https://fred.stlouisfed.org/) | Optional CPI/PPI/NFP/UNRATE |
| [MetaTrader 5](https://www.metatrader5.com/) | Optional demo execution bridge |

Proposal document: `Final_BTC_Futures_Project_Proposal.docx`.

---

## 6. Repository layout

```text
Semester_Project/
├── README.md                 ← project report (this file)
├── 26K-8039.md               ← team-lead contribution
├── 26K-8036.md               ← member contribution
├── 26K-8054.md               ← member contribution
├── data/                     ← dataset + source notes
├── models/                   ← frozen models + multitf freezes
├── notebooks/                ← EDA / regime / model / backtest stubs
├── reports/                  ← methodology results & order audits
├── scripts/                  ← download, train, optimize, dashboard, MT5
├── src/btc_futures/          ← library code
└── tests/                    ← leakage, store, ICT, MT5 parity tests
```

---

## 7. Team & contribution documents

Per course guidelines, each member submits a **roll-number** document (not a full project report):

| Roll no. | Name | File |
|----------|------|------|
| 26K-8039 | Muhammad Qasim Keeryo (Team Lead) | [`26K-8039.md`](26K-8039.md) |
| 26K-8036 | Dawood Bilal | [`26K-8036.md`](26K-8036.md) |
| 26K-8054 | Syed Bilal Gillani | [`26K-8054.md`](26K-8054.md) |

Each file includes understanding/learning, challenges, and the GitHub repository link.

---

## 8. Disclaimer

Educational research only. ICT features are OHLC approximations, not Level-2 order flow. Macro event times are approximate calendar rules. Past simulated performance does not guarantee future results. Do not trade real capital based solely on this repository.
