# Best 1-Minute Strategy (past-data freeze)

History: `2026-10-05 14:43:00+00:00` → `2026-12-05 10:46:00+00:00` (87604 candles)
Capital: **$100** · fees=0 · chronological 70/15/15

**Winner:** `ict` / `ict_bos`

## Test (held-out)
- Profit: **$65.79**
- Final equity: **$165.79**
- Trades: 2548 · Win rate: 0.407
- Profit factor: 2.210 · Max DD: -0.0094

## Validation (selection)
- Profit: $52.54 · WR 0.419 · PF 2.280

## Broker params
```json
{
  "fee_rate": 0.0,
  "slippage": 0.0,
  "max_hold_bars": 3,
  "use_tp_sl": true,
  "tp_atr_mult": 0.55,
  "sl_atr_mult": 0.3,
  "trail_atr_mult": 0.2,
  "allow_flip": true,
  "conservative_path": true,
  "initial_capital_usd": 100.0
}
```

## Signal params
```json
{
  "mode": "bos",
  "avoid_macro": true,
  "hour_filter": "all",
  "side_mode": "both"
}
```

Artifacts: `models/multitf/1m/`, `reports/one_min_best.json`
