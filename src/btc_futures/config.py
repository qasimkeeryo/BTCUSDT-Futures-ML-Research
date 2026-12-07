"""Central configuration for paths, dates, costs, and experiment settings."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SYMBOL = "BTCUSDT"
INTERVAL = "1h"
MARKET = "futures/um"

# Multi-timeframe trading targets
TIMEFRAMES = ("1m", "5m", "15m", "30m", "1h", "4h")
INITIAL_CAPITAL_USD = 100.0

# Shared paper + MT5 demo defaults (keep Live Replay and demo bot aligned)
LIVE_LEVERAGE = 100.0
LIVE_MARGIN_BUDGET = 1.0  # full equity as margin, then × leverage (paper compound sizing)
LIVE_RISK_FRACTION = 1.0
LIVE_MIN_EQUITY_USD = 1.0  # allow recovery trades like paper (was 20 on MT5-only)
LIVE_LIQUIDATE_ON_MARGIN = False  # paper matches demo: no soft margin wipe

# Practical history windows per TF (lower TFs use shorter windows for speed/size)
TF_HISTORY_DAYS = {
    "1m": 60,
    "5m": 120,
    "15m": 365,
    "30m": 548,
    "1h": 0,  # 0 => use HISTORY_START
    "4h": 0,
}

# Reproducible baseline from the project proposal
HISTORY_START = datetime(2020, 1, 1, tzinfo=timezone.utc)
HISTORY_END = datetime(2026, 10, 31, 23, 0, 0, tzinfo=timezone.utc)

TRAIN_START = datetime(2020, 1, 1, tzinfo=timezone.utc)
TRAIN_END = datetime(2024, 12, 31, 23, 0, 0, tzinfo=timezone.utc)
VAL_START = datetime(2025, 1, 1, tzinfo=timezone.utc)
VAL_END = datetime(2025, 12, 31, 23, 0, 0, tzinfo=timezone.utc)
TEST_START = datetime(2026, 1, 1, tzinfo=timezone.utc)
TEST_END = datetime(2026, 10, 31, 23, 0, 0, tzinfo=timezone.utc)

ARCHIVE_BASE_URL = "https://data.binance.vision/data"
FUTURES_REST_BASE = "https://fapi.binance.com"

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
LOGS_DIR = PROJECT_ROOT / "logs"
DB_PATH = PROCESSED_DIR / "btc_futures.db"

KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "n_trades",
    "taker_buy_base",
    "taker_buy_quote",
    "ignore",
]

FEE_RATE_MAIN = 0.0005  # 0.05% per side
FEE_RATE_LOW = 0.0002
FEE_RATE_HIGH = 0.0010
SLIPPAGE_MAIN = 0.0001
DEFAULT_LONG_THRESHOLD = 0.60
DEFAULT_SHORT_THRESHOLD = 0.40

RANDOM_SEED = 42
KMEANS_K_CANDIDATES = (2, 3, 4, 5)
DEFAULT_KMEANS_K = 3

FEATURE_COLUMNS = [
    "ret_1h",
    "ret_3h",
    "ret_6h",
    "ret_24h",
    "rsi_14",
    "macd",
    "macd_signal",
    "macd_hist",
    "ema_20",
    "ema_50",
    "ema_sep",
    "trend_slope",
    "atr_14",
    "vol_roll_24",
    "bb_width",
    "hl_range",
    "body_frac",
    "log_volume",
    "volume_change",
    "log_n_trades",
    "taker_buy_ratio",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
]

REGIME_FEATURE_COLUMNS = [
    "ret_24h",
    "ema_sep",
    "trend_slope",
    "atr_14",
    "vol_roll_24",
    "log_volume",
    "volume_change",
]

ICT_FEATURE_COLUMNS = [
    "swing_high",
    "swing_low",
    "liq_sweep_high",
    "liq_sweep_low",
    "bullish_ob_dist_atr",
    "bearish_ob_dist_atr",
    "bullish_ob_mitigated",
    "bearish_ob_mitigated",
    "fvg_bull_dist_atr",
    "fvg_bear_dist_atr",
    "fvg_bull_active",
    "fvg_bear_active",
    "bos_up",
    "bos_down",
    "choch_up",
    "choch_down",
    "eq_highs",
    "eq_lows",
    "displacement_up",
    "displacement_down",
    "premium_discount",
    "dealing_range_pos",
]

DXY_FEATURE_COLUMNS = [
    "dxy_close",
    "dxy_ret_1d",
    "dxy_ret_5d",
    "dxy_z_20",
    "btc_dxy_corr_48",
]

MACRO_FEATURE_COLUMNS = [
    "cpi_mom",
    "cpi_yoy",
    "ppi_mom",
    "ppi_yoy",
    "nfp_mom",
    "unrate_level",
    "hours_to_cpi",
    "hours_to_ppi",
    "hours_to_nfp",
    "hours_to_fomc",
    "hours_since_cpi",
    "hours_since_ppi",
    "hours_since_nfp",
    "in_cpi_window",
    "in_ppi_window",
    "in_nfp_window",
    "in_fomc_window",
    "macro_risk_score",
]

PSYCHOLOGY_FEATURE_COLUMNS = [
    "fear_greed",
    "fear_greed_z_30",
    "fear_greed_chg_7d",
    "psych_risk_on",
]

ADVANCED_FEATURE_COLUMNS = (
    FEATURE_COLUMNS
    + ICT_FEATURE_COLUMNS
    + DXY_FEATURE_COLUMNS
    + MACRO_FEATURE_COLUMNS
    + PSYCHOLOGY_FEATURE_COLUMNS
)

CLASSIC_PLUS_ICT_COLUMNS = FEATURE_COLUMNS + ICT_FEATURE_COLUMNS

FRED_SERIES = {
    "CPIAUCSL": "cpi",
    "PPIACO": "ppi",
    "PAYEMS": "nfp",
    "UNRATE": "unrate",
}
FRED_API_BASE = "https://api.stlouisfed.org/fred/series/observations"
FEAR_GREED_URL = "https://api.alternative.me/fng/?limit=0&format=json"
DXY_YAHOO_SYMBOL = "DX-Y.NYB"


@dataclass
class BacktestConfig:
    fee_rate: float = FEE_RATE_MAIN
    slippage: float = SLIPPAGE_MAIN
    long_threshold: float = DEFAULT_LONG_THRESHOLD
    short_threshold: float = DEFAULT_SHORT_THRESHOLD
    notional: float = 1.0


@dataclass
class PipelineConfig:
    symbol: str = SYMBOL
    interval: str = INTERVAL
    db_path: Path = field(default_factory=lambda: DB_PATH)
    random_seed: int = RANDOM_SEED
    backtest: BacktestConfig = field(default_factory=BacktestConfig)


def ensure_directories() -> None:
    for path in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, REPORTS_DIR, LOGS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def load_dotenv(path: Path | None = None) -> None:
    """Load KEY=VALUE pairs from .env into os.environ (does not override existing)."""
    import os

    env_path = path or (PROJECT_ROOT / ".env")
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


# Load local secrets early for FRED and similar clients
load_dotenv()
