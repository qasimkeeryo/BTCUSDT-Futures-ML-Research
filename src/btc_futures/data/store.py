"""SQLite persistence for candles, predictions, and run metadata."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from btc_futures.config import DB_PATH, INTERVAL, SYMBOL, ensure_directories

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS candles (
    symbol TEXT NOT NULL,
    interval TEXT NOT NULL,
    open_time TEXT NOT NULL,
    close_time TEXT,
    open REAL NOT NULL,
    high REAL NOT NULL,
    low REAL NOT NULL,
    close REAL NOT NULL,
    volume REAL,
    quote_volume REAL,
    n_trades INTEGER,
    taker_buy_base REAL,
    taker_buy_quote REAL,
    PRIMARY KEY (symbol, interval, open_time)
);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    interval TEXT NOT NULL,
    candle_open_time TEXT NOT NULL,
    predicted_at TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT,
    regime INTEGER,
    prob_up REAL,
    signal TEXT,
    actual_up INTEGER,
    actual_recorded_at TEXT,
    meta_json TEXT,
    UNIQUE (symbol, interval, candle_open_time, model_name, model_version)
);

CREATE TABLE IF NOT EXISTS run_metadata (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS quality_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    report_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dxy (
    date TEXT PRIMARY KEY,
    open REAL,
    high REAL,
    low REAL,
    close REAL,
    volume REAL
);

CREATE TABLE IF NOT EXISTS macro_series (
    series_id TEXT NOT NULL,
    date TEXT NOT NULL,
    value REAL,
    PRIMARY KEY (series_id, date)
);

CREATE TABLE IF NOT EXISTS fear_greed (
    date TEXT PRIMARY KEY,
    value REAL NOT NULL,
    classification TEXT
);

CREATE TABLE IF NOT EXISTS econ_events (
    event_id TEXT PRIMARY KEY,
    event_type TEXT NOT NULL,
    event_time TEXT NOT NULL,
    title TEXT,
    source TEXT
);

CREATE TABLE IF NOT EXISTS advanced_forecasts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    candle_open_time TEXT NOT NULL,
    predicted_at TEXT NOT NULL,
    bias TEXT,
    conviction REAL,
    prob_up REAL,
    pred_close_1h REAL,
    pred_high_1h REAL,
    pred_low_1h REAL,
    pred_ret_1h_pct REAL,
    pred_close_4h REAL,
    pred_close_24h REAL,
    invalidation REAL,
    risk_notes TEXT,
    ict_context TEXT,
    card_json TEXT,
    UNIQUE (candle_open_time, predicted_at)
);
"""


class CandleStore:
    def __init__(self, db_path: Path | None = None) -> None:
        ensure_directories()
        self.db_path = Path(db_path or DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def upsert_candles(self, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        cols = [
            "symbol",
            "interval",
            "open_time",
            "close_time",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "quote_volume",
            "n_trades",
            "taker_buy_base",
            "taker_buy_quote",
        ]
        frame = df.copy()
        if "symbol" not in frame.columns:
            frame["symbol"] = SYMBOL
        if "interval" not in frame.columns:
            frame["interval"] = INTERVAL
        frame["open_time"] = pd.to_datetime(frame["open_time"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        if "close_time" in frame.columns:
            frame["close_time"] = pd.to_datetime(frame["close_time"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        for c in cols:
            if c not in frame.columns:
                frame[c] = None
        records = frame[cols].where(pd.notnull(frame[cols]), None).values.tolist()
        sql = f"""
        INSERT INTO candles ({', '.join(cols)})
        VALUES ({', '.join(['?'] * len(cols))})
        ON CONFLICT(symbol, interval, open_time) DO UPDATE SET
            close_time=excluded.close_time,
            open=excluded.open,
            high=excluded.high,
            low=excluded.low,
            close=excluded.close,
            volume=excluded.volume,
            quote_volume=excluded.quote_volume,
            n_trades=excluded.n_trades,
            taker_buy_base=excluded.taker_buy_base,
            taker_buy_quote=excluded.taker_buy_quote
        """
        with self.connect() as conn:
            conn.executemany(sql, records)
        return len(records)

    def load_candles(
        self,
        start: datetime | None = None,
        end: datetime | None = None,
        symbol: str = SYMBOL,
        interval: str = INTERVAL,
    ) -> pd.DataFrame:
        clauses = ["symbol = ?", "interval = ?"]
        params: list[Any] = [symbol, interval]
        if start is not None:
            clauses.append("open_time >= ?")
            ts = pd.Timestamp(start)
            if ts.tzinfo is None:
                ts = ts.tz_localize("UTC")
            else:
                ts = ts.tz_convert("UTC")
            params.append(ts.strftime("%Y-%m-%dT%H:%M:%SZ"))
        if end is not None:
            clauses.append("open_time <= ?")
            ts = pd.Timestamp(end)
            if ts.tzinfo is None:
                ts = ts.tz_localize("UTC")
            else:
                ts = ts.tz_convert("UTC")
            params.append(ts.strftime("%Y-%m-%dT%H:%M:%SZ"))
        sql = f"SELECT * FROM candles WHERE {' AND '.join(clauses)} ORDER BY open_time"
        with self.connect() as conn:
            df = pd.read_sql_query(sql, conn, params=params)
        if df.empty:
            return df
        df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
        df["close_time"] = pd.to_datetime(df["close_time"], utc=True)
        return df

    def log_quality(self, report: dict) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO quality_logs (created_at, report_json) VALUES (?, ?)",
                (datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), json.dumps(report)),
            )

    def log_run(self, run_name: str, payload: dict) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO run_metadata (run_name, created_at, payload_json) VALUES (?, ?, ?)",
                (
                    run_name,
                    datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    json.dumps(payload, default=str),
                ),
            )

    def upsert_prediction(self, row: dict) -> None:
        cols = [
            "symbol",
            "interval",
            "candle_open_time",
            "predicted_at",
            "model_name",
            "model_version",
            "regime",
            "prob_up",
            "signal",
            "actual_up",
            "actual_recorded_at",
            "meta_json",
        ]
        values = [row.get(c) for c in cols]
        sql = f"""
        INSERT INTO predictions ({', '.join(cols)})
        VALUES ({', '.join(['?'] * len(cols))})
        ON CONFLICT(symbol, interval, candle_open_time, model_name, model_version) DO UPDATE SET
            predicted_at=excluded.predicted_at,
            regime=excluded.regime,
            prob_up=excluded.prob_up,
            signal=excluded.signal,
            meta_json=excluded.meta_json
        """
        with self.connect() as conn:
            conn.execute(sql, values)

    def update_prediction_outcome(
        self,
        candle_open_time: str,
        actual_up: int,
        model_name: str,
        model_version: str = "v1",
        symbol: str = SYMBOL,
        interval: str = INTERVAL,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE predictions
                SET actual_up = ?, actual_recorded_at = ?
                WHERE symbol = ? AND interval = ? AND candle_open_time = ?
                  AND model_name = ? AND model_version = ?
                  AND actual_up IS NULL
                """,
                (
                    actual_up,
                    datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    symbol,
                    interval,
                    candle_open_time,
                    model_name,
                    model_version,
                ),
            )

    def load_predictions(self, model_name: str | None = None) -> pd.DataFrame:
        sql = "SELECT * FROM predictions"
        params: list[Any] = []
        if model_name:
            sql += " WHERE model_name = ?"
            params.append(model_name)
        sql += " ORDER BY candle_open_time"
        with self.connect() as conn:
            return pd.read_sql_query(sql, conn, params=params)

    def candle_count(self) -> int:
        with self.connect() as conn:
            cur = conn.execute("SELECT COUNT(*) FROM candles")
            return int(cur.fetchone()[0])

    def upsert_dxy(self, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        frame = df.copy()
        frame["date"] = pd.to_datetime(frame["date"], utc=True).dt.strftime("%Y-%m-%d")
        cols = ["date", "open", "high", "low", "close", "volume"]
        for c in cols:
            if c not in frame.columns:
                frame[c] = None
        records = frame[cols].where(pd.notnull(frame[cols]), None).values.tolist()
        sql = """
        INSERT INTO dxy (date, open, high, low, close, volume)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(date) DO UPDATE SET
            open=excluded.open, high=excluded.high, low=excluded.low,
            close=excluded.close, volume=excluded.volume
        """
        with self.connect() as conn:
            conn.executemany(sql, records)
        return len(records)

    def load_dxy(self) -> pd.DataFrame:
        with self.connect() as conn:
            df = pd.read_sql_query("SELECT * FROM dxy ORDER BY date", conn)
        if not df.empty:
            df["date"] = pd.to_datetime(df["date"], utc=True)
        return df

    def upsert_macro_series(self, series_id: str, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        frame = df.copy()
        frame["series_id"] = series_id
        frame["date"] = pd.to_datetime(frame["date"], utc=True).dt.strftime("%Y-%m-%d")
        records = frame[["series_id", "date", "value"]].where(pd.notnull(frame[["series_id", "date", "value"]]), None).values.tolist()
        sql = """
        INSERT INTO macro_series (series_id, date, value)
        VALUES (?, ?, ?)
        ON CONFLICT(series_id, date) DO UPDATE SET value=excluded.value
        """
        with self.connect() as conn:
            conn.executemany(sql, records)
        return len(records)

    def load_macro_series(self, series_id: str | None = None) -> pd.DataFrame:
        if series_id:
            sql = "SELECT * FROM macro_series WHERE series_id = ? ORDER BY date"
            params: list[Any] = [series_id]
        else:
            sql = "SELECT * FROM macro_series ORDER BY series_id, date"
            params = []
        with self.connect() as conn:
            df = pd.read_sql_query(sql, conn, params=params)
        if not df.empty:
            df["date"] = pd.to_datetime(df["date"], utc=True)
        return df

    def upsert_fear_greed(self, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        frame = df.copy()
        frame["date"] = pd.to_datetime(frame["date"], utc=True).dt.strftime("%Y-%m-%d")
        records = frame[["date", "value", "classification"]].where(
            pd.notnull(frame[["date", "value", "classification"]]), None
        ).values.tolist()
        sql = """
        INSERT INTO fear_greed (date, value, classification)
        VALUES (?, ?, ?)
        ON CONFLICT(date) DO UPDATE SET value=excluded.value, classification=excluded.classification
        """
        with self.connect() as conn:
            conn.executemany(sql, records)
        return len(records)

    def load_fear_greed(self) -> pd.DataFrame:
        with self.connect() as conn:
            df = pd.read_sql_query("SELECT * FROM fear_greed ORDER BY date", conn)
        if not df.empty:
            df["date"] = pd.to_datetime(df["date"], utc=True)
        return df

    def upsert_econ_events(self, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        frame = df.copy()
        frame["event_time"] = pd.to_datetime(frame["event_time"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        cols = ["event_id", "event_type", "event_time", "title", "source"]
        for c in cols:
            if c not in frame.columns:
                frame[c] = None
        records = frame[cols].where(pd.notnull(frame[cols]), None).values.tolist()
        sql = """
        INSERT INTO econ_events (event_id, event_type, event_time, title, source)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(event_id) DO UPDATE SET
            event_type=excluded.event_type, event_time=excluded.event_time,
            title=excluded.title, source=excluded.source
        """
        with self.connect() as conn:
            conn.executemany(sql, records)
        return len(records)

    def load_econ_events(self, event_type: str | None = None) -> pd.DataFrame:
        if event_type:
            sql = "SELECT * FROM econ_events WHERE event_type = ? ORDER BY event_time"
            params: list[Any] = [event_type]
        else:
            sql = "SELECT * FROM econ_events ORDER BY event_time"
            params = []
        with self.connect() as conn:
            df = pd.read_sql_query(sql, conn, params=params)
        if not df.empty:
            df["event_time"] = pd.to_datetime(df["event_time"], utc=True)
        return df

    def upsert_advanced_forecast(self, row: dict) -> None:
        cols = [
            "candle_open_time",
            "predicted_at",
            "bias",
            "conviction",
            "prob_up",
            "pred_close_1h",
            "pred_high_1h",
            "pred_low_1h",
            "pred_ret_1h_pct",
            "pred_close_4h",
            "pred_close_24h",
            "invalidation",
            "risk_notes",
            "ict_context",
            "card_json",
        ]
        values = [row.get(c) for c in cols]
        sql = f"""
        INSERT INTO advanced_forecasts ({', '.join(cols)})
        VALUES ({', '.join(['?'] * len(cols))})
        ON CONFLICT(candle_open_time, predicted_at) DO UPDATE SET
            bias=excluded.bias, conviction=excluded.conviction, prob_up=excluded.prob_up,
            pred_close_1h=excluded.pred_close_1h, pred_high_1h=excluded.pred_high_1h,
            pred_low_1h=excluded.pred_low_1h, pred_ret_1h_pct=excluded.pred_ret_1h_pct,
            pred_close_4h=excluded.pred_close_4h, pred_close_24h=excluded.pred_close_24h,
            invalidation=excluded.invalidation, risk_notes=excluded.risk_notes,
            ict_context=excluded.ict_context, card_json=excluded.card_json
        """
        with self.connect() as conn:
            conn.execute(sql, values)

    def load_advanced_forecasts(self, limit: int = 100) -> pd.DataFrame:
        with self.connect() as conn:
            return pd.read_sql_query(
                "SELECT * FROM advanced_forecasts ORDER BY predicted_at DESC LIMIT ?",
                conn,
                params=[limit],
            )
