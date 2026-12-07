"""Download DXY, FRED macro series, Fear & Greed, and build US event calendar."""

from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
import requests

from btc_futures.config import (
    DXY_YAHOO_SYMBOL,
    FEAR_GREED_URL,
    FRED_API_BASE,
    FRED_SERIES,
    HISTORY_END,
    HISTORY_START,
)

logger = logging.getLogger(__name__)
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "btc-futures-research/0.2"})


def download_dxy(start: datetime = HISTORY_START, end: datetime | None = None) -> pd.DataFrame:
    """Download daily US Dollar Index via yfinance."""
    end = end or datetime.now(timezone.utc)
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError("yfinance is required for DXY download. pip install yfinance") from exc

    ticker = yf.Ticker(DXY_YAHOO_SYMBOL)
    hist = ticker.history(start=start.date(), end=(end + timedelta(days=1)).date(), auto_adjust=True)
    if hist.empty:
        # Fallback ticker sometimes used for DXY futures
        ticker = yf.Ticker("DX=F")
        hist = ticker.history(start=start.date(), end=(end + timedelta(days=1)).date(), auto_adjust=True)
    if hist.empty:
        logger.warning("DXY download returned empty frame")
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

    out = hist.reset_index()
    date_col = "Date" if "Date" in out.columns else out.columns[0]
    out = out.rename(
        columns={
            date_col: "date",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
    )
    out["date"] = pd.to_datetime(out["date"], utc=True).dt.normalize()
    return out[["date", "open", "high", "low", "close", "volume"]].dropna(subset=["close"])


def download_fred_series(
    series_id: str,
    start: datetime = HISTORY_START,
    end: datetime | None = None,
    api_key: str | None = None,
) -> pd.DataFrame:
    """Download one FRED series. Returns empty frame if API key missing or request fails."""
    api_key = api_key or os.environ.get("FRED_API_KEY", "").strip()
    if not api_key:
        logger.warning("FRED_API_KEY not set; skipping series %s", series_id)
        return pd.DataFrame(columns=["date", "value"])

    end = end or datetime.now(timezone.utc)
    params = {
        "series_id": series_id,
        "api_key": api_key,
        "file_type": "json",
        "observation_start": start.strftime("%Y-%m-%d"),
        "observation_end": end.strftime("%Y-%m-%d"),
    }
    try:
        resp = SESSION.get(FRED_API_BASE, params=params, timeout=60)
        resp.raise_for_status()
        obs = resp.json().get("observations", [])
    except Exception as exc:  # noqa: BLE001
        logger.error("FRED download failed for %s: %s", series_id, exc)
        return pd.DataFrame(columns=["date", "value"])

    rows = []
    for o in obs:
        if o.get("value") in (".", None, ""):
            continue
        rows.append({"date": o["date"], "value": float(o["value"])})
    if not rows:
        return pd.DataFrame(columns=["date", "value"])
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"], utc=True)
    return df


def download_all_fred(api_key: str | None = None) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for series_id in FRED_SERIES:
        out[series_id] = download_fred_series(series_id, api_key=api_key)
        logger.info("FRED %s rows=%s", series_id, len(out[series_id]))
    return out


def download_fear_greed() -> pd.DataFrame:
    """Historical Crypto Fear & Greed Index from alternative.me."""
    try:
        resp = SESSION.get(FEAR_GREED_URL, timeout=60)
        resp.raise_for_status()
        data = resp.json().get("data", [])
    except Exception as exc:  # noqa: BLE001
        logger.error("Fear & Greed download failed: %s", exc)
        return pd.DataFrame(columns=["date", "value", "classification"])

    rows = []
    for item in data:
        ts = int(item["timestamp"])
        rows.append(
            {
                "date": datetime.fromtimestamp(ts, tz=timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0),
                "value": float(item["value"]),
                "classification": item.get("value_classification"),
            }
        )
    if not rows:
        return pd.DataFrame(columns=["date", "value", "classification"])
    df = pd.DataFrame(rows).sort_values("date").drop_duplicates("date", keep="last")
    return df.reset_index(drop=True)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> datetime:
    """Return the n-th weekday (0=Mon..6=Sun) of month as UTC noon placeholder."""
    d = datetime(year, month, 1, 13, 30, tzinfo=timezone.utc)  # ~08:30 ET ≈ 13:30 UTC
    # advance to first desired weekday
    while d.weekday() != weekday:
        d += timedelta(days=1)
    d += timedelta(weeks=n - 1)
    return d


def build_econ_event_calendar(
    start: datetime = HISTORY_START,
    end: datetime | None = None,
) -> pd.DataFrame:
    """
    Deterministic approximate US macro calendar (research-grade proximity features).

    - NFP: first Friday of each month ~13:30 UTC
    - CPI: typically around mid-month (10th–14th); use 2nd Tuesday approximation
    - PPI: often a few days before CPI; use 2nd Wednesday prior week approx → 11th-ish weekday
    - FOMC: approximate 8 meetings/year on known rough schedule (mid months)
    """
    end = end or datetime.now(timezone.utc) + timedelta(days=60)
    events: list[dict[str, Any]] = []

    y, m = start.year, start.month
    while datetime(y, m, 1, tzinfo=timezone.utc) <= end:
        # NFP first Friday
        nfp = _nth_weekday(y, m, weekday=4, n=1)
        events.append(
            {
                "event_id": f"nfp-{y:04d}-{m:02d}",
                "event_type": "nfp",
                "event_time": nfp,
                "title": "Non-Farm Payrolls (approx)",
                "source": "calendar_rule",
            }
        )
        # CPI ~ second Tuesday
        cpi = _nth_weekday(y, m, weekday=1, n=2)
        events.append(
            {
                "event_id": f"cpi-{y:04d}-{m:02d}",
                "event_type": "cpi",
                "event_time": cpi,
                "title": "CPI (approx)",
                "source": "calendar_rule",
            }
        )
        # PPI ~ day before CPI approximation (Monday of that week)
        ppi = cpi - timedelta(days=1)
        events.append(
            {
                "event_id": f"ppi-{y:04d}-{m:02d}",
                "event_type": "ppi",
                "event_time": ppi,
                "title": "PPI (approx)",
                "source": "calendar_rule",
            }
        )

        if m == 12:
            y, m = y + 1, 1
        else:
            m += 1

    # Approximate FOMC: Jan/Mar/May/Jun/Jul/Sep/Nov + Dec (8/year pattern)
    fomc_months = {1, 3, 5, 6, 7, 9, 11, 12}
    y = start.year
    while y <= end.year + 1:
        for m in sorted(fomc_months):
            # typically mid-month Wednesday decision ~19:00 UTC
            et = _nth_weekday(y, m, weekday=2, n=2).replace(hour=19, minute=0)
            if start <= et <= end:
                events.append(
                    {
                        "event_id": f"fomc-{y:04d}-{m:02d}",
                        "event_type": "fomc",
                        "event_time": et,
                        "title": "FOMC decision (approx)",
                        "source": "calendar_rule",
                    }
                )
        y += 1

    df = pd.DataFrame(events)
    if df.empty:
        return df
    df = df[(df["event_time"] >= pd.Timestamp(start)) & (df["event_time"] <= pd.Timestamp(end))]
    return df.sort_values("event_time").reset_index(drop=True)


def download_all_context(api_key: str | None = None) -> dict[str, Any]:
    """Fetch all external context datasets."""
    dxy = download_dxy()
    fred = download_all_fred(api_key=api_key)
    fng = download_fear_greed()
    events = build_econ_event_calendar()
    return {
        "dxy": dxy,
        "fred": fred,
        "fear_greed": fng,
        "econ_events": events,
        "fred_available": {k: (not v.empty) for k, v in fred.items()},
    }
