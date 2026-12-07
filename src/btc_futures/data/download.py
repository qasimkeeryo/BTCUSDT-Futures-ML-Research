"""Download Binance public-archive USD-M futures klines with checksum verification."""

from __future__ import annotations

import hashlib
import io
import logging
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests

from btc_futures.config import (
    ARCHIVE_BASE_URL,
    HISTORY_END,
    HISTORY_START,
    INTERVAL,
    KLINE_COLUMNS,
    RAW_DIR,
    SYMBOL,
    ensure_directories,
)

logger = logging.getLogger(__name__)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "btc-futures-research/0.1"})


def _month_starts(start: datetime, end: datetime) -> list[datetime]:
    months: list[datetime] = []
    cur = datetime(start.year, start.month, 1, tzinfo=timezone.utc)
    end_month = datetime(end.year, end.month, 1, tzinfo=timezone.utc)
    while cur <= end_month:
        months.append(cur)
        if cur.month == 12:
            cur = datetime(cur.year + 1, 1, 1, tzinfo=timezone.utc)
        else:
            cur = datetime(cur.year, cur.month + 1, 1, tzinfo=timezone.utc)
    return months


def _archive_urls(
    year: int,
    month: int,
    interval: str = INTERVAL,
    daily: bool = False,
    day: int | None = None,
) -> tuple[str, str, str]:
    if daily:
        assert day is not None
        fname = f"{SYMBOL}-{interval}-{year:04d}-{month:02d}-{day:02d}.zip"
        rel = f"{ARCHIVE_BASE_URL}/futures/um/daily/klines/{SYMBOL}/{interval}/{fname}"
    else:
        fname = f"{SYMBOL}-{interval}-{year:04d}-{month:02d}.zip"
        rel = f"{ARCHIVE_BASE_URL}/futures/um/monthly/klines/{SYMBOL}/{interval}/{fname}"
    return rel, f"{rel}.CHECKSUM", fname


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_checksum(text: str) -> str:
    # Formats seen: "<hash>  <filename>" or "<hash> *<filename>"
    token = text.strip().split()[0]
    return token.lower()


def download_file(url: str, dest: Path, timeout: int = 120) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        resp = SESSION.get(url, timeout=timeout, stream=True)
    except requests.RequestException as exc:
        logger.warning("Request failed for %s: %s", url, exc)
        return False
    if resp.status_code == 404:
        logger.info("Not found (skip): %s", url)
        return False
    resp.raise_for_status()
    with dest.open("wb") as f:
        for chunk in resp.iter_content(chunk_size=1 << 20):
            if chunk:
                f.write(chunk)
    return True


def verify_checksum(zip_path: Path, checksum_url: str) -> bool:
    try:
        resp = SESSION.get(checksum_url, timeout=60)
    except requests.RequestException as exc:
        logger.warning("Checksum download failed for %s: %s", checksum_url, exc)
        return False
    if resp.status_code != 200:
        logger.warning("Checksum missing for %s (status %s)", zip_path.name, resp.status_code)
        return False
    expected = _parse_checksum(resp.text)
    actual = _sha256_file(zip_path)
    if actual != expected:
        logger.error("Checksum mismatch for %s: expected %s got %s", zip_path.name, expected, actual)
        return False
    logger.info("Checksum OK: %s", zip_path.name)
    return True


def _normalize_timestamp_series(series: pd.Series) -> pd.Series:
    """Convert ms or us epoch timestamps to UTC datetimes."""
    vals = pd.to_numeric(series, errors="coerce")
    # Microseconds are ~1e15 for 2020+; milliseconds ~1e12
    max_val = vals.dropna().max() if len(vals.dropna()) else 0
    unit = "us" if max_val > 1e14 else "ms"
    return pd.to_datetime(vals, unit=unit, utc=True)


def parse_kline_zip(zip_path: Path, interval: str = INTERVAL) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            if not name.lower().endswith(".csv"):
                continue
            with zf.open(name) as fh:
                raw = fh.read()
            text = raw.decode("utf-8", errors="replace")
            # Newer dumps may include a header row
            first = text.splitlines()[0] if text else ""
            has_header = first.lower().startswith("open_time")
            df = pd.read_csv(
                io.StringIO(text),
                header=0 if has_header else None,
                names=None if has_header else KLINE_COLUMNS,
            )
            if has_header:
                rename = {
                    "open_time": "open_time",
                    "Open time": "open_time",
                    "open": "open",
                    "high": "high",
                    "low": "low",
                    "close": "close",
                    "volume": "volume",
                    "close_time": "close_time",
                    "Close time": "close_time",
                    "quote_volume": "quote_volume",
                    "quote_asset_volume": "quote_volume",
                    "Quote asset volume": "quote_volume",
                    "count": "n_trades",
                    "number_of_trades": "n_trades",
                    "Number of trades": "n_trades",
                    "taker_buy_volume": "taker_buy_base",
                    "taker_buy_base_asset_volume": "taker_buy_base",
                    "Taker buy base asset volume": "taker_buy_base",
                    "taker_buy_quote_volume": "taker_buy_quote",
                    "taker_buy_quote_asset_volume": "taker_buy_quote",
                    "Taker buy quote asset volume": "taker_buy_quote",
                    "ignore": "ignore",
                    "Ignore": "ignore",
                }
                df = df.rename(columns={c: rename.get(c, c) for c in df.columns})
                for col in KLINE_COLUMNS:
                    if col not in df.columns:
                        df[col] = pd.NA
                df = df[KLINE_COLUMNS]
            rows.append(df)
    if not rows:
        return pd.DataFrame(columns=KLINE_COLUMNS)
    out = pd.concat(rows, ignore_index=True)
    # Drop non-numeric open_time rows (header leftovers)
    out = out[pd.to_numeric(out["open_time"], errors="coerce").notna()].copy()
    out["open_time"] = _normalize_timestamp_series(out["open_time"])
    out["close_time"] = _normalize_timestamp_series(out["close_time"])
    for col in [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "n_trades",
        "taker_buy_base",
        "taker_buy_quote",
    ]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.drop(columns=["ignore"], errors="ignore")
    out["symbol"] = SYMBOL
    out["interval"] = interval
    return out


def download_historical_klines(
    start: datetime = HISTORY_START,
    end: datetime = HISTORY_END,
    raw_dir: Path | None = None,
    verify: bool = True,
    interval: str = INTERVAL,
) -> pd.DataFrame:
    """Download monthly archive ZIPs for a given interval."""
    ensure_directories()
    raw_dir = raw_dir or RAW_DIR
    frames: list[pd.DataFrame] = []
    skipped: list[str] = []

    for month_dt in _month_starts(start, end):
        url, checksum_url, fname = _archive_urls(month_dt.year, month_dt.month, interval=interval)
        dest = raw_dir / "monthly" / interval / fname
        if not dest.exists():
            ok = download_file(url, dest)
            if not ok:
                skipped.append(fname)
                continue
        if verify and not verify_checksum(dest, checksum_url):
            logger.warning("Keeping file without verified checksum: %s", dest.name)
        try:
            frames.append(parse_kline_zip(dest, interval=interval))
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to parse %s: %s", dest, exc)
            skipped.append(fname)

    if not frames:
        raise RuntimeError(f"No {interval} kline archives were downloaded or parsed successfully.")

    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values("open_time").drop_duplicates(subset=["open_time"], keep="last")
    df = df[(df["open_time"] >= pd.Timestamp(start)) & (df["open_time"] <= pd.Timestamp(end))]
    df = df.reset_index(drop=True)
    logger.info(
        "Downloaded %s %s candles from %s to %s (%s archives skipped/missing)",
        len(df),
        interval,
        df["open_time"].min(),
        df["open_time"].max(),
        len(skipped),
    )
    return df


def iter_missing_months(existing: Iterable[str]) -> list[str]:
    return sorted(set(existing))
