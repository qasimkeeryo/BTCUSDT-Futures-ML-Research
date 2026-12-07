"""Pakistan Standard Time helpers — 12-hour clock with AM/PM for the dashboard.

PST here = Pakistan Standard Time (Asia/Karachi, UTC+5). No daylight saving.
"""

from __future__ import annotations

from datetime import datetime, time as dtime
from zoneinfo import ZoneInfo

import pandas as pd

TZ_PST = "Asia/Karachi"
PST = ZoneInfo(TZ_PST)
UTC = ZoneInfo("UTC")
# Display label requested by project (Pakistan Standard Time)
PST_LABEL = "PST"


def to_pst(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    else:
        t = t.tz_convert("UTC")
    return t.tz_convert(TZ_PST)


def format_pst(ts, *, with_tz: bool = True) -> str:
    """e.g. Dec 04, 2026 6:00 PM PST (Pakistan)."""
    t = to_pst(ts)
    hour12 = t.strftime("%I").lstrip("0") or "12"
    body = f"{t.strftime('%b %d, %Y')} {hour12}:{t.strftime('%M %p')}"
    if not with_tz:
        return body
    return f"{body} {PST_LABEL}"


def format_pst_short(ts) -> str:
    """e.g. 6:00 PM"""
    t = to_pst(ts)
    hour12 = t.strftime("%I").lstrip("0") or "12"
    return f"{hour12}:{t.strftime('%M %p')}"


def split_12h(time_val) -> tuple[int, int, str]:
    """Return (hour_1_12, minute, 'AM'|'PM') from a datetime.time."""
    h24 = int(time_val.hour)
    minute = int(time_val.minute)
    ampm = "AM" if h24 < 12 else "PM"
    hour12 = h24 % 12
    if hour12 == 0:
        hour12 = 12
    return hour12, minute, ampm


def combine_12h(hour12: int, minute: int, ampm: str) -> dtime:
    """Build datetime.time from 12-hour components."""
    h = int(hour12) % 12
    if str(ampm).upper() == "PM":
        h += 12
    return dtime(hour=h, minute=int(minute), second=0)


def pst_wall_to_utc(date_val, time_val) -> datetime:
    """Interpret a date+time the user typed as Pakistan wall clock → UTC."""
    naive = datetime.combine(date_val, time_val)
    local = naive.replace(tzinfo=PST)
    return local.astimezone(UTC)


def utc_to_pst_parts(ts) -> tuple:
    """Return (date, time) in Pakistan Standard Time for Streamlit inputs."""
    t = to_pst(ts)
    return t.date(), t.time().replace(second=0, microsecond=0)
