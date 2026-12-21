"""A-share trading calendar, session slots, price limits, and relative labels."""
from __future__ import annotations

import bisect
import datetime
import math
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

import pandas as pd

from .config import TZ_CN

SESSIONS_60M: list[tuple[str, str]] = [
    ("09:30", "10:30"),
    ("10:30", "11:30"),
    ("13:00", "14:00"),
    ("14:00", "15:00"),
]

SLOT_CLOSE_MAP: dict[str, str] = {
    "09:30": "10:30",
    "10:30": "11:30",
    "13:00": "14:00",
    "14:00": "15:00",
}

CLOSE_TO_OPEN_SLOT: dict[str, str] = {v: k for k, v in SLOT_CLOSE_MAP.items()}


def round_price(px: float) -> float:
    """Round price to 0.01 yuan using Decimal ROUND_HALF_UP."""
    val = float(px)
    if not math.isfinite(val):
        return 0.0
    return float(Decimal(str(val)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def calc_limits(pre_close: float, rate: float = 0.10) -> tuple[float, float]:
    """Calculate A-share (limit_up, limit_down) rounded to 0.01 via ROUND_HALF_UP."""
    try:
        pc_val = float(pre_close)
        rate_val = float(rate)
    except (TypeError, ValueError):
        return (0.0, 0.0)
    if not math.isfinite(pc_val) or pc_val <= 0.0 or not math.isfinite(rate_val) or rate_val < 0.0:
        return (0.0, 0.0)
    pc = Decimal(str(pc_val))
    r = Decimal(str(rate_val))
    limit_up = float((pc * (Decimal("1") + r)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    limit_down = float((pc * (Decimal("1") - r)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    if limit_down < 0.01:
        limit_down = 0.01
    return (limit_up, limit_down)


def date_hm_to_ts(trade_date: int, hm: str) -> int:
    """Convert YYYYMMDD integer and 'HH:MM' string (UTC+8) to Unix seconds."""
    d = int(trade_date)
    year = d // 10000
    month = (d % 10000) // 100
    day = d % 100
    hour_s, min_s = hm.strip().split(":")
    dt_obj = datetime.datetime(year, month, day, int(hour_s), int(min_s), 0, tzinfo=TZ_CN)
    return int(dt_obj.timestamp())


def ts_to_date_hm(ts: int) -> tuple[int, str]:
    """Convert Unix seconds to (YYYYMMDD int, 'HH:MM' str) in UTC+8."""
    dt_obj = datetime.datetime.fromtimestamp(int(ts), tz=TZ_CN)
    trade_date = dt_obj.year * 10000 + dt_obj.month * 100 + dt_obj.day
    hm = f"{dt_obj.hour:02d}:{dt_obj.minute:02d}"
    return trade_date, hm


def _extract_hm(dt_obj: Any) -> str:
    """Extract 'HH:MM' string from datetime, Timestamp, time, Unix int, or str."""
    if isinstance(dt_obj, pd.Timestamp):
        # 统一按 A 股时区解释：tz-aware 时间先转 TZ_CN，避免 UTC 09:30 被当成本地 09:30。
        if dt_obj.tzinfo is not None:
            dt_obj = dt_obj.tz_convert(TZ_CN)
        return f"{dt_obj.hour:02d}:{dt_obj.minute:02d}"
    if isinstance(dt_obj, datetime.datetime):
        if dt_obj.tzinfo is not None:
            dt_obj = dt_obj.astimezone(TZ_CN)
        return f"{dt_obj.hour:02d}:{dt_obj.minute:02d}"
    if isinstance(dt_obj, datetime.time):
        if dt_obj.tzinfo is not None:
            ref = datetime.datetime.combine(datetime.date.today(), dt_obj).astimezone(TZ_CN)
            return f"{ref.hour:02d}:{ref.minute:02d}"
        return f"{dt_obj.hour:02d}:{dt_obj.minute:02d}"
    if isinstance(dt_obj, (int, float)) and not isinstance(dt_obj, bool):
        _, hm = ts_to_date_hm(int(dt_obj))
        return hm
    if isinstance(dt_obj, str):
        s = dt_obj.strip()
        if len(s) == 5 and s[2] == ":":
            return s
        ts = pd.Timestamp(s)
        if ts.tzinfo is not None:
            ts = ts.tz_convert(TZ_CN)
        return f"{ts.hour:02d}:{ts.minute:02d}"
    raise TypeError(f"Unsupported datetime object: {type(dt_obj)!r}")


def slot_from_dt(dt_obj: Any) -> str:
    """Map an AmazingData 60m bar timestamp to its session open slot.

    Open times map directly: 09:30, 10:30, 13:00, 14:00.
    Close-only times map gracefully: 11:30 -> 10:30, 15:00 -> 14:00.
    Intraday times inside a session bucket fall back to that session's open slot.
    """
    hm = _extract_hm(dt_obj)
    if hm in SLOT_CLOSE_MAP:
        return hm
    if hm in CLOSE_TO_OPEN_SLOT:
        return CLOSE_TO_OPEN_SLOT[hm]
    hour_s, min_s = hm.split(":")
    mins = int(hour_s) * 60 + int(min_s)
    if 9 * 60 + 30 <= mins < 10 * 60 + 30:
        return "09:30"
    if 10 * 60 + 30 <= mins <= 11 * 60 + 30:
        return "10:30"
    if 13 * 60 <= mins < 14 * 60:
        return "13:00"
    if 14 * 60 <= mins <= 15 * 60:
        return "14:00"
    raise ValueError(f"Time {hm!r} is outside A-share 60m trading sessions")


def bar_close_time(open_ts: int, tf: str = "60m") -> int:
    """Return the bar close timestamp (Unix seconds, UTC+8) for a bar opening at open_ts."""
    ts_int = int(open_ts)
    tf_norm = tf.lower().strip()
    if tf_norm in ("60m", "1h", "h1"):
        td, hm = ts_to_date_hm(ts_int)
        # AmazingData 也可能以收盘时刻打戳（10:30/11:30/14:00/15:00）。
        # 11:30 / 15:00 在开盘映射里不存在，必须显式识别为“这已经是收盘时间”。
        if hm in ("11:30", "15:00"):
            return ts_int
        close_hm = SLOT_CLOSE_MAP.get(hm)
        if close_hm is not None:
            return date_hm_to_ts(td, close_hm)
        return ts_int + 3600
    if tf_norm in ("30m", "m30"):
        return ts_int + 1800
    if tf_norm in ("15m", "m15"):
        return ts_int + 900
    if tf_norm in ("1d", "d", "day"):
        td, _ = ts_to_date_hm(ts_int)
        return date_hm_to_ts(td, "15:00")
    raise ValueError(f"Unsupported timeframe: {tf!r}")


def daily_closed_before(
    daily_df: pd.DataFrame,
    ref_close_ts: int,
    n: int | None = None,
) -> pd.DataFrame:
    """Return daily bars strictly closed at or before ref_close_ts (no lookahead)."""
    if daily_df is None or daily_df.empty:
        cols = list(daily_df.columns) if daily_df is not None else []
        return pd.DataFrame(columns=cols)
    closed = daily_df[daily_df["close_time"] <= int(ref_close_ts)]
    if closed.empty:
        return pd.DataFrame(columns=daily_df.columns)
    if not closed["close_time"].is_monotonic_increasing:
        closed = closed.sort_values("close_time")
    if n is not None:
        if n <= 0:
            return pd.DataFrame(columns=daily_df.columns)
        closed = closed.tail(n)
    return closed.reset_index(drop=True)


def _row_trade_date(row_val: Any, ts_val: Any) -> int:
    if row_val is not None and pd.notna(row_val):
        return int(row_val)
    if ts_val is not None and pd.notna(ts_val):
        td, _ = ts_to_date_hm(int(ts_val))
        return td
    raise ValueError("Cannot determine trade_date for relative label formatting")


def _row_close_hm(df: pd.DataFrame, idx: int) -> str:
    if "slot" in df.columns:
        slot_val = df["slot"].iloc[idx]
        if isinstance(slot_val, str) and slot_val.strip():
            s = slot_val.strip()
            return SLOT_CLOSE_MAP.get(s, s)
    if "close_time" in df.columns:
        ct = df["close_time"].iloc[idx]
        if pd.notna(ct):
            _, hm = ts_to_date_hm(int(ct))
            return hm
    if "time" in df.columns:
        t = df["time"].iloc[idx]
        if pd.notna(t):
            _, hm = ts_to_date_hm(int(t))
            return SLOT_CLOSE_MAP.get(hm, hm)
    return "15:00"


def format_relative_labels(
    df: pd.DataFrame,
    anchor_trade_date: int,
    trading_dates: list[int] | None = None,
) -> list[str]:
    """Format strictly anonymized relative bar labels with zero calendar dates.

    Examples: 'D-3 10:30', 'D0 15:00', 'D+1 10:30 跳空+1.4%'.
    A gap tag is appended whenever trade_date changes vs the previous row and
    |(open / prev_close) - 1| >= 0.3%.
    """
    if df is None or df.empty:
        return []

    anchor = int(anchor_trade_date)
    n = len(df)
    has_td = "trade_date" in df.columns
    has_time = "time" in df.columns
    has_ct = "close_time" in df.columns

    row_tds: list[int] = []
    for i in range(n):
        td_val = df["trade_date"].iloc[i] if has_td else None
        ts_val = (
            df["close_time"].iloc[i]
            if has_ct
            else (df["time"].iloc[i] if has_time else None)
        )
        row_tds.append(_row_trade_date(td_val, ts_val))

    if trading_dates:
        cal_dates = sorted({int(d) for d in trading_dates})
    else:
        cal_dates = sorted(set(row_tds) | {anchor})

    date_to_idx: dict[int, int] = {d: idx for idx, d in enumerate(cal_dates)}
    if anchor in date_to_idx:
        anchor_idx = date_to_idx[anchor]
    else:
        anchor_idx = max(0, bisect.bisect_right(cal_dates, anchor) - 1)

    def _day_offset(td: int) -> int:
        if td in date_to_idx:
            return date_to_idx[td] - anchor_idx
        # Fallback if a date is missing from supplied calendar list
        pos = bisect.bisect_left(cal_dates, td)
        if pos >= len(cal_dates):
            return len(cal_dates) - 1 - anchor_idx + 1
        return pos - anchor_idx

    has_open = "open" in df.columns
    has_close = "close" in df.columns
    labels: list[str] = []
    prev_td: int | None = None
    prev_close: float | None = None

    for i in range(n):
        td = row_tds[i]
        offset = _day_offset(td)
        day_tag = "D0" if offset == 0 else (f"D+{offset}" if offset > 0 else f"D{offset}")
        hm = _row_close_hm(df, i)
        label = f"{day_tag} {hm}"

        cur_open = float(df["open"].iloc[i]) if has_open and pd.notna(df["open"].iloc[i]) else 0.0
        if prev_td is not None and td != prev_td and prev_close is not None and prev_close > 0.0 and cur_open > 0.0:
            gap_pct = (cur_open / prev_close - 1.0) * 100.0
            if abs(gap_pct) >= 0.3:
                label = f"{label} 跳空{gap_pct:+.1f}%"

        labels.append(label)
        prev_td = td
        if has_close and pd.notna(df["close"].iloc[i]):
            prev_close = float(df["close"].iloc[i])
        else:
            prev_close = None

    return labels
