"""Thread-safe SQLite cache with dynamic point-in-time forward adjustment."""
from __future__ import annotations

import bisect
import logging
import math
import sqlite3
import threading
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .calendar import date_hm_to_ts
from .config import CACHE_DB, MAIN_INDICES, is_mainboard

_LOG = logging.getLogger(__name__)

_PRICE_COLS_DAILY = ("open", "high", "low", "close", "pre_close", "high_limited", "low_limited")


def _wilder_atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    if df.empty:
        return pd.Series(dtype=float)
    # 在有效价格序列上取前收，跨过停牌占位及其他无效行。
    cols = ["high", "low", "close"]
    if "open" in df.columns:
        cols.append("open")
    work = df[cols].apply(pd.to_numeric, errors="coerce").astype(float)
    valid = ((work > 0.0) & np.isfinite(work)).all(axis=1)
    h, l, c = (work.loc[valid, col] for col in ("high", "low", "close"))
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr = pd.Series(index=df.index, dtype=float)
    atr.loc[valid] = tr.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean().to_numpy()
    return atr.ffill()


def _ema(close: pd.Series, n: int = 20) -> pd.Series:
    if close.empty:
        return pd.Series(dtype=float)
    return close.ewm(span=n, adjust=False, min_periods=n).mean()


def _opt_float(val, default: float | None = None) -> float | None:
    if val is None:
        return default
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _positive_float_or_none(val) -> float | None:
    """Missing/non-positive/non-finite values are stored as SQL NULL, never 0.0/1.0 sentinels."""
    try:
        f = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) and f > 0.0 else None


def _opt_int(val, default: int | None = None) -> int | None:
    if val is None:
        return default
    try:
        f = float(val)
        if not math.isfinite(f):
            return default
        return int(f)
    except (TypeError, ValueError):
        return default


def _opt_str(val, default: str = "") -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return default
    return str(val).strip()


class AShareCache:
    """Thread-safe local SQLite storage for A-share market data."""

    def __init__(self, db_path: Path | str = CACHE_DB) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            timeout=30.0,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA temp_store=MEMORY;")
            self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS calendar (
                trade_date INTEGER PRIMARY KEY
            );

            CREATE TABLE IF NOT EXISTS stock_meta (
                code TEXT PRIMARY KEY,
                name TEXT,
                industry_code TEXT,
                industry_name TEXT,
                list_date INTEGER
            );

            CREATE TABLE IF NOT EXISTS daily_bars (
                code TEXT,
                trade_date INTEGER,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                volume REAL,
                amount REAL,
                adj_factor REAL,
                pre_close REAL,
                high_limited REAL,
                low_limited REAL,
                is_st INTEGER,
                is_suspended INTEGER,
                PRIMARY KEY (code, trade_date)
            );
            CREATE INDEX IF NOT EXISTS idx_daily_date ON daily_bars(trade_date);

            CREATE TABLE IF NOT EXISTS bars_60m (
                code TEXT,
                ts INTEGER,
                close_ts INTEGER,
                trade_date INTEGER,
                slot TEXT,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                volume REAL,
                amount REAL,
                PRIMARY KEY (code, ts)
            );
            CREATE INDEX IF NOT EXISTS idx_60m_code_date ON bars_60m(code, trade_date);

            CREATE TABLE IF NOT EXISTS index_daily (
                code TEXT,
                trade_date INTEGER,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                volume REAL,
                amount REAL,
                PRIMARY KEY (code, trade_date)
            );
            """
        )
        self._conn.commit()

    def __enter__(self) -> "AShareCache":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ---------- Upsert methods ----------

    def upsert_calendar(self, dates: Iterable[int]) -> int:
        rows = [(int(d),) for d in dates]
        if not rows:
            return 0
        with self._lock:
            self._conn.executemany(
                "INSERT OR REPLACE INTO calendar(trade_date) VALUES (?)",
                rows,
            )
            self._conn.commit()
        return len(rows)

    def upsert_stock_meta(self, data: pd.DataFrame | Iterable[dict]) -> int:
        if isinstance(data, pd.DataFrame):
            if data.empty:
                return 0
            records = data.to_dict("records")
        else:
            records = list(data)
        if not records:
            return 0
        rows = [
            (
                _opt_str(r.get("code")),
                _opt_str(r.get("name")),
                _opt_str(r.get("industry_code")),
                _opt_str(r.get("industry_name")),
                _opt_int(r.get("list_date"), 0),
            )
            for r in records
            if _opt_str(r.get("code"))
        ]
        if not rows:
            return 0
        with self._lock:
            self._conn.executemany(
                """
                INSERT OR REPLACE INTO stock_meta(code, name, industry_code, industry_name, list_date)
                VALUES (?, ?, ?, ?, ?)
                """,
                rows,
            )
            self._conn.commit()
        return len(rows)

    def upsert_daily_bars(self, df: pd.DataFrame | Iterable[dict]) -> int:
        if isinstance(df, pd.DataFrame):
            if df.empty:
                return 0
            records = df.to_dict("records")
        else:
            records = list(df)
        if not records:
            return 0
        rows = [
            (
                _opt_str(r.get("code")),
                _opt_int(r.get("trade_date"), 0),
                _opt_float(r.get("open"), 0.0),
                _opt_float(r.get("high"), 0.0),
                _opt_float(r.get("low"), 0.0),
                _opt_float(r.get("close"), 0.0),
                _opt_float(r.get("volume"), 0.0),
                _opt_float(r.get("amount"), 0.0),
                _positive_float_or_none(r.get("adj_factor")),
                _positive_float_or_none(r.get("pre_close")),
                _positive_float_or_none(r.get("high_limited")),
                _positive_float_or_none(r.get("low_limited")),
                # 未提供 is_st / is_suspended（None/NaN）时写 NULL，配合 ON CONFLICT
                # COALESCE 保留历史真实标记，绝不用默认 0 擦除。
                _opt_int(r.get("is_st"), None),
                _opt_int(r.get("is_suspended"), None),
            )
            for r in records
            if _opt_str(r.get("code")) and _opt_int(r.get("trade_date"), 0)
        ]
        if not rows:
            return 0
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO daily_bars(
                    code, trade_date, open, high, low, close, volume, amount,
                    adj_factor, pre_close, high_limited, low_limited, is_st, is_suspended
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(code, trade_date) DO UPDATE SET
                    open = excluded.open,
                    high = excluded.high,
                    low = excluded.low,
                    close = excluded.close,
                    volume = excluded.volume,
                    amount = excluded.amount,
                    adj_factor = COALESCE(excluded.adj_factor, daily_bars.adj_factor),
                    pre_close = COALESCE(excluded.pre_close, daily_bars.pre_close),
                    high_limited = COALESCE(excluded.high_limited, daily_bars.high_limited),
                    low_limited = COALESCE(excluded.low_limited, daily_bars.low_limited),
                    is_st = COALESCE(excluded.is_st, daily_bars.is_st),
                    is_suspended = COALESCE(excluded.is_suspended, daily_bars.is_suspended)
                """,
                rows,
            )
            self._conn.commit()
        return len(rows)

    def upsert_bars_60m(self, df: pd.DataFrame | Iterable[dict]) -> int:
        if isinstance(df, pd.DataFrame):
            if df.empty:
                return 0
            records = df.to_dict("records")
        else:
            records = list(df)
        if not records:
            return 0
        rows = [
            (
                _opt_str(r.get("code")),
                _opt_int(r.get("ts"), 0),
                _opt_int(r.get("close_ts"), 0),
                _opt_int(r.get("trade_date"), 0),
                _opt_str(r.get("slot")),
                _opt_float(r.get("open"), 0.0),
                _opt_float(r.get("high"), 0.0),
                _opt_float(r.get("low"), 0.0),
                _opt_float(r.get("close"), 0.0),
                _opt_float(r.get("volume"), 0.0),
                _opt_float(r.get("amount"), 0.0),
            )
            for r in records
            if _opt_str(r.get("code")) and _opt_int(r.get("ts"), 0)
        ]
        if not rows:
            return 0
        # 同一 (code, trade_date, slot) 只保留最后一条：AmazingData 偶发重复槽位，
        # 若直接按 (code, ts) 写入会留下同槽两根 K 线，污染 60m 序列与覆盖检查。
        dedup: dict[tuple[str, int, str], tuple] = {}
        for row in rows:
            dedup[(row[0], int(row[3]), str(row[4]))] = row
        rows = list(dedup.values())
        with self._lock:
            self._conn.executemany(
                "DELETE FROM bars_60m WHERE code = ? AND trade_date = ? AND slot = ?",
                list(dedup.keys()),
            )
            self._conn.executemany(
                """
                INSERT OR REPLACE INTO bars_60m(
                    code, ts, close_ts, trade_date, slot, open, high, low, close, volume, amount
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            self._conn.commit()
        return len(rows)

    def upsert_index_daily(self, df: pd.DataFrame | Iterable[dict]) -> int:
        if isinstance(df, pd.DataFrame):
            if df.empty:
                return 0
            records = df.to_dict("records")
        else:
            records = list(df)
        if not records:
            return 0
        rows = [
            (
                _opt_str(r.get("code")),
                _opt_int(r.get("trade_date"), 0),
                _opt_float(r.get("open"), 0.0),
                _opt_float(r.get("high"), 0.0),
                _opt_float(r.get("low"), 0.0),
                _opt_float(r.get("close"), 0.0),
                _opt_float(r.get("volume"), 0.0),
                _opt_float(r.get("amount"), 0.0),
            )
            for r in records
            if _opt_str(r.get("code")) and _opt_int(r.get("trade_date"), 0)
        ]
        if not rows:
            return 0
        with self._lock:
            self._conn.executemany(
                """
                INSERT OR REPLACE INTO index_daily(
                    code, trade_date, open, high, low, close, volume, amount
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            self._conn.commit()
        return len(rows)

    # ---------- Query helpers ----------

    def _query_df(self, sql: str, params: tuple = ()) -> pd.DataFrame:
        with self._lock:
            cur = self._conn.execute(sql, params)
            rows = cur.fetchall()
            cols = [desc[0] for desc in cur.description] if cur.description else []
        if not rows:
            return pd.DataFrame(columns=cols)
        return pd.DataFrame([tuple(r) for r in rows], columns=cols)

    def _valid_factor_history(self, code: str, as_of_date: int) -> list[tuple[int, float]]:
        """Valid positive finite factors at or before as_of_date, ascending."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT trade_date, adj_factor FROM daily_bars
                WHERE code = ? AND trade_date <= ? AND adj_factor IS NOT NULL AND adj_factor > 0
                ORDER BY trade_date ASC
                """,
                (code, int(as_of_date)),
            ).fetchall()
        history: list[tuple[int, float]] = []
        for r in rows:
            try:
                td = int(r[0])
                val = float(r[1])
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(val) and val > 0.0:
                history.append((td, val))
        return history

    def _resolve_anchor_factor(self, code: str, as_of_date: int) -> float:
        """Return the latest valid adj_factor <= as_of_date.

        Fail-closed: never silently substitutes 1.0 when the whole history has no
        valid positive finite factor, otherwise unadjusted prices would look legit.
        """
        history = self._valid_factor_history(code, as_of_date)
        if not history:
            raise ValueError(
                f"no valid adj_factor for {code} at or before {int(as_of_date)}")
        return history[-1][1]

    def _ratios_for_trade_dates(self, code: str, trade_dates, as_of_date: int) -> np.ndarray:
        """Forward-fill the last valid factor <= each row's trade_date, then scale to anchor.

        The anchor is always the latest valid factor <= ``as_of_date`` (no lookahead
        into the valuation basis). Rows later than ``as_of_date`` are scaled onto that
        basis using their own date's factor, which is required to compare prices across
        a split (e.g. forward-return horizons).
        """
        anchor = self._resolve_anchor_factor(code, as_of_date)
        tds: list[int] = []
        for raw_td in trade_dates:
            try:
                tds.append(int(raw_td))
            except (TypeError, ValueError, OverflowError):
                raise ValueError(f"invalid trade_date {raw_td!r} for {code}") from None
        fill_as_of = max([int(as_of_date)] + tds) if tds else int(as_of_date)
        history = self._valid_factor_history(code, fill_as_of)
        hist_dates = [td for td, _ in history]
        hist_vals = [val for _, val in history]
        ratios = np.empty(len(tds), dtype=float)
        for i, td in enumerate(tds):
            pos = bisect.bisect_right(hist_dates, td) - 1
            if pos < 0:
                raise ValueError(
                    f"no valid adj_factor for {code} on or before {td}")
            ratios[i] = hist_vals[pos] / anchor
        return ratios

    @staticmethod
    def _compute_adj_ratio(adj_series: pd.Series, anchor_factor: float) -> np.ndarray:
        if not math.isfinite(anchor_factor) or anchor_factor <= 0.0:
            return np.ones(len(adj_series), dtype=float)
        arr = pd.to_numeric(adj_series, errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(arr) & (arr > 0.0)
        # 缺失因子按 <= 当日的最后一个有效值前向填充（不默认 1.0）。
        last = np.nan
        filled = np.empty(len(arr), dtype=float)
        for i, ok in enumerate(valid):
            if ok:
                last = arr[i]
            filled[i] = last
        ratio = np.ones(len(arr), dtype=float)
        good = np.isfinite(filled) & (filled > 0.0)
        ratio[good] = filled[good] / anchor_factor
        return ratio

    # ---------- Public query methods ----------

    def get_trading_dates(
        self,
        start_date: int | None = None,
        end_date: int | None = None,
    ) -> list[int]:
        clauses: list[str] = []
        params: list[int] = []
        if start_date is not None:
            clauses.append("trade_date >= ?")
            params.append(int(start_date))
        if end_date is not None:
            clauses.append("trade_date <= ?")
            params.append(int(end_date))
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT trade_date FROM calendar{where} ORDER BY trade_date ASC"
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [int(r[0]) for r in rows]

    def get_stock_meta(self, code: str | None = None) -> dict | None | pd.DataFrame:
        if code is not None:
            with self._lock:
                row = self._conn.execute(
                    """
                    SELECT code, name, industry_code, industry_name, list_date
                    FROM stock_meta WHERE code = ?
                    """,
                    (code,),
                ).fetchone()
            return dict(row) if row is not None else None
        return self._query_df(
            """
            SELECT code, name, industry_code, industry_name, list_date
            FROM stock_meta ORDER BY code ASC
            """
        )

    def get_cross_section(self, trade_date: int) -> pd.DataFrame:
        return self._query_df(
            """
            SELECT
                d.code, d.trade_date, d.open, d.high, d.low, d.close,
                d.volume, d.amount, d.adj_factor, d.pre_close,
                d.high_limited, d.low_limited, d.is_st, d.is_suspended,
                m.name, m.industry_code, m.industry_name, m.list_date
            FROM daily_bars d
            LEFT JOIN stock_meta m ON d.code = m.code
            WHERE d.trade_date = ?
            ORDER BY d.code ASC
            """,
            (int(trade_date),),
        )

    def load_daily_adjusted(
        self,
        code: str,
        as_of_date: int,
        start_date: int | None = None,
        end_date: int | None = None,
    ) -> pd.DataFrame:
        """Load daily bars dynamically forward-adjusted to as_of_date.

        If end_date is omitted, defaults to as_of_date to prevent accidental lookahead.
        Passing an explicit end_date > as_of_date keeps those rows scaled onto the
        as_of_date basis (so historical rows <= as_of_date never change).
        """
        eff_end = int(end_date) if end_date is not None else int(as_of_date)
        clauses = ["code = ?", "trade_date <= ?"]
        params: list = [code, eff_end]
        if start_date is not None:
            clauses.append("trade_date >= ?")
            params.append(int(start_date))
        sql = f"""
            SELECT code, trade_date, open, high, low, close, volume, amount,
                   adj_factor, pre_close, high_limited, low_limited, is_st, is_suspended
            FROM daily_bars
            WHERE {' AND '.join(clauses)}
            ORDER BY trade_date ASC
        """
        df = self._query_df(sql, tuple(params))
        if df.empty:
            for col in ("time", "close_time", "tick_volume", "atr", "ema20"):
                df[col] = pd.Series(dtype=float)
            return df

        # 按每一行的 <= trade_date 前向填充有效因子（可回看到窗口起点之前的历史因子），
        # 整段窗口没有任何有效因子时 fail-closed 抛错，绝不默认 1.0。
        ratio = self._ratios_for_trade_dates(
            code, df["trade_date"].tolist(), int(as_of_date))
        for col in _PRICE_COLS_DAILY:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce") * ratio

        close_ts = [date_hm_to_ts(int(td), "15:00") for td in df["trade_date"]]
        df["time"] = close_ts
        df["close_time"] = close_ts
        df["tick_volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)
        df["atr"] = _wilder_atr(df, 14)
        df["ema20"] = _ema(df["close"], 20)
        return df.reset_index(drop=True)

    def load_60m_adjusted(
        self,
        code: str,
        as_of_date: int,
        start_date: int | None = None,
        end_date: int | None = None,
    ) -> pd.DataFrame:
        """Load 60m bars joined with daily metadata, forward-adjusted to as_of_date."""
        eff_end = int(end_date) if end_date is not None else int(as_of_date)
        clauses = ["b.code = ?", "b.trade_date <= ?"]
        params: list = [code, eff_end]
        if start_date is not None:
            clauses.append("b.trade_date >= ?")
            params.append(int(start_date))
        sql = f"""
            SELECT
                b.ts AS time,
                b.close_ts AS close_time,
                b.trade_date,
                b.slot,
                b.open, b.high, b.low, b.close,
                b.volume, b.amount,
                d.adj_factor, d.pre_close, d.high_limited, d.low_limited,
                COALESCE(d.is_st, 0) AS is_st,
                COALESCE(d.is_suspended, 0) AS is_suspended
            FROM bars_60m b
            LEFT JOIN daily_bars d
                ON b.code = d.code AND b.trade_date = d.trade_date
            WHERE {' AND '.join(clauses)}
            ORDER BY b.ts ASC
        """
        df = self._query_df(sql, tuple(params))
        if df.empty:
            for col in ("tick_volume", "atr", "ema20"):
                df[col] = pd.Series(dtype=float)
            return df

        # 与日线一致的逐行前向填充：窗口内缺失因子回看更早的有效因子；
        # 整段窗口无有效因子时 fail-closed。
        ratio = self._ratios_for_trade_dates(
            code, df["trade_date"].tolist(), int(as_of_date))
        for col in _PRICE_COLS_DAILY:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce") * ratio

        df["tick_volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)
        df["atr"] = _wilder_atr(df, 14)
        df["ema20"] = _ema(df["close"], 20)
        ordered = [
            "time", "close_time", "trade_date", "slot",
            "open", "high", "low", "close",
            "volume", "tick_volume", "amount",
            "pre_close", "high_limited", "low_limited",
            "is_st", "is_suspended", "atr", "ema20",
        ]
        return df[ordered].reset_index(drop=True)

    def get_stock_daily_window(
        self,
        code: str,
        end_date: int,
        n_days: int = 120,
    ) -> pd.DataFrame:
        """Load the most recent n_days daily bars <= end_date, adjusted to end_date."""
        if n_days <= 0:
            return pd.DataFrame()
        # Fetch extra history so EMA20 / Wilder ATR are warm on the returned window.
        fetch_limit = int(n_days) + 40
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT MIN(trade_date) FROM (
                    SELECT trade_date FROM daily_bars
                    WHERE code = ? AND trade_date <= ?
                    ORDER BY trade_date DESC
                    LIMIT ?
                )
                """,
                (code, int(end_date), fetch_limit),
            ).fetchone()
        if rows is None or rows[0] is None:
            return pd.DataFrame()
        df = self.load_daily_adjusted(
            code,
            as_of_date=int(end_date),
            start_date=int(rows[0]),
            end_date=int(end_date),
        )
        return df.tail(int(n_days)).reset_index(drop=True)

    def get_index_window(
        self,
        code: str,
        end_date: int,
        n_days: int = 120,
    ) -> pd.DataFrame:
        """Load the most recent n_days index daily bars <= end_date in ascending order."""
        if n_days <= 0:
            return pd.DataFrame()
        df = self._query_df(
            """
            SELECT code, trade_date, open, high, low, close, volume, amount
            FROM index_daily
            WHERE code = ? AND trade_date <= ?
            ORDER BY trade_date DESC
            LIMIT ?
            """,
            (code, int(end_date), int(n_days)),
        )
        if df.empty:
            _LOG.warning(
                "index window %s is empty at or before %s", code, int(end_date))
            return df
        out = df.iloc[::-1].reset_index(drop=True)
        last_td = int(out["trade_date"].iloc[-1])
        requested = int(end_date)
        if last_td < requested:
            behind = len(self.get_trading_dates(last_td + 1, requested))
            _LOG.warning(
                "index window %s is stale: latest trade_date %s < requested %s "
                "(%d trading day(s) behind)",
                code, last_td, requested, behind,
            )
        return out

    def get_industry_ranks(
        self,
        trade_date: int,
        lookback: int = 20,
    ) -> pd.DataFrame:
        """Rank industry indices by lookback-day return descending.

        Returns DataFrame with columns [code, name, ret_5d, ret_20d].
        """
        td = int(trade_date)
        need = max(int(lookback), 5) + 1
        main_set = set(MAIN_INDICES)

        with self._lock:
            code_rows = self._conn.execute(
                "SELECT DISTINCT code FROM index_daily ORDER BY code ASC"
            ).fetchall()
            name_rows = self._conn.execute(
                """
                SELECT DISTINCT industry_code, industry_name
                FROM stock_meta
                WHERE industry_code IS NOT NULL AND industry_code != ''
                """
            ).fetchall()

        name_map = {str(r[0]): str(r[1] or r[0]) for r in name_rows}
        ind_codes = [str(r[0]) for r in code_rows if str(r[0]) not in main_set]
        if not ind_codes:
            return pd.DataFrame(columns=["code", "name", "ret_5d", "ret_20d"])

        records: list[dict] = []
        stale: list[tuple[str, int]] = []
        for ic in ind_codes:
            win = self.get_index_window(ic, td, n_days=need)
            if win.empty:
                stale.append((ic, 0))
                continue
            last_td = int(win["trade_date"].iloc[-1])
            if last_td < td:
                stale.append((ic, last_td))
            closes = pd.to_numeric(win["close"], errors="coerce").to_numpy(dtype=float)
            last_c = closes[-1]
            ret_5d = np.nan
            ret_20d = np.nan
            if len(closes) >= 6 and np.isfinite(closes[-6]) and closes[-6] > 0 and np.isfinite(last_c):
                ret_5d = float(last_c / closes[-6] - 1.0)
            lb_idx = int(lookback) + 1
            if len(closes) >= lb_idx and np.isfinite(closes[-lb_idx]) and closes[-lb_idx] > 0 and np.isfinite(last_c):
                ret_20d = float(last_c / closes[-lb_idx] - 1.0)
            records.append(
                {
                    "code": ic,
                    "name": name_map.get(ic, ic),
                    "ret_5d": ret_5d,
                    "ret_20d": ret_20d,
                }
            )
        if not records:
            return pd.DataFrame(columns=["code", "name", "ret_5d", "ret_20d"])
        if stale:
            _LOG.warning(
                "industry ranks at %s use stale index data for %d/%d codes: %s",
                td, len(stale), len(ind_codes),
                ", ".join(f"{c}@{d or 'empty'}" for c, d in stale[:5]),
            )
        out = pd.DataFrame(records, columns=["code", "name", "ret_5d", "ret_20d"])
        return out.sort_values("ret_20d", ascending=False, na_position="last").reset_index(drop=True)

    def has_60m_coverage(
        self,
        code: str,
        begin_date: int,
        end_date: int,
        trading_dates: Iterable[int] | None = None,
    ) -> bool:
        """Return True iff every active day in [begin_date, end_date] has exactly 4 slots.

        Expected trading days come from the explicit ``trading_dates`` or, by
        default, from the ``calendar`` table (never from the possibly-incomplete
        ``daily_bars`` table).  Days confirmed as suspended (``is_suspended=1``)
        are excluded.  Every remaining day must have a daily status row AND
        exactly the four canonical 60m slots (09:30/10:30/13:00/14:00) with no
        duplicate or extra slot rows; otherwise the data is not trustworthy.
        """
        b = int(begin_date)
        e = int(end_date)
        if b > e:
            return False

        with self._lock:
            slot_rows = self._conn.execute(
                """
                SELECT trade_date, slot FROM bars_60m
                WHERE code = ? AND trade_date >= ? AND trade_date <= ?
                """,
                (code, b, e),
            ).fetchall()
            daily_status_rows = self._conn.execute(
                """
                SELECT trade_date, is_suspended FROM daily_bars
                WHERE code = ? AND trade_date >= ? AND trade_date <= ?
                ORDER BY trade_date ASC
                """,
                (code, b, e),
            ).fetchall()
            if trading_dates is None:
                # ``calendar`` is the authoritative trading-day denominator; a
                # stock's own daily_bars may legitimately miss days (suspensions).
                expected_source = self.get_trading_dates(b, e)
            else:
                expected_source = sorted({
                    int(d) for d in trading_dates if b <= int(d) <= e
                })

        # CSV/logs may legitimately carry NULL suspension flags; only an explicit
        # 1 is a confirmed suspension.  A missing row is NOT a suspension.
        daily_status: dict[int, int | None] = {}
        for r in daily_status_rows:
            try:
                day = int(r[0])
            except (TypeError, ValueError, OverflowError):
                continue
            raw_susp = r[1]
            daily_status[day] = None if raw_susp is None else int(raw_susp)

        slots_by_date: dict[int, list[str]] = {}
        for r in slot_rows:
            slots_by_date.setdefault(int(r[0]), []).append(str(r[1]))

        canonical = {"09:30", "10:30", "13:00", "14:00"}

        def _exact_day(day: int) -> bool:
            vals = slots_by_date.get(day, [])
            return len(vals) == 4 and set(vals) == canonical

        if not expected_source:
            return False
        expected = [
            int(d) for d in expected_source if daily_status.get(int(d)) != 1
        ]
        if not expected:
            # Every expected day is confirmed suspended -> nothing to fetch.
            return True
        for day in expected:
            if day not in daily_status:
                # A 60m day with no daily status row cannot be proven complete.
                return False
            if not _exact_day(day):
                return False
        return True

    def get_forward_daily_returns(
        self,
        code: str,
        as_of_date: int,
        horizons: tuple[int, ...] = (5, 10, 20),
    ) -> dict[str, float | int | None]:
        """Compute calendar-aligned forward adjusted-close returns from as_of_date.

        For horizon h the target is the exact trading date ``calendar[pos+h]``;
        a missing stock row on that date yields ``None`` (never shifts to the
        next available row). Also reports ``date_{h}d`` and ``max_maturity_date``.
        """
        as_of = int(as_of_date)
        hs = [int(h) for h in horizons]
        result: dict[str, float | int | None] = {}
        for h in hs:
            result[f"ret_{h}d"] = None
            result[f"date_{h}d"] = None
        result["max_maturity_date"] = None
        if not hs:
            return result

        cal = self.get_trading_dates()
        if not cal:
            with self._lock:
                rows = self._conn.execute(
                    """
                    SELECT DISTINCT trade_date FROM daily_bars
                    WHERE code = ? ORDER BY trade_date ASC
                    """,
                    (code,),
                ).fetchall()
            cal = [int(r[0]) for r in rows]
        if not cal:
            return result

        try:
            pos = cal.index(as_of)
        except ValueError:
            return result

        targets: list[int | None] = [
            cal[pos + h] if (h >= 0 and pos + h < len(cal)) else None for h in hs
        ]
        for h, td in zip(hs, targets):
            result[f"date_{h}d"] = td

        end = max([as_of] + [td for td in targets if td is not None])
        df = self.load_daily_adjusted(
            code,
            as_of_date=as_of,
            start_date=as_of,
            end_date=end,
        )
        if df.empty:
            return result

        closes: dict[int, float] = {}
        active: dict[int, bool] = {}
        for _, row in df.iterrows():
            try:
                td = int(row["trade_date"])
            except (TypeError, ValueError):
                continue
            close_val = _opt_float(row.get("close"))
            susp_val = _opt_int(row.get("is_suspended"), 0)
            try:
                suspended = bool(susp_val)
            except (TypeError, ValueError):
                suspended = True
            if close_val is not None:
                closes[td] = close_val
            active[td] = (not suspended) and close_val is not None and close_val > 0.0

        base = closes.get(as_of)
        if base is None or not np.isfinite(base) or base <= 0.0 or not active.get(as_of, False):
            return result

        for h, td in zip(hs, targets):
            if td is None or not active.get(td, False):
                continue
            close_h = closes.get(td)
            if close_h is None or not np.isfinite(close_h):
                continue
            result[f"ret_{h}d"] = float(close_h / base - 1.0)

        maturities = [
            int(result[f"date_{h}d"])
            for h in hs
            if result[f"ret_{h}d"] is not None and result[f"date_{h}d"] is not None
        ]
        result["max_maturity_date"] = max(maturities) if maturities else None
        return result

    def get_index_forward_returns_by_dates(
        self,
        index_code: str,
        as_of_date: int,
        target_dates: dict[int, int],
    ) -> dict[int, float | None]:
        """Benchmark return from as_of_date to each EXACT target date (never shifts)."""
        as_of = int(as_of_date)
        out: dict[int, float | None] = {int(h): None for h in target_dates}
        valid_targets = [int(td) for td in target_dates.values() if td is not None]
        if not valid_targets:
            return out
        end = max([as_of] + valid_targets)
        df = self._query_df(
            """
            SELECT trade_date, close FROM index_daily
            WHERE code = ? AND trade_date >= ? AND trade_date <= ?
            ORDER BY trade_date ASC
            """,
            (index_code, as_of, end),
        )
        if df.empty:
            return out
        closes: dict[int, float] = {}
        for td, c in zip(df["trade_date"], pd.to_numeric(df["close"], errors="coerce")):
            try:
                closed = int(td)
            except (TypeError, ValueError):
                continue
            if np.isfinite(c):
                closes[closed] = float(c)
        base = closes.get(as_of)
        if base is None or base <= 0.0:
            return out
        for h, td in target_dates.items():
            if td is None:
                continue
            close_h = closes.get(int(td))
            if close_h is None:
                continue
            out[int(h)] = float(close_h / base - 1.0)
        return out

    def stats(self) -> dict:
        """Return summary statistics of cached tables."""
        with self._lock:
            stock_codes = [
                str(r[0])
                for r in self._conn.execute("SELECT code FROM stock_meta").fetchall()
            ]
            daily_rows = int(self._conn.execute("SELECT COUNT(*) FROM daily_bars").fetchone()[0])
            bars_60m_rows = int(self._conn.execute("SELECT COUNT(*) FROM bars_60m").fetchone()[0])
            index_count = int(
                self._conn.execute("SELECT COUNT(DISTINCT code) FROM index_daily").fetchone()[0]
            )
            calendar_days = int(self._conn.execute("SELECT COUNT(*) FROM calendar").fetchone()[0])
            span = self._conn.execute(
                "SELECT MIN(trade_date), MAX(trade_date) FROM daily_bars"
            ).fetchone()
        return {
            "stock_count": len(stock_codes),
            "mainboard_count": sum(1 for c in stock_codes if is_mainboard(c)),
            "daily_rows": daily_rows,
            "bars_60m_rows": bars_60m_rows,
            "index_count": index_count,
            "calendar_days": calendar_days,
            "min_date": int(span[0]) if span and span[0] is not None else None,
            "max_date": int(span[1]) if span and span[1] is not None else None,
        }
