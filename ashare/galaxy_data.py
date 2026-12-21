"""Galaxy Securities AmazingData sync client and CLI.

IMPORTANT: Never call AmazingData login automatically on import. Use
GalaxyDataClient as a context manager only when live sync credentials are set
in AD_USERNAME, AD_PASSWORD, AD_HOST, AD_PORT.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import logging
import math
import numbers
import os
import random
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from .cache import AShareCache
from .calendar import (
    CLOSE_TO_OPEN_SLOT,
    bar_close_time,
    calc_limits,
    date_hm_to_ts,
    slot_from_dt,
    ts_to_date_hm,
)
from .config import (
    CACHE_DB,
    INFO_CACHE_DIR,
    LIMIT_RATE_MAIN,
    LIMIT_RATE_ST,
    MAIN_INDICES,
    TZ_CN,
    is_mainboard,
)

_LOG = logging.getLogger(__name__)
_LOGIN_LOCK = threading.Lock()


class FactorDataUnavailable(RuntimeError):
    """A requested code has no usable backward-adjustment factor series.

    Writing bars without a valid factor would make the read-side forward-fill
    reuse a stale factor on a new ex-dividend/ex-rights day, fabricating a fake
    price crash.  Fail closed instead of silently storing NULL.
    """


@contextlib.contextmanager
def _skip_trade_center_init(ad_mod: Any):
    """Bypass AmazingData's trade_center HTTP token init during data-only login.

    AmazingData>=1.1.x calls ``trade.init_cgst(username, password)`` unconditionally
    inside ``ad.login()``. That hits ``onequantcp.chinastock.com.cn:9443/gid/sdk/api/get-token``
    with a double-SHA256-hashed password (``tgid_common.init_cgst`` + ``GidHClient.get_key``)
    and logs spurious ``UA401`` errors (exposing ``user-id`` and hashed ``app-key``) on
    data-only tgw accounts, while ``BaseData`` / ``MarketData`` / ``InfoData`` never use
    ``trade_center``.
    """
    login_fn = getattr(ad_mod, "login", None)
    login_globals = getattr(login_fn, "__globals__", None)
    trade_mod = login_globals.get("trade") if isinstance(login_globals, dict) else None
    if trade_mod is None:
        trade_mod = sys.modules.get("AmazingData.trade_center.trade")

    orig_init_cgst = getattr(trade_mod, "init_cgst", None) if trade_mod is not None else None
    if trade_mod is None or not callable(orig_init_cgst):
        yield
        return

    with _LOGIN_LOCK:
        def _noop_init_cgst(*args: Any, **kwargs: Any) -> None:
            return None

        setattr(trade_mod, "init_cgst", _noop_init_cgst)
        try:
            yield
        finally:
            setattr(trade_mod, "init_cgst", orig_init_cgst)

# Well-known liquid main-board anchors preferred when stratified pilot sampling runs
_PREFERRED_PILOT_CODES: tuple[str, ...] = (
    "600519.SH", "601318.SH", "600036.SH", "600900.SH", "601899.SH",
    "600276.SH", "600030.SH", "601012.SH", "601166.SH", "600887.SH",
    "601398.SH", "600028.SH", "601857.SH", "600031.SH", "601668.SH",
    "600309.SH", "601088.SH", "600690.SH", "601888.SH", "600585.SH",
    "000858.SZ", "000333.SZ", "000001.SZ", "000002.SZ", "000651.SZ",
    "002415.SZ", "002594.SZ", "002475.SZ", "000568.SZ", "000725.SZ",
    "002371.SZ", "002352.SZ", "002230.SZ", "000063.SZ", "002027.SZ",
    "000338.SZ", "000792.SZ", "002714.SZ", "002142.SZ", "000425.SZ",
)


def _norm_local_path(path: Path | str) -> str:
    p = Path(path).resolve()
    p.mkdir(parents=True, exist_ok=True)
    return str(p).replace("\\", "/").rstrip("/") + "/"


def _norm_date_int(val: Any) -> int | None:
    """Normalize an AmazingData date field to a YYYYMMDD int.

    Correctly distinguishes 8-digit ``YYYYMMDD`` integers from 10-digit epoch
    seconds and 13-digit epoch milliseconds. Values such as ``None``/NaN/NaT or
    impossible calendar dates return ``None`` (fail-closed).
    """
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (datetime.datetime, pd.Timestamp)):
        if pd.isna(val):
            return None
        ts = val
        if ts.tzinfo is not None:
            ts = ts.tz_convert(TZ_CN) if isinstance(ts, pd.Timestamp) else ts.astimezone(TZ_CN)
        return ts.year * 10000 + ts.month * 100 + ts.day
    if isinstance(val, datetime.date):
        return val.year * 10000 + val.month * 100 + val.day

    def _from_digits(digits: str) -> int | None:
        if len(digits) == 8:
            d = int(digits)
            y, m, dd = d // 10000, (d // 100) % 100, d % 100
            try:
                datetime.date(y, m, dd)
            except ValueError:
                return None
            return d
        if len(digits) in (10, 13):
            try:
                raw = int(digits)
            except ValueError:
                return None
            secs = raw / 1000.0 if len(digits) == 13 else float(raw)
            try:
                dt_obj = datetime.datetime.fromtimestamp(secs, tz=TZ_CN)
            except (OverflowError, OSError, ValueError):
                return None
            return dt_obj.year * 10000 + dt_obj.month * 100 + dt_obj.day
        return None

    if isinstance(val, numbers.Integral):
        return _from_digits(str(int(val)))
    if isinstance(val, numbers.Real):
        f = float(val)
        if not math.isfinite(f) or f != int(f):
            return None
        return _from_digits(str(int(f)))

    s = str(val).strip()
    if not s or s.lower() in ("nan", "none", "nat"):
        return None
    if s.isdigit():
        normalized = _from_digits(s)
        if normalized is not None or len(s) in (8, 10, 13):
            return normalized
    # Numeric floats rendered as strings, e.g. "1704153600.0".
    try:
        f = float(s)
    except (TypeError, ValueError):
        f = None
    if f is not None and math.isfinite(f) and f == int(f):
        normalized = _from_digits(str(int(f)))
        if normalized is not None:
            return normalized
    try:
        ts = pd.Timestamp(s)
        if pd.isna(ts):
            return None
        if ts.tzinfo is not None:
            ts = ts.tz_convert(TZ_CN)
        return ts.year * 10000 + ts.month * 100 + ts.day
    except Exception:
        return None


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _extract_kline_df(kline_obj: Any, code: str) -> pd.DataFrame:
    if kline_obj is None:
        return pd.DataFrame()
    if isinstance(kline_obj, dict):
        df = kline_obj.get(code)
    elif isinstance(kline_obj, pd.DataFrame):
        df = kline_obj
    else:
        return pd.DataFrame()
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    out.columns = [str(c).lower() for c in out.columns]
    if "kline_time" not in out.columns:
        out["kline_time"] = out.index
    return out.reset_index(drop=True)


def normalize_60m_timestamps(dt_values: list[Any]) -> list[tuple[int, int, int, str]]:
    """Normalize a stock's 60m bar timestamps into (open_ts, close_ts, trade_date, open_slot).

    AmazingData 60m bars can be stamped either at bar open (09:30, 10:30, 13:00, 14:00)
    or bar close (10:30, 11:30, 14:00, 15:00). Inspecting the full series resolves the
    10:30 / 14:00 ambiguity cleanly.
    """
    parsed: list[tuple[int, str]] = []
    hms: set[str] = set()
    for val in dt_values:
        if isinstance(val, (datetime.datetime, pd.Timestamp)):
            td = val.year * 10000 + val.month * 100 + val.day
            hm = f"{val.hour:02d}:{val.minute:02d}"
        elif isinstance(val, (int, float)) and not isinstance(val, bool):
            td, hm = ts_to_date_hm(int(val))
        else:
            ts = pd.Timestamp(val)
            td = ts.year * 10000 + ts.month * 100 + ts.day
            hm = f"{ts.hour:02d}:{ts.minute:02d}"
        parsed.append((td, hm))
        hms.add(hm)

    uses_close_stamp = bool(hms & {"11:30", "15:00"}) and not bool(hms & {"09:30", "13:00"})
    out: list[tuple[int, int, int, str]] = []
    for td, hm in parsed:
        if uses_close_stamp:
            open_slot = CLOSE_TO_OPEN_SLOT.get(hm, slot_from_dt(hm))
            open_ts = date_hm_to_ts(td, open_slot)
            close_ts = date_hm_to_ts(td, hm) if hm in CLOSE_TO_OPEN_SLOT else bar_close_time(open_ts, "60m")
        else:
            open_slot = slot_from_dt(hm)
            open_ts = date_hm_to_ts(td, open_slot)
            close_ts = bar_close_time(open_ts, "60m")
        out.append((open_ts, close_ts, td, open_slot))
    return out


def select_pilot_codes(
    cache: AShareCache,
    n_target: int = 80,
    seed: int = 42,
) -> list[str]:
    """Deterministically select stratified main-board stocks across Shenwan L1 industries."""
    meta = cache.get_stock_meta()
    if meta is None or isinstance(meta, dict) or meta.empty:
        return []

    df = meta[meta["code"].map(is_mainboard)].copy()
    if df.empty:
        return []

    # Prefer non-ST names if enough exist
    non_st = df[~df["name"].fillna("").str.upper().str.contains("ST", na=False)]
    pool = non_st if len(non_st) >= min(n_target, len(df)) else df

    rng = random.Random(int(seed))
    preferred_rank = {c: idx for idx, c in enumerate(_PREFERRED_PILOT_CODES)}

    by_ind: dict[str, list[str]] = defaultdict(list)
    for _, row in pool.iterrows():
        ind = str(row["industry_code"] or row["industry_name"] or "__UNKNOWN__")
        by_ind[ind].append(str(row["code"]))

    # Order within each industry: preferred active anchors first, then seeded shuffle
    buckets: dict[str, list[str]] = {}
    for ind in sorted(by_ind.keys()):
        codes = sorted(by_ind[ind])
        pref = sorted(
            [c for c in codes if c in preferred_rank],
            key=lambda c: preferred_rank[c],
        )
        rest = [c for c in codes if c not in preferred_rank]
        rng.shuffle(rest)
        buckets[ind] = pref + rest

    ind_order = sorted(buckets.keys())
    selected: list[str] = []
    round_idx = 0
    while len(selected) < n_target:
        added = 0
        for ind in ind_order:
            lst = buckets[ind]
            if round_idx < len(lst):
                selected.append(lst[round_idx])
                added += 1
                if len(selected) >= n_target:
                    break
        if added == 0:
            break
        round_idx += 1
    return sorted(selected)


class GalaxyDataClient:
    """Single-session context manager wrapping AmazingData APIs."""

    def __init__(
        self,
        *,
        local_info_dir: Path | str = INFO_CACHE_DIR,
        is_local: bool = True,
    ) -> None:
        self.local_info_dir = Path(local_info_dir)
        self.is_local = bool(is_local)
        self._ad: Any = None
        self._username: str | None = None
        self._base: Any = None
        self._market: Any = None
        self._info: Any = None
        self._calendar: list[int] = []
        self._sw_l1_codes: list[str] = []
        self._factor_cache: dict[str, pd.Series] = {}

    def __enter__(self) -> "GalaxyDataClient":
        required = ("AD_USERNAME", "AD_PASSWORD", "AD_HOST", "AD_PORT")
        missing = [k for k in required if not os.environ.get(k)]
        if missing:
            raise RuntimeError(f"Missing AmazingData environment variables: {', '.join(missing)}")

        import AmazingData as ad  # Local import so tests never touch AmazingData login

        username = os.environ["AD_USERNAME"]
        password = os.environ["AD_PASSWORD"]
        host = os.environ["AD_HOST"]
        port = int(os.environ["AD_PORT"])

        _LOG.info("Connecting to AmazingData service")
        with _skip_trade_center_init(ad):
            ad.login(username=username, password=password, host=host, port=port)
        self._ad = ad
        self._username = username
        self._base = ad.BaseData()
        raw_cal = self._base.get_calendar()
        self._calendar = sorted({d for x in raw_cal if (d := _norm_date_int(x)) is not None})
        self._market = ad.MarketData(self._calendar)
        self._info = ad.InfoData()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._ad is not None and self._username is not None:
            try:
                self._ad.logout(self._username)
            except Exception as exc:
                _LOG.warning("AmazingData logout error: %s", type(exc).__name__)
        self._username = None
        self._base = None
        self._market = None
        self._info = None
        self._ad = None

    def sync_calendar(self, cache: AShareCache) -> int:
        raw_cal = self._base.get_calendar()
        dates = sorted({d for x in raw_cal if (d := _norm_date_int(x)) is not None})
        self._calendar = dates
        return cache.upsert_calendar(dates)

    def _fetch_industry_map(
        self,
        local_path: str,
    ) -> tuple[dict[str, tuple[str, str]], list[str]]:
        """Map stock_code -> (sw_l1_index_code, sw_l1_name) with graceful fallback."""
        ind_map: dict[str, tuple[str, str]] = {}
        l1_codes: list[str] = []
        try:
            ind_info_raw = self._info.get_industry_base_info(
                local_path=local_path,
                is_local=self.is_local,
            )
            if isinstance(ind_info_raw, dict):
                frames = [v for v in ind_info_raw.values() if isinstance(v, pd.DataFrame) and not v.empty]
                ind_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
            elif isinstance(ind_info_raw, pd.DataFrame):
                ind_df = ind_info_raw.copy()
            else:
                ind_df = pd.DataFrame()

            if ind_df.empty:
                return ind_map, l1_codes

            cols = {str(c).upper(): c for c in ind_df.columns}
            code_col = cols.get("INDEX_CODE")
            lvl_col = cols.get("LEVEL_TYPE")
            name_col = cols.get("LEVEL1_NAME") or cols.get("INDUSTRY_NAME")
            if not code_col:
                return ind_map, l1_codes

            if lvl_col:
                sub = ind_df[pd.to_numeric(ind_df[lvl_col], errors="coerce") == 1]
                if not sub.empty:
                    ind_df = sub

            ind_names: dict[str, str] = {}
            for _, row in ind_df.iterrows():
                ic = str(row[code_col]).strip()
                if not ic:
                    continue
                nm = str(row[name_col]).strip() if name_col and pd.notna(row[name_col]) else ic
                ind_names[ic] = nm
            l1_codes = sorted(ind_names.keys())
            if not l1_codes:
                return ind_map, l1_codes

            const_raw = self._info.get_industry_constituent(
                l1_codes,
                local_path=local_path,
                is_local=self.is_local,
            )
            if (not isinstance(const_raw, dict) or not const_raw) and self.is_local:
                const_raw = self._info.get_industry_constituent(
                    l1_codes,
                    local_path=local_path,
                    is_local=False,
                )
            if not isinstance(const_raw, dict):
                return ind_map, l1_codes

            for ic in l1_codes:
                cdf = const_raw.get(ic)
                if cdf is None or cdf.empty:
                    continue
                ccols = {str(c).upper(): c for c in cdf.columns}
                con_col = ccols.get("CON_CODE")
                out_col = ccols.get("OUTDATE")
                nm_col = ccols.get("INDEX_NAME")
                if not con_col:
                    continue
                for _, row in cdf.iterrows():
                    sc = str(row[con_col]).strip().upper()
                    if not sc:
                        continue
                    out_val = row[out_col] if out_col else None
                    is_active = out_val is None or (isinstance(out_val, float) and math.isnan(out_val)) or not str(out_val).strip()
                    if sc in ind_map and not is_active:
                        continue
                    nm = ind_names.get(ic, ic)
                    if nm_col and pd.notna(row[nm_col]):
                        nm = str(row[nm_col]).strip() or nm
                    ind_map[sc] = (ic, nm)
        except Exception as exc:
            _LOG.warning("Shenwan L1 industry mapping unavailable: %s", type(exc).__name__)
        return ind_map, l1_codes

    def sync_universe_meta(
        self,
        cache: AShareCache,
        local_info_dir: Path | str = INFO_CACHE_DIR,
    ) -> list[str]:
        local_path = _norm_local_path(local_info_dir)
        all_codes = self._base.get_code_list(security_type="EXTRA_STOCK_A_SH_SZ")
        main_codes = sorted({str(c).strip().upper() for c in all_codes if is_mainboard(str(c))})

        name_map: dict[str, str] = {}
        try:
            code_info = self._base.get_code_info(security_type="EXTRA_STOCK_A_SH_SZ")
            if isinstance(code_info, pd.DataFrame) and not code_info.empty:
                sym_col = next((c for c in code_info.columns if str(c).lower() in ("symbol", "name", "security_name")), None)
                if sym_col is not None:
                    code_col = next((c for c in code_info.columns if str(c).lower() in ("code", "market_code")), None)
                    if code_col is not None:
                        for _, row in code_info.iterrows():
                            name_map[str(row[code_col]).strip().upper()] = str(row[sym_col]).strip()
                    else:
                        for idx, row in code_info.iterrows():
                            name_map[str(idx).strip().upper()] = str(row[sym_col]).strip()
        except Exception as exc:
            _LOG.warning("get_code_info unavailable: %s", type(exc).__name__)

        list_date_map: dict[str, int] = {}
        try:
            for i in range(0, len(main_codes), 500):
                batch = main_codes[i : i + 500]
                basic = self._info.get_stock_basic(batch)
                if isinstance(basic, pd.DataFrame) and not basic.empty:
                    bcols = {str(c).upper(): c for c in basic.columns}
                    mc = bcols.get("MARKET_CODE")
                    ld = bcols.get("LISTDATE")
                    sn = bcols.get("SECURITY_NAME")
                    for _, row in basic.iterrows():
                        sc = str(row[mc]).strip().upper() if mc else ""
                        if not sc:
                            continue
                        if ld:
                            d_int = _norm_date_int(row[ld])
                            if d_int:
                                list_date_map[sc] = d_int
                        if sn and sc not in name_map and pd.notna(row[sn]):
                            name_map[sc] = str(row[sn]).strip()
        except Exception as exc:
            _LOG.warning("get_stock_basic unavailable: %s", type(exc).__name__)

        ind_map, l1_codes = self._fetch_industry_map(local_path)
        self._sw_l1_codes = l1_codes

        records = [
            {
                "code": code,
                "name": name_map.get(code, ""),
                "industry_code": ind_map.get(code, ("", ""))[0],
                "industry_name": ind_map.get(code, ("", ""))[1],
                "list_date": list_date_map.get(code, 0),
            }
            for code in main_codes
        ]
        cache.upsert_stock_meta(records)
        return main_codes

    def sync_indices(
        self,
        cache: AShareCache,
        begin_date: int,
        end_date: int,
        include_industries: bool = True,
    ) -> dict[str, int]:
        period_day = self._ad.constant.Period.day.value
        total_rows = 0
        main_count = 0
        ind_count = 0

        kline_dict = self._market.query_kline(
            MAIN_INDICES,
            begin_date=int(begin_date),
            end_date=int(end_date),
            period=period_day,
        )
        rows: list[dict] = []
        for code in MAIN_INDICES:
            df = _extract_kline_df(kline_dict, code)
            if df.empty:
                continue
            main_count += 1
            for _, r in df.iterrows():
                td = _norm_date_int(r.get("kline_time"))
                if not td:
                    continue
                rows.append(
                    {
                        "code": code,
                        "trade_date": td,
                        "open": _safe_float(r.get("open")),
                        "high": _safe_float(r.get("high")),
                        "low": _safe_float(r.get("low")),
                        "close": _safe_float(r.get("close")),
                        "volume": _safe_float(r.get("volume")),
                        "amount": _safe_float(r.get("amount")),
                    }
                )
        total_rows += cache.upsert_index_daily(rows)

        if include_industries:
            ind_codes = list(self._sw_l1_codes)
            if not ind_codes:
                meta = cache.get_stock_meta()
                if isinstance(meta, pd.DataFrame) and not meta.empty:
                    ind_codes = sorted({str(x) for x in meta["industry_code"].dropna() if str(x).strip()})
            if ind_codes:
                local_path = _norm_local_path(self.local_info_dir)
                try:
                    ind_daily = self._info.get_industry_daily(
                        ind_codes,
                        local_path=local_path,
                        is_local=self.is_local,
                        begin_date=int(begin_date),
                        end_date=int(end_date),
                    )
                    if isinstance(ind_daily, dict):
                        ind_rows: list[dict] = []
                        for ic, idf in ind_daily.items():
                            if idf is None or idf.empty:
                                continue
                            ind_count += 1
                            icols = {str(c).upper(): c for c in idf.columns}
                            td_col = icols.get("TRADE_DATE")
                            for idx, r in idf.iterrows():
                                td = _norm_date_int(r[td_col] if td_col else idx)
                                if not td or td < int(begin_date) or td > int(end_date):
                                    continue
                                ind_rows.append(
                                    {
                                        "code": str(ic).strip(),
                                        "trade_date": td,
                                        "open": _safe_float(r[icols["OPEN"]]) if "OPEN" in icols else 0.0,
                                        "high": _safe_float(r[icols["HIGH"]]) if "HIGH" in icols else 0.0,
                                        "low": _safe_float(r[icols["LOW"]]) if "LOW" in icols else 0.0,
                                        "close": _safe_float(r[icols["CLOSE"]]) if "CLOSE" in icols else 0.0,
                                        "volume": _safe_float(r[icols["VOLUME"]]) if "VOLUME" in icols else 0.0,
                                        "amount": _safe_float(r[icols["AMOUNT"]]) if "AMOUNT" in icols else 0.0,
                                    }
                                )
                        total_rows += cache.upsert_index_daily(ind_rows)
                except Exception as exc:
                    _LOG.warning("Industry daily sync unavailable: %s", type(exc).__name__)

        return {
            "main_indices": main_count,
            "industry_indices": ind_count,
            "rows": total_rows,
        }

    def _get_factors_for_batch(self, batch: list[str], local_path: str) -> dict[str, dict[int, float]]:
        missing = [c for c in batch if c not in self._factor_cache]
        if missing:
            try:
                raw = self._base.get_backward_factor(
                    missing,
                    local_path=local_path,
                    is_local=self.is_local,
                )
                if isinstance(raw, pd.DataFrame) and not raw.empty:
                    idx_dates = [_norm_date_int(x) for x in raw.index]
                    for code in missing:
                        if code in raw.columns:
                            s = pd.Series(raw[code].values, index=idx_dates)
                            self._factor_cache[code] = s
                elif isinstance(raw, dict):
                    for code, obj in raw.items():
                        if isinstance(obj, pd.Series) and not obj.empty:
                            idx_dates = [_norm_date_int(x) for x in obj.index]
                            self._factor_cache[str(code)] = pd.Series(obj.values, index=idx_dates)
                        elif isinstance(obj, pd.DataFrame) and not obj.empty:
                            idx_dates = [_norm_date_int(x) for x in obj.index]
                            self._factor_cache[str(code)] = pd.Series(obj.iloc[:, 0].values, index=idx_dates)
            except Exception as exc:
                # 绝不能被吞掉：静默缺失因子会让 sync_daily_bars 用 1.0 覆盖旧因子。
                _LOG.error(
                    "get_backward_factor unavailable (%s); aborting factor sync",
                    type(exc).__name__,
                    exc_info=True,
                )
                raise

        out: dict[str, dict[int, float]] = {}
        blocked: list[str] = []
        for code in batch:
            s = self._factor_cache.get(code)
            if s is None or s.empty:
                blocked.append(code)
                continue
            mapping: dict[int, float] = {}
            for k, v in s.items():
                if k is None:
                    continue
                try:
                    td = int(k)
                except (TypeError, ValueError, OverflowError):
                    continue
                fv = _safe_float(v, 0.0)
                if fv > 0.0 and math.isfinite(fv):
                    mapping[td] = fv
            if not mapping:
                # 空列 / 全 NaN / 全 <=0 同样无法证明复权因子有效，必须阻断。
                blocked.append(code)
                continue
            out[code] = mapping
        if blocked:
            msg = (
                "get_backward_factor returned no non-empty positive finite factor "
                "series for: " + ", ".join(blocked)
            )
            _LOG.error("%s; refusing to write daily bars without factors", msg)
            raise FactorDataUnavailable(msg)
        return out

    def _get_status_for_batch(
        self,
        batch: list[str],
        begin_date: int,
        end_date: int,
        local_path: str,
    ) -> dict[tuple[str, int], dict[str, Any]]:
        status_map: dict[tuple[str, int], dict[str, Any]] = {}
        try:
            sdf = self._info.get_history_stock_status(
                batch,
                local_path=local_path,
                is_local=self.is_local,
                begin_date=int(begin_date),
                end_date=int(end_date),
            )
            if isinstance(sdf, dict):
                frames = [v for v in sdf.values() if isinstance(v, pd.DataFrame) and not v.empty]
                sdf = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
            if not isinstance(sdf, pd.DataFrame) or sdf.empty:
                return status_map
            cols = {str(c).upper(): c for c in sdf.columns}
            mc = cols.get("MARKET_CODE")
            td_col = cols.get("TRADE_DATE")
            if not mc or not td_col:
                return status_map
            for _, row in sdf.iterrows():
                sc = str(row[mc]).strip().upper()
                td = _norm_date_int(row[td_col])
                if not sc or not td:
                    continue
                st_raw = row[cols["IS_ST_SEC"]] if "IS_ST_SEC" in cols else 0
                susp_raw = row[cols["IS_SUSP_SEC"]] if "IS_SUSP_SEC" in cols else 0
                status_map[(sc, td)] = {
                    "pre_close": _safe_float(row[cols["PRECLOSE"]], 0.0) if "PRECLOSE" in cols else 0.0,
                    "high_limited": _safe_float(row[cols["HIGH_LIMITED"]], 0.0) if "HIGH_LIMITED" in cols else 0.0,
                    "low_limited": _safe_float(row[cols["LOW_LIMITED"]], 0.0) if "LOW_LIMITED" in cols else 0.0,
                    "is_st": 1 if str(st_raw).strip() in ("1", "1.0", "True", "true") else 0,
                    "is_suspended": 1 if str(susp_raw).strip() in ("1", "1.0", "True", "true") else 0,
                }
        except Exception as exc:
            _LOG.warning("get_history_stock_status unavailable: %s", type(exc).__name__)
        return status_map

    def sync_daily_bars(
        self,
        cache: AShareCache,
        codes: list[str],
        begin_date: int,
        end_date: int,
        batch_size: int = 80,
    ) -> int:
        period_day = self._ad.constant.Period.day.value
        local_path = _norm_local_path(self.local_info_dir)

        total_rows = 0
        for i in range(0, len(codes), max(1, int(batch_size))):
            batch = list(codes[i : i + max(1, int(batch_size))])
            kline_dict = self._market.query_kline(
                batch,
                begin_date=int(begin_date),
                end_date=int(end_date),
                period=period_day,
            )
            # 只对真正有 K 线的代码要求因子；无行情的代码本来就不会写库。
            data_codes = [
                code for code in batch
                if not _extract_kline_df(kline_dict, code).empty
            ]
            if not data_codes:
                continue
            factor_maps = self._get_factors_for_batch(data_codes, local_path)
            status_map = self._get_status_for_batch(data_codes, begin_date, end_date, local_path)

            records: list[dict] = []
            for code in data_codes:
                df = _extract_kline_df(kline_dict, code)
                fmap = factor_maps.get(code, {})
                if not fmap:
                    raise FactorDataUnavailable(
                        f"no valid backward factor series for {code}")
                sorted_fdates = sorted(fmap.keys())

                # Sort ascending by trade_date so pre_close fallback works cleanly
                parsed_rows: list[tuple[int, dict]] = []
                for _, r in df.iterrows():
                    td = _norm_date_int(r.get("kline_time"))
                    if td is not None:
                        parsed_rows.append((td, r))
                parsed_rows.sort(key=lambda x: x[0])

                # 逐行前向填充因子；若某交易日之前没有任何有效因子，直接在
                # 落库前阻断（绝不写 NULL 或伪造 1.0）。
                last_factor: float | None = None
                f_ptr = 0
                for td, r in parsed_rows:
                    while f_ptr < len(sorted_fdates) and sorted_fdates[f_ptr] <= td:
                        last_factor = fmap[sorted_fdates[f_ptr]]
                        f_ptr += 1
                    if last_factor is None:
                        # 没有 <= 该交易日的有效因子时绝不写 NULL：读取端会前向
                        # 填充旧因子，在新除权日制造假暴跌。整批阻断、不落库。
                        raise FactorDataUnavailable(
                            f"no valid adj_factor on or before {td} for {code}")

                    o = _safe_float(r.get("open"))
                    h = _safe_float(r.get("high"))
                    l = _safe_float(r.get("low"))
                    c = _safe_float(r.get("close"))
                    vol = _safe_float(r.get("volume"))
                    amt = _safe_float(r.get("amount"))

                    st_info = status_map.get((code, td))
                    if st_info:
                        # 历史状态缺 pre_close -> NULL，绝不回退上一根/当前名伪造。
                        raw_pre_close = st_info["pre_close"]
                        pre_close = raw_pre_close if raw_pre_close > 0 else None
                        is_st = st_info["is_st"]
                        is_susp = st_info["is_suspended"]
                        hi_lim = st_info["high_limited"] if st_info["high_limited"] > 0 else None
                        lo_lim = st_info["low_limited"] if st_info["low_limited"] > 0 else None
                    else:
                        # 历史状态整段缺失：不回退当前 stock_meta.name 判 ST，
                        # 也不伪造过期 pre_close（缺值存 None）。is_st 同样写 None，
                        # 让 upsert 的 COALESCE 保留历史真实 ST=1，绝不用 0 擦除。
                        pre_close = None
                        is_st = None
                        is_susp = 1 if vol <= 0.0 else 0
                        hi_lim, lo_lim = None, None

                    if pre_close is not None and (hi_lim is None or lo_lim is None):
                        lim_rate = LIMIT_RATE_ST if is_st else LIMIT_RATE_MAIN
                        hi_lim, lo_lim = calc_limits(pre_close, rate=lim_rate)

                    records.append(
                        {
                            "code": code,
                            "trade_date": td,
                            "open": o,
                            "high": h,
                            "low": l,
                            "close": c,
                            "volume": vol,
                            "amount": amt,
                            "adj_factor": last_factor,
                            "pre_close": pre_close,
                            "high_limited": hi_lim,
                            "low_limited": lo_lim,
                            "is_st": is_st,
                            "is_suspended": is_susp,
                        }
                    )

            total_rows += cache.upsert_daily_bars(records)
        return total_rows

    def select_pilot_codes(
        self,
        cache: AShareCache,
        n_target: int = 80,
        seed: int = 42,
    ) -> list[str]:
        return select_pilot_codes(cache, n_target=n_target, seed=seed)

    def ensure_60m_bars(
        self,
        cache: AShareCache,
        code: str,
        begin_date: int,
        end_date: int,
    ) -> int:
        if cache.has_60m_coverage(code, begin_date, end_date):
            return 0
        period_60m = self._ad.constant.Period.min60.value
        kline_dict = self._market.query_kline(
            [code],
            begin_date=int(begin_date),
            end_date=int(end_date),
            period=period_60m,
        )
        df = _extract_kline_df(kline_dict, code)
        if df.empty:
            raise RuntimeError(
                f"no 60m bars returned for {code} "
                f"({int(begin_date)}..{int(end_date)})"
            )
        stamps = normalize_60m_timestamps(list(df["kline_time"].values))
        records: list[dict] = []
        for idx, (open_ts, close_ts, td, slot) in enumerate(stamps):
            row = df.iloc[idx]
            records.append(
                {
                    "code": code,
                    "ts": open_ts,
                    "close_ts": close_ts,
                    "trade_date": td,
                    "slot": slot,
                    "open": _safe_float(row.get("open")),
                    "high": _safe_float(row.get("high")),
                    "low": _safe_float(row.get("low")),
                    "close": _safe_float(row.get("close")),
                    "volume": _safe_float(row.get("volume")),
                    "amount": _safe_float(row.get("amount")),
                }
            )
        written = cache.upsert_bars_60m(records)
        # 拉取后复核：写入成功不代表每天 4 个规范时段齐全，残缺数据必须 fail-closed。
        if not cache.has_60m_coverage(code, begin_date, end_date):
            raise RuntimeError(
                f"60m coverage still incomplete for {code} after sync "
                f"({int(begin_date)}..{int(end_date)})"
            )
        return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sync A-share data from Galaxy AmazingData")
    parser.add_argument("--mode", choices=("pilot", "full"), required=True)
    parser.add_argument("--start", type=int, default=20210101)
    parser.add_argument("--end", type=int, default=20261221)
    parser.add_argument("--n-pilot", type=int, default=80)
    parser.add_argument("--with-60m", action="store_true")
    parser.add_argument("--db", type=str, default=str(CACHE_DB))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    t0 = time.monotonic()
    try:
        with AShareCache(args.db) as cache, GalaxyDataClient() as client:
            cal_n = client.sync_calendar(cache)
            all_main = client.sync_universe_meta(cache)
            idx_summary = client.sync_indices(cache, args.start, args.end, include_industries=True)

            if args.mode == "pilot":
                target_codes = client.select_pilot_codes(cache, n_target=args.n_pilot, seed=args.seed)
            else:
                target_codes = all_main

            daily_n = client.sync_daily_bars(cache, target_codes, args.start, args.end)
            bars_60m_n = 0
            if args.with_60m:
                for code in target_codes:
                    bars_60m_n += client.ensure_60m_bars(cache, code, args.start, args.end)

            st = cache.stats()
            elapsed = time.monotonic() - t0
            print(
                f"Galaxy sync complete ({args.mode}): "
                f"stocks={len(target_codes)}/{st['mainboard_count']}, "
                f"industries={idx_summary['industry_indices']}, "
                f"daily_rows={daily_n} (total={st['daily_rows']}), "
                f"60m_rows={bars_60m_n} (total={st['bars_60m_rows']}), "
                f"calendar={cal_n}, "
                f"span={st['min_date']}..{st['max_date']}, "
                f"elapsed={elapsed:.1f}s"
            )
    except Exception as exc:
        _LOG.error("Galaxy sync failed: %s", type(exc).__name__, exc_info=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
