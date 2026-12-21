"""A 股主板匿名候选池构建、确定性选股器与 AI 选股器。"""
from __future__ import annotations

import logging
import math
import random
from typing import Any

import numpy as np
import pandas as pd

from .anonymizer import audit_no_leak
from .config import (
    DEFAULT_CANDIDATE_COUNT,
    MAIN_INDICES,
    MIN_AVG_AMOUNT,
    MIN_LIST_DAYS,
    SELECTION_REGIMES,
    is_mainboard,
)
from .prompts import build_select_prompt

_logger = logging.getLogger(__name__)


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _finite_or_none(val: Any) -> float | None:
    """Return a finite float or None (never silently coerce to 0.0)."""
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _tri_state_flag(val: Any) -> int | None:
    """Parse a historical 0/1 flag; missing/NaN stays unknown (``None``)."""
    if val is None:
        return None
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, float) and math.isnan(val):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return 1 if f != 0.0 else 0


def _amount_to_yuan(val: Any) -> float | None:
    """Normalize an average-amount field to yuan.

    A-share 20-day ADV is normally reported in yuan.  Some vendors ship it in
    万元 (e.g. ``22000`` 万元 = 2.2 亿元) and legacy rows may use 亿元
    (e.g. ``2.2`` 亿元 = 2.2 亿元).  Magnitude decides the source unit:
    >=1e5 is already yuan, >500 is 万元, otherwise 亿元.  Non-positive /
    non-finite values are always None.
    """
    f = _finite_or_none(val)
    if f is None or f <= 0:
        return None
    if f >= 1e5:
        return f
    if f > 500:
        return f * 1e4
    return f * 1e8


def _is_st_name(name: str) -> bool:
    up = str(name or "").upper()
    return ("ST" in up) or ("退" in up) or ("PT" in up)


def _infer_market_regime(cache, as_of_date: int) -> tuple[str, dict]:
    """根据主指数窗口推断大盘环境标签（对齐 SELECTION_REGIMES）。"""
    summary: dict[str, Any] = {}
    idx_code = MAIN_INDICES[0] if MAIN_INDICES else "000300.SH"
    df = None
    try:
        df = cache.get_index_window(idx_code, as_of_date, 30)
    except Exception:
        df = None

    ret_5d = 0.0
    ret_20d = 0.0
    above_ema20 = False
    if df is not None and len(df) >= 2:
        closes = pd.to_numeric(df["close"], errors="coerce").dropna().tolist()
        if len(closes) >= 2:
            c_last = closes[-1]
            c_5 = closes[-6] if len(closes) >= 6 else closes[0]
            c_20 = closes[-21] if len(closes) >= 21 else closes[0]
            if c_5 > 0:
                ret_5d = (c_last / c_5 - 1.0) * 100.0
            if c_20 > 0:
                ret_20d = (c_last / c_20 - 1.0) * 100.0
            if "ema20" in df.columns and pd.notna(df["ema20"].iloc[-1]):
                above_ema20 = c_last >= float(df["ema20"].iloc[-1])
            else:
                ema20 = pd.Series(closes).ewm(span=20, adjust=False).mean().iloc[-1]
                above_ema20 = c_last >= float(ema20)
            summary = {
                "指数5日涨跌%": round(ret_5d, 2),
                "指数20日涨跌%": round(ret_20d, 2),
                "站上20日均线": "是" if above_ema20 else "否",
            }

    regimes = list(SELECTION_REGIMES) if SELECTION_REGIMES else [
        "强势上涨", "温和上涨", "震荡轮动", "温和下跌", "恐慌下跌"
    ]

    def _pick(*keywords: str) -> str:
        for kw in keywords:
            for r in regimes:
                if kw in r:
                    return r
        return regimes[len(regimes) // 2]

    if ret_20d >= 6.0 and above_ema20:
        regime = _pick("强势上涨", "强", "主升", "牛", "多头", "上涨")
    elif ret_20d >= 0.0 and above_ema20:
        regime = _pick("震荡偏强", "温和上", "趋势上", "上涨", "多头", "偏强")
    elif ret_20d <= -6.0 and not above_ema20:
        regime = _pick("弱势下跌", "恐慌", "急跌", "强跌", "熊", "下跌")
    elif ret_20d <= 0.0 and not above_ema20:
        regime = _pick("震荡偏弱", "温和下", "弱势", "空头", "下跌", "偏弱")
    else:
        regime = _pick("震荡偏强" if above_ema20 else "震荡偏弱", "震荡", "轮动", "区间", "分化")
    return regime, summary


def _compute_row_metrics(row: pd.Series | dict, cache=None, as_of_date: int | None = None,
                         *, daily_window: pd.DataFrame | None = None,
                         valid_days: int | None = None) -> dict:
    """从截面行提取候选指标；若缺少派生指标则尽力用历史窗口补算。"""
    def _get(keys, default=None):
        for k in keys:
            if k in row and row[k] is not None and not (isinstance(row[k], float) and math.isnan(row[k])):
                return row[k]
        return default

    code = str(_get(["code", "symbol", "ts_code"], ""))
    name = str(_get(["name", "stock_name"], code))
    sector = str(_get(["industry_name", "sector", "industry", "sw_industry"], "未分类"))

    ret_5d = _get(["ret_5d", "pct_5d", "chg_5d"])
    ret_20d = _get(["ret_20d", "pct_20d", "chg_20d"])
    vol_ratio = _get(["vol_ratio", "volume_ratio"])
    dist_ema20_atr = _get(["dist_ema20_atr", "ema20_dist_atr"])
    close_pos_20d = _get(["close_pos_20d", "pos_20d"])

    w = daily_window
    need_win = any(x is None for x in (ret_5d, ret_20d, vol_ratio, dist_ema20_atr, close_pos_20d))
    if w is None and need_win and cache is not None and as_of_date is not None:
        try:
            w = cache.get_stock_daily_window(code, as_of_date, 30)
        except Exception:
            w = None
    window_len = 0 if w is None else len(w)
    if w is not None and window_len >= 2:
        c = pd.to_numeric(w["close"], errors="coerce")
        h = pd.to_numeric(w["high"], errors="coerce")
        l = pd.to_numeric(w["low"], errors="coerce")
        vcol = "volume" if "volume" in w.columns else ("tick_volume" if "tick_volume" in w.columns else None)
        c_last = float(c.iloc[-1])
        if ret_5d is None:
            c_5 = float(c.iloc[-6] if len(c) >= 6 else c.iloc[0])
            ret_5d = ((c_last / c_5 - 1.0) * 100.0
                      if math.isfinite(c_last) and math.isfinite(c_5) and c_5 > 0
                      else None)
        if ret_20d is None:
            c_20 = float(c.iloc[-21] if len(c) >= 21 else c.iloc[0])
            ret_20d = ((c_last / c_20 - 1.0) * 100.0
                       if math.isfinite(c_last) and math.isfinite(c_20) and c_20 > 0
                       else None)
        if vol_ratio is None and vcol is not None:
            vs = pd.to_numeric(w[vcol], errors="coerce").dropna()
            if len(vs) >= 2:
                base_v = float(vs.iloc[:-1].tail(20).mean())
                vol_ratio = (
                    float(vs.iloc[-1]) / base_v
                    if math.isfinite(base_v) and base_v > 0 else None
                )
        # 历史不足 20 日时保留 None：短历史/缺失历史绝不进入 ema20-pullback 切片。
        if dist_ema20_atr is None and window_len >= 20:
            ema20 = float(w["ema20"].iloc[-1]) if "ema20" in w.columns and pd.notna(w["ema20"].iloc[-1]) else float(c.ewm(span=20, adjust=False).mean().iloc[-1])
            tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
            atr = float(w["atr"].iloc[-1]) if "atr" in w.columns and pd.notna(w["atr"].iloc[-1]) else float(tr.tail(14).mean())
            dist_ema20_atr = (c_last - ema20) / atr if atr > 0 else None
        if close_pos_20d is None:
            hi20 = float(h.tail(20).max())
            lo20 = float(l.tail(20).min())
            close_pos_20d = (c_last - lo20) / (hi20 - lo20) if hi20 > lo20 else None

    # 严格 20 日均额：只统计有限且严格为正的成交额；NaN/inf/0/负数既不算
    # 有效交易日，也绝不参与均值（否则 adv20 可能变成 inf 或负数）。
    adv_from_window = None
    amount_valid_days = 0
    if w is not None and "amount" in getattr(w, "columns", []):
        amt_tail = pd.to_numeric(w["amount"], errors="coerce").tail(20)
        valid_amt = amt_tail[np.isfinite(amt_tail) & (amt_tail > 0)]
        amount_valid_days = int(len(valid_amt))
        if amount_valid_days >= 20:
            adv_yuan = float(valid_amt.mean())
            if math.isfinite(adv_yuan) and adv_yuan > 0:
                adv_from_window = adv_yuan
    if valid_days is None:
        valid_days = amount_valid_days
    else:
        try:
            valid_days = int(valid_days)
        except (TypeError, ValueError):
            valid_days = amount_valid_days

    avg_amt_val: float | None = None
    if adv_from_window is not None:
        avg_amt_val = adv_from_window
        avg_amount_yi = adv_from_window / 1e8
    else:
        # 显式给的 20 日均额字段才可用；绝不再回落到单日 amount。
        explicit_amt = _get(["avg_amount_20d", "avg_amount", "amount_20d"])
        if explicit_amt is not None:
            # ``avg_amount_20d`` is normalized to yuan first (元/万元/亿元).
            explicit_yuan = _amount_to_yuan(explicit_amt)
            if explicit_yuan is None:
                avg_amt_val = None
                avg_amount_yi = None
            else:
                avg_amt_val = explicit_yuan
                avg_amount_yi = explicit_yuan / 1e8
        else:
            explicit_yi = None
            if "avg_amount_yi" in row:
                raw_yi = row["avg_amount_yi"]
                if raw_yi is not None and not (isinstance(raw_yi, float) and math.isnan(raw_yi)):
                    explicit_yi = _safe_float(raw_yi, 0.0)
            if explicit_yi is None or not math.isfinite(explicit_yi) or explicit_yi <= 0:
                avg_amount_yi = None
            else:
                avg_amount_yi = explicit_yi
                avg_amt_val = explicit_yi * 1e8
    if avg_amount_yi is not None and (
        not math.isfinite(avg_amount_yi) or avg_amount_yi <= 0
    ):
        # 最终兜底：绝不能把 inf/nan/负数 ADV 传给下游。
        avg_amount_yi = None
        avg_amt_val = None

    return {
        "code": code,
        "name": name,
        "sector": sector,
        # Missing momentum is NOT zero: keep None so the prompt can render "-".
        "ret_5d": (round(float(ret_5d), 2) if _finite_or_none(ret_5d) is not None else None),
        "ret_20d": (round(float(ret_20d), 2) if _finite_or_none(ret_20d) is not None else None),
        "vol_ratio": (round(float(vol_ratio), 2) if _finite_or_none(vol_ratio) is not None else None),
        "dist_ema20_atr": (round(float(dist_ema20_atr), 2) if _finite_or_none(dist_ema20_atr) is not None else None),
        "avg_amount_yi": (round(avg_amount_yi, 2) if avg_amount_yi is not None else None),
        "adv20_yi": (round(avg_amount_yi, 2) if avg_amount_yi is not None else None),
        "close_pos_20d": (round(float(close_pos_20d), 3) if _finite_or_none(close_pos_20d) is not None else None),
        "raw_avg_amount": avg_amt_val,
        "valid_days": int(valid_days or 0),
    }


def _calc_list_days(row: pd.Series | dict, as_of_date: int | None) -> int | None:
    if "list_days" in row and row["list_days"] is not None:
        raw_days = _finite_or_none(row["list_days"])
        if raw_days is not None:
            try:
                return int(raw_days)
            except (TypeError, ValueError, OverflowError):
                pass
    ld = row.get("list_date")
    if ld is None or as_of_date is None:
        return None
    ld_int = _finite_or_none(ld)
    if ld_int is None:
        return None
    try:
        import datetime as _dt
        lds = str(int(ld_int))
        ads = str(int(as_of_date))
        if len(lds) == 8 and len(ads) == 8:
            d1 = _dt.date(int(lds[:4]), int(lds[4:6]), int(lds[6:8]))
            d2 = _dt.date(int(ads[:4]), int(ads[4:6]), int(ads[6:8]))
            # 粗略折算交易日（自然日 * 244 / 365）
            return max(0, int((d2 - d1).days * 244 / 365))
    except (ValueError, TypeError, OverflowError):
        pass
    return None


def _passes_hard_filters(row: pd.Series | dict, *, as_of_date: int | None = None,
                         check_amount: bool = True, check_list_days: bool = True) -> bool:
    code = str(row.get("code", row.get("symbol", row.get("ts_code", ""))))
    if not code or not is_mainboard(code):
        return False

    name = str(row.get("name", row.get("stock_name", "")))
    # Historical ST is authoritative whenever the cross-section row carries a
    # definite 0/1.  A stale CURRENT stock_meta name (which may contain "ST")
    # must never override a valid historical is_st=0 record.
    hist_st = _tri_state_flag(row.get("is_st"))
    if hist_st == 1:
        return False
    if hist_st is None and _is_st_name(name):
        # Unknown history: fail closed on the current name.
        return False

    is_susp = row.get("is_suspended")
    if is_susp is True or (isinstance(is_susp, (int, float)) and not (isinstance(is_susp, float) and math.isnan(is_susp)) and int(is_susp) == 1):
        return False
    for vcol in ("volume", "tick_volume", "amount"):
        if vcol in row and row[vcol] is not None and not (isinstance(row[vcol], float) and math.isnan(row[vcol])):
            if _safe_float(row[vcol], 0.0) <= 0:
                return False

    # A future list_date contradicts any stored list_days and is never tradable
    # evidence.  This check must stay active even in the third, most-relaxed
    # fallback (check_list_days=False): that fallback may only relax the listing
    # DAY threshold, never skip future-list_date rejection.
    if as_of_date is not None:
        ld = _finite_or_none(row.get("list_date"))
        try:
            if ld is not None and int(ld) > int(as_of_date):
                return False
        except (TypeError, ValueError, OverflowError):
            return False

    if check_list_days:
        ldays = _calc_list_days(row, as_of_date)
        # Fail closed: missing / zero / None / future list_date is not tradable
        # evidence and must never pass the hard filter.
        if ldays is None or ldays < MIN_LIST_DAYS:
            return False

    if check_amount:
        amt = None
        for acol in ("avg_amount_20d", "avg_amount", "amount_20d"):
            if acol in row and row[acol] is not None and not (isinstance(row[acol], float) and math.isnan(row[acol])):
                amt = _finite_or_none(row[acol])
                break
        if amt is None:
            # 无严格 20 日均额 -> 不放行（池子过小时由放宽档兜底）。
            return False
        # ``avg_amount_20d`` is normalized to yuan (万元 values are converted)
        # before comparison; MIN_AVG_AMOUNT may be yuan (1.5e8) or 亿元 (1.5).
        amt_yuan = _amount_to_yuan(amt)
        if amt_yuan is None:
            return False
        min_thr = float(MIN_AVG_AMOUNT)
        if min_thr >= 1e4:
            amt_cmp = amt_yuan
        else:
            amt_cmp = amt_yuan / 1e8
        if amt_cmp < min_thr:
            return False

    # 当日一字涨停过滤（兼容 limit_up / high_limited；<=0 视为缺失并回退
    # 到截面 OHLC + pre_close 判定，避免 limit_up=0 时漏掉一字板）。
    o = _finite_or_none(row.get("open"))
    h = _finite_or_none(row.get("high"))
    l = _finite_or_none(row.get("low"))
    c = _finite_or_none(row.get("close"))
    pre_close = _finite_or_none(row.get("pre_close"))
    hi_lim = _finite_or_none(row.get("limit_up"))
    if hi_lim is None or hi_lim <= 0:
        hi_lim = _finite_or_none(row.get("high_limited"))

    if hi_lim is not None and hi_lim > 0:
        if (o is not None and l is not None
                and o >= hi_lim - 1e-6 and l >= hi_lim - 1e-6):
            return False

    # One-word board fallback: open == high == low == close.
    if all(v is not None for v in (o, h, l, c)):
        one_word = (
            abs(o - h) < 1e-6 and abs(h - l) < 1e-6
            and abs(l - c) < 1e-6
        )
        if one_word:
            # 平价一字板无法证明不是涨停板：limit_up/high_limited、pre_close、
            # pct_chg 全部缺失时 fail-closed，绝不放行。
            proven_non_limit = hi_lim is not None and hi_lim > 0
            # Definite historical ST wins; only fall back to the current name when
            # the historical flag is genuinely unknown.
            st_flag = (hist_st == 1) if hist_st is not None else _is_st_name(name)
            limit = 0.045 if st_flag else 0.095
            if pre_close is not None and pre_close > 0:
                gain = c / pre_close - 1.0
                if math.isfinite(gain) and gain >= limit - 1e-9:
                    return False
                proven_non_limit = True
            pct = _finite_or_none(row.get("pct_chg", row.get("ret_1d")))
            if pct is not None:
                # Accept both fraction (0.099) and percent (9.9) vendor formats.
                if abs(pct) <= 1.0:
                    pct *= 100.0
                if pct >= (4.5 if st_flag else 9.5):
                    return False
                proven_non_limit = True
            if not proven_non_limit:
                return False

    return True


def build_candidate_pool(cache, as_of_date: int, rng: random.Random,
                         n_candidates: int = DEFAULT_CANDIDATE_COUNT) -> dict:
    """构建匿名化多切片 A 股主板候选池。"""
    market_regime, market_summary = _infer_market_regime(cache, as_of_date)
    try:
        ind_df = cache.get_industry_ranks(as_of_date, lookback=20)
        if isinstance(ind_df, pd.DataFrame):
            ind_ranks = ind_df.to_dict(orient="records") if not ind_df.empty else []
        else:
            ind_ranks = list(ind_df or [])
    except Exception:
        ind_ranks = []

    cs = cache.get_cross_section(as_of_date)
    rows = cs.to_dict(orient="records") if isinstance(cs, pd.DataFrame) else list(cs or [])

    # 真实 20 日均额必须在硬性成交额过滤之前算好（单日 amount 会被脉冲误导）。
    windows: dict[str, pd.DataFrame | None] = {}
    for r in rows:
        code = str(r.get("code") or "").strip()
        if not code or not is_mainboard(code) or code in windows:
            continue
        try:
            w = cache.get_stock_daily_window(code, as_of_date, 30)
        except Exception:
            w = None
        windows[code] = w
        adv_yuan = None
        valid_days = 0
        if w is not None and len(w) > 0 and "amount" in getattr(w, "columns", []):
            amt_tail = pd.to_numeric(w["amount"], errors="coerce").tail(20)
            valid_amt = amt_tail[np.isfinite(amt_tail) & (amt_tail > 0)]
            valid_days = int(len(valid_amt))
            if valid_days >= 20:
                window_adv = float(valid_amt.mean())
                if math.isfinite(window_adv) and window_adv > 0:
                    adv_yuan = window_adv
        if adv_yuan is not None and valid_days >= 20:
            # 严格 20 日均额：有效交易日不足 20 天时绝不写入，避免单日均额冒名顶替。
            # Window amount is already yuan; a sub-1e5 value would be
            # misread as 万元 by ``_amount_to_yuan`` downstream, so mark it
            # as unavailable instead of double-converting it.
            r["avg_amount_20d"] = adv_yuan if adv_yuan >= 1e5 else 0.0
        r["valid_days"] = valid_days

    # 严格过滤 -> 若试点池过小则逐级放宽成交额与上市天数，绝不放宽主板/非ST/非停牌/非一字涨停
    filtered = [r for r in rows if _passes_hard_filters(r, as_of_date=as_of_date, check_amount=True, check_list_days=True)]
    if len(filtered) < n_candidates:
        filtered = [r for r in rows if _passes_hard_filters(r, as_of_date=as_of_date, check_amount=False, check_list_days=True)]
    if len(filtered) < n_candidates:
        filtered = [r for r in rows if _passes_hard_filters(r, as_of_date=as_of_date, check_amount=False, check_list_days=False)]

    enriched = []
    for r in filtered:
        code = str(r.get("code") or "").strip()
        w = windows.get(code)
        valid_days = r.get("valid_days")
        enriched.append(_compute_row_metrics(
            r, cache=cache, as_of_date=as_of_date,
            daily_window=w, valid_days=valid_days,
        ))

    # 申万一级板块排名（1-based）与 20 日涨跌（%）：附到每个候选行。
    sector_rank_map: dict[str, tuple[int, float | None]] = {}
    for rank, item in enumerate(ind_ranks, 1):
        if not isinstance(item, dict):
            continue
        sec_name = item.get("sector") or item.get("industry_name") or item.get("industry") or item.get("name")
        if not sec_name:
            continue
        key = str(sec_name)
        if key in sector_rank_map:
            continue
        try:
            ret_val = float(item.get("ret_20d"))
            if not math.isfinite(ret_val):
                ret_pct = None
            elif abs(ret_val) <= 1.0:
                ret_pct = ret_val * 100.0
            else:
                ret_pct = ret_val
        except (TypeError, ValueError):
            ret_pct = None
        sector_rank_map[key] = (int(rank), ret_pct)
    for rec in enriched:
        rank_val, ret_val = sector_rank_map.get(str(rec.get("sector") or ""), (None, None))
        rec["sector_rank"] = rank_val
        rec["sector_ret_20d"] = (round(ret_val, 2) if ret_val is not None else None)

    # 识别强势行业集合
    top_sectors = set()
    for item in ind_ranks[:max(3, len(ind_ranks) // 3)]:
        if isinstance(item, dict):
            # ``get_industry_ranks`` returns ``name`` while other callers use
            # ``sector`` / ``industry_name``; accept every documented key.
            sec = (item.get("sector") or item.get("industry_name")
                   or item.get("industry") or item.get("name"))
            if sec:
                top_sectors.add(str(sec))

    per_slice = max(1, n_candidates // 4)
    chosen: list[dict] = []
    used_codes: set[str] = set()

    def _add_slice(items: list[dict], tag: str, limit: int) -> None:
        added = 0
        for it in items:
            if len(chosen) >= n_candidates or added >= limit:
                break
            code = it["code"]
            if code in used_codes:
                continue
            used_codes.add(code)
            rec = dict(it)
            rec.pop("raw_avg_amount", None)
            rec["slice_tag"] = tag
            rec["selected"] = False
            chosen.append(rec)
            added += 1

    # 切片 1：sector-leaders
    sec_leaders = sorted(
        (x for x in enriched if (not top_sectors or x["sector"] in top_sectors)),
        key=lambda x: (_finite_or_none(x.get("ret_20d"))
                       if _finite_or_none(x.get("ret_20d")) is not None
                       else float("-inf")),
        reverse=True,
    )
    _add_slice(sec_leaders, "sector-leaders", per_slice)

    # 切片 2：ema20-pullback
    pullbacks = sorted(
        (x for x in enriched
         if x.get("dist_ema20_atr") is not None
         and x.get("ret_20d") is not None
         and x["ret_20d"] > -2.0
         and -1.2 <= x["dist_ema20_atr"] <= 1.2),
        key=lambda x: (abs(x["dist_ema20_atr"]), -float(x["ret_20d"])),
    )
    _add_slice(pullbacks, "ema20-pullback", per_slice)

    # 切片 3：volume-breakout
    breakouts = sorted(
        (x for x in enriched
         if x.get("vol_ratio") is not None
         and x.get("close_pos_20d") is not None
         and x["vol_ratio"] >= 1.2 and x["close_pos_20d"] >= 0.65),
        key=lambda x: (x["vol_ratio"], x["close_pos_20d"]),
        reverse=True,
    )
    _add_slice(breakouts, "volume-breakout", per_slice)

    # 切片 4：random-exploration
    rest = [x for x in enriched if x["code"] not in used_codes]
    rng.shuffle(rest)
    _add_slice(rest, "random-exploration", n_candidates - len(chosen))

    # 若仍不足则再补齐
    if len(chosen) < n_candidates:
        leftover = [x for x in enriched if x["code"] not in used_codes]
        rng.shuffle(leftover)
        _add_slice(leftover, "random-exploration", n_candidates - len(chosen))

    # 洗牌并分配匿名代号 S01..S20
    rng.shuffle(chosen)
    for i, rec in enumerate(chosen, 1):
        rec["alias"] = f"S{i:02d}"

    return {
        "as_of_date": int(as_of_date),
        "market_regime": market_regime,
        "market_summary": market_summary,
        "industry_ranks": ind_ranks,
        "candidates": chosen,
    }


def _strip_candidates_for_prompt(candidates: list[dict]) -> list[dict]:
    """只剥离真实代码与名称；保留申万一级板块等匿名特征。"""
    safe = []
    for c in candidates:
        rec = {k: v for k, v in c.items() if k not in ("code", "name")}
        rec["alias"] = c.get("alias", "")
        # 历史不足时 dist 为 None；提示词渲染只接受数值，缺省即可。
        if rec.get("dist_ema20_atr") is None:
            rec.pop("dist_ema20_atr", None)
        safe.append(rec)
    return safe


def _audit_prompt(text: str, forbidden_codes: list[str], forbidden_names: list[str]) -> dict:
    """调用 anonymizer.audit_no_leak 并归一化返回结构。"""
    violations = audit_no_leak(text, forbidden_codes=forbidden_codes, forbidden_names=forbidden_names)
    return {"ok": len(violations) == 0, "leaks": list(violations)}


class DummySelector:
    """离线确定性平衡打分选股器。"""

    def select(self, pool: dict, selection_cards_text: str = "") -> dict:
        cands = pool.get("candidates") or []
        regime = pool.get("market_regime") or (SELECTION_REGIMES[0] if SELECTION_REGIMES else "震荡轮动")
        if not cands:
            return {
                "select": "skip",
                "regime": regime,
                "thesis": "候选池为空，跳过本局。",
                "candidates_seen": 0,
                "prompt_audit": {"ok": True, "leaks": []},
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0},
            }

        def score(c: dict) -> float:
            r20 = _safe_float(c.get("ret_20d"), 0.0)
            r5 = _safe_float(c.get("ret_5d"), 0.0)
            vr = _safe_float(c.get("vol_ratio"), 1.0)
            dist = _safe_float(c.get("dist_ema20_atr"), 0.0)
            pos = _safe_float(c.get("close_pos_20d"), 0.5)
            # 偏好温和多头趋势、靠近 EMA20、放量适中、未过度透支
            trend_s = min(max(r20, -10.0), 20.0) / 10.0
            pullback_s = -abs(dist - 0.3) * 0.6
            vol_s = min(vr, 2.5) * 0.35
            pos_s = (pos - 0.4) * 0.8
            overext_pen = -max(0.0, r5 - 12.0) * 0.15
            return trend_s + pullback_s + vol_s + pos_s + overext_pen

        best = max(cands, key=score)
        best_alias = best["alias"]

        def _fmt_opt(val: Any, spec: str, default: str) -> str:
            """缺失/非有限值统一显示 '-'，绝不让 None 进入数值格式化。"""
            try:
                f = float(val)
            except (TypeError, ValueError):
                return "-"
            if not math.isfinite(f):
                return "-"
            try:
                return format(f, spec)
            except (TypeError, ValueError):
                return default

        r20_txt = _fmt_opt(best.get("ret_20d"), "+.2f", "-")
        dist_txt = _fmt_opt(best.get("dist_ema20_atr"), "+.2f", "-")
        vr_txt = _fmt_opt(best.get("vol_ratio"), ".2f", "-")
        pos_txt = _fmt_opt(best.get("close_pos_20d"), ".2f", "-")
        thesis = (
            f"确定性评分最高({best_alias})：20日动量{r20_txt}%、"
            f"距EMA20 {dist_txt}ATR、量比{vr_txt}、"
            f"20日收盘位置{pos_txt}。"
        )
        return {
            "select": best_alias,
            "regime": regime,
            "thesis": thesis,
            "candidates_seen": len(cands),
            "prompt_audit": {"ok": True, "leaks": []},
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0},
        }


class AISelector:
    """调用大模型从匿名候选池选股，执行严格零泄露审计。"""

    def __init__(self, max_tokens: int = 1024, temperature: float = 0.2):
        self.max_tokens = max_tokens
        self.temperature = temperature

    def select(self, pool: dict, selection_cards_text: str = "") -> dict:
        pool = pool if isinstance(pool, dict) else {}
        cands = [
            c for c in (pool.get("candidates") or []) if isinstance(c, dict)
        ]
        regime = pool.get("market_regime") or (SELECTION_REGIMES[0] if SELECTION_REGIMES else "震荡轮动")

        def _skip(
            thesis: str,
            *,
            status: str = "model_skip",
            audit: dict | None = None,
            trace: dict | None = None,
            usage: dict | None = None,
            error_detail: str | None = None,
            audit_violations: list[str] | None = None,
        ) -> dict:
            payload = {
                "select": "skip",
                # Explicit status lets upstream distinguish a model-initiated
                # skip from an execution/audit failure.
                "status": status,
                "regime": regime,
                "thesis": thesis,
                "candidates_seen": len(cands),
                "prompt_audit": audit or {"ok": True, "leaks": []},
                "usage": usage or {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0},
            }
            if error_detail is not None:
                payload["error_detail"] = error_detail
            if audit_violations is not None:
                payload["audit_violations"] = list(audit_violations)
            if trace is not None:
                payload["trace"] = trace
                payload["model_regime_raw"] = None
            return payload

        if not cands:
            return _skip("候选池为空，跳过本局。", status="no_candidates")

        try:
            from sim import llm
        except Exception as exc:
            _logger.warning("AISelector: unable to import sim.llm: %s", exc)
            return _skip(
                f"选股模型不可用，已跳过：{type(exc).__name__}",
                status="llm_error",
                error_detail=f"{type(exc).__name__}: {exc}"[:500],
            )

        safe_cands = _strip_candidates_for_prompt(
            [c for c in cands if isinstance(c, dict)]
        )
        try:
            safe_ctx = {
                "market_regime": pool.get("market_regime", ""),
                "market_summary": pool.get("market_summary", {}),
                "industry_ranks": [
                    {
                        # 申万一级板块真实名称允许进入提示词（绝不含股票代码/名称/日期）。
                        "sector": item.get("sector") or item.get("industry_name")
                        or item.get("industry") or item.get("name") or "",
                        "ret_20d": item.get("ret_20d", item.get("ret", 0.0)),
                    }
                    for item in (pool.get("industry_ranks") or [])[:8]
                    if isinstance(item, dict)
                ],
            }
            system, user = build_select_prompt(safe_ctx, safe_cands, selection_cards_text)
        except Exception as exc:
            _logger.warning("AISelector: prompt build failed: %s", exc, exc_info=True)
            return _skip(
                f"选股提示词构建失败，已跳过：{type(exc).__name__}",
                status="llm_error",
                error_detail=f"{type(exc).__name__}: {exc}"[:500],
            )

        f_codes = [str(c.get("code", "")).strip() for c in cands if c.get("code")]
        f_names = [str(c.get("name", "")).strip() for c in cands if c.get("name")]
        audit = _audit_prompt(system + "\n" + user, f_codes, f_names)
        if not audit.get("ok", True):
            # P0-2: 审计不过就不发外网请求，直接返回被拦截结果。
            blocked_audit = dict(audit)
            blocked_audit["blocked"] = True
            violations = [str(v) for v in (blocked_audit.get("leaks") or [])]
            return {
                "select": "skip",
                "status": "audit_blocked",
                "regime": regime,
                "thesis": "选股提示词审计未通过（疑似信息泄露），已拦截外发调用。",
                "candidates_seen": len(cands),
                "prompt_audit": blocked_audit,
                "audit_violations": violations,
                "model_regime_raw": None,
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0},
                "trace": {
                    "phase": "select",
                    "system": system[:4000],
                    "user": user[:12000],
                    "raw_output": "",
                },
            }

        txt = ""
        usage: dict = {}
        try:
            txt, usage = llm.chat(
                system, user,
                max_tokens=self.max_tokens, temperature=self.temperature,
            )
        except Exception as exc:
            # A single network/model failure must never abort a whole backtest run.
            _logger.warning(
                "AISelector: model call failed, skipping: %s: %s",
                type(exc).__name__, exc,
            )
            return _skip(
                f"选股模型调用失败，已安全跳过：{type(exc).__name__}",
                status="llm_error",
                audit=audit,
                trace={
                    "phase": "select",
                    "system": system[:4000],
                    "user": user[:12000],
                    "raw_output": str(txt or "")[:4000],
                    "error": str(exc)[:500],
                },
                error_detail=str(exc)[:500],
            )

        try:
            d = llm.extract_json(txt)
            if not isinstance(d, dict):
                raise ValueError("LLM JSON root is not an object")
        except Exception as exc:
            _logger.warning(
                "AISelector: JSON parse failed, skipping: %s: %s",
                type(exc).__name__, exc,
            )
            return _skip(
                f"选股模型响应解析失败，已安全跳过：{type(exc).__name__}",
                status="parse_error",
                audit=audit,
                trace={
                    "phase": "select",
                    "system": system[:4000],
                    "user": user[:12000],
                    "raw_output": str(txt or "")[:4000],
                    "error": str(exc)[:500],
                },
                error_detail=str(exc)[:500],
            )

        valid_aliases = {
            str(c.get("alias")) for c in cands if isinstance(c, dict) and c.get("alias")
        }
        usage = usage if isinstance(usage, dict) else {}

        def _usage_int(key: str) -> int:
            try:
                return int(usage.get(key, 0) or 0)
            except (TypeError, ValueError, OverflowError):
                return 0

        call_usage = {
            "prompt_tokens": _usage_int("prompt_tokens"),
            "completion_tokens": _usage_int("completion_tokens"),
            "calls": 1,
        }
        trace = {
            "phase": "select",
            "system": system[:4000],
            "user": user[:12000],
            "raw_output": str(txt)[:4000],
        }

        # 合法 JSON 也必须严格校验 select：只有字符串 "skip" 才是模型主动跳过；
        # 缺字段 / null / 非字符串 / 未知别名一律 parse_error，绝不吞成 model_skip。
        raw_select = d.get("select") if "select" in d else None
        if not isinstance(raw_select, str):
            if "select" not in d:
                detail = "LLM JSON 缺少 select 字段（需为候选 alias 字符串或 'skip'）"
            else:
                detail = (
                    "LLM JSON select 字段必须为字符串，实际为 "
                    f"{type(raw_select).__name__}: {raw_select!r}"
                )[:500]
            _logger.warning("AISelector: invalid select field: %s", detail)
            return _skip(
                "选股模型响应 select 字段非法，已安全跳过。",
                status="parse_error",
                audit=audit,
                usage=call_usage,
                trace=trace,
                error_detail=detail,
            )

        sel = raw_select.strip()
        if sel.lower() == "skip":
            sel = "skip"
            status = "model_skip"
        elif sel in valid_aliases:
            status = "ok"
        else:
            detail = (
                f"LLM JSON select 别名未知: {sel!r}；候选 alias 为 "
                f"{sorted(valid_aliases)}，只允许这些 alias 或 'skip'"
            )[:500]
            _logger.warning("AISelector: unknown select alias: %s", detail)
            return _skip(
                "选股模型响应 select 别名非法，已安全跳过。",
                status="parse_error",
                audit=audit,
                usage=call_usage,
                trace=trace,
                error_detail=detail,
            )

        rep_regime = str(d.get("regime") or "").strip()
        model_regime_raw = rep_regime
        if not rep_regime or (SELECTION_REGIMES and rep_regime not in SELECTION_REGIMES):
            rep_regime = regime

        return {
            "select": sel,
            "status": status,
            "regime": rep_regime or regime,
            "model_regime_raw": model_regime_raw,
            "thesis": str(d.get("thesis") or "")[:500],
            "candidates_seen": len(cands),
            "prompt_audit": audit,
            "usage": call_usage,
            "trace": trace,
        }
