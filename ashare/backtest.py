"""A 股主板回测引擎与命令行入口（串联选股、脱敏审计、60m+1d 逐棒执行、T+1、经验卡与汇总统计）。"""
from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import json
import math
import os
import random
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from sim import cards as SCards
from sim import config as SC
from sim import labels as SLabels
from sim.ai_decider import AIDecider
from sim.ashare_rules import AShareCosts, AShareRules
from sim.engine import BarDecision, EpisodeState, ZonePlan, run_episode

from . import prompts as AP
from .anonymizer import AnonymizedDeciderWrapper, EpisodeAnonymizer
from .cache import AShareCache
from .calendar import daily_closed_before, format_relative_labels
from .config import (
    BUY_COMMISSION_BPS,
    CACHE_DB,
    CARDS_DIR,
    CONTEXT_BARS,
    CYCLES,
    EPISODES_CSV,
    EPISODES_DIR,
    HIGH_CONTEXT_BARS,
    MAIN_INDICES,
    MAX_BARS,
    SELL_COMMISSION_BPS,
    SELL_STAMP_DUTY_BPS,
    SELECTION_CARDS_DIR,
    SLIPPAGE_BPS,
    SUMMARY_JSON,
    TEST_END,
    TEST_START,
    TRAIN_END,
    TRAIN_START,
    TRANSFER_FEE_BPS,
    WARMUP_BARS,
)
from .selection_cards import SelectionCardStore
from .selector import AISelector, DummySelector, build_candidate_pool

_csv_lock = threading.Lock()
_cards_lock = threading.RLock()
_summary_lock = threading.Lock()

CSV_FIELDS = [
    "episode_id", "split", "as_of_date", "code", "name", "alias", "sector",
    "cycle", "upper", "lower", "atr", "outcome",
    "gross_R", "cost_R", "net_R", "result_R",
    "excess_5d", "excess_10d", "excess_20d",
    "n_steps", "n_orders", "n_fills", "decider", "model",
    "prompt_tokens", "completion_tokens", "calls", "audit_ok",
]


class AShareDummyDecider:
    """离线仅做多确定性交易决策器（用于端到端冒烟与无 API 回测验证）。"""

    def __init__(self, *, daily_provider=None, sector_context: dict | None = None):
        self.daily_provider = daily_provider
        self.sector_context = sector_context
        self.usage = {"prompt": 0, "completion": 0, "calls": 0}
        self.last_trace: dict | None = None
        self.last_cycle = "震荡区间"
        self._placed_once = False

    def plan(self, warmup: pd.DataFrame) -> ZonePlan:
        atr = float(warmup["atr"].dropna().iloc[-1]) if "atr" in warmup.columns and warmup["atr"].notna().any() else 1.0
        min_gap = max(SC.MIN_TP1_ATR * atr * 1.15, 0.5)
        tail = warmup.tail(30)
        upper = float(tail["high"].max())
        lower = float(tail["low"].min())
        if upper - lower < min_gap:
            mid = (upper + lower) / 2.0
            upper = mid + min_gap / 2.0
            lower = max(0.01, mid - min_gap / 2.0)
        close = float(warmup["close"].iloc[-1])
        ema20 = float(warmup["ema20"].iloc[-1]) if "ema20" in warmup.columns and pd.notna(warmup["ema20"].iloc[-1]) else close
        cycle = "上涨通道" if close >= ema20 else "震荡区间"
        self.last_cycle = cycle
        daily_df = self.daily_provider(warmup) if self.daily_provider else None
        sys_p, usr_p = AP.build_plan_prompt(
            warmup, min_gap=min_gap, atr=atr, daily_df=daily_df, sector_ctx=self.sector_context
        )
        self.last_trace = {
            "phase": "plan",
            "system": sys_p,
            "user": usr_p,
            "raw_output": json.dumps({"cycle": cycle, "upper": round(upper, 2), "lower": round(lower, 2), "skip": 0}, ensure_ascii=False),
        }
        return ZonePlan(cycle=cycle, upper=upper, lower=lower, reason="离线确定性区间规划", skip=0)

    def decide(self, ctx: pd.DataFrame, state: EpisodeState) -> BarDecision:
        atr = float(ctx["atr"].dropna().iloc[-1]) if "atr" in ctx.columns and ctx["atr"].notna().any() else 1.0
        tail = ctx.tail(20)
        upper = float(tail["high"].max())
        lower = float(tail["low"].min())
        min_gap = max(SC.MIN_TP1_ATR * atr * 1.15, 0.5)
        if upper - lower < min_gap:
            mid = (upper + lower) / 2.0
            upper = mid + min_gap / 2.0
            lower = max(0.01, mid - min_gap / 2.0)

        cur_td = int(ctx["trade_date"].iloc[-1]) if "trade_date" in ctx.columns and pd.notna(ctx["trade_date"].iloc[-1]) else None
        state_text = AP.state_to_text(state, current_trade_date=cur_td)
        daily_df = self.daily_provider(ctx) if self.daily_provider else None
        sys_p, usr_p = AP.build_decide_prompt(
            ctx, state_text, self.last_cycle, "", min_tp1_pts=SC.MIN_TP1_ATR * atr,
            atr=atr, daily_df=daily_df, sector_ctx=self.sector_context,
        )

        dec = BarDecision(action="hold", upper=upper, lower=lower, cycle=self.last_cycle, reason="观望等待")
        if state.position is None and state.pending is None and not self._placed_once:
            last = ctx.iloc[-1]
            entry = float(last["high"]) + 0.05 * max(atr, 0.2)
            # 若存在涨停价，挂单不超过涨停价
            for lcol in ("limit_up", "high_limited"):
                if lcol in ctx.columns and pd.notna(last[lcol]) and float(last[lcol]) > 0:
                    entry = min(entry, float(last[lcol]) - 0.01)
            recent_low = float(ctx["low"].tail(5).min())
            min_tp1 = max(SC.MIN_TP1_ATR * atr * 1.05, 0.5)
            risk = max(entry - recent_low, min_tp1 / 1.4, 0.2)
            sl = max(0.01, entry - risk)
            tp1 = entry + max(min_tp1, risk * 1.2)
            tp2 = entry + max(tp1 - entry, 1.5 * (tp1 - entry))
            self._placed_once = True
            dec = BarDecision(
                action="place_stop",
                side="buy",
                entry=round(entry, 2),
                sl=round(sl, 2),
                tp1=round(tp1, 2),
                tp2=round(tp2, 2),
                upper=round(upper, 2),
                lower=round(lower, 2),
                cycle=self.last_cycle,
                reason="离线示例：顺势在近期高点上方挂突破买单（仅做多）",
            )

        self.last_trace = {
            "phase": "decide",
            "system": sys_p,
            "user": usr_p,
            "raw_output": json.dumps(asdict(dec), ensure_ascii=False),
        }
        return dec


def _trim_trace(trace: Any, *, max_sys: int = 4000, max_user: int = 12000, max_raw: int = 4000) -> dict | None:
    if not isinstance(trace, dict):
        return None
    out = {}
    for k, lim in (("phase", 64), ("system", max_sys), ("user", max_user), ("raw_output", max_raw), ("cards_text", 4000)):
        val = trace.get(k)
        if isinstance(val, str):
            out[k] = val[:lim]
    if isinstance(trace.get("attempts"), list):
        out["attempts"] = trace["attempts"][:5]
    return out


def _safe_cycle(cycle: str) -> str:
    return cycle if cycle in CYCLES else "震荡区间"


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _save_ashare_trading_cards(cards: list[dict], cards_dir: Path) -> int:
    if not cards:
        return 0
    cards_dir.mkdir(parents=True, exist_ok=True)
    by_cycle: dict[str, list[dict]] = {}
    for c in cards:
        by_cycle.setdefault(_safe_cycle(c.get("cycle", "")), []).append(c)
    saved = 0
    with _cards_lock:
        for cyc, cs in by_cycle.items():
            path = cards_dir / f"{cyc}.jsonl"
            existing = _load_jsonl(path)
            seen = {r.get("card_id") for r in existing}
            added = []
            for c in cs:
                if c.get("card_id") not in seen:
                    seen.add(c.get("card_id"))
                    added.append(c)
            if added:
                _write_jsonl(path, existing + added)
                saved += len(added)
    return saved


def _pick_ashare_trading_cards_text(cycle: str, as_of_date: int, cards_dir: Path, max_per_side: int = 5) -> str:
    """严格无未来函数检索归一化 A 股交易经验卡。"""
    path = cards_dir / f"{_safe_cycle(cycle)}.jsonl"
    raw = _load_jsonl(path)
    eligible = []
    for c in raw:
        meta = c.get("meta") or {}
        end_td = meta.get("end_trade_date")
        if end_td is None:
            continue
        if int(end_td) >= int(as_of_date):
            continue
        if int(end_td) > int(TRAIN_END):
            continue
        eligible.append(c)
    if not eligible:
        return ""

    def _score(card: dict) -> float:
        cf = card.get("counterfactual") or {}
        val = cf.get("delta_R")
        if isinstance(val, (int, float)) and math.isfinite(val):
            return float(val)
        res = (card.get("result") or {}).get("R")
        if isinstance(res, (int, float)) and math.isfinite(res):
            return float(res)
        return 0.0

    wins = sorted((c for c in eligible if _score(c) > 0), key=_score, reverse=True)[:max_per_side]
    losses = sorted((c for c in eligible if _score(c) <= 0), key=_score)[:max_per_side]
    picked = wins + losses
    lines = []
    for i, c in enumerate(picked, 1):
        d = c.get("decision") or {}
        res = c.get("result") or {}
        sc = _score(c)
        lines.append(
            f"[交易例{i} 周期={c.get('cycle', '')} 模拟ΔR={sc:+.3f}]\n"
            f"  动作: {d.get('action')} {d.get('side', '')} 入场{d.get('entry')} 止损{d.get('sl')} "
            f"tp1={d.get('tp1')} tp2={d.get('tp2')}\n"
            f"  理由: {str(c.get('reason', ''))[:160]}\n"
            f"  结果: {res.get('outcome', '')} 净R={res.get('R')}"
        )
    return "\n\n".join(lines)


def _extract_ashare_trading_cards(
    ep_dict: dict,
    df_60m: pd.DataFrame,
    df_1d: pd.DataFrame,
    anonymizer: EpisodeAnonymizer,
    *,
    as_of_date: int,
    end_trade_date: int,
    trading_dates: list[int] | None = None,
) -> list[dict]:
    """抽取归一化价格的 A 股交易经验卡（不含真实代码/名称/日期）。"""
    steps = ep_dict.get("steps") or []
    actionable = [
        (idx, s) for idx, s in enumerate(steps)
        if isinstance(s, dict)
        and (s.get("decision") or {}).get("action") in ("place_stop", "place_limit", "modify", "cancel")
        and (s.get("extra") or {}).get("applied") is not False
    ]
    if not actionable:
        return []

    df_norm = anonymizer.scale_df(df_60m, trading_dates=trading_dates)
    d1_norm = anonymizer.scale_df(df_1d, trading_dates=trading_dates) if df_1d is not None and len(df_1d) > 0 else pd.DataFrame()
    raw_n, hist_n = 20, CONTEXT_BARS
    result = {
        "outcome": ep_dict.get("outcome", ""),
        "R": round(float(ep_dict["net_R"]), 4) if ep_dict.get("net_R") is not None else None,
        "gross_R": round(float(ep_dict["gross_R"]), 4) if ep_dict.get("gross_R") is not None else None,
        "cost_R": round(float(ep_dict["cost_R"]), 4) if ep_dict.get("cost_R") is not None else None,
        "net_R": round(float(ep_dict["net_R"]), 4) if ep_dict.get("net_R") is not None else None,
    }

    cards = []
    for _, s in actionable:
        j = int(s["bar_index"])
        dec = s["decision"]
        extra = s.get("extra") or {}
        win = df_norm.iloc[max(0, j - hist_n + 1):j + 1]
        ref_close_ts = int(df_norm["close_time"].iloc[j]) if "close_time" in df_norm.columns else int(df_norm["time"].iloc[j]) + 3600
        d1_win = daily_closed_before(d1_norm, ref_close_ts, HIGH_CONTEXT_BARS) if not d1_norm.empty and "close_time" in d1_norm.columns else pd.DataFrame()

        scaled_dec = {
            "action": dec.get("action", ""),
            "side": dec.get("side", ""),
            "entry": round(anonymizer.scale_price(dec["entry"]), 2) if dec.get("entry") else 0.0,
            "sl": round(anonymizer.scale_price(dec["sl"]), 2) if dec.get("sl") else 0.0,
            "tp1": round(anonymizer.scale_price(dec["tp1"]), 2) if dec.get("tp1") else 0.0,
            "tp2": round(anonymizer.scale_price(dec["tp2"]), 2) if dec.get("tp2") else 0.0,
        }
        zone_raw = extra.get("zone") or {}
        zone = {}
        if zone_raw.get("upper") and zone_raw.get("lower"):
            zone = {
                "upper": round(anonymizer.scale_price(zone_raw["upper"]), 2),
                "lower": round(anonymizer.scale_price(zone_raw["lower"]), 2),
            }
        step_cycle = _safe_cycle(str(dec.get("cycle") or ep_dict.get("cycle") or "震荡区间"))
        cards.append({
            "card_id": f"{ep_dict['episode_id']}_b{j}",
            "cycle": step_cycle,
            "fmt": 4,
            "credit_R": SCards.action_credit(extra),
            "counterfactual": copy.deepcopy(extra.get("counterfactual")),
            "reaction": copy.deepcopy(extra.get("reaction")),
            "bars": SCards._bars_text(win.tail(raw_n)) if not win.empty else "",
            "bars_struct": SCards.structure_text(win.iloc[:-raw_n], len(win)) if len(win) > raw_n else "",
            "h1_bars": SCards._bars_text(d1_win.tail(raw_n)) if not d1_win.empty else "",
            "h1_struct": SCards.structure_text(d1_win.iloc[:-raw_n], len(d1_win)) if len(d1_win) > raw_n else "",
            "zone": zone,
            "reason": str(dec.get("reason", "")),
            "decision": scaled_dec,
            "result": result.copy(),
            "meta": {
                "episode": ep_dict["episode_id"],
                "bar_index": j,
                "as_of_date": int(as_of_date),
                "end_trade_date": int(end_trade_date),
                "ashare": True,
                "timeframe": "60m",
                "high_timeframe": "1d",
                "price_normalized": True,
            },
        })
    return cards


def _compute_forward_eval(cache: AShareCache, code: str, as_of_date: int) -> dict:
    """计算选股后 5/10/20 个交易日股票收益、基准收益与超额收益（百分点）。"""
    horizons = (5, 10, 20)
    stock_rets: dict[str, float | None] = {f"ret_{h}d": None for h in horizons}
    try:
        stock_rets = cache.get_forward_daily_returns(code, int(as_of_date), horizons)
    except Exception:
        pass

    bench_rets: dict[str, float | None] = {f"ret_{h}d": None for h in horizons}
    idx_code = MAIN_INDICES[0] if MAIN_INDICES else "000001.SH"
    try:
        idx_df = cache.get_index_window(idx_code, 99991231, n_days=10000)
        if idx_df is not None and not idx_df.empty:
            pos_rows = idx_df[idx_df["trade_date"].astype(int) == int(as_of_date)]
            if not pos_rows.empty:
                i0 = int(pos_rows.index[0])
                closes = pd.to_numeric(idx_df["close"], errors="coerce").to_numpy(dtype=float)
                base = closes[i0]
                if base > 0 and math.isfinite(base):
                    for h in horizons:
                        if i0 + h < len(closes) and math.isfinite(closes[i0 + h]):
                            bench_rets[f"ret_{h}d"] = float(closes[i0 + h] / base - 1.0)
    except Exception:
        pass

    out: dict[str, Any] = {"benchmark": idx_code}
    for h in horizons:
        sr = stock_rets.get(f"ret_{h}d")
        br = bench_rets.get(f"ret_{h}d")
        out[f"stock_{h}d"] = round(sr * 100.0, 2) if sr is not None else None
        out[f"bench_{h}d"] = round(br * 100.0, 2) if br is not None else None
        if sr is not None and br is not None:
            out[f"excess_{h}d"] = round((sr - br) * 100.0, 2)
        elif sr is not None:
            out[f"excess_{h}d"] = round(sr * 100.0, 2)
        else:
            out[f"excess_{h}d"] = None
    return out


def _build_chart_payload(df_60m: pd.DataFrame, df_1d: pd.DataFrame, start_index: int,
                         anchor_trade_date: int, trading_dates: list[int] | None = None) -> dict:
    labels_60m = format_relative_labels(df_60m, anchor_trade_date, trading_dates=trading_dates) if not df_60m.empty else []
    bars_60m = []
    for i, (_, r) in enumerate(df_60m.iterrows()):
        hi_lim = r["high_limited"] if "high_limited" in df_60m.columns and pd.notna(r["high_limited"]) else (
            r["limit_up"] if "limit_up" in df_60m.columns and pd.notna(r["limit_up"]) else None
        )
        lo_lim = r["low_limited"] if "low_limited" in df_60m.columns and pd.notna(r["low_limited"]) else (
            r["limit_down"] if "limit_down" in df_60m.columns and pd.notna(r["limit_down"]) else None
        )
        bars_60m.append({
            "i": int(i),
            "t": int(r["time"]),
            "close_t": int(r["close_time"]) if "close_time" in df_60m.columns and pd.notna(r["close_time"]) else int(r["time"]) + 3600,
            "trade_date": int(r["trade_date"]) if "trade_date" in df_60m.columns and pd.notna(r["trade_date"]) else None,
            "slot": str(r["slot"]) if "slot" in df_60m.columns and pd.notna(r["slot"]) else "",
            "rel_label": labels_60m[i] if i < len(labels_60m) else "",
            "o": round(float(r["open"]), 2),
            "h": round(float(r["high"]), 2),
            "l": round(float(r["low"]), 2),
            "c": round(float(r["close"]), 2),
            "vol": float(r["volume"]) if "volume" in df_60m.columns and pd.notna(r["volume"]) else 0.0,
            "ema20": round(float(r["ema20"]), 3) if "ema20" in df_60m.columns and pd.notna(r["ema20"]) else None,
            "limit_up": round(float(hi_lim), 2) if hi_lim is not None else None,
            "limit_down": round(float(lo_lim), 2) if lo_lim is not None else None,
        })

    bars_1d = []
    if df_1d is not None and not df_1d.empty:
        for _, r in df_1d.iterrows():
            bars_1d.append({
                "t": int(r["time"]),
                "close_t": int(r["close_time"]) if "close_time" in df_1d.columns and pd.notna(r["close_time"]) else int(r["time"]),
                "trade_date": int(r["trade_date"]) if "trade_date" in df_1d.columns and pd.notna(r["trade_date"]) else None,
                "o": round(float(r["open"]), 2),
                "h": round(float(r["high"]), 2),
                "l": round(float(r["low"]), 2),
                "c": round(float(r["close"]), 2),
                "vol": float(r["volume"]) if "volume" in df_1d.columns and pd.notna(r["volume"]) else 0.0,
                "ema20": round(float(r["ema20"]), 3) if "ema20" in df_1d.columns and pd.notna(r["ema20"]) else None,
            })

    return {
        "bars_60m": bars_60m,
        "bars_1d": bars_1d,
        "start_index": int(start_index),
        "warmup_len": int(start_index),
    }


def _append_episode_csv(ep_dict: dict, csv_path: Path) -> None:
    meta = ep_dict.get("meta") or {}
    fe = meta.get("forward_eval") or {}
    steps = ep_dict.get("steps") or []
    row = {
        "episode_id": ep_dict["episode_id"],
        "split": meta.get("split", ""),
        "as_of_date": meta.get("as_of_date", ""),
        "code": meta.get("code", ""),
        "name": meta.get("name", ""),
        "alias": meta.get("alias", ""),
        "sector": meta.get("sector", ""),
        "cycle": ep_dict.get("cycle", ""),
        "upper": round(float(ep_dict.get("upper", 0.0)), 2),
        "lower": round(float(ep_dict.get("lower", 0.0)), 2),
        "atr": round(float(ep_dict.get("atr", 0.0)), 3),
        "outcome": ep_dict.get("outcome", ""),
        "gross_R": "" if ep_dict.get("gross_R") is None else round(float(ep_dict["gross_R"]), 4),
        "cost_R": "" if ep_dict.get("cost_R") is None else round(float(ep_dict["cost_R"]), 4),
        "net_R": "" if ep_dict.get("net_R") is None else round(float(ep_dict["net_R"]), 4),
        "result_R": "" if ep_dict.get("result_R") is None else round(float(ep_dict["result_R"]), 4),
        "excess_5d": "" if fe.get("excess_5d") is None else fe["excess_5d"],
        "excess_10d": "" if fe.get("excess_10d") is None else fe["excess_10d"],
        "excess_20d": "" if fe.get("excess_20d") is None else fe["excess_20d"],
        "n_steps": len(steps),
        "n_orders": sum(1 for s in steps if (s.get("decision") or {}).get("action") in ("place_stop", "place_limit")),
        "n_fills": sum(1 for s in steps if (s.get("decision") or {}).get("action") == "filled"),
        "decider": meta.get("decider", ""),
        "model": meta.get("model", ""),
        "prompt_tokens": meta.get("prompt_tokens", 0),
        "completion_tokens": meta.get("completion_tokens", 0),
        "calls": meta.get("calls", 0),
        "audit_ok": bool((meta.get("audit") or {}).get("passed", True)),
    }
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with _csv_lock:
        is_new = not csv_path.exists()
        with csv_path.open("a", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
            if is_new:
                w.writeheader()
            w.writerow(row)


def update_summary_json(
    episodes_dir: Path = EPISODES_DIR,
    summary_path: Path = SUMMARY_JSON,
    cards_dir: Path = CARDS_DIR,
    selection_cards_dir: Path = SELECTION_CARDS_DIR,
) -> dict:
    """汇总全部已落盘 A 股回测局（Train vs Test 对比与经验卡数量）。"""
    with _summary_lock:
        episodes = []
        if episodes_dir.exists():
            for p in sorted(episodes_dir.glob("*.json")):
                if p.name == summary_path.name:
                    continue
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                    if isinstance(data, dict) and data.get("episode_id"):
                        episodes.append(data)
                except (OSError, json.JSONDecodeError):
                    continue

        def _agg(items: list[dict]) -> dict:
            nets = [float(x["net_R"]) for x in items if x.get("net_R") is not None]
            grosses = [float(x["gross_R"]) for x in items if x.get("gross_R") is not None]
            costs = [float(x["cost_R"]) for x in items if x.get("cost_R") is not None]
            ex20 = [
                float((x.get("meta") or {}).get("forward_eval", {}).get("excess_20d"))
                for x in items
                if ((x.get("meta") or {}).get("forward_eval") or {}).get("excess_20d") is not None
            ]
            ex5 = [
                float((x.get("meta") or {}).get("forward_eval", {}).get("excess_5d"))
                for x in items
                if ((x.get("meta") or {}).get("forward_eval") or {}).get("excess_5d") is not None
            ]
            wins = sum(1 for r in nets if r > 0)
            return {
                "episodes": len(items),
                "traded": len(nets),
                "win_rate": round(wins / len(nets), 4) if nets else None,
                "avg_gross_R": round(sum(grosses) / len(grosses), 4) if grosses else None,
                "avg_cost_R": round(sum(costs) / len(costs), 4) if costs else None,
                "avg_net_R": round(sum(nets) / len(nets), 4) if nets else None,
                "total_net_R": round(sum(nets), 4) if nets else 0.0,
                "avg_excess_5d": round(sum(ex5) / len(ex5), 2) if ex5 else None,
                "avg_excess_20d": round(sum(ex20) / len(ex20), 2) if ex20 else None,
            }

        train_eps = [e for e in episodes if (e.get("meta") or {}).get("split") == "train"]
        test_eps = [e for e in episodes if (e.get("meta") or {}).get("split") == "test"]
        trading_cards_total = 0
        if cards_dir.exists():
            for p in cards_dir.glob("*.jsonl"):
                trading_cards_total += len(_load_jsonl(p))
        sel_stats = SelectionCardStore(selection_cards_dir).stats()

        summary = {
            "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "total_episodes": len(episodes),
            "overall": _agg(episodes),
            "train": _agg(train_eps),
            "test": _agg(test_eps),
            "cards": {
                "trading_cards": trading_cards_total,
                "selection_cards": sel_stats["total"],
                "selection_by_regime": sel_stats["by_regime"],
            },
        }
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = summary_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, summary_path)
        return summary


def run_ashare_episode(
    cache: AShareCache,
    as_of_date: int,
    *,
    split: str,
    episode_id: str,
    selector,
    decider_factory: Callable[..., Any],
    rng: random.Random,
    sync_fn: Callable[[str, int, int], None] | None = None,
    decider_name: str = "dummy",
    model_name: str = "",
    episodes_dir: Path = EPISODES_DIR,
    cards_dir: Path = CARDS_DIR,
    selection_cards_dir: Path = SELECTION_CARDS_DIR,
    episodes_csv: Path = EPISODES_CSV,
    summary_json: Path = SUMMARY_JSON,
    save_cards_flag: bool = True,
) -> dict | None:
    """运行单局完整的 A 股「选股 -> 脱敏 -> 60m+1d 执行 -> 评估 -> 经验卡」流程。"""
    as_of = int(as_of_date)
    pool = build_candidate_pool(cache, as_of, rng)
    sel_store = SelectionCardStore(selection_cards_dir)
    sel_cards = sel_store.pick_cards(pool["market_regime"], as_of, max_cards=10)
    sel_cards_txt = sel_store.format_cards_text(sel_cards)
    sel_res = selector.select(pool, sel_cards_txt)

    chosen_alias = str(sel_res.get("select", "skip"))
    if chosen_alias == "skip":
        return None
    chosen = next((c for c in pool["candidates"] if c["alias"] == chosen_alias), None)
    if chosen is None:
        return None
    chosen["selected"] = True

    code = chosen["code"]
    name = chosen["name"]
    sector = chosen["sector"]

    # 定位前后交易日边界
    all_tds = cache.get_trading_dates(0, 99991231)
    if not all_tds:
        return None
    after_tds = [d for d in all_tds if d > as_of]
    if split == "train":
        after_tds = [d for d in after_tds if d <= TRAIN_END]
    if not after_tds:
        return None
    n_fwd_days = max(25, math.ceil(MAX_BARS / 4) + 8)
    end_date = after_tds[min(len(after_tds) - 1, n_fwd_days - 1)]

    before_tds = [d for d in all_tds if d <= as_of]
    n_back_days = max(60, math.ceil(WARMUP_BARS / 4) + 25)
    start_date = before_tds[max(0, len(before_tds) - n_back_days)]
    daily_start = before_tds[max(0, len(before_tds) - max(HIGH_CONTEXT_BARS + 50, 120))]

    if sync_fn is not None:
        sync_fn(code, start_date, end_date)

    df_60m = cache.load_60m_adjusted(code, as_of, start_date=start_date, end_date=end_date)
    df_1d = cache.load_daily_adjusted(code, as_of, start_date=daily_start, end_date=end_date)
    if df_60m is None or df_60m.empty:
        return None

    # 找到 as_of_date 收盘后的第一根 60m K 线作为 start_index
    after_mask = df_60m["trade_date"].astype(int) > as_of
    if not after_mask.any():
        return None
    start_index = int(np.flatnonzero(after_mask.to_numpy())[0])
    if start_index < 20 or len(df_60m) - start_index < 2:
        return None

    anchor_close = float(df_60m["close"].iloc[start_index - 1])
    if not math.isfinite(anchor_close) or anchor_close <= 0:
        return None

    anonymizer = EpisodeAnonymizer(
        alias=chosen_alias,
        sector_name=sector,
        real_code=code,
        real_name=name,
        anchor_close=anchor_close,
        anchor_trade_date=as_of,
    )

    # 行业排名匿名摘要
    ind_ranks = pool.get("industry_ranks") or []
    sec_rank = None
    sec_ret_20d = None
    for idx, item in enumerate(ind_ranks, 1):
        if isinstance(item, dict) and str(item.get("name") or item.get("sector") or "") == sector:
            sec_rank = idx
            raw_r = item.get("ret_20d")
            if raw_r is not None and math.isfinite(float(raw_r)):
                sec_ret_20d = float(raw_r) * 100.0 if abs(float(raw_r)) <= 1.0 else float(raw_r)
            break
    sector_ctx = {
        "market_regime": sel_res.get("regime") or pool["market_regime"],
        "market_summary": pool.get("market_summary") or {},
        "sector_rank": sec_rank,
        "sector_total": len(ind_ranks) if ind_ranks else None,
        "sector_ret_20d": round(sec_ret_20d, 2) if sec_ret_20d is not None else None,
        "thesis": sel_res.get("thesis", ""),
    }

    # 归一化日线用于安全投喂 AI（按当前 60m 收盘时间戳动态截断，严防未来函数）
    df_1d_norm = anonymizer.scale_df(df_1d, trading_dates=all_tds) if df_1d is not None and not df_1d.empty else pd.DataFrame()

    def _daily_provider(frame: pd.DataFrame) -> pd.DataFrame:
        if df_1d_norm.empty or frame is None or frame.empty:
            return pd.DataFrame()
        if "close_time" in frame.columns and pd.notna(frame["close_time"].iloc[-1]):
            ref_ct = int(frame["close_time"].iloc[-1])
        else:
            ref_ct = int(frame["time"].iloc[-1]) + 3600
        return daily_closed_before(df_1d_norm, ref_ct, HIGH_CONTEXT_BARS)

    def _card_provider(cycle: str, around_time: int | None = None) -> str:
        return _pick_ashare_trading_cards_text(cycle, as_of, cards_dir)

    # 暂存并恢复 sim.config 全局配置，避免污染加密货币/外汇引擎
    saved_cfg = {
        k: getattr(SC, k)
        for k in (
            "WARMUP_BARS", "CONTEXT_BARS", "MAX_BARS", "CARDS_DIR",
            "BASE_TF_SEC", "HIGH_TF_SEC", "BASE_TF_LABEL", "HIGH_TF_LABEL",
            "USE_TICK_FOR_SAME_BAR",
        )
    }
    try:
        SC.WARMUP_BARS = min(WARMUP_BARS, start_index)
        SC.CONTEXT_BARS = min(CONTEXT_BARS, start_index)
        SC.MAX_BARS = MAX_BARS
        SC.CARDS_DIR = cards_dir
        SC.BASE_TF_SEC = 3600
        SC.HIGH_TF_SEC = 86400
        SC.BASE_TF_LABEL = "60m"
        SC.HIGH_TF_LABEL = "1d"
        SC.USE_TICK_FOR_SAME_BAR = False

        inner = decider_factory(
            anonymizer=anonymizer,
            daily_provider=_daily_provider,
            sector_ctx=sector_ctx,
            as_of_date=as_of,
            card_provider=_card_provider,
        )
        wrapper = AnonymizedDeciderWrapper(
            inner,
            anonymizer,
            trading_dates=all_tds,
            forbidden_codes=[code],
            forbidden_names=[name],
        )
        costs = AShareCosts(
            buy_commission=BUY_COMMISSION_BPS,
            sell_commission=SELL_COMMISSION_BPS,
            sell_stamp_duty=SELL_STAMP_DUTY_BPS,
            transfer_fee=TRANSFER_FEE_BPS,
            slippage=SLIPPAGE_BPS,
        )
        rules = AShareRules()
        ep = run_episode(
            df_60m,
            wrapper,
            episode_id,
            rng,
            train_only=(split == "train"),
            start_index=start_index,
            costs=costs,
            market_rules=rules,
        )

        # 组装 JSON 字典并打 T+1 三重障碍标签
        ep_dict = asdict(ep)
        for s in ep_dict.get("steps") or []:
            ex = s.get("extra")
            if isinstance(ex, dict) and ex.get("trace") is not None:
                ex["trace"] = _trim_trace(ex["trace"])

        sel_usage = sel_res.get("usage") or {}
        dec_usage = getattr(wrapper, "usage", {}) or {}
        total_prompt_tokens = int(sel_usage.get("prompt_tokens", 0)) + int(dec_usage.get("prompt", 0))
        total_comp_tokens = int(sel_usage.get("completion_tokens", 0)) + int(dec_usage.get("completion", 0))
        total_calls = int(sel_usage.get("calls", 0)) + int(dec_usage.get("calls", 0))

        sel_audit = sel_res.get("prompt_audit") or {"ok": True, "leaks": []}
        wrap_audit = wrapper.audit_summary()
        combined_violations = list(sel_audit.get("leaks") or []) + list(wrap_audit.get("violations") or [])
        audit_summary = {
            "passed": len(combined_violations) == 0,
            "violations": combined_violations,
            "checks_run": int(wrap_audit.get("checks_run", 0)) + (1 if sel_audit else 0),
        }

        end_bar_idx = max(
            (int(s["bar_index"]) for s in ep_dict.get("steps") or [] if s.get("bar_index") is not None),
            default=start_index,
        )
        end_bar_idx = min(end_bar_idx, len(df_60m) - 1)
        end_trade_date = int(df_60m["trade_date"].iloc[end_bar_idx])

        forward_eval = _compute_forward_eval(cache, code, as_of)
        # 匿名化候选池记录（给 UI 选股审计展示）
        safe_pool_candidates = [
            {
                "alias": c["alias"],
                "sector": c["sector"],
                "ret_5d": c["ret_5d"],
                "ret_20d": c["ret_20d"],
                "vol_ratio": c["vol_ratio"],
                "dist_ema20_atr": c["dist_ema20_atr"],
                "avg_amount_yi": c["avg_amount_yi"],
                "close_pos_20d": c["close_pos_20d"],
                "slice_tag": c["slice_tag"],
                "selected": bool(c.get("selected", False)),
            }
            for c in pool["candidates"]
        ]

        ep_dict["meta"] = {
            "ashare": True,
            "split": split,
            "as_of_date": as_of,
            "end_trade_date": end_trade_date,
            "code": code,
            "name": name,
            "alias": chosen_alias,
            "sector": sector,
            "price_scale": round(anonymizer.scale, 6),
            "anchor_close": round(anchor_close, 4),
            "timeframe": "60m",
            "high_timeframe": "1d",
            "decider": decider_name,
            "model": model_name,
            "calls": total_calls,
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_comp_tokens,
            "selection": {
                "select": chosen_alias,
                "regime": sel_res.get("regime") or pool["market_regime"],
                "thesis": sel_res.get("thesis", ""),
                "candidates_seen": len(pool["candidates"]),
                "candidates": safe_pool_candidates,
                "market_summary": pool.get("market_summary") or {},
                "trace": _trim_trace(sel_res.get("trace")),
            },
            "forward_eval": forward_eval,
            "audit": audit_summary,
            "labels": {},
            "chart": _build_chart_payload(df_60m, df_1d, start_index, as_of, trading_dates=all_tds),
        }

        ep_labels = SLabels.compute_labels(ep_dict, df_60m)
        ep_dict["labels"] = ep_labels
        ep_dict["meta"]["labels"] = ep_labels

        # 落盘 JSON & CSV
        episodes_dir.mkdir(parents=True, exist_ok=True)
        ep_path = episodes_dir / f"{episode_id}.json"
        ep_path.write_text(json.dumps(ep_dict, ensure_ascii=False, indent=2), encoding="utf-8")
        _append_episode_csv(ep_dict, episodes_csv)

        # 保存交易经验卡与选股经验卡
        if save_cards_flag:
            t_cards = _extract_ashare_trading_cards(
                ep_dict, df_60m, df_1d, anonymizer,
                as_of_date=as_of, end_trade_date=end_trade_date, trading_dates=all_tds,
            )
            _save_ashare_trading_cards(t_cards, cards_dir)

            sel_store.save_card({
                "card_id": f"selcard_{episode_id}",
                "episode_id": episode_id,
                "regime": sel_res.get("regime") or pool["market_regime"],
                "as_of_date": as_of,
                "end_trade_date": end_trade_date,
                "split": split,
                "thesis": sel_res.get("thesis", ""),
                "features": {
                    "slice_tag": chosen.get("slice_tag"),
                    "ret_5d": chosen.get("ret_5d"),
                    "ret_20d": chosen.get("ret_20d"),
                    "vol_ratio": chosen.get("vol_ratio"),
                    "dist_ema20_atr": chosen.get("dist_ema20_atr"),
                    "avg_amount_yi": chosen.get("avg_amount_yi"),
                    "close_pos_20d": chosen.get("close_pos_20d"),
                },
                "forward_eval": forward_eval,
                "excess_return_5d": forward_eval.get("excess_5d"),
                "excess_return_20d": forward_eval.get("excess_20d"),
                "net_R": ep_dict.get("net_R"),
            })

        update_summary_json(episodes_dir, summary_json, cards_dir, selection_cards_dir)
        return ep_dict
    finally:
        for k, v in saved_cfg.items():
            setattr(SC, k, v)


def _default_decider_factory(decider_type: str):
    if decider_type == "ai":
        def _factory(*, anonymizer, daily_provider, sector_ctx, as_of_date, card_provider):
            return AIDecider(
                card_provider=card_provider,
                around_time=as_of_date,
                prompt_builder=AP,
                state_formatter=AP.state_to_text,
                daily_provider=daily_provider,
                sector_context=sector_ctx,
            )
        return _factory

    def _dummy_factory(*, anonymizer, daily_provider, sector_ctx, as_of_date, card_provider):
        return AShareDummyDecider(daily_provider=daily_provider, sector_context=sector_ctx)
    return _dummy_factory


def run_backtest_batch(
    split: str,
    episodes: int,
    decider: str = "dummy",
    seed: int = 42,
    cache_db: Path | str = CACHE_DB,
    no_sync: bool = False,
    progress_cb: Callable[[dict], None] | None = None,
) -> dict:
    """批量运行 A 股回测局（Train 或 Test）。"""
    if split not in ("train", "test"):
        raise ValueError(f"split 必须是 train 或 test，收到 {split!r}")
    rng = random.Random(seed)
    cache = AShareCache(cache_db)

    lo_date, hi_date = (TRAIN_START, TRAIN_END) if split == "train" else (TEST_START, TEST_END)
    dates = cache.get_trading_dates(lo_date, hi_date)
    # 需要留出前序预热与后序评估空间
    if len(dates) < 60:
        raise RuntimeError(f"{split} 区间可用交易日不足（当前 {len(dates)} 天）")
    sample_dates = dates[max(1, len(dates) // 5):max(2, len(dates) - 25)]
    if not sample_dates:
        sample_dates = dates

    selector = AISelector() if decider == "ai" else DummySelector()
    decider_factory = _default_decider_factory(decider)
    model_name = ""
    if decider == "ai":
        try:
            from sim import llm
            model_name = str(llm.model_config().get("model", ""))
        except Exception:
            model_name = ""

    sync_fn = None
    galaxy_client = None
    if not no_sync:
        try:
            from .galaxy_data import GalaxyDataClient
            galaxy_client = GalaxyDataClient()
            galaxy_client.__enter__()

            def _sync(code: str, start_d: int, end_d: int) -> None:
                if not cache.has_60m_coverage(code, start_d, end_d):
                    galaxy_client.ensure_60m_bars(cache, code, start_d, end_d)
            sync_fn = _sync
        except Exception:
            if galaxy_client is not None:
                try:
                    galaxy_client.__exit__(None, None, None)
                except Exception:
                    pass
                galaxy_client = None
            sync_fn = None

    results = []
    skipped = 0
    existing_ids = set()
    if EPISODES_DIR.exists():
        existing_ids = {p.stem for p in EPISODES_DIR.glob("ashare_*.json")}

    try:
        seq = 1
        attempts = 0
        max_attempts = max(episodes * 5, 20)
        while len(results) < episodes and attempts < max_attempts:
            attempts += 1
            as_of = rng.choice(sample_dates)
            while f"ashare_{split}_{seq:04d}" in existing_ids:
                seq += 1
            ep_id = f"ashare_{split}_{seq:04d}"
            existing_ids.add(ep_id)
            seq += 1

            t0 = time.time()
            ep = run_ashare_episode(
                cache,
                as_of,
                split=split,
                episode_id=ep_id,
                selector=selector,
                decider_factory=decider_factory,
                rng=rng,
                sync_fn=sync_fn,
                decider_name=decider,
                model_name=model_name,
                save_cards_flag=(split == "train"),
            )
            if ep is None:
                skipped += 1
                if progress_cb:
                    progress_cb({"done": len(results), "target": episodes, "skipped": skipped, "status": "skip"})
                continue
            results.append(ep)
            if progress_cb:
                progress_cb({
                    "done": len(results),
                    "target": episodes,
                    "skipped": skipped,
                    "episode_id": ep_id,
                    "outcome": ep.get("outcome"),
                    "net_R": ep.get("net_R"),
                    "elapsed_sec": round(time.time() - t0, 2),
                })
    finally:
        if galaxy_client is not None:
            try:
                galaxy_client.__exit__(None, None, None)
            except Exception:
                pass

    summary = update_summary_json()
    return {
        "split": split,
        "decider": decider,
        "completed": len(results),
        "skipped": skipped,
        "summary": summary,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="A股主板 AI 价格行为回测引擎")
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--decider", choices=["dummy", "ai"], default="dummy")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-db", type=str, default=str(CACHE_DB))
    parser.add_argument("--no-sync", action="store_true")
    args = parser.parse_args(argv)

    def _log(info: dict) -> None:
        if info.get("status") == "skip":
            print(f"  [跳过] 已完成 {info['done']}/{info['target']} (累计跳过 {info['skipped']})")
        else:
            print(
                f"  [{info['done']}/{info['target']}] {info.get('episode_id')} "
                f"结局={info.get('outcome')} 净R={info.get('net_R')} ({info.get('elapsed_sec')}s)"
            )

    res = run_backtest_batch(
        split=args.split,
        episodes=args.episodes,
        decider=args.decider,
        seed=args.seed,
        cache_db=args.cache_db,
        no_sync=args.no_sync,
        progress_cb=_log,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
