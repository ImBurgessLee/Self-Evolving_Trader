"""A股工作台 FastAPI 路由。

提供概览、回放局列表/详情、经验卡分页、后台回测任务与模型配置接口。
所有文件系统访问均做了空目录容错与路径穿越校验。
"""
from __future__ import annotations

import datetime as dt
import inspect
import json
import math
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Query
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from ashare.config import (
    CACHE_DB,
    CARDS_DIR as TRADING_CARDS_DIR,
    EPISODES_DIR,
    SELECTION_CARDS_DIR,
)

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
ASHARE_HTML = STATIC_DIR / "ashare.html"
# R2-P0-7：A 股工作台独立模型配置，绝不写原版实盘的 web/.model_cfg.json。
ASHARE_MODEL_CFG_FILE = ROOT / "web" / ".ashare_model_cfg.json"

PAGE_SIZE = 8
EPISODE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
DEFAULT_CYCLES = ["极速上涨", "极速下跌", "上涨通道", "下跌通道", "震荡区间"]
PREVIEW_LIMIT = 700
CARD_LONG_TEXT_FIELDS = (
    "reason",
    "zone_reason",
    "summary",
    "after",
    "thesis",
    "lesson",
    "bars",
    "bars_struct",
    "h1_bars",
    "h1_struct",
    "cards_text",
)

try:
    from sim.config import CYCLES as _SIM_CYCLES
    CYCLES = list(_SIM_CYCLES)
except Exception:
    CYCLES = list(DEFAULT_CYCLES)

router = APIRouter()

# ---------------------------------------------------------------------------
# 后台回测任务状态（单并发守护线程）
# ---------------------------------------------------------------------------
_JOB_LOCK = threading.Lock()
_MAX_LOGS = 200
_MAX_RECENT_RESULTS = 30
_LIVE_EPISODE: dict[str, Any] | None = None
_STOP_EVENT: threading.Event | None = None
_JOB_STATE: dict[str, Any] = {
    "running": False,
    "job_id": None,
    "split": None,
    "episodes": 0,
    "done": 0,
    "completed": 0,
    "attempted": 0,
    "skipped": 0,
    "data_missing": 0,
    "errors": 0,
    "last_error": None,
    "total": 0,
    "decider": None,
    "seed": None,
    "latest_episode": None,
    "error": None,
    "logs": [],
    "started_at": None,
    "started_ts": None,
    "finished_at": None,
    # 实时训练进度扩展字段
    "stage": "idle",
    "stage_label": "空闲就绪",
    "current_episode_id": None,
    "current_as_of_date": None,
    "current_symbol": "",
    "current_cycle": "",
    "current_rel_label": "",
    "current_step": 0,
    "current_bar_step": 0,
    "max_bars": 0,
    "last_action": "",
    "last_reason": "",
    "position_status": "flat",
    "position_pct": 0,
    "position_summary": "空仓",
    "position_t1_locked": False,
    "terminal_status": "",
    "calls": 0,
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "cards_added_trading": 0,
    "cards_added_selection": 0,
    "stop_requested": False,
    "stopped": False,
    "live_version": 0,
    "recent_results": [],
}


def _now_iso() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _append_log(msg: str) -> None:
    text = f"[{dt.datetime.now().strftime('%H:%M:%S')}] {str(msg).strip()}"
    with _JOB_LOCK:
        logs = _JOB_STATE["logs"]
        logs.append(text)
        if len(logs) > _MAX_LOGS:
            del logs[:-_MAX_LOGS]


def _job_snapshot() -> dict[str, Any]:
    with _JOB_LOCK:
        return {
            **{k: v for k, v in _JOB_STATE.items() if k not in ("logs", "recent_results")},
            "logs": list(_JOB_STATE["logs"]),
            "recent_results": list(_JOB_STATE["recent_results"]),
        }


def _json_safe(obj: Any) -> Any:
    """递归把 NaN/Inf 替换成 None，保证实时快照严格可 JSON 序列化。"""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, int):
        return obj
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(v) for v in obj]
    return obj


def _live_snapshot() -> dict[str, Any]:
    with _JOB_LOCK:
        return _json_safe({
            "live_version": int(_JOB_STATE.get("live_version") or 0),
            "running": bool(_JOB_STATE.get("running")),
            "job_id": _JOB_STATE.get("job_id"),
            "stage": _JOB_STATE.get("stage") or "idle",
            "stage_label": _JOB_STATE.get("stage_label") or "",
            "episode_id": _JOB_STATE.get("current_episode_id"),
            "episode": _LIVE_EPISODE,
        })


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
def _num(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _int_or_none(val: Any) -> int | None:
    """把批次统计字段可靠地收敛为整数；布尔或非法值返回 None。"""
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return int(f)


def _avg(values: list[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 6)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError, TypeError):
        return None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                    if isinstance(item, dict):
                        out.append(item)
                except ValueError:
                    continue
    except (OSError, UnicodeError):
        return []
    return out


def _normalize_base(base: Any) -> str:
    """与 sim.llm._normalize_base 一致：补齐百炼 Token Plan 版本路径。"""
    text = str(base or "").strip()
    token_plan = "https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode"
    if text.rstrip("/") == token_plan:
        return token_plan + "/v1"
    return text


def _mask_key(key: str) -> str:
    if not key:
        return ""
    if len(key) <= 8:
        return "****"
    return key[:3] + "****" + key[-4:]


def _read_ashare_model_cfg() -> dict[str, Any] | None:
    try:
        data = json.loads(Path(ASHARE_MODEL_CFG_FILE).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def _effective_ashare_model_cfg(data: dict[str, Any]) -> dict[str, str]:
    """P1-4-cfg：把 A 股配置补齐为完整 base/model/key（空字段用自身默认）。

    只配置 key/model 时走 legacy 接口；只配置 base 时使用该接口的默认模型。
    绝不读取/继承原版实盘 ``sim.llm.OVERRIDE_*``（``web/.model_cfg.json``）。
    """
    raw_base = _normalize_base(data.get("base"))
    raw_model = str(data.get("model") or "").strip()
    raw_key = str(data.get("key") or "").strip()
    try:
        from sim import llm
        legacy_base = _normalize_base(getattr(llm, "_LEGACY_BASE", ""))
        default_base = _normalize_base(getattr(llm, "BASE", ""))
        legacy_model = str(getattr(llm, "_LEGACY_MODEL", "") or "").strip()
        default_model = str(getattr(llm, "MODEL", "") or "").strip()
    except Exception:
        legacy_base = default_base = legacy_model = default_model = ""
    base = raw_base or (legacy_base if (raw_model or raw_key) else default_base)
    if not base:
        base = legacy_base or default_base
    if raw_model:
        model = raw_model
    elif legacy_base and base.rstrip("/") == legacy_base.rstrip("/"):
        model = legacy_model
    else:
        model = default_model or legacy_model
    return {"base": base, "model": model, "key": raw_key}


def _safe_model_config() -> dict[str, Any]:
    """优先读取 A 股独立配置文件；不存在时只读回退 sim.llm.model_config()。

    绝不调用 ``sim.llm.set_overrides``，因此原版实盘的全局 OVERRIDE_* 与
    ``web/.model_cfg.json`` 永远不会被 A 股工作台读写。
    """
    data = _read_ashare_model_cfg()
    if data is not None:
        cfg = _effective_ashare_model_cfg(data)
        base = cfg["base"]
        model = cfg["model"]
        key = cfg["key"]
        return {
            "base": base,
            "model": model,
            "key_mask": _mask_key(key),
            "has_key": bool(key),
            "is_custom": bool(
                _normalize_base(data.get("base"))
                or str(data.get("model") or "").strip()
                or str(data.get("key") or "").strip()
            ),
            "source": "ashare",
        }
    try:
        from sim import llm
        cfg = llm.model_config()
        if isinstance(cfg, dict):
            return {
                "base": cfg.get("base", ""),
                "model": cfg.get("model", ""),
                "key_mask": cfg.get("key_mask", ""),
                "has_key": bool(cfg.get("has_key")),
                "is_custom": bool(cfg.get("is_custom")),
                "source": "fallback",
            }
    except Exception as exc:
        return {
            "base": "",
            "model": "",
            "key_mask": "",
            "has_key": False,
            "is_custom": False,
            "source": "fallback",
            "error": str(exc),
        }
    return {
        "base": "", "model": "", "key_mask": "", "has_key": False,
        "is_custom": False, "source": "fallback",
    }

def _cache_stats() -> dict[str, Any]:
    cache_path = Path(CACHE_DB)
    try:
        from ashare.cache import AShareCache
        if cache_path.is_file():
            cache = AShareCache(cache_path)
            try:
                res = cache.stats()
            finally:
                cache.close()
            if isinstance(res, dict):
                return {
                    "available": bool(res.get("daily_rows", 0) or res.get("stock_count", 0)),
                    "path": str(cache_path),
                    "symbols": int(res.get("mainboard_count") or res.get("stock_count") or 0),
                    "daily_rows": int(res.get("daily_rows") or 0),
                    "bars_60m_rows": int(res.get("bars_60m_rows") or 0),
                    "index_count": int(res.get("index_count") or 0),
                    "min_date": res.get("min_date"),
                    "max_date": res.get("max_date"),
                    "size_mb": round(cache_path.stat().st_size / (1024 * 1024), 2),
                }
    except Exception as exc:
        return {
            "available": False,
            "path": str(cache_path),
            "files": 0,
            "symbols": 0,
            "daily_rows": 0,
            "bars_60m_rows": 0,
            "index_count": 0,
            "size_mb": 0.0,
            "error": f"{type(exc).__name__}: {exc}",
        }

    size_mb = 0.0
    if cache_path.is_file():
        try:
            size_mb = round(cache_path.stat().st_size / (1024 * 1024), 2)
        except OSError:
            size_mb = 0.0
    return {
        "available": False,
        "path": str(cache_path),
        "files": 1 if cache_path.is_file() else 0,
        "symbols": 0,
        "daily_rows": 0,
        "bars_60m_rows": 0,
        "index_count": 0,
        "size_mb": size_mb,
    }


def _selected_from_selection(meta: dict[str, Any], selection: dict[str, Any]) -> dict[str, str]:
    """把 selection.select 的脱敏别名回填到候选股，补齐代码/名称/板块。"""
    candidates = selection.get("candidates")
    cand_list = [c for c in candidates if isinstance(c, dict)] if isinstance(candidates, list) else []
    alias = str(
        selection.get("select")
        or selection.get("selected_alias")
        or ""
    ).strip()
    code = str(selection.get("selected_code") or "").strip()
    chosen: dict[str, Any] | None = None
    for cand in cand_list:
        cand_alias = str(cand.get("alias") or "").strip()
        cand_code = str(cand.get("code") or "").strip()
        if (alias and cand_alias == alias) or (code and cand_code == code):
            chosen = cand
            break
    if chosen is None:
        chosen = next((c for c in cand_list if c.get("selected") is True), None)
    if chosen is None and len(cand_list) == 1:
        chosen = cand_list[0]
    chosen = chosen or {}

    def _pick(primary: Any, fallback: Any) -> str:
        text = str(primary or "").strip()
        return text or str(fallback or "").strip()

    return {
        "code": _pick(meta.get("code") or code, chosen.get("code")),
        "name": _pick(meta.get("name") or selection.get("selected_name"), chosen.get("name")),
        "alias": _pick(meta.get("alias") or alias, chosen.get("alias")),
        "sector": _pick(meta.get("sector") or selection.get("selected_sector"), chosen.get("sector")),
    }


def _episode_summary(data: dict[str, Any], fallback_id: str) -> dict[str, Any]:
    meta = data.get("meta") if isinstance(data.get("meta"), dict) else {}
    selection = meta.get("selection") if isinstance(meta.get("selection"), dict) else {}
    fwd = meta.get("forward_eval") if isinstance(meta.get("forward_eval"), dict) else {}
    audit = meta.get("audit") if isinstance(meta.get("audit"), dict) else {}
    steps = data.get("steps") if isinstance(data.get("steps"), list) else []

    net_r = _num(data.get("net_R"))
    if net_r is None:
        net_r = _num(data.get("result_R"))
    gross_r = _num(data.get("gross_R"))
    cost_r = _num(data.get("cost_R"))

    as_of = meta.get("as_of_date")
    try:
        as_of_int = int(as_of) if as_of is not None else 0
    except (TypeError, ValueError):
        as_of_int = 0

    violations = audit.get("violations") if isinstance(audit.get("violations"), list) else []
    selected = _selected_from_selection(meta, selection)
    calls = _int_or_none(meta.get("calls"))
    outcome = str(data.get("outcome") or "")
    unsellable_deferred = bool(meta.get("unsellable_deferred")) or "不可卖" in outcome

    return {
        "episode_id": str(data.get("episode_id") or fallback_id),
        "split": str(meta.get("split") or "unknown"),
        "as_of_date": as_of_int,
        "real_time_start": str(data.get("real_time_start") or ""),
        "code": selected["code"],
        "name": selected["name"],
        "alias": selected["alias"],
        "sector": selected["sector"],
        "cycle": str(data.get("cycle") or ""),
        "outcome": outcome,
        "unsellable_deferred": unsellable_deferred,
        "result_R": _num(data.get("result_R")),
        "gross_R": gross_r,
        "cost_R": cost_r,
        "net_R": net_r,
        "cost_bps": data.get("cost_bps") if isinstance(data.get("cost_bps"), dict) else _num(data.get("cost_bps")),
        "steps_count": len(steps),
        "decider": str(meta.get("decider") or ""),
        "model": str(meta.get("model") or ""),
        "calls": calls if calls is not None else 0,
        "market_regime": str(selection.get("market_regime") or selection.get("regime") or ""),
        "ret_5d": _num(fwd.get("ret_5d") if fwd.get("ret_5d") is not None else fwd.get("stock_5d")),
        "ret_10d": _num(fwd.get("ret_10d") if fwd.get("ret_10d") is not None else fwd.get("stock_10d")),
        "ret_20d": _num(fwd.get("ret_20d") if fwd.get("ret_20d") is not None else fwd.get("stock_20d")),
        "excess_5d": _num(fwd.get("excess_5d")),
        "excess_10d": _num(fwd.get("excess_10d")),
        "excess_20d": _num(fwd.get("excess_20d")),
        "audit_passed": audit.get("passed") if isinstance(audit.get("passed"), bool) else None,
        "audit_violations_count": len(violations),
        "price_scale": _num(meta.get("price_scale")),
        "anchor_close": _num(meta.get("anchor_close")),
    }


def _load_episode_summaries(split: str = "all") -> list[dict[str, Any]]:
    if not EPISODES_DIR.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    for path in EPISODES_DIR.glob("*.json"):
        if path.stem == "summary" or not EPISODE_ID_RE.match(path.stem):
            continue
        data = _read_json(path)
        if not data or not data.get("episode_id"):
            continue
        row = _episode_summary(data, path.stem)
        if split != "all" and row["split"] != split:
            continue
        rows.append(row)
    rows.sort(key=lambda r: (r["as_of_date"], r["episode_id"]), reverse=True)
    return rows


def _summarize_episodes(rows: list[dict[str, Any]]) -> dict[str, Any]:
    net_rs = [r["net_R"] for r in rows if r["net_R"] is not None]
    gross_rs = [r["gross_R"] for r in rows if r["gross_R"] is not None]
    cost_rs = [r["cost_R"] for r in rows if r["cost_R"] is not None]
    exc10 = [r["excess_10d"] for r in rows if r["excess_10d"] is not None]
    exc20 = [r["excess_20d"] for r in rows if r["excess_20d"] is not None]
    exc5 = [r["excess_5d"] for r in rows if r["excess_5d"] is not None]
    ret5 = [r["ret_5d"] for r in rows if r["ret_5d"] is not None]
    ret10 = [r["ret_10d"] for r in rows if r["ret_10d"] is not None]
    ret20 = [r["ret_20d"] for r in rows if r["ret_20d"] is not None]

    wins = sum(1 for v in net_rs if v > 0)
    losses = sum(1 for v in net_rs if v < 0)
    flats = len(net_rs) - wins - losses
    win_rate = round(wins / len(net_rs), 4) if net_rs else None

    audit_checked = [r for r in rows if r["audit_passed"] is not None]
    audit_passed = sum(1 for r in audit_checked if r["audit_passed"] is True)
    audit_failed = len(audit_checked) - audit_passed
    unsellable = sum(
        1 for r in rows
        if r.get("unsellable_deferred") or "不可卖" in str(r.get("outcome") or "")
    )

    return {
        "episodes": len(rows),
        "traded": len(net_rs),
        "entry_rate": round(len(net_rs) / len(rows), 4) if rows else None,
        "unsellable_deferred": unsellable,
        "wins": wins,
        "losses": losses,
        "flats": flats,
        "win_rate": win_rate,
        "total_net_R": round(sum(net_rs), 4) if net_rs else 0.0,
        "avg_net_R": _avg(net_rs),
        "avg_gross_R": _avg(gross_rs),
        "avg_cost_R": _avg(cost_rs),
        "avg_ret_5d": _avg(ret5),
        "avg_ret_10d": _avg(ret10),
        "avg_ret_20d": _avg(ret20),
        "avg_excess_5d": _avg(exc5),
        "avg_excess_10d": _avg(exc10),
        "avg_excess_20d": _avg(exc20),
        "audit_passed": audit_passed,
        "audit_failed": audit_failed,
        "audit_rate": round(audit_passed / len(audit_checked), 4) if audit_checked else None,
    }


def _card_score(card: dict[str, Any]) -> float | None:
    for key in ("net_R", "credit_R", "result_R", "R", "r"):
        val = _num(card.get(key))
        if val is not None:
            return val
    res = card.get("result")
    if isinstance(res, dict):
        for key in ("net_R", "R", "result_R", "gross_R"):
            val = _num(res.get(key))
            if val is not None:
                return val
    return None


def _trading_card_score(card: dict[str, Any]) -> float | None:
    """交易卡胜负统一口径：动作贡献优先，fmt>=3 无归因保持中性。"""
    try:
        from ashare.backtest import _ashare_selection_score as _score

        score = _score(card)
    except Exception:
        try:
            fmt = int(card.get("fmt", 2) or 2)
        except (TypeError, ValueError):
            fmt = 2
        return None if fmt >= 3 else _card_score(card)
    if score is not None:
        return score
    try:
        fmt = int(card.get("fmt", 2) or 2)
    except (TypeError, ValueError):
        fmt = 2
    if fmt >= 3:
        return None
    # 旧卡（fmt<3）没有 result.R 时保留历史退回口径（net_R/credit_R）。
    return _card_score(card)


def _card_source(card: dict[str, Any]) -> str:
    """卡片来源：显式 source 优先，其次 meta.decider；未知记为空。"""
    meta = card.get("meta") if isinstance(card.get("meta"), dict) else {}
    raw = (
        card.get("source")
        or meta.get("source")
        or meta.get("decider")
        or card.get("decider")
        or ""
    )
    return str(raw).strip().lower()


def _card_split(card: dict[str, Any]) -> str:
    meta = card.get("meta") if isinstance(card.get("meta"), dict) else {}
    raw = card.get("split") if card.get("split") is not None else meta.get("split")
    return str(raw or "").strip().lower()


def _preview(value: Any, limit: int = PREVIEW_LIMIT) -> str:
    text = str(value or "")
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)] + "…"


def _preview_card(card: dict[str, Any]) -> dict[str, Any]:
    """保留卡片全部展示字段，仅裁剪前端不需要完整长度的大文本。"""
    if not isinstance(card, dict):
        return card
    out = dict(card)
    for key in CARD_LONG_TEXT_FIELDS:
        if isinstance(out.get(key), str):
            out[key] = _preview(out[key])
    return out


def _filter_cards(
    cards: list[dict[str, Any]],
    source: str,
    split: str,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for card in cards:
        if not isinstance(card, dict):
            continue
        if source != "all" and _card_source(card) != source:
            continue
        if split != "all" and _card_split(card) != split:
            continue
        out.append(card)
    return out


def _load_trading_card_groups() -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {c: [] for c in CYCLES}
    if not TRADING_CARDS_DIR.is_dir():
        return groups
    for path in sorted(TRADING_CARDS_DIR.glob("*.jsonl")):
        # 下划线开头是压缩日志等辅助文件，绝不能当成交易经验卡。
        if path.name.startswith((".", "_")):
            continue
        stem = path.stem
        items = _read_jsonl(path)
        if stem not in groups:
            groups[stem] = []
        groups[stem].extend(items)
    return groups


def _load_selection_card_groups() -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    if not SELECTION_CARDS_DIR.is_dir():
        return groups
    for path in sorted(SELECTION_CARDS_DIR.glob("*.jsonl")):
        # 下划线开头是压缩日志等辅助文件，绝不能当成选股卡。
        if path.name.startswith((".", "_")):
            continue
        items = _read_jsonl(path)
        if not items:
            continue
        for item in items:
            regime = str(
                item.get("market_regime")
                or item.get("regime")
                or (path.stem if path.stem not in ("cards", "selection_cards", "all") else "未分类")
            ).strip() or "未分类"
            groups.setdefault(regime, []).append(item)
    return groups


def _trading_cards_summary() -> dict[str, dict[str, int]]:
    groups = _load_trading_card_groups()
    out: dict[str, dict[str, int]] = {}
    for name, items in groups.items():
        scores = [_trading_card_score(c) for c in items]
        wins = sum(1 for s in scores if s is not None and s > 0)
        losses = sum(1 for s in scores if s is not None and s < 0)
        out[name] = {"total": len(items), "wins": wins, "losses": losses}
    return out


def _selection_cards_summary() -> dict[str, int]:
    groups = _load_selection_card_groups()
    return {name: len(items) for name, items in groups.items()}


def _selection_score(card: dict[str, Any]) -> float | None:
    """选股卡胜负口径：与 SelectionCardStore 对齐，优先 20 日超额。

    仅当 ``excess_20d`` 缺失（None 或非数值）时才回退 ``excess_10d``，
    避免同一张卡在概览、分组与卡片详情里胜负反复跳变。
    """
    fwd = card.get("forward_eval") if isinstance(card.get("forward_eval"), dict) else {}
    for container in (card, fwd):
        val = _num(container.get("excess_20d"))
        if val is not None:
            return val
    for container in (card, fwd):
        val = _num(container.get("excess_10d"))
        if val is not None:
            return val
    return None


def _load_summary_json() -> dict[str, Any]:
    if not EPISODES_DIR.is_dir():
        return {}
    data = _read_json(EPISODES_DIR / "summary.json")
    return data or {}


def _merge_summary_bucket(bucket: dict[str, Any], summary_bucket: Any) -> dict[str, Any]:
    if not isinstance(summary_bucket, dict):
        return bucket
    merged = dict(bucket)
    for key in (
        "traded",
        "entry_rate",
        "unsellable_deferred",
        "avg_excess_5d",
        "win_rate",
        "avg_net_R",
        "avg_gross_R",
        "avg_cost_R",
        "avg_excess_20d",
    ):
        if summary_bucket.get(key) is not None:
            merged[key] = summary_bucket[key]
    return merged


# ---------------------------------------------------------------------------
# 请求模型
# ---------------------------------------------------------------------------
class RunRequest(BaseModel):
    split: str = Field(default="train")
    episodes: int = Field(default=3, ge=1, le=50)
    decider: str = Field(default="dummy")
    seed: int = Field(default=42)


class ConfigRequest(BaseModel):
    base: str | None = None
    model: str | None = None
    key: str | None = None


# ---------------------------------------------------------------------------
# 后台回测执行器
# ---------------------------------------------------------------------------
def _run_backtest_worker(
    job_id: str,
    split: str,
    episodes: int,
    decider: str,
    seed: int,
    stop_event: threading.Event | None = None,
) -> None:
    global _LIVE_EPISODE, _STOP_EVENT
    _append_log(f"启动回测任务 {job_id}: split={split}, episodes={episodes}, decider={decider}, seed={seed}")
    last_logged_stage = {"key": ""}
    try:
        from ashare import backtest as ashare_bt  # type: ignore
        fn = getattr(ashare_bt, "run_backtest_batch", None)
        if not callable(fn):
            raise RuntimeError("ashare.backtest.run_backtest_batch 不存在")

        sig = inspect.signature(fn)
        params = sig.parameters
        accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        progress_ids: list[str] = []

        def _on_live(payload: dict[str, Any]) -> None:
            global _LIVE_EPISODE
            if not isinstance(payload, dict):
                return
            stage = str(payload.get("stage") or "")
            stage_label = str(payload.get("stage_label") or "")
            ep_id = payload.get("episode_id")
            last_act = str(payload.get("last_action") or "")
            live_ep = payload.get("live_episode")

            with _JOB_LOCK:
                if stage:
                    _JOB_STATE["stage"] = stage
                if stage_label:
                    _JOB_STATE["stage_label"] = stage_label
                if ep_id:
                    _JOB_STATE["current_episode_id"] = str(ep_id)
                if payload.get("as_of_date") is not None:
                    _JOB_STATE["current_as_of_date"] = _int_or_none(payload.get("as_of_date"))
                if "symbol" in payload:
                    _JOB_STATE["current_symbol"] = str(payload.get("symbol") or "")
                if "cycle" in payload:
                    _JOB_STATE["current_cycle"] = str(payload.get("cycle") or "")
                if "rel_label" in payload:
                    _JOB_STATE["current_rel_label"] = str(payload.get("rel_label") or "")
                for src_k, dst_k in (
                    ("step_count", "current_step"),
                    ("bar_step", "current_bar_step"),
                    ("max_bars", "max_bars"),
                    ("done", "done"),
                    ("attempted", "attempted"),
                    ("skipped", "skipped"),
                    ("data_missing", "data_missing"),
                    ("calls", "calls"),
                    ("prompt_tokens", "prompt_tokens"),
                    ("completion_tokens", "completion_tokens"),
                    ("cards_added_trading", "cards_added_trading"),
                    ("cards_added_selection", "cards_added_selection"),
                    ("errors", "errors"),
                ):
                    iv = _int_or_none(payload.get(src_k))
                    if iv is not None:
                        _JOB_STATE[dst_k] = iv
                if "last_action" in payload:
                    _JOB_STATE["last_action"] = last_act
                if "last_reason" in payload:
                    _JOB_STATE["last_reason"] = str(payload.get("last_reason") or "")
                if "position_status" in payload:
                    _JOB_STATE["position_status"] = str(payload.get("position_status") or "flat")
                if "position_pct" in payload:
                    iv_pct = _int_or_none(payload.get("position_pct"))
                    if iv_pct is not None:
                        _JOB_STATE["position_pct"] = iv_pct
                if "position_summary" in payload:
                    _JOB_STATE["position_summary"] = str(payload.get("position_summary") or "")
                if "position_t1_locked" in payload:
                    _JOB_STATE["position_t1_locked"] = bool(payload.get("position_t1_locked"))
                if "terminal_status" in payload or stage == "selecting":
                    _JOB_STATE["terminal_status"] = str(payload.get("terminal_status") or "")
                if payload.get("last_error"):
                    _JOB_STATE["last_error"] = str(payload.get("last_error"))
                if stage in ("selecting", "loading_data", "planning") and "position_status" not in payload:
                    _JOB_STATE["position_status"] = "flat"
                    _JOB_STATE["position_pct"] = 0
                    _JOB_STATE["position_summary"] = "空仓"
                    _JOB_STATE["position_t1_locked"] = False
                if isinstance(live_ep, dict):
                    _LIVE_EPISODE = live_ep
                    _JOB_STATE["live_version"] = int(_JOB_STATE.get("live_version") or 0) + 1

            # TP1 半仓事件独立写入实时日志（即使同棒还跟随了 AI 的 modify/hold）
            tp1_msg = str(payload.get("tp1_event_msg") or "").strip()
            if tp1_msg:
                tp1_key = f"{ep_id}|tp1_partial|{payload.get('bar_step')}"
                if tp1_key != last_logged_stage.get("tp1_key"):
                    last_logged_stage["tp1_key"] = tp1_key
                    prefix = f"[{ep_id}] " if ep_id else ""
                    _append_log(f"{prefix}TP1平半仓 · {tp1_msg[:120]}")

            # 关键阶段变化与重要交易事件写入实时日志（避免 hold/bar 刷屏）
            log_key = f"{ep_id}|{stage}|{last_act}|{payload.get('step_count')}"
            notable_action = last_act.lower() in (
                "place_limit", "place_stop", "filled", "tp1_partial", "cancel", "modify",
                "close", "auto_exit", "rezone", "order_invalidated",
            )
            if stage in ("connecting", "selecting", "loading_data", "planning", "saving_cards") or notable_action:
                stage_dedup = f"{ep_id}|{stage}" if not notable_action else log_key
                if stage_dedup != last_logged_stage["key"]:
                    last_logged_stage["key"] = stage_dedup
                    prefix = f"[{ep_id}] " if ep_id else ""
                    detail = stage_label or last_act
                    if notable_action and payload.get("last_reason"):
                        detail = f"{detail} · {str(payload['last_reason'])[:60]}"
                    _append_log(f"{prefix}{detail}")

        def _on_progress(*args: Any, **kwargs: Any) -> None:
            done_val = kwargs.get("done")
            total_val = kwargs.get("total", kwargs.get("target"))
            ep_id = kwargs.get("episode_id") or kwargs.get("latest_episode")
            msg = kwargs.get("message") or kwargs.get("msg")
            payload: dict[str, Any] = dict(kwargs)
            if args:
                if isinstance(args[0], dict):
                    payload = dict(args[0])
                    done_val = payload.get("done", done_val)
                    total_val = payload.get("total", payload.get("target", total_val))
                    ep_id = payload.get("episode_id") or payload.get("latest_episode") or ep_id
                    msg = payload.get("message") or msg
                elif len(args) >= 2 and isinstance(args[0], int) and isinstance(args[1], int):
                    done_val, total_val = args[0], args[1]
                    if len(args) >= 3 and isinstance(args[2], str):
                        ep_id = args[2]
            with _JOB_LOCK:
                if isinstance(done_val, int):
                    _JOB_STATE["done"] = done_val
                    _JOB_STATE["completed"] = done_val
                if isinstance(total_val, int) and total_val > 0:
                    _JOB_STATE["total"] = total_val
                for src_k, dst_k in (
                    ("attempted", "attempted"),
                    ("skipped", "skipped"),
                    ("data_missing", "data_missing"),
                    ("calls", "calls"),
                    ("prompt_tokens", "prompt_tokens"),
                    ("completion_tokens", "completion_tokens"),
                    ("cards_added_trading", "cards_added_trading"),
                    ("cards_added_selection", "cards_added_selection"),
                    ("errors", "errors"),
                ):
                    iv = _int_or_none(payload.get(src_k))
                    if iv is not None:
                        _JOB_STATE[dst_k] = iv
                if ep_id:
                    _JOB_STATE["latest_episode"] = str(ep_id)
                    progress_ids.append(str(ep_id))
                    _JOB_STATE["recent_results"].append({
                        "episode_id": str(ep_id),
                        "as_of_date": _int_or_none(payload.get("as_of_date")),
                        "symbol": str(payload.get("symbol") or ""),
                        "cycle": str(payload.get("cycle") or ""),
                        "outcome": str(payload.get("outcome") or ""),
                        "net_R": _num(payload.get("net_R")),
                        "elapsed_sec": _num(payload.get("elapsed_sec")),
                        "status": "completed",
                    })
                    if len(_JOB_STATE["recent_results"]) > _MAX_RECENT_RESULTS:
                        del _JOB_STATE["recent_results"][:-_MAX_RECENT_RESULTS]
                if payload.get("last_error"):
                    _JOB_STATE["last_error"] = str(payload.get("last_error"))
                if payload.get("status") in ("skip", "skipped", "data_missing"):
                    _JOB_STATE["recent_results"].append({
                        "episode_id": "",
                        "as_of_date": _int_or_none(payload.get("as_of_date")),
                        "symbol": "",
                        "cycle": "",
                        "outcome": "数据缺失" if payload.get("status") == "data_missing" else "AI跳过",
                        "net_R": None,
                        "elapsed_sec": _num(payload.get("elapsed_sec")),
                        "status": str(payload.get("status")),
                    })
                    if len(_JOB_STATE["recent_results"]) > _MAX_RECENT_RESULTS:
                        del _JOB_STATE["recent_results"][:-_MAX_RECENT_RESULTS]
            if msg:
                _append_log(str(msg))
            elif ep_id:
                net_r_val = _num(payload.get("net_R"))
                net_str = f" 净R={net_r_val:+.3f}R" if net_r_val is not None else ""
                out_str = f" 结局={payload.get('outcome')}" if payload.get("outcome") else ""
                el_str = f" ({payload.get('elapsed_sec')}s)" if payload.get("elapsed_sec") is not None else ""
                _append_log(f"完成局: {ep_id}{out_str}{net_str}{el_str}")
            elif payload.get("status") in ("skip", "skipped", "data_missing"):
                tag = "数据缺失跳过" if payload.get("status") == "data_missing" else "AI选股跳过"
                as_of_s = f" {payload.get('as_of_date')}" if payload.get("as_of_date") else ""
                _append_log(f"[{tag}]{as_of_s} (累计跳过={payload.get('skipped', 0)}, 缺数据={payload.get('data_missing', 0)})")

        kwargs: dict[str, Any] = {}
        candidate_args = {
            "split": split,
            "episodes": episodes,
            "n_episodes": episodes,
            "count": episodes,
            "decider": decider,
            "seed": seed,
            "progress_cb": _on_progress,
            "on_progress": _on_progress,
            "live_cb": _on_live,
            "stop_event": stop_event,
            "log_cb": _append_log,
        }
        for k, v in candidate_args.items():
            if k in params:
                kwargs[k] = v
        if accepts_varkw:
            kwargs.setdefault("split", split)
            kwargs.setdefault("episodes", episodes)
            kwargs.setdefault("decider", decider)
            kwargs.setdefault("seed", seed)

        result = fn(**kwargs)
        latest = None
        done_count = episodes
        completed: int | None = None
        attempted: int | None = None
        skipped: int | None = None
        data_missing: int | None = None
        errors: int | None = None
        last_error: str | None = None
        was_stopped = bool(stop_event is not None and stop_event.is_set())

        if isinstance(result, list):
            done_count = len(result)
            completed = done_count
            attempted = done_count
            if result:
                last = result[-1]
                if isinstance(last, dict):
                    latest = last.get("episode_id")
                elif isinstance(last, str):
                    latest = last
        elif isinstance(result, dict):
            eps = result.get("episodes")
            eps_list = eps if isinstance(eps, list) else None
            attempted = _int_or_none(result.get("attempted"))
            completed = _int_or_none(result.get("completed"))
            skipped = _int_or_none(result.get("skipped"))
            data_missing = _int_or_none(result.get("data_missing"))
            errors = _int_or_none(result.get("errors"))
            if result.get("last_error"):
                last_error = str(result["last_error"])
            if result.get("stopped"):
                was_stopped = True
            if eps_list is not None:
                done_count = len(eps_list)
                if completed is None:
                    completed = done_count
                if eps_list:
                    last = eps_list[-1]
                    latest = last.get("episode_id") if isinstance(last, dict) else str(last)
            elif completed is not None:
                # 关键修复：批次返回 completed 时必须如实使用，不能回退为请求局数。
                done_count = completed
            else:
                legacy_done = _int_or_none(result.get("done"))
                if legacy_done is not None:
                    done_count = legacy_done
                    completed = legacy_done
            if result.get("latest_episode"):
                latest = str(result["latest_episode"])
            elif latest is None and progress_ids:
                latest = progress_ids[-1]
            if attempted is None:
                attempted = done_count + (skipped or 0) + (data_missing or 0)
        elif progress_ids:
            latest = progress_ids[-1]

        final_done = max(0, int(done_count))
        final_completed = max(0, int(completed if completed is not None else final_done))
        final_attempted = max(
            0,
            int(attempted if attempted is not None else (final_done + (skipped or 0) + (data_missing or 0))),
        )
        final_skipped = max(0, int(skipped or 0))
        final_data_missing = max(0, int(data_missing or 0))
        final_errors = max(0, int(errors or 0))
        with _JOB_LOCK:
            live_errors = _int_or_none(_JOB_STATE.get("errors"))
            if live_errors is not None:
                final_errors = max(final_errors, max(0, int(live_errors)))
            if _JOB_STATE.get("last_error") and not last_error:
                last_error = str(_JOB_STATE.get("last_error"))

        terminal_error = final_completed == 0 and final_errors > 0
        if last_error is None and terminal_error:
            last_error = (
                f"训练未产出任何完成局：errors={final_errors}，"
                f"skipped={final_skipped}，data_missing={final_data_missing}"
            )

        with _JOB_LOCK:
            _JOB_STATE["done"] = final_done
            _JOB_STATE["completed"] = final_completed
            _JOB_STATE["attempted"] = final_attempted
            _JOB_STATE["skipped"] = final_skipped
            _JOB_STATE["data_missing"] = final_data_missing
            _JOB_STATE["errors"] = final_errors
            _JOB_STATE["last_error"] = last_error
            _JOB_STATE["stopped"] = was_stopped
            if terminal_error:
                # C-P1-9：0 完成 + 有错误时绝不再显示「训练完成 0 局」。
                _JOB_STATE["stage"] = "error"
                _JOB_STATE["error"] = last_error
                _JOB_STATE["stage_label"] = (
                    f"训练失败 · 0 局完成（错误 {final_errors} 次）"
                )
            else:
                _JOB_STATE["stage"] = "stopped" if was_stopped else "done"
                _JOB_STATE["stage_label"] = (
                    f"已手动停止 · 完成 {final_completed} 局"
                    if was_stopped
                    else f"训练完成 · 共完成 {final_completed} 局"
                )
                if final_errors:
                    _JOB_STATE["stage_label"] += f"（错误 {final_errors} 次，已隔离继续）"
            if isinstance(result, dict):
                for k in ("calls", "prompt_tokens", "completion_tokens", "cards_added_trading", "cards_added_selection"):
                    iv = _int_or_none(result.get(k))
                    if iv is not None:
                        _JOB_STATE[k] = iv
            if latest:
                _JOB_STATE["latest_episode"] = str(latest)
        _append_log(
            f"{'回测任务已停止' if was_stopped else '回测任务完成'}: completed={final_completed} / attempted={final_attempted} "
            f"skipped={final_skipped} data_missing={final_data_missing} errors={final_errors}"
        )
        if terminal_error:
            _append_log(f"训练失败摘要: {last_error}")
    except Exception as exc:
        with _JOB_LOCK:
            _JOB_STATE["error"] = f"{type(exc).__name__}: {exc}"
            _JOB_STATE["stage"] = "error"
            _JOB_STATE["stage_label"] = f"任务失败: {type(exc).__name__}"
        _append_log(f"回测任务失败: {type(exc).__name__}: {exc}")
    finally:
        with _JOB_LOCK:
            _JOB_STATE["running"] = False
            _JOB_STATE["finished_at"] = _now_iso()
            if _STOP_EVENT is stop_event:
                _STOP_EVENT = None


# ---------------------------------------------------------------------------
# 路由定义
# ---------------------------------------------------------------------------
@router.get("/ashare")
def ashare_page():
    if not ASHARE_HTML.is_file():
        return JSONResponse({"error": "A股工作台前端页面尚未就绪"}, status_code=404)
    return FileResponse(ASHARE_HTML, headers={"Cache-Control": "no-store"})


@router.get("/api/ashare/overview")
def api_ashare_overview():
    all_rows = _load_episode_summaries("all")
    train_rows = [r for r in all_rows if r["split"] == "train"]
    test_rows = [r for r in all_rows if r["split"] == "test"]
    summary = _load_summary_json()
    train = _merge_summary_bucket(_summarize_episodes(train_rows), summary.get("train"))
    test = _merge_summary_bucket(_summarize_episodes(test_rows), summary.get("test"))
    total = _merge_summary_bucket(
        _summarize_episodes(all_rows), summary.get("overall") or summary.get("total")
    )
    return JSONResponse(
        {
            "cache": _cache_stats(),
            "train": train,
            "test": test,
            "total": total,
            "by_decider": summary.get("by_decider") if isinstance(summary.get("by_decider"), dict) else {},
            "by_split_decider": (
                summary.get("by_split_decider")
                if isinstance(summary.get("by_split_decider"), dict)
                else {}
            ),
            "ashare_environment_stats": summary.get("ashare_environment_stats")
            if isinstance(summary.get("ashare_environment_stats"), list)
            else [],
            "entry_rate": summary.get("entry_rate") if summary.get("entry_rate") is not None else total.get("entry_rate"),
            "traded": summary.get("traded") if summary.get("traded") is not None else total.get("traded"),
            "unsellable_deferred": (
                summary.get("unsellable_deferred")
                if summary.get("unsellable_deferred") is not None
                else total.get("unsellable_deferred")
            ),
            "avg_excess_5d": (
                summary.get("avg_excess_5d")
                if summary.get("avg_excess_5d") is not None
                else total.get("avg_excess_5d")
            ),
            "trading_cards": _trading_cards_summary(),
            "selection_cards": _selection_cards_summary(),
            "model": _safe_model_config(),
            "running_job": _job_snapshot(),
        },
        headers={"Cache-Control": "no-store"},
    )


@router.get("/api/ashare/episodes")
def api_ashare_episodes(split: str = Query(default="all")):
    split_norm = (split or "all").strip().lower()
    if split_norm not in ("all", "train", "test"):
        return JSONResponse({"error": "split 参数必须为 all / train / test"}, status_code=400)
    rows = _load_episode_summaries(split_norm)
    return JSONResponse(
        {"split": split_norm, "total": len(rows), "episodes": rows},
        headers={"Cache-Control": "no-store"},
    )


@router.get("/api/ashare/episodes/{episode_id}")
def api_ashare_episode_detail(episode_id: str):
    if not EPISODE_ID_RE.fullmatch(episode_id or ""):
        return JSONResponse({"error": "非法的 episode_id"}, status_code=400)
    if not EPISODES_DIR.is_dir():
        return JSONResponse({"error": "回放目录不存在"}, status_code=404)
    base_dir = EPISODES_DIR.resolve()
    target = (base_dir / f"{episode_id}.json").resolve()
    if target.parent != base_dir or not target.is_file():
        return JSONResponse({"error": "未找到该回放局"}, status_code=404)
    data = _read_json(target)
    if data is None:
        return JSONResponse({"error": "回放文件读取失败或格式损坏"}, status_code=500)
    return JSONResponse(data, headers={"Cache-Control": "no-store"})


@router.get("/api/ashare/cards")
def api_ashare_cards(
    kind: str = Query(default="trading"),
    group: str = Query(default=""),
    page: int = Query(default=1, ge=1),
    source: str = Query(default="all"),
    split: str = Query(default="all"),
):
    kind_norm = (kind or "trading").strip().lower()
    if kind_norm not in ("trading", "selection"):
        return JSONResponse({"error": "kind 参数必须为 trading 或 selection"}, status_code=400)
    source_norm = (source or "all").strip().lower()
    if source_norm not in ("all", "ai", "dummy"):
        return JSONResponse({"error": "source 参数必须为 all / ai / dummy"}, status_code=400)
    split_norm = (split or "all").strip().lower()
    if split_norm not in ("all", "train", "test"):
        return JSONResponse({"error": "split 参数必须为 all / train / test"}, status_code=400)
    group_raw = (group or "").strip()
    all_names = {"all", "全部"}

    if kind_norm == "trading":
        groups_map = _load_trading_card_groups()
        group_rows = []
        for name, items in groups_map.items():
            filtered = _filter_cards(items, source_norm, split_norm)
            scores = [_trading_card_score(c) for c in filtered]
            wins = sum(1 for s in scores if s is not None and s > 0)
            losses = sum(1 for s in scores if s is not None and s < 0)
            group_rows.append({
                "name": name,
                "total": len(filtered),
                "wins": wins,
                "losses": losses,
                "other": len(filtered) - wins - losses,
            })
        if group_raw.lower() in all_names:
            active = "全部"
            selected = [c for items in groups_map.values() for c in items]
        elif group_raw in groups_map:
            active = group_raw
            selected = groups_map[active]
        else:
            first_non_empty = next((r["name"] for r in group_rows if r["total"] > 0), "")
            active = first_non_empty or (CYCLES[0] if CYCLES[0] in groups_map else (next(iter(groups_map), "")))
            selected = groups_map.get(active, [])
        selected = _filter_cards(selected, source_norm, split_norm)
    else:
        groups_map = _load_selection_card_groups()
        filtered_map = {
            name: _filter_cards(items, source_norm, split_norm)
            for name, items in groups_map.items()
        }
        selected_scores = {
            name: [_selection_score(c) for c in items]
            for name, items in filtered_map.items()
        }
        group_rows = [
            {
                "name": name,
                "total": len(items),
                "wins": sum(1 for s in selected_scores.get(name, []) if s is not None and s > 0),
                "losses": sum(1 for s in selected_scores.get(name, []) if s is not None and s < 0),
                "other": 0,
            }
            for name, items in sorted(filtered_map.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        ]
        for row in group_rows:
            row["other"] = max(0, row["total"] - row["wins"] - row["losses"])
        if group_raw.lower() in all_names or (not group_raw and not groups_map):
            active = "全部"
            selected = [c for items in filtered_map.values() for c in items]
        elif group_raw and group_raw in groups_map:
            active = group_raw
            selected = filtered_map[active]
        else:
            active = group_rows[0]["name"] if group_rows else ""
            selected = filtered_map.get(active, [])

    total = len(selected)
    pages = max(1, (total + PAGE_SIZE - 1) // PAGE_SIZE)
    page_num = min(page, pages)
    offset = (page_num - 1) * PAGE_SIZE
    page_cards = [_preview_card(c) for c in selected[::-1][offset:offset + PAGE_SIZE]]

    return JSONResponse(
        {
            "kind": kind_norm,
            "group": active,
            "source": source_norm,
            "split": split_norm,
            "groups": group_rows,
            "page": page_num,
            "pages": pages,
            "page_size": PAGE_SIZE,
            "total": total,
            "cards": page_cards,
        },
        headers={"Cache-Control": "no-store"},
    )


def _cards_dir_for_kind(kind: str) -> Path:
    return TRADING_CARDS_DIR if kind == "trading" else SELECTION_CARDS_DIR


@router.get("/api/ashare/cards/archive")
def api_ashare_cards_archive(
    kind: str = Query(default="trading"),
    limit: int = Query(default=200, ge=1, le=1000),
):
    """只读浏览 compressed_out/*.jsonl 中已被压缩归档的经验卡。"""
    kind_norm = (kind or "trading").strip().lower()
    if kind_norm not in ("trading", "selection"):
        return JSONResponse({"error": "kind 参数必须为 trading 或 selection"}, status_code=400)
    archive_dir = _cards_dir_for_kind(kind_norm) / "compressed_out"
    cards: list[dict[str, Any]] = []
    groups: list[dict[str, Any]] = []
    if archive_dir.is_dir():
        for path in sorted(archive_dir.glob("*.jsonl")):
            if path.name.startswith((".", "_")):
                continue
            items = _read_jsonl(path)
            groups.append({"name": path.stem, "total": len(items)})
            cards.extend(items)
    total = len(cards)
    selected = cards[::-1][:limit]
    page_cards = [_preview_card(c) for c in selected]
    return JSONResponse(
        {
            "kind": kind_norm,
            "total": total,
            "groups": groups,
            "cards": page_cards,
            "entries": page_cards,
        },
        headers={"Cache-Control": "no-store"},
    )


@router.get("/api/ashare/cards/compress-log")
def api_ashare_cards_compress_log(
    kind: str = Query(default="trading"),
    limit: int = Query(default=100, ge=1, le=1000),
):
    """只读浏览 _compress_log.jsonl 压缩审计日志。"""
    kind_norm = (kind or "trading").strip().lower()
    if kind_norm not in ("trading", "selection"):
        return JSONResponse({"error": "kind 参数必须为 trading 或 selection"}, status_code=400)
    path = _cards_dir_for_kind(kind_norm) / "_compress_log.jsonl"
    entries = _read_jsonl(path)
    logs = entries[::-1][:limit]
    return JSONResponse(
        {
            "kind": kind_norm,
            "total": len(entries),
            "path": str(path),
            "logs": logs,
            "entries": logs,
        },
        headers={"Cache-Control": "no-store"},
    )


@router.post("/api/ashare/run")
def api_ashare_run(req: RunRequest):
    global _LIVE_EPISODE, _STOP_EVENT
    split = req.split.strip().lower()
    if split not in ("train", "test"):
        return JSONResponse({"ok": False, "error": "split 必须为 train 或 test"}, status_code=400)
    decider = req.decider.strip().lower()
    if decider not in ("dummy", "ai"):
        return JSONResponse({"ok": False, "error": "decider 必须为 dummy 或 ai"}, status_code=400)

    stop_event = threading.Event()
    with _JOB_LOCK:
        if _JOB_STATE["running"]:
            return JSONResponse(
                {"ok": False, "error": "已有回测任务正在运行中", "job": _JOB_STATE["job_id"]},
                status_code=409,
            )
        # R2-P0-8：跨进程互斥——另一个进程（或 CLI）已占用产物目录时直接 409。
        # P0-1：必须用真实非阻塞抢锁探测，而不是看锁文件是否存在（release
        # 会保留锁文件，文件存在 ≠ 仍被持有）。
        try:
            from ashare import backtest as _ashare_bt
            probe = None
            acquire = getattr(_ashare_bt, "acquire_run_lock", None)
            if callable(acquire):
                probe = acquire(EPISODES_DIR, timeout=0)
                if probe is None:
                    return JSONResponse(
                        {
                            "ok": False,
                            "error": (
                                "A 股回测产物目录已被其他进程占用"
                                f"（{getattr(_ashare_bt, 'ASHARE_RUN_LOCK_NAME', '.ashare_run.lock')}）"
                            ),
                        },
                        status_code=409,
                    )
                probe.release()
            elif callable(getattr(_ashare_bt, "ashare_run_lock_held", None)) and _ashare_bt.ashare_run_lock_held(EPISODES_DIR):
                return JSONResponse(
                    {
                        "ok": False,
                        "error": (
                            "A 股回测产物目录已被其他进程占用"
                            f"（{getattr(_ashare_bt, 'ASHARE_RUN_LOCK_NAME', '.ashare_run.lock')}）"
                        ),
                    },
                    status_code=409,
                )
        except Exception:
            # 锁探测失败不应阻止正常启动；批次入口本身仍会再次强校验。
            pass
        job_id = f"bt_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        _LIVE_EPISODE = None
        _STOP_EVENT = stop_event
        _JOB_STATE.update({
            "running": True,
            "job_id": job_id,
            "split": split,
            "episodes": req.episodes,
            "done": 0,
            "completed": 0,
            "attempted": 0,
            "skipped": 0,
            "data_missing": 0,
            "total": req.episodes,
            "decider": decider,
            "seed": req.seed,
            "latest_episode": None,
            "error": None,
            "logs": [],
            "started_at": _now_iso(),
            "started_ts": time.time(),
            "finished_at": None,
            "stage": "starting",
            "stage_label": "正在初始化训练任务...",
            "current_episode_id": None,
            "current_as_of_date": None,
            "current_symbol": "",
            "current_cycle": "",
            "current_rel_label": "",
            "current_step": 0,
            "current_bar_step": 0,
            "max_bars": 0,
            "last_action": "",
            "last_reason": "",
            "position_status": "flat",
            "position_pct": 0,
            "position_summary": "空仓",
            "position_t1_locked": False,
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cards_added_trading": 0,
            "cards_added_selection": 0,
            "errors": 0,
            "last_error": None,
            "terminal_status": "",
            "stop_requested": False,
            "stopped": False,
            "live_version": int(_JOB_STATE.get("live_version") or 0) + 1,
            "recent_results": [],
        })

    thread = threading.Thread(
        target=_run_backtest_worker,
        args=(job_id, split, req.episodes, decider, req.seed, stop_event),
        daemon=True,
        name=f"ashare-{job_id}",
    )
    try:
        thread.start()
    except Exception as exc:
        with _JOB_LOCK:
            _JOB_STATE["running"] = False
            _JOB_STATE["stage"] = "error"
            _JOB_STATE["stage_label"] = f"任务启动失败: {type(exc).__name__}"
            _JOB_STATE["error"] = f"{type(exc).__name__}: {exc}"
            _JOB_STATE["finished_at"] = _now_iso()
            if _STOP_EVENT is stop_event:
                _STOP_EVENT = None
        _append_log(f"回测任务启动失败: {type(exc).__name__}: {exc}")
        return JSONResponse(
            {"ok": False, "error": f"无法启动训练线程: {exc}", "job_id": job_id},
            status_code=500,
        )
    return JSONResponse({"ok": True, "job_id": job_id})


@router.get("/api/ashare/run/status")
def api_ashare_run_status():
    return JSONResponse(_job_snapshot(), headers={"Cache-Control": "no-store"})


@router.get("/api/ashare/run/live")
def api_ashare_run_live():
    return JSONResponse(_live_snapshot(), headers={"Cache-Control": "no-store"})


@router.post("/api/ashare/run/stop")
def api_ashare_run_stop():
    with _JOB_LOCK:
        if not _JOB_STATE.get("running"):
            return JSONResponse({"ok": False, "error": "当前没有运行中的训练任务"}, status_code=409)
        if _STOP_EVENT is not None:
            _STOP_EVENT.set()
        _JOB_STATE["stop_requested"] = True
        _JOB_STATE["stage_label"] = "正在安全停止（等待当前步骤结束）..."
    _append_log("收到停止训练请求，将在当前步骤完成后安全停止...")
    return JSONResponse({"ok": True, "stop_requested": True})


@router.get("/api/ashare/config")
def api_ashare_get_config():
    return JSONResponse({"ok": True, "config": _safe_model_config()}, headers={"Cache-Control": "no-store"})


@router.post("/api/ashare/config")
def api_ashare_set_config(req: ConfigRequest):
    base = req.base.strip() if isinstance(req.base, str) else None
    model = req.model.strip() if isinstance(req.model, str) else None
    key = req.key.strip() if isinstance(req.key, str) else None

    if base and not re.match(r"^https?://", base, re.IGNORECASE):
        return JSONResponse({"ok": False, "error": "API Base 必须以 http:// 或 https:// 开头"}, status_code=400)

    # R2-P0-7：只写 A 股独立配置文件；绝不调用 sim.llm.set_overrides，
    # 因此不会污染原版实盘的 OVERRIDE_* 与 web/.model_cfg.json。
    path = Path(ASHARE_MODEL_CFG_FILE)
    existing = _read_ashare_model_cfg() or {}
    old_base = _normalize_base(existing.get("base"))
    new_base = _normalize_base(base) if base is not None else old_base
    new_model = model if model is not None else str(existing.get("model") or "").strip()
    existing_key = str(existing.get("key") or "").strip()
    if key:
        new_key = key
    elif base is not None and new_base != old_base:
        # 接口换了却没有提供新 Key：清空旧 Key，避免把旧服务凭据发给新端点。
        new_key = ""
    else:
        new_key = existing_key
    payload = {"base": new_base, "model": new_model, "key": new_key}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
        try:
            tmp.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            try:
                os.chmod(tmp, 0o600)
            except OSError:
                pass
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
        cfg = _safe_model_config()
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"保存配置失败: {exc}"}, status_code=500)

    return JSONResponse({"ok": True, "config": cfg})
