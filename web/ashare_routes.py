"""A股工作台 FastAPI 路由。

提供概览、回放局列表/详情、经验卡分页、后台回测任务与模型配置接口。
所有文件系统访问均做了空目录容错与路径穿越校验。
"""
from __future__ import annotations

import datetime as dt
import inspect
import json
import math
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Query
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
ASHARE_HTML = STATIC_DIR / "ashare.html"

EPISODES_DIR = ROOT / "episodes_ashare"
TRADING_CARDS_DIR = ROOT / "knowledge" / "cards_ashare"
SELECTION_CARDS_DIR = ROOT / "knowledge" / "selection_cards"
CACHE_DIR = ROOT / "data" / "ashare"

PAGE_SIZE = 8
EPISODE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
DEFAULT_CYCLES = ["极速上涨", "极速下跌", "上涨通道", "下跌通道", "震荡区间"]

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
    "total": 0,
    "decider": None,
    "seed": None,
    "latest_episode": None,
    "error": None,
    "logs": [],
    "started_at": None,
    "finished_at": None,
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
            **{k: v for k, v in _JOB_STATE.items() if k != "logs"},
            "logs": list(_JOB_STATE["logs"]),
        }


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
    except OSError:
        return []
    return out


def _safe_model_config() -> dict[str, Any]:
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
            }
    except Exception as exc:
        return {
            "base": "",
            "model": "",
            "key_mask": "",
            "has_key": False,
            "is_custom": False,
            "error": str(exc),
        }
    return {"base": "", "model": "", "key_mask": "", "has_key": False, "is_custom": False}


def _cache_stats() -> dict[str, Any]:
    try:
        from ashare.cache import AShareCache
        from ashare.config import CACHE_DB
        if Path(CACHE_DB).is_file():
            cache = AShareCache(CACHE_DB)
            try:
                res = cache.stats()
            finally:
                cache.close()
            if isinstance(res, dict):
                return {
                    "available": bool(res.get("daily_rows", 0) or res.get("stock_count", 0)),
                    "path": str(CACHE_DB),
                    "symbols": int(res.get("mainboard_count") or res.get("stock_count") or 0),
                    "daily_rows": int(res.get("daily_rows") or 0),
                    "bars_60m_rows": int(res.get("bars_60m_rows") or 0),
                    "index_count": int(res.get("index_count") or 0),
                    "min_date": res.get("min_date"),
                    "max_date": res.get("max_date"),
                    "size_mb": round(Path(CACHE_DB).stat().st_size / (1024 * 1024), 2),
                }
    except Exception:
        pass

    if not CACHE_DIR.exists():
        return {
            "available": False,
            "path": str(CACHE_DIR),
            "files": 0,
            "symbols": 0,
            "size_mb": 0.0,
        }

    files = 0
    total_bytes = 0
    symbol_stems: set[str] = set()
    try:
        for p in CACHE_DIR.rglob("*"):
            if p.is_file() and p.suffix.lower() in (".parquet", ".csv", ".json"):
                files += 1
                try:
                    total_bytes += p.stat().st_size
                except OSError:
                    pass
                m = re.search(r"(\d{6}\.(?:SH|SZ|BJ))", p.name, re.IGNORECASE)
                if m:
                    symbol_stems.add(m.group(1).upper())
    except OSError:
        pass
    return {
        "available": files > 0,
        "path": str(CACHE_DIR),
        "files": files,
        "symbols": len(symbol_stems),
        "size_mb": round(total_bytes / (1024 * 1024), 2),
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

    return {
        "episode_id": str(data.get("episode_id") or fallback_id),
        "split": str(meta.get("split") or "unknown"),
        "as_of_date": as_of_int,
        "real_time_start": str(data.get("real_time_start") or ""),
        "code": str(meta.get("code") or selection.get("selected_code") or ""),
        "name": str(meta.get("name") or selection.get("selected_name") or ""),
        "alias": str(meta.get("alias") or selection.get("selected_alias") or ""),
        "sector": str(meta.get("sector") or selection.get("selected_sector") or ""),
        "cycle": str(data.get("cycle") or ""),
        "outcome": str(data.get("outcome") or ""),
        "result_R": _num(data.get("result_R")),
        "gross_R": gross_r,
        "cost_R": cost_r,
        "net_R": net_r,
        "cost_bps": data.get("cost_bps") if isinstance(data.get("cost_bps"), dict) else _num(data.get("cost_bps")),
        "steps_count": len(steps),
        "decider": str(meta.get("decider") or ""),
        "model": str(meta.get("model") or ""),
        "calls": int(meta.get("calls") or 0),
        "market_regime": str(selection.get("market_regime") or selection.get("regime") or ""),
        "ret_5d": _num(fwd.get("ret_5d") if fwd.get("ret_5d") is not None else fwd.get("stock_5d")),
        "ret_10d": _num(fwd.get("ret_10d") if fwd.get("ret_10d") is not None else fwd.get("stock_10d")),
        "ret_20d": _num(fwd.get("ret_20d") if fwd.get("ret_20d") is not None else fwd.get("stock_20d")),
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

    return {
        "episodes": len(rows),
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
        scores = [_card_score(c) for c in items]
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
def _run_backtest_worker(job_id: str, split: str, episodes: int, decider: str, seed: int) -> None:
    _append_log(f"启动回测任务 {job_id}: split={split}, episodes={episodes}, decider={decider}, seed={seed}")
    try:
        from ashare import backtest as ashare_bt  # type: ignore
        fn = getattr(ashare_bt, "run_backtest_batch", None)
        if not callable(fn):
            raise RuntimeError("ashare.backtest.run_backtest_batch 不存在")

        sig = inspect.signature(fn)
        params = sig.parameters
        accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        progress_ids: list[str] = []

        def _on_progress(*args: Any, **kwargs: Any) -> None:
            done_val = kwargs.get("done")
            total_val = kwargs.get("total", kwargs.get("target"))
            ep_id = kwargs.get("episode_id") or kwargs.get("latest_episode")
            msg = kwargs.get("message") or kwargs.get("msg")
            if args:
                if isinstance(args[0], dict):
                    payload = args[0]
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
                if isinstance(total_val, int) and total_val > 0:
                    _JOB_STATE["total"] = total_val
                if ep_id:
                    _JOB_STATE["latest_episode"] = str(ep_id)
                    progress_ids.append(str(ep_id))
            if msg:
                _append_log(str(msg))
            elif ep_id:
                _append_log(f"完成局: {ep_id}")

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

        with _JOB_LOCK:
            _JOB_STATE["done"] = final_done
            _JOB_STATE["completed"] = final_completed
            _JOB_STATE["attempted"] = final_attempted
            _JOB_STATE["skipped"] = final_skipped
            _JOB_STATE["data_missing"] = final_data_missing
            if latest:
                _JOB_STATE["latest_episode"] = str(latest)
        _append_log(
            f"回测任务完成: completed={final_completed} / attempted={final_attempted} "
            f"skipped={final_skipped} data_missing={final_data_missing}"
        )
    except Exception as exc:
        with _JOB_LOCK:
            _JOB_STATE["error"] = f"{type(exc).__name__}: {exc}"
        _append_log(f"回测任务失败: {type(exc).__name__}: {exc}")
    finally:
        with _JOB_LOCK:
            _JOB_STATE["running"] = False
            _JOB_STATE["finished_at"] = _now_iso()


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
    return JSONResponse(
        {
            "cache": _cache_stats(),
            "train": _summarize_episodes(train_rows),
            "test": _summarize_episodes(test_rows),
            "total": _summarize_episodes(all_rows),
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
):
    kind_norm = (kind or "trading").strip().lower()
    if kind_norm not in ("trading", "selection"):
        return JSONResponse({"error": "kind 参数必须为 trading 或 selection"}, status_code=400)

    if kind_norm == "trading":
        groups_map = _load_trading_card_groups()
        group_rows = []
        for name, items in groups_map.items():
            scores = [_card_score(c) for c in items]
            wins = sum(1 for s in scores if s is not None and s > 0)
            losses = sum(1 for s in scores if s is not None and s < 0)
            group_rows.append({
                "name": name,
                "total": len(items),
                "wins": wins,
                "losses": losses,
                "other": len(items) - wins - losses,
            })
        if group.strip() in groups_map:
            active = group.strip()
        else:
            first_non_empty = next((r["name"] for r in group_rows if r["total"] > 0), "")
            active = first_non_empty or (CYCLES[0] if CYCLES[0] in groups_map else (next(iter(groups_map), "")))
        selected = groups_map.get(active, [])
    else:
        groups_map = _load_selection_card_groups()
        selected_scores = {
            name: [_selection_score(c) for c in items]
            for name, items in groups_map.items()
        }
        group_rows = [
            {
                "name": name,
                "total": len(items),
                "wins": sum(1 for s in selected_scores.get(name, []) if s is not None and s > 0),
                "losses": sum(1 for s in selected_scores.get(name, []) if s is not None and s < 0),
                "other": 0,
            }
            for name, items in sorted(groups_map.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        ]
        for row in group_rows:
            row["other"] = max(0, row["total"] - row["wins"] - row["losses"])
        if group.strip() and group.strip() in groups_map:
            active = group.strip()
            selected = groups_map[active]
        elif group.strip() == "全部" or (not group.strip() and not groups_map):
            active = "全部"
            selected = [c for items in groups_map.values() for c in items]
        else:
            active = group_rows[0]["name"] if group_rows else ""
            selected = groups_map.get(active, [])

    total = len(selected)
    pages = max(1, (total + PAGE_SIZE - 1) // PAGE_SIZE)
    page_num = min(page, pages)
    offset = (page_num - 1) * PAGE_SIZE
    page_cards = selected[::-1][offset:offset + PAGE_SIZE]

    return JSONResponse(
        {
            "kind": kind_norm,
            "group": active,
            "groups": group_rows,
            "page": page_num,
            "pages": pages,
            "page_size": PAGE_SIZE,
            "total": total,
            "cards": page_cards,
        },
        headers={"Cache-Control": "no-store"},
    )


@router.post("/api/ashare/run")
def api_ashare_run(req: RunRequest):
    split = req.split.strip().lower()
    if split not in ("train", "test"):
        return JSONResponse({"ok": False, "error": "split 必须为 train 或 test"}, status_code=400)
    decider = req.decider.strip().lower()
    if decider not in ("dummy", "ai"):
        return JSONResponse({"ok": False, "error": "decider 必须为 dummy 或 ai"}, status_code=400)

    with _JOB_LOCK:
        if _JOB_STATE["running"]:
            return JSONResponse(
                {"ok": False, "error": "已有回测任务正在运行中", "job": _JOB_STATE["job_id"]},
                status_code=409,
            )
        job_id = f"bt_{int(time.time())}_{uuid.uuid4().hex[:6]}"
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
            "finished_at": None,
        })

    thread = threading.Thread(
        target=_run_backtest_worker,
        args=(job_id, split, req.episodes, decider, req.seed),
        daemon=True,
        name=f"ashare-{job_id}",
    )
    thread.start()
    return JSONResponse({"ok": True, "job_id": job_id})


@router.get("/api/ashare/run/status")
def api_ashare_run_status():
    return JSONResponse(_job_snapshot(), headers={"Cache-Control": "no-store"})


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

    try:
        from sim import llm
        llm.set_overrides(base=base, model=model, key=key)
        cfg = _safe_model_config()
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"保存配置失败: {exc}"}, status_code=500)

    return JSONResponse({"ok": True, "config": cfg})
