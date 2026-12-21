"""A 股主板回测引擎与命令行入口（串联选股、脱敏审计、60m+1d 逐棒执行、T+1、经验卡与汇总统计）。"""
from __future__ import annotations

import argparse
import copy
import contextvars
import csv
import datetime as dt
import inspect
import json
import logging
import math
import os
import random
import re
import threading
import time
import uuid
from contextlib import contextmanager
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
from .anonymizer import (
    AnonymizedDeciderWrapper,
    EpisodeAnonymizer,
    audit_card_payload,
    validate_unscaled_decision,
)
from .cache import AShareCache
from .calendar import daily_closed_before, format_relative_labels
from .config import (
    BUY_COMMISSION_BPS,
    CACHE_DB,
    CARD_LOSS_R,
    CARD_WIN_R,
    CARDS_DIR,
    CARDS_PER_SIDE,
    COMPRESS_KEEP,
    COMPRESS_TRIGGER,
    CONTEXT_BARS,
    CYCLES,
    EPISODES_CSV,
    EPISODES_DIR,
    HIGH_CONTEXT_BARS,
    MAIN_INDICES,
    MAX_BARS,
    MIN_GAP_FILL_RR,
    OVERLAP_EXCLUDE_DAYS,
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

_LOG = logging.getLogger(__name__)

_csv_lock = threading.Lock()
_cards_lock = threading.RLock()
_summary_lock = threading.Lock()
_skip_lock = threading.Lock()

# R2-P0-7：A 股工作台使用完全独立的模型配置文件，绝不写原版实盘的
# web/.model_cfg.json，也不修改 sim.llm 的全局 OVERRIDE_*。
ASHARE_MODEL_CFG_FILE: Path = (
    Path(__file__).resolve().parent.parent / "web" / ".ashare_model_cfg.json"
)

# R2-P0-8：同一产物目录的跨进程互斥/占位文件。
ASHARE_RUN_LOCK_NAME = ".ashare_run.lock"
RUN_LOCK_TIMEOUT_SEC = 2.0
RUN_LOCK_STALE_SEC = 6 * 3600

# P1-4-cfg：批量任务开始时解析一次完整的 A 股模型配置快照，并在该任务
# 的 contextvars 上下文内固定复用；子局绝不再逐局重读配置。
_ASHARE_MODEL_CFG_CTX: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "ashare_model_cfg_snapshot", default=None
)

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

    def __init__(self, *, daily_provider=None, sector_context: dict | None = None,
                 anchor_trade_date: int | None = None,
                 trading_dates: list[int] | None = None):
        self.daily_provider = daily_provider
        self.sector_context = sector_context
        self.anchor_trade_date = anchor_trade_date
        self.trading_dates = trading_dates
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
            warmup, min_gap=min_gap, atr=atr, daily_df=daily_df, sector_ctx=self.sector_context,
            anchor_trade_date=self.anchor_trade_date, trading_dates=self.trading_dates,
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
            anchor_trade_date=self.anchor_trade_date, trading_dates=self.trading_dates,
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
        if not isinstance(val, str):
            continue
        if len(val) <= lim:
            out[k] = val
            continue
        if k in ("user", "cards_text"):
            # P1-D: 用户提示词最后一段是最新 60m K 线，必须同时保留头尾，
            # 否则截断后模型永远看不到当下行情。
            sep = "\n... [中间截断] ...\n"
            head = lim // 3
            tail = max(0, lim - head - len(sep))
            out[k] = val[:head] + sep + (val[-tail:] if tail > 0 else "")
        else:
            out[k] = val[:lim]
    if isinstance(trace.get("attempts"), list):
        out["attempts"] = trace["attempts"][:5]
    return out


def _safe_cycle(cycle: str) -> str:
    return cycle if cycle in CYCLES else "震荡区间"


def _json_safe(obj: Any) -> Any:
    """递归把非有限浮点（NaN/Inf）替换成 None，保证严格 JSON 可解析。

    ``json.dumps(..., allow_nan=False)`` 遇到 NaN/Inf 会直接抛 ValueError，
    而回测数据（ATR、收益、R 值）在极端行情/缺失数据下经常出现 NaN。写盘前
    统一清洗，既保留字段结构，又绝不把非法数值写进 episode/summary 文件。
    """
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
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    return obj


def _offline_60m_coverage_ok(
    cache: AShareCache,
    code: str,
    start_td: int,
    end_td: int,
    expected_tds: list[int],
    df_60m: pd.DataFrame,
) -> tuple[bool, str]:
    """P1-1-offline：离线路径的 60m/日线覆盖校验。

    只要 cache 的 trading_calendar 有数据，就必须复用
    ``cache.has_60m_coverage(..., trading_dates=...)`` 的严格标准：每个交易日
    4 根 60m（09:30/10:30/13:00/14:00）且日线状态行完整。没有 calendar 的
    合成测试/旧缓存则回退到按交易日出现率的宽松校验，保持兼容。
    """
    expected = sorted({int(d) for d in (expected_tds or [])})
    if not expected:
        return True, ""
    strict = callable(getattr(cache, "has_60m_coverage", None))
    calendar_tds: list[int] = []
    if strict:
        try:
            calendar_tds = [
                int(d) for d in (cache.get_trading_dates(start_td, end_td) or [])
            ]
        except Exception:
            calendar_tds = []
    if strict and calendar_tds:
        try:
            ok = bool(cache.has_60m_coverage(
                code, start_td, end_td, trading_dates=expected,
            ))
        except TypeError:
            # 兼容尚未接受 trading_dates 的旧 cache 实现。
            try:
                ok = bool(cache.has_60m_coverage(code, start_td, end_td))
            except Exception:
                ok = False
        except Exception:
            ok = False
        if not ok:
            return False, (
                "60m/日线严格覆盖不足（每个交易日必须 09:30/10:30/13:00/14:00 "
                "四根 60m 且日线行完整）"
            )
        return True, ""
    if not isinstance(df_60m, pd.DataFrame) or "trade_date" not in df_60m.columns:
        return True, ""
    actual_tds = {
        int(v) for v in pd.to_numeric(
            df_60m["trade_date"], errors="coerce",
        ).dropna().unique().tolist()
    }
    missing_tds = [d for d in expected if d not in actual_tds]
    coverage = 1.0 - (len(missing_tds) / len(expected))
    if coverage < 0.9:
        return False, (
            f"60m 交易日历覆盖不足（{len(actual_tds)}/{len(expected)}，"
            f"缺失 {len(missing_tds)} 天）"
        )
    return True, ""


def _atomic_write_text(path: Path, text: str) -> None:
    """唯一后缀临时文件 + flush/fsync + os.replace 原子替换。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _atomic_write_json(path: Path, payload: Any, *, indent: int = 2) -> None:
    """严格 JSON（allow_nan=False）原子写盘；非有限浮点先统一转 None。"""
    text = json.dumps(
        _json_safe(payload), ensure_ascii=False, indent=indent, allow_nan=False,
    )
    _atomic_write_text(path, text)


def _normalize_model_base(base: Any) -> str:
    """与 sim.llm._normalize_base 保持一致的接口路径归一化。"""
    text = str(base or "").strip()
    token_plan = "https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode"
    if text.rstrip("/") == token_plan:
        return token_plan + "/v1"
    return text


def _read_ashare_model_cfg() -> dict | None:
    """只读 A 股独立模型配置；文件不存在/损坏时返回 None（调用方回退）。"""
    try:
        data = json.loads(Path(ASHARE_MODEL_CFG_FILE).read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, ValueError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def _ashare_model_config_snapshot() -> dict:
    """一次性解析完整 A 股模型配置快照（base/model/key 均为显式值）。

    P1-4-cfg：配置文件存在但字段为空时，必须补齐“A 股自己的”默认值，绝不
    把 ``None`` 留给 ``use_model_config``（那会回退到原版实盘全局 OVERRIDE_*）。
    配置文件不存在/损坏时，固定批次启动时有效的模型配置。
    """
    from sim import llm

    data = _read_ashare_model_cfg()
    if data is None:
        base = llm._base()
        try:
            key = llm._key(base)
        except RuntimeError:
            key = ""
        return {"base": base, "model": llm._model(), "key": key, "source": "effective"}
    raw_base = _normalize_model_base(data.get("base"))
    raw_model = str(data.get("model") or "").strip()
    raw_key = str(data.get("key") or "").strip()
    legacy_base = _normalize_model_base(llm._LEGACY_BASE)
    default_base = _normalize_model_base(llm.BASE)
    legacy_model = llm._LEGACY_MODEL
    default_model = llm.MODEL
    # 只填 model/key 时与 sim.llm 的设置页历史行为一致：走 legacy 接口；
    # 只填 base 时 model 取该接口自己的默认模型，绝不继承全局 OVERRIDE_MODEL。
    base = raw_base or (legacy_base if (raw_model or raw_key) else default_base)
    if not base:
        base = legacy_base or default_base
    if raw_model:
        model = raw_model
    elif legacy_base and base.rstrip("/") == legacy_base.rstrip("/"):
        model = legacy_model
    else:
        model = default_model or legacy_model
    return {
        "base": base,
        "model": model,
        "key": raw_key,
        # 显式标记快照完整，方便诊断“是否仍在使用原版全局配置”。
        "source": "ashare",
    }


@contextmanager
def _ashare_model_scope(snapshot: dict | None = None):
    """在当前回测上下文固定 base、model 和 key，子局复用批次快照。"""

    active = _ASHARE_MODEL_CFG_CTX.get()
    if snapshot is None and isinstance(active, dict):
        # 批量入口已经固定快照：子局直接复用，绝不逐局重读磁盘配置。
        snapshot = active
    if snapshot is None:
        snapshot = _ashare_model_config_snapshot()
    from sim import llm

    token = _ASHARE_MODEL_CFG_CTX.set(snapshot)
    try:
        with llm.use_model_config(
            base=snapshot["base"], model=snapshot["model"], key=snapshot["key"],
        ):
            yield
    finally:
        _ASHARE_MODEL_CFG_CTX.reset(token)


def _clean_live_payload(payload: Any) -> Any:
    """R2-P0-5：发布前递归清洗 live_episode 的非有限浮点。"""
    if not isinstance(payload, dict):
        return _json_safe(payload)
    cleaned = dict(payload)
    if "live_episode" in cleaned:
        cleaned["live_episode"] = _json_safe(cleaned.get("live_episode"))
    return cleaned


def _coerce_int(value: Any, default: int, *, minimum: int | None = None) -> int:
    """严格整数收敛：布尔/None/字符串/浮点等非法类型全部回退默认值。"""
    if isinstance(value, bool) or not isinstance(value, int):
        return int(default)
    out = int(value)
    if minimum is not None and out < minimum:
        out = int(minimum)
    return out


def _try_os_lock(fd: int) -> bool:
    """在已打开句柄上尝试非阻塞 OS 级排他锁；失败/被占用统一返回 False。"""
    try:
        if os.name == "nt":                 # pragma: no cover - Windows 分支
            import msvcrt
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:                                # pragma: no cover - POSIX 分支
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except (OSError, IOError):
        return False


def _unlock_os_fd(fd: int) -> None:
    """尽力释放 OS 锁；即使平台不支持也必须让调用方继续关闭句柄。"""
    try:
        if os.name == "nt":                 # pragma: no cover - Windows 分支
            import msvcrt
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:                                # pragma: no cover - POSIX 分支
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_UN)
    except (OSError, IOError):
        pass


class _RunLock:
    """持有打开文件句柄的 OS 级跨进程锁。

    锁的生命周期与进程绑定：进程存活期间即使锁文件 mtime 很旧也绝不会被
    其他进程“按超时抢走”；进程崩溃时由 OS 自动释放。``release`` 只解锁并
    关闭自己的句柄，绝不删除锁文件（删除可能误删其他进程刚创建的锁）。
    """

    def __init__(self, path: Path, fd: int) -> None:
        self.path = Path(path)
        self.fd: int | None = int(fd)
        self._released = False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        fd, self.fd = self.fd, None
        if fd is None:
            return
        try:
            _unlock_os_fd(fd)
        finally:
            try:
                os.close(fd)
            except OSError:
                _LOG.warning("关闭 A 股回测锁句柄失败：%s", self.path, exc_info=True)


# 兼容旧测试/调用方对锁类名的引用。
_AShareRunLock = _RunLock


def _run_lock_path(episodes_dir: Path) -> Path:
    return Path(episodes_dir) / ASHARE_RUN_LOCK_NAME


def _lock_is_stale(path: Path, stale_after: float) -> bool:
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return False
    return (time.time() - float(mtime)) > max(0.0, float(stale_after))


def acquire_run_lock(
    episodes_dir: Path,
    *,
    timeout: float = RUN_LOCK_TIMEOUT_SEC,
    stale_after: float = RUN_LOCK_STALE_SEC,
) -> _RunLock | None:
    """真实非阻塞地抢占 ``.ashare_run.lock`` 的 OS 排他锁。

    以打开句柄上的 ``msvcrt.locking``/``fcntl.flock`` 为准：进程存活时永不
    按 mtime 判定陈旧；只有超时或确实被其他进程持锁才返回 ``None``。
    ``stale_after`` 仅为兼容旧调用签名保留，不再参与锁归属判断。
    """
    path = _run_lock_path(episodes_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + max(0.0, float(timeout))
    while True:
        fd: int | None = None
        try:
            fd = os.open(str(path), os.O_CREAT | os.O_RDWR, 0o644)
        except OSError:
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.05)
            continue
        if not _try_os_lock(fd):
            try:
                os.close(fd)
            except OSError:
                pass
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.05)
            continue
        try:
            holder = json.dumps(
                {"pid": os.getpid(), "created_at": time.time()},
                ensure_ascii=False,
            )
            os.lseek(fd, 0, os.SEEK_SET)
            os.ftruncate(fd, 0)
            os.write(fd, holder.encode("utf-8"))
            os.fsync(fd)
        except Exception:
            # 初始化元数据失败绝不残留“半持锁”状态：解锁并关闭本句柄。
            try:
                _unlock_os_fd(fd)
            finally:
                try:
                    os.close(fd)
                except OSError:
                    pass
            return None
        return _RunLock(path, fd)


def ashare_run_lock_held(
    episodes_dir: Path,
    *,
    stale_after: float = RUN_LOCK_STALE_SEC,
) -> bool:
    """以真实非阻塞抢锁探测跨进程锁是否被活跃进程占用。

    绝不能只看文件是否存在：``release`` 会保留锁文件，只有 OS 锁仍被其他
    进程持有才算“占用”。``stale_after`` 仅为签名兼容保留。
    """
    path = _run_lock_path(episodes_dir)
    try:
        fd = os.open(str(path), os.O_RDWR)
    except OSError:
        return False
    try:
        acquired = _try_os_lock(fd)
        if not acquired:
            return True
        _unlock_os_fd(fd)
        return False
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _reserve_episode_slot(
    episodes_dir: Path,
    episode_id: str,
    *,
    stale_after: float = RUN_LOCK_STALE_SEC,
) -> Path | None:
    """为 episode_id 做原子占位，避免多进程同时分配到同一编号。"""
    path = Path(episodes_dir) / f".{episode_id}.reserve"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        if not _lock_is_stale(path, stale_after):
            return None
        try:
            path.unlink()
        except OSError:
            return None
        try:
            fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except OSError:
            return None
    except OSError:
        return None
    try:
        os.write(fd, str(os.getpid()).encode("ascii"))
        os.fsync(fd)
    finally:
        os.close(fd)
    return path


def _release_episode_slot(path: Path | None) -> None:
    if path is None:
        return
    try:
        Path(path).unlink()
    except FileNotFoundError:
        pass
    except OSError:
        _LOG.warning("释放 episode 占位失败：%s", path, exc_info=True)


def _install_plan_trace_capture(inner: Any, holder: dict) -> None:
    """P1-D: keep the FIRST plan trace and collect later rezone traces separately.

    同时把最近一次真实的 ``ZonePlan`` 存进 ``holder["plan"]``：经验卡检索需要
    “当时真实有效区间”，而不是每根都重算的 20 根滚动高低点。
    """
    original = getattr(inner, "plan", None)
    if not callable(original):
        return

    def _plan_with_trace(warmup, _orig=original, _inner=inner):
        result = _orig(warmup)
        holder["plan"] = result
        try:
            up = float(getattr(result, "upper", 0.0) or 0.0)
            lo = float(getattr(result, "lower", 0.0) or 0.0)
            if math.isfinite(up) and math.isfinite(lo) and up > 0 and lo > 0 and up > lo:
                # inner.plan 接收的是已归一化 warmup，其返回值天然是 100 基准。
                holder["current_zone"] = {
                    "upper": up, "lower": lo, "price_unit": "normalized",
                }
        except (TypeError, ValueError, OverflowError):
            pass
        trace = _trim_trace(getattr(_inner, "last_trace", None))
        if trace is not None:
            if holder.get("initial") is None:
                holder["initial"] = trace
            else:
                holder.setdefault("rezones", []).append(trace)
        return result

    try:
        inner.plan = _plan_with_trace
    except Exception:
        pass


def _attach_rezone_trace_bar_indices(ep_dict: dict) -> None:
    """P0-3: 按完整 plan 触发事件序列精确绑定 trace 因果坐标。

    ``plan()`` 每次调用最多产生一个紧随其后的时间线事件：
    ``skip`` / ``init_zone`` / ``rezone``。只收集 init_zone/rezone 并从末尾
    zip 会在 ``skip@19 -> init_zone@25 -> skip@32 -> rezone@41`` 这类序列上
    整体错位。这里把三类事件全部按步骤顺序收集，再与
    ``[plan_trace, *rezone_traces]`` 顺序一一对应，写入
    ``bar_index`` / ``step_index`` / ``event_type``。

    缺初始 trace 的旧回放：第一条事件属于初始 plan，直接跳过，剩余 trace
    仍按顺序对齐。对不上的 trace 保持缺省坐标，前端 fail-closed 隐藏。
    """
    if not isinstance(ep_dict, dict):
        return
    meta = ep_dict.get("meta")
    if not isinstance(meta, dict):
        return
    traces = meta.get("rezone_traces")
    steps = ep_dict.get("steps")
    if not isinstance(traces, list) or not traces or not isinstance(steps, list):
        return
    # 完整 plan 触发事件序列：skip / init_zone / rezone，按步骤顺序。
    zone_events: list[dict] = []
    for pos, step in enumerate(steps):
        if not isinstance(step, dict):
            continue
        event = str(step.get("event") or "")
        if event not in ("skip", "init_zone", "rezone"):
            continue
        raw_idx = step.get("bar_index")
        if isinstance(raw_idx, bool):
            continue
        try:
            bar_index = int(raw_idx)
        except (TypeError, ValueError, OverflowError):
            continue
        if bar_index < 0:
            continue
        zone_events.append({
            "event": event,
            "bar_index": bar_index,
            "step_index": pos,
        })
    if not zone_events:
        return

    initial_trace = meta.get("plan_trace")
    trace_seq: list[dict] = []
    if isinstance(initial_trace, dict):
        trace_seq.append(initial_trace)
    else:
        # 初始 trace 缺失时，第一条事件一定是初始 plan 的产物。
        zone_events = zone_events[1:]
    for item in traces:
        if isinstance(item, dict):
            trace_seq.append(item)

    # 顺序对齐（绝不从末尾 zip）：每条 trace 只绑定它真正触发的那一步。
    usable = min(len(trace_seq), len(zone_events))
    if usable <= 0:
        return
    for trace, event in zip(trace_seq[:usable], zone_events[:usable]):
        trace["bar_index"] = int(event["bar_index"])
        trace["step_index"] = int(event["step_index"])
        trace["event_type"] = str(event["event"])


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
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(
                    json.dumps(_json_safe(r), ensure_ascii=False, allow_nan=False) + "\n"
                )
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _append_jsonl(path: Path, rows: list[dict]) -> None:
    """Append records without rewriting (archives / compression logs)."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(_json_safe(r), ensure_ascii=False, allow_nan=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _days_between(a: Any, b: Any) -> int | None:
    """Absolute calendar-day distance between two strict YYYYMMDD dates."""
    da, db = _to_date_int(a), _to_date_int(b)
    if da is None or db is None:
        return None
    try:
        d1 = dt.date(da // 10000, (da // 100) % 100, da % 100)
        d2 = dt.date(db // 10000, (db // 100) % 100, db % 100)
    except ValueError:
        return None
    return abs((d1 - d2).days)


def _map_timestamp_to_trade_date(ts: Any, df_60m: pd.DataFrame | None) -> int | None:
    """Map a Unix timestamp to the trade_date of the latest bar fully closed by it."""
    if df_60m is None or df_60m.empty or "trade_date" not in df_60m.columns:
        return None
    if isinstance(ts, bool) or ts is None:
        return None
    try:
        stamp = float(ts)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(stamp) or stamp <= 0:
        return None
    idx = None
    if "close_time" in df_60m.columns:
        close_times = pd.to_numeric(df_60m["close_time"], errors="coerce")
        mask = close_times.notna() & (close_times <= stamp)
        if bool(mask.any()):
            idx = int(np.flatnonzero(mask.to_numpy())[-1])
    if idx is None and "time" in df_60m.columns:
        times = pd.to_numeric(df_60m["time"], errors="coerce")
        mask = times.notna() & (times < stamp)
        if bool(mask.any()):
            idx = int(np.flatnonzero(mask.to_numpy())[-1])
    if idx is None:
        return None
    return _to_date_int(df_60m["trade_date"].iloc[idx])


def _episode_observed_end_trade_date(
    ep_dict: dict,
    df_60m: pd.DataFrame,
    fallback_td: int,
) -> int:
    """P0-1: the true last trade date observed by the episode's reviews.

    The indexed steps may stop early (e.g. an early ``cancel`` + ``rezone``), while
    counterfactual / reaction reviews keep consuming bars afterwards.  Taking the
    max over every observed source keeps the card from maturing too early.
    """
    fallback = _to_date_int(fallback_td)
    dates: list[int] = [fallback] if fallback is not None else []
    steps = ep_dict.get("steps") if isinstance(ep_dict, dict) else []
    tds = None
    if df_60m is not None and not df_60m.empty and "trade_date" in df_60m.columns:
        tds = df_60m["trade_date"]
    for s in steps or []:
        if not isinstance(s, dict):
            continue
        bi = s.get("bar_index")
        if tds is not None and isinstance(bi, (int, float)) and not isinstance(bi, bool):
            try:
                idx = int(bi)
            except (TypeError, ValueError):
                idx = -1
            if 0 <= idx < len(tds):
                d = _to_date_int(tds.iloc[idx])
                if d is not None:
                    dates.append(d)
        extra = s.get("extra") if isinstance(s.get("extra"), dict) else {}
        cf = extra.get("counterfactual") if isinstance(extra.get("counterfactual"), dict) else {}
        if cf:
            d = _to_date_int(cf.get("end_trade_date"))
            if d is not None:
                dates.append(d)
            d = _map_timestamp_to_trade_date(cf.get("end_time"), df_60m)
            if d is not None:
                dates.append(d)
        react = extra.get("reaction") if isinstance(extra.get("reaction"), dict) else {}
        if react:
            d = _to_date_int(react.get("through_trade_date"))
            if d is not None:
                dates.append(d)
            d = _map_timestamp_to_trade_date(react.get("through"), df_60m)
            if d is not None:
                dates.append(d)
    return max(dates) if dates else int(fallback_td or 0)


def _trading_card_available_at(card: dict) -> int | None:
    """A 股交易卡的有效可得日：所有已揭晓日期的最大值（fail-closed）。

    任何交易卡都必须携带真实日历日 ``meta.end_trade_date``：没有它就无法
    证明这一局交易到哪一天结束，顶层的 ``available_at`` 也不能替代。
    任何非空日期字段不是真实日历日 -> 返回 None（该卡不可用于训练/提示词）。
    `after` 里出现「最大浮盈/最大浮亏」即含退场后 MFE/MAE 摘要，必须能证明
    标签截止日（meta.label_end_trade_date）存在且合法，否则无法证明没有偷看
    退场后的未来 K 线，fail-closed 丢弃。
    含 counterfactual / reaction 的卡还必须携带对应的揭晓交易日，否则无法证明
    这两个复盘没有使用未来 K 线，同样 fail-closed。
    """
    if not isinstance(card, dict):
        return None
    meta = card.get("meta") if isinstance(card.get("meta"), dict) else {}
    # P0: 交易卡必须证明交易结束日；缺 meta.end_trade_date 或非法 -> fail-closed。
    if _to_date_int(meta.get("end_trade_date")) is None:
        return None
    after_text = str(card.get("after") or "")
    if "最大浮盈" in after_text or "最大浮亏" in after_text:
        if _to_date_int(meta.get("label_end_trade_date")) is None:
            return None
    # P0-1: counterfactual / reaction 用了退场后的 K 线，缺揭晓日 -> 不可证明。
    if isinstance(card.get("counterfactual"), dict) and card.get("counterfactual"):
        if _to_date_int(meta.get("counterfactual_end_trade_date")) is None:
            return None
    if isinstance(card.get("reaction"), dict) and card.get("reaction"):
        if _to_date_int(meta.get("reaction_end_trade_date")) is None:
            return None
    dates: list[int] = []
    for val in (
        card.get("available_at"),
        meta.get("available_at"),
        meta.get("end_trade_date"),
        meta.get("label_end_trade_date"),
        meta.get("counterfactual_end_trade_date"),
        meta.get("reaction_end_trade_date"),
    ):
        d = _to_date_int(val)
        if d is None:
            if val is None:
                continue
            # 非空但非法日期 -> 无法证明可得日，fail-closed。
            return None
        dates.append(d)
    return max(dates) if dates else None


_KNOWN_IDENTITIES_CACHE: dict[str, tuple[list[str], list[str]]] = {}
_KNOWN_IDENTITIES_LOCK = threading.Lock()


def _load_known_stock_identities(cache) -> tuple[list[str], list[str]]:
    """一次读取 cache.stock_meta 的全部真实代码/名称，并按 cache 进程内缓存。

    P0-2：写卡/读卡渲染时要把本市场已知股票名称也当黑名单，否则旧卡里
    写死某个真实股票名会绕过审计。名称只收 `len(name) >= 2`，避免单字
    噪音误伤正常中文叙述。代码不在这里全量回传审计（已有裸 6 位正则
    O(text_len) 覆盖），只作为调用方挑选候选时使用。
    """
    key = str(getattr(cache, "db_path", "") or id(cache))
    with _KNOWN_IDENTITIES_LOCK:
        cached = _KNOWN_IDENTITIES_CACHE.get(key)
    if cached is not None:
        return cached
    codes: list[str] = []
    names: list[str] = []
    seen_codes: set[str] = set()
    seen_names: set[str] = set()
    rows: list[Any] = []
    try:
        meta = cache.get_stock_meta()
    except Exception:
        meta = None
    try:
        if isinstance(meta, pd.DataFrame):
            rows = meta.to_dict(orient="records")
        else:
            rows = list(meta or [])
    except Exception:
        rows = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        code = str(row.get("code") or "").strip()
        name = str(row.get("name") or "").strip()
        if code and code not in seen_codes:
            seen_codes.add(code)
            codes.append(code)
        if len(name) >= 2 and name not in seen_names:
            seen_names.add(name)
            names.append(name)
    result = (codes, names)
    with _KNOWN_IDENTITIES_LOCK:
        _KNOWN_IDENTITIES_CACHE[key] = result
    return result


def _render_pre_state(pre: Any) -> str:
    """Render a normalized pre-action state concisely (no dates / no raw prices)."""
    if not isinstance(pre, dict) or not pre:
        return ""
    pos = pre.get("position") if isinstance(pre.get("position"), dict) else None
    pend = pre.get("pending") if isinstance(pre.get("pending"), dict) else None
    # Tolerate a bare position/pending dict (legacy/extractor variants).
    if pos is None and pend is None and any(
        k in pre for k in ("entry", "sl", "tp1", "tp2")
    ):
        if str(pre.get("kind") or "").strip():
            pend = pre
        else:
            pos = pre

    def _px(val: Any) -> str:
        try:
            f = float(val)
        except (TypeError, ValueError):
            return "?"
        if not math.isfinite(f):
            return "?"
        return f"{f:.2f}"

    def _side(side: Any) -> str:
        return {"buy": "多", "sell": "空"}.get(str(side or "").lower(), str(side or ""))

    def _pending_text(p: dict) -> str:
        kind = str(p.get("kind") or "").strip()
        side = str(p.get("side") or "").strip()
        return (
            f"有挂单: {kind} {side} 入场{_px(p.get('entry'))} "
            f"止损{_px(p.get('sl'))} tp1={_px(p.get('tp1'))} tp2={_px(p.get('tp2'))}"
        )

    if pos is None and pend is None:
        return "空仓无挂单"
    if pos is None:
        return "空仓" + _pending_text(pend)
    text = (
        f"持{_side(pos.get('side'))}单: 入场{_px(pos.get('entry'))} "
        f"止损{_px(pos.get('sl'))} tp1={_px(pos.get('tp1'))} tp2={_px(pos.get('tp2'))}"
    )
    flags: list[str] = []
    if pos.get("half_closed"):
        rr = pos.get("realized_R")
        r_tag = f", 已锁{float(rr):+.2f}R" if isinstance(rr, (int, float)) and not isinstance(rr, bool) and math.isfinite(float(rr)) else ""
        flags.append(f"剩余50%·TP1已平半仓{r_tag}")
    else:
        flags.append("剩余100%")
    t1 = pre.get("t1_locked")
    if t1 is True:
        flags.append("T+1锁仓中")
    elif t1 is False:
        flags.append("T+1已解锁")
    if flags:
        text += " (" + ", ".join(flags) + ")"
    if pend is not None:
        text += " 另有挂单: " + _pending_text(pend).split(": ", 1)[-1]
    return text


def _strip_mfe_suffix(text: Any) -> str:
    """Drop the episode-level ``（成交后最大浮盈…）`` suffix from an after-text."""
    s = str(text or "")
    marker = "（成交后最大浮盈"
    idx = s.rfind(marker)
    if idx >= 0 and s.rstrip().endswith("）"):
        return s[:idx].rstrip()
    return s


def _norm_pre_state_for_card(
    pre_state: Any,
    anonymizer: EpisodeAnonymizer,
    extra: dict | None = None,
) -> dict:
    """Anonymize the pre-decision state, never keeping raw dates or absolute prices."""
    src = pre_state if isinstance(pre_state, dict) else {}
    extra = extra if isinstance(extra, dict) else {}
    pos_raw = src.get("position") if isinstance(src.get("position"), dict) else None
    pend_raw = src.get("pending") if isinstance(src.get("pending"), dict) else None
    if pos_raw is None and pend_raw is None and any(
        k in src for k in ("entry", "sl", "tp1", "tp2")
    ):
        if str(src.get("kind") or "").strip():
            pend_raw = src
        else:
            pos_raw = src

    def _norm_leg(raw: Any, *, is_position: bool) -> dict | None:
        if not isinstance(raw, dict):
            return None
        out = {
            "side": str(raw.get("side") or ""),
            "entry": _scale_optional_price(anonymizer, raw.get("entry")) or 0.0,
            "sl": _scale_optional_price(anonymizer, raw.get("sl")) or 0.0,
            "tp1": _scale_optional_price(anonymizer, raw.get("tp1")) or 0.0,
            "tp2": _scale_optional_price(anonymizer, raw.get("tp2")) or 0.0,
            "half_closed": bool(raw.get("half_closed")),
        }
        if is_position:
            if raw.get("tp1_exit_px") is not None:
                out["tp1_exit_px"] = _scale_optional_price(anonymizer, raw.get("tp1_exit_px"))
            rr = raw.get("realized_R")
            if isinstance(rr, (int, float)) and not isinstance(rr, bool) and math.isfinite(float(rr)):
                out["realized_R"] = round(float(rr), 4)
            out["remaining_pct"] = 50 if out["half_closed"] else 100
        else:
            out["kind"] = str(raw.get("kind") or "")
        return out

    def _pick_bool(*vals: Any) -> bool | None:
        for v in vals:
            if isinstance(v, bool):
                return v
        return None

    pos = _norm_leg(pos_raw, is_position=True)
    pend = _norm_leg(pend_raw, is_position=False)
    out = {
        "position": pos,
        "pending": pend,
        "half_closed": bool(pos and pos.get("half_closed")),
        "t1_locked": _pick_bool(src.get("t1_locked"), extra.get("t1_locked")),
        "limit_down_locked": _pick_bool(
            src.get("limit_down_locked"), extra.get("limit_down_locked")
        ),
    }
    # Flat mirrors for the primary leg keep side/kind inspectable without
    # forcing callers to know whether the state came from a position or an order.
    primary = pos if pos is not None else pend
    out["side"] = str(primary.get("side") or "") if primary is not None else ""
    out["kind"] = str(pend.get("kind") or "") if pend is not None else ""
    return out


_CARD_ENV_KEYS: tuple[str, ...] = (
    "market_regime",
    "daily_trend",
    "zone_pos",
    "vol_ratio",
    "session_slot",
    "t1_locked",
    "has_position",
    "half_closed",
    "has_pending",
    "sector_rank_bucket",
    "dist_ema20_atr",
)


def _render_card_environment(ctx: Any) -> str:
    """按白名单渲染“当时环境”，只输出因果、无量纲、无代码/日期的字段。"""
    if not isinstance(ctx, dict) or not ctx:
        return ""
    bits: list[str] = []
    for key in _CARD_ENV_KEYS:
        val = ctx.get(key)
        if val is None or val == "":
            continue
        if isinstance(val, bool):
            bits.append(f"{key}={'true' if val else 'false'}")
        elif isinstance(val, (int, float)) and not isinstance(val, bool):
            try:
                num = float(val)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(num):
                continue
            bits.append(f"{key}={round(num, 4):g}")
        else:
            bits.append(f"{key}={val}")
    return " ".join(bits)


def _card_zone(plan: Any, win: pd.DataFrame | None) -> dict | None:
    """优先使用开局/换区间得到的真实有效区间；不可用时才退回 20 根滚动高低点。"""
    if plan is not None:
        try:
            up = float(
                plan.get("upper") if isinstance(plan, dict) else getattr(plan, "upper")
            )
            lo = float(
                plan.get("lower") if isinstance(plan, dict) else getattr(plan, "lower")
            )
        except (TypeError, ValueError, AttributeError):
            up = lo = None
        if (
            up is not None and lo is not None
            and math.isfinite(up) and math.isfinite(lo)
            and up > lo > 0.0
        ):
            return {"upper": up, "lower": lo}
    if isinstance(win, pd.DataFrame) and not win.empty:
        try:
            tail = win.tail(20)
            up = float(tail["high"].max())
            lo = float(tail["low"].min())
        except (KeyError, TypeError, ValueError):
            return None
        if math.isfinite(up) and math.isfinite(lo) and up > lo:
            return {"upper": up, "lower": lo}
    return None


def _normalize_card_zone(zone: Any, anonymizer: EpisodeAnonymizer) -> dict | None:
    """把经验卡检索区间统一到 100 基准归一化价格。

    P1-3：引擎 ``pre_zone`` / 同步回调给的是真实元价（如 9~11），而抽卡
    所用的 60m 窗口已被 anonymizer 归一化（收盘价 ~100）。若直接混用，
    ``zone_pos`` 会严重错位。带 ``price_unit="real"`` 的区间必须先
    ``scale_price``；已标记 normalized 的 plan 区间则原样使用。
    """
    if not isinstance(zone, dict):
        return None
    try:
        up = float(zone.get("upper"))
        lo = float(zone.get("lower"))
    except (TypeError, ValueError, OverflowError):
        return None
    if not (math.isfinite(up) and math.isfinite(lo) and up > lo > 0.0):
        return None
    unit = str(zone.get("price_unit") or "normalized").strip().lower()
    if unit != "normalized":
        try:
            up = float(anonymizer.scale_price(up))
            lo = float(anonymizer.scale_price(lo))
        except (TypeError, ValueError, OverflowError):
            return None
    if not (math.isfinite(up) and math.isfinite(lo) and up > lo > 0.0):
        return None
    return {"upper": up, "lower": lo}


def _card_provider_zone(
    current_zone: Any,
    plan: Any,
    win: pd.DataFrame | None,
    anonymizer: EpisodeAnonymizer,
) -> dict | None:
    """抽卡区间优先级：引擎真实区间（先归一化）> plan 区间 > 滚动高低点。"""
    zone = _normalize_card_zone(current_zone, anonymizer)
    if zone is not None:
        return zone
    return _card_zone(plan, win)


def _render_single_trading_card(card: dict, index: int = 1) -> str:
    """把一张归一化 A 股交易经验卡渲染成提示词文本（写卡与读取共用）。"""
    c = card or {}
    d = c.get("decision") or {}
    res = c.get("result") or {}
    base, high = "60m", "1d"
    raw_h = "开,高,低,收,ema20,量"
    parts = [f"[交易例{index} {_ashare_credit_label(c)} 周期={c.get('cycle', '')}]"]
    env_text = _render_card_environment(c.get("ashare_context"))
    if env_text:
        # 标题后立刻给“当时环境”，让读取方先建立市场状态，再看动作与结果。
        parts.append(f"当时环境: {env_text}")

    cf = c.get("counterfactual") or {}
    delta_r = cf.get("delta_R")
    if isinstance(delta_r, (int, float)) and not isinstance(delta_r, bool) and math.isfinite(float(delta_r)):
        parts.append(f"动作相对不动的模拟净差={float(delta_r):.6g}R（之后均不干预，非整局收益）")
        if cf.get("action_R") is not None and cf.get("hold_R") is not None:
            parts.append(
                f"后续{cf.get('bars', '?')}根：执行{float(cf['action_R']):.5g}R，"
                f"不动{float(cf['hold_R']):.5g}R"
            )
        if cf.get("timing_delta_R") is not None:
            delayed = cf.get("delayed_R")
            try:
                delayed_txt = f"{float(delayed):.5g}R"
            except (TypeError, ValueError):
                delayed_txt = "?"
            parts.append(
                f"同价挂单推迟一根为{delayed_txt}，立即挂单相对延迟"
                f"{float(cf['timing_delta_R']):+.5g}R"
            )
        changes = cf.get("changes")
        if isinstance(changes, dict) and changes:
            parts.append(
                "本次调整（合计贡献）："
                + "，".join(f"{k} {pair[0]}→{pair[1]}" for k, pair in changes.items() if len(pair) == 2)
            )

    reaction = c.get("reaction") or {}
    if reaction:
        items = []
        for label, key in (("高", "next_high_change"), ("低", "next_low_change"), ("收", "next_close_change")):
            val = reaction.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                items.append(f"{label}{float(val):+.6g}")
        if items:
            parts.append("下一根相对决策收盘价：" + "，".join(items))
    if c.get("zone_text"):
        parts.append(f"当时支撑阻力: {c['zone_text']}")
    if c.get("zone_reason"):
        parts.append(f"支撑阻力理由: {c['zone_reason']}")

    for name, struct, raw_bars in (
        (f"{high}大周期", c.get("h1_struct", ""), c.get("h1_bars", "")),
        (f"{base}", c.get("bars_struct", ""), c.get("bars", "")),
    ):
        if struct:
            parts.append(f"{name} 较早走势(只列关键结构):\n{_indent_text(struct)}")
        if raw_bars:
            rows = str(raw_bars).split(";")
            cols = len(rows[0].split(",")) if rows else 0
            hdr = "开,高,低,收,ema20,量,净量,cvd" if cols >= 8 else raw_h
            parts.append(f"{name} 最近{len(rows)}根({hdr}): {raw_bars}")

    pre_state_text = _render_pre_state(c.get("pre_state"))
    if pre_state_text:
        parts.append(f"动作前状态: {pre_state_text}")
    parts.append(f"当时的想法: {c.get('reason', '')}")
    parts.append(
        f"当时决策: {d.get('action')} {d.get('side', '')} 入场{d.get('entry')} 止损{d.get('sl')} "
        f"tp1={d.get('tp1')} tp2={d.get('tp2')}"
    )
    action = d.get("action")
    if c.get("after") and action in ("place_stop", "place_limit"):
        parts.append(f"之后发生: {c['after']}")
    elif c.get("after") and action in ("modify", "cancel"):
        # P1-A: modify/cancel 也要展示后续事件序列，但不重复整局 MFE/MAE 摘要。
        tail = _strip_mfe_suffix(c["after"])
        if tail:
            parts.append(f"之后发生: {tail}")
    total = f"{res['R']}R" if res.get("R") is not None else "无成交收益"
    parts.append(f"整局结果（不代表每步贡献）: {res.get('outcome', '')} {total}")
    return "\n".join(parts)


def _save_ashare_trading_cards(
    cards: list[dict],
    cards_dir: Path,
    *,
    forbidden_codes: list[str] | None = None,
    forbidden_names: list[str] | None = None,
    allow_ai_compress: bool = False,
    as_of_date: int | None = None,
    source_filter: str | None = None,
) -> int:
    if not cards:
        return 0
    cards_dir.mkdir(parents=True, exist_ok=True)
    by_cycle: dict[str, list[dict]] = {}
    for c in cards:
        if not isinstance(c, dict):
            continue
        meta = c.get("meta") if isinstance(c.get("meta"), dict) else {}
        split = c.get("split") if c.get("split") is not None else meta.get("split")
        if str(split) != "train":
            continue
        avail = _trading_card_available_at(c)
        if avail is None or avail > int(TRAIN_END):
            continue
        # P0-2: 写卡前审计叙述字段 + 渲染文本，泄露卡直接丢弃。
        if audit_card_payload(
            c,
            _render_single_trading_card(c, 1),
            forbidden_codes=forbidden_codes,
            forbidden_names=forbidden_names,
        ):
            continue
        by_cycle.setdefault(_safe_cycle(c.get("cycle", "")), []).append(c)
    saved = 0
    with _cards_lock:
        for cyc, cs in by_cycle.items():
            path = cards_dir / f"{cyc}.jsonl"
            existing = _load_jsonl(path)
            seen = {r.get("card_id") for r in existing}
            # 已归档（被压缩掉）的 card_id 绝不允许再次写回活跃文件。
            archived = _load_jsonl(cards_dir / "compressed_out" / f"{cyc}.jsonl")
            seen.update(r.get("card_id") for r in archived)
            added = []
            for c in cs:
                if c.get("card_id") not in seen:
                    seen.add(c.get("card_id"))
                    added.append(c)
            if added:
                _write_jsonl(path, existing + added)
                saved += len(added)
                maybe_compress_ashare_cards(
                    cyc,
                    cards_dir,
                    allow_ai=allow_ai_compress,
                    as_of_date=as_of_date,
                    source_filter=source_filter,
                    # 生产写卡路径严格按来源压缩：legacy 无来源卡不得混入 AI 桶。
                    allow_legacy=False,
                    forbidden_codes=forbidden_codes,
                    forbidden_names=forbidden_names,
                )
    return saved


def _to_date_int(val: Any) -> int | None:
    """严格解析真实存在的 YYYYMMDD 日历日；0/负数/非法日期一律返回 None。"""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        try:
            f = float(val)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(f) or f != int(f):
            return None
        d = int(f)
    else:
        text = str(val).strip().replace("-", "").replace("/", "")
        if len(text) != 8 or not text.isdigit():
            return None
        d = int(text)
    if not (19900101 <= d <= 21001231):
        return None
    y, m, dd = d // 10000, (d // 100) % 100, d % 100
    if not (1990 <= y <= 2100):
        return None
    try:
        dt.date(y, m, dd)
    except ValueError:
        return None
    return d


def _scale_optional_price(anonymizer: EpisodeAnonymizer, val: Any) -> Any:
    """把真实价格换成归一化价格；0/None/非法值原样保留（0 表示"未提供"）。"""
    if val is None or isinstance(val, bool):
        return val
    try:
        f = float(val)
    except (TypeError, ValueError):
        return val
    if not math.isfinite(f) or f <= 0.0:
        return val
    return round(anonymizer.scale_price(f), 2)


_REVERSE_REASON_RE = re.compile(
    r"(反向(?:突破|限价)单转为平仓触发\s*@\s*)([0-9]+(?:\.[0-9]+)?)"
)
_TARGET_REASON_RE = re.compile(
    r"(?P<label>TP1|TP2|止损)(\s*)(?P<old>[0-9]+(?:\.[0-9]+)?)(\s*)(?:→|->)(\s*)(?P<new>[0-9]+(?:\.[0-9]+)?)"
)


def _sanitize_ashare_reason(reason: Any, anonymizer: EpisodeAnonymizer) -> str:
    """把引擎注入 reason 的真实价格前缀改成归一化价格，避免卡片泄漏绝对价位。"""
    text = str(reason or "")
    if not text:
        return ""

    def _reverse_sub(m: re.Match) -> str:
        px = _scale_optional_price(anonymizer, m.group(2))
        return f"{m.group(1)}{px:.2f}"

    def _target_sub(m: re.Match) -> str:
        old = _scale_optional_price(anonymizer, m.group("old"))
        new = _scale_optional_price(anonymizer, m.group("new"))
        # P0-1: 箭头后只保留原始空白（group 5）。group 6 是“原始新价”，
        # 拼进字符串会把 29.25 这类真实绝对价直接泄露到 reason/卡片。
        return f"{m.group('label')}{m.group(2)}{old:.2f}{m.group(4)}→{m.group(5)}{new:.2f}"

    text = _REVERSE_REASON_RE.sub(_reverse_sub, text)
    text = _TARGET_REASON_RE.sub(_target_sub, text)
    return text


def _last_finite_atr(ctx: Any) -> float | None:
    """当前上下文里最近一个有限正 ATR（真实价格口径）。"""
    if not isinstance(ctx, pd.DataFrame) or "atr" not in ctx.columns or ctx.empty:
        return None
    vals = pd.to_numeric(ctx["atr"], errors="coerce").dropna()
    for raw in reversed(vals.tolist()):
        try:
            val = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(val) and val > 0:
            return val
    return None


def _revalidate_unscaled_decision(
    dec: Any,
    *,
    atr: float | None = None,
    min_tp1_atr: float | None = None,
) -> Any:
    """反算后复验多单结构；不合法则降级为 hold（绝不交给撮合引擎）。"""
    if dec is None:
        return dec
    try:
        ok, why = validate_unscaled_decision(dec, atr=atr, min_tp1_atr=min_tp1_atr)
    except Exception as exc:                      # 校验器自身异常也按失败处理
        ok, why = False, f"校验异常 {type(exc).__name__}: {exc}"
    if ok:
        return dec
    out = copy.copy(dec)
    out.action = "hold"
    out.side = ""
    out.entry = out.sl = out.tp1 = out.tp2 = 0.0
    out.reason = (
        f"反算复验失败，拒绝下单：{why}；" + str(getattr(out, "reason", ""))
    ).strip()
    return out


class _UnscaleValidationDecider:
    """在脱敏包装器之外再复验一次反算结果（AI 可带真实 ATR / 最小 TP1）。"""

    def __init__(
        self,
        inner: Any,
        *,
        check_atr: bool = False,
        min_tp1_atr: float | None = None,
    ) -> None:
        self.inner = inner
        self.check_atr = bool(check_atr)
        self.min_tp1_atr = min_tp1_atr

    def plan(self, warmup):
        return self.inner.plan(warmup)

    def decide(self, ctx, state):
        dec = self.inner.decide(ctx, state)
        if self.check_atr and self.min_tp1_atr is not None:
            atr = _last_finite_atr(ctx)
            if atr is not None and self.min_tp1_atr > 0:
                return _revalidate_unscaled_decision(
                    dec, atr=atr, min_tp1_atr=self.min_tp1_atr,
                )
        return _revalidate_unscaled_decision(dec)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


def _norm_decision_for_card(dec: dict, anonymizer: EpisodeAnonymizer) -> dict:
    return {
        "action": dec.get("action", ""),
        "side": dec.get("side", ""),
        "entry": _scale_optional_price(anonymizer, dec.get("entry")) or 0.0,
        "sl": _scale_optional_price(anonymizer, dec.get("sl")) or 0.0,
        "tp1": _scale_optional_price(anonymizer, dec.get("tp1")) or 0.0,
        "tp2": _scale_optional_price(anonymizer, dec.get("tp2")) or 0.0,
    }


def _norm_reaction_for_card(reaction: Any, anonymizer: EpisodeAnonymizer) -> dict | None:
    if not isinstance(reaction, dict) or not reaction:
        return None
    out = dict(reaction)
    for key in ("next_close_change", "next_high_change", "next_low_change"):
        val = out.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            out[key] = round(float(val) * anonymizer.scale, 4)
    # Unix 时间戳不进卡片（时间在别处已相对化）。
    out.pop("through", None)
    return out


def _norm_counterfactual_for_card(cf: Any, anonymizer: EpisodeAnonymizer) -> dict | None:
    if not isinstance(cf, dict) or not cf:
        return None
    out = copy.deepcopy(cf)
    changes = out.get("changes")
    if isinstance(changes, dict):
        scaled: dict[str, list] = {}
        for field, pair in changes.items():
            try:
                old, new = pair
            except (TypeError, ValueError):
                continue
            scaled[field] = [
                _scale_optional_price(anonymizer, old),
                _scale_optional_price(anonymizer, new),
            ]
        out["changes"] = scaled
    return out


def _norm_extra_for_card(extra: dict, anonymizer: EpisodeAnonymizer) -> dict:
    out = copy.deepcopy(extra) if isinstance(extra, dict) else {}
    for key in ("filled_at", "exit"):
        if key in out:
            out[key] = _scale_optional_price(anonymizer, out[key])
    if "reaction" in out:
        out["reaction"] = _norm_reaction_for_card(out.get("reaction"), anonymizer)
    if "counterfactual" in out:
        out["counterfactual"] = _norm_counterfactual_for_card(out.get("counterfactual"), anonymizer)
    return out


def _norm_steps_for_card(steps: list, anonymizer: EpisodeAnonymizer) -> list[dict]:
    """给 sim.cards._after_text 用的镜像 steps：动作与成交/出场价全部归一化。"""
    out: list[dict] = []
    for s in steps or []:
        if not isinstance(s, dict):
            continue
        rec = copy.deepcopy(s)
        if rec.get("event") == "tp1_partial":
            for pk in ("exit", "tp1", "tp2", "sl"):
                if pk in rec:
                    rec[pk] = _scale_optional_price(anonymizer, rec[pk])
            if isinstance(rec.get("position"), dict):
                pos_n = dict(rec["position"])
                for pk in ("entry", "sl", "tp1", "tp2", "initial_risk", "tp1_exit_px"):
                    if pk in pos_n:
                        pos_n[pk] = _scale_optional_price(anonymizer, pos_n[pk])
                rec["position"] = pos_n
            if rec.get("exit") is not None:
                rr = rec.get("realized_R")
                r_txt = f"，已锁 {float(rr):+.2f}R" if isinstance(rr, (int, float)) and not isinstance(rr, bool) and math.isfinite(float(rr)) else ""
                rec["reason"] = f"TP1平半仓(50%) @ {rec['exit']}{r_txt}"
        if isinstance(rec.get("decision"), dict):
            rec["decision"] = _norm_decision_for_card(rec["decision"], anonymizer)
        if "extra" in rec:
            rec["extra"] = _norm_extra_for_card(rec.get("extra") or {}, anonymizer)
        out.append(rec)
    return out


def _zone_text_for_card(zone: dict, close: float | None, atr: float) -> str:
    up, lo = zone.get("upper"), zone.get("lower")
    if not up or not lo:
        return ""

    def _rel(px: float) -> str:
        if close is None or atr <= 0 or not math.isfinite(atr):
            return ""
        return f"(收盘{'上方' if px >= close else '下方'}{abs(px - close) / atr:.1f}ATR)"

    return f"阻力 {up:.2f}{_rel(float(up))} 支撑 {lo:.2f}{_rel(float(lo))}"


def _card_action_credit(card: dict) -> float | None:
    """已知动作贡献（counterfactual delta_R / credit_R）与未知严格区分。"""
    cf = card.get("counterfactual") or {}
    for val in (cf.get("delta_R"), card.get("credit_R")):
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            return round(float(val), 8)
    return None


def _card_result_R(card: dict) -> float | None:
    res = card.get("result") or {}
    val = res.get("R")
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    return None


def _ashare_credit_label(card: dict) -> str:
    credit = _card_action_credit(card)
    if credit is None:
        res_r = _card_result_R(card)
        r_txt = f"{res_r:+g}R" if res_r is not None else "未知"
        return f"旧例·动作贡献未知，整局净R={r_txt}"
    return f"动作{'改善' if credit > 0 else '恶化' if credit < 0 else '中性'} ΔR={credit:+g}"


def _ashare_selection_score(card: dict) -> float | None:
    """P0-4: 动作贡献优先；未归因的整局结果绝不参与动作排序。

    - 有 counterfactual/credit_R -> 直接用动作贡献。
    - fmt >= 3（新版动作卡）但贡献未知 -> None（中性，绝不进 wins/losses）。
    - 旧卡（fmt < 3）-> 退回整局 R 兜底，提示词里明确标注"动作贡献未知"。
    """
    if not isinstance(card, dict):
        return None
    credit = _card_action_credit(card)
    if credit is not None:
        return credit
    try:
        fmt = int(card.get("fmt", 2) or 2)
    except (TypeError, ValueError):
        fmt = 2
    if fmt >= 3:
        return None
    return _card_result_R(card)


def _split_ashare_cards_by_score(cards: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """Split cards into wins / losses / neutral using the action-credit score."""
    wins: list[dict] = []
    losses: list[dict] = []
    neutral: list[dict] = []
    for c in cards or []:
        if not isinstance(c, dict):
            continue
        score = _ashare_selection_score(c)
        if score is not None and score > CARD_WIN_R:
            wins.append(c)
        elif score is not None and score < CARD_LOSS_R:
            losses.append(c)
        else:
            neutral.append(c)
    return wins, losses, neutral


def _sector_rank_bucket(rank: Any, total: Any) -> str:
    """Bucket a 1-based sector rank into top/mid/bottom (unit-free)."""
    try:
        r = int(rank)
        n = int(total)
    except (TypeError, ValueError):
        return ""
    if n <= 0 or r <= 0 or r > n:
        return ""
    if r <= n / 3.0:
        return "top"
    if r > (2.0 * n) / 3.0:
        return "bottom"
    return "mid"


_ASHARE_CONTEXT_SCALES: dict[str, float] = {
    "dist_ema20_atr": 2.0,
    "zone_pos": 1.0,
    "vol_ratio": 1.5,
}


def _session_slot_from_label(rel_label: Any) -> str:
    text = str(rel_label or "")
    m = re.search(r"(?<!\d)(10:30|11:30|14:00|15:00)(?!\d)", text)
    return m.group(1) if m else ""


def extract_ashare_card_context(
    df_60m_win: pd.DataFrame | None,
    df_1d_win: pd.DataFrame | None,
    *,
    zone: dict | None = None,
    sector_ctx: dict | None = None,
    pre_state: dict | None = None,
    rel_label: str = "",
) -> dict:
    """P1-A: strictly causal, unit-free, zero dates/codes/absolute prices."""
    sector_ctx = sector_ctx if isinstance(sector_ctx, dict) else {}
    ctx: dict[str, Any] = {}

    regime = str(sector_ctx.get("market_regime") or "").strip()
    if regime:
        ctx["market_regime"] = regime
    bucket = _sector_rank_bucket(sector_ctx.get("sector_rank"), sector_ctx.get("sector_total"))
    if bucket:
        ctx["sector_rank_bucket"] = bucket

    # Daily trend only from the already-closed 1d window.
    if isinstance(df_1d_win, pd.DataFrame) and not df_1d_win.empty:
        try:
            row = df_1d_win.iloc[-1]
            close_d = float(row["close"])
            ema_d = None
            if "ema20" in df_1d_win.columns and pd.notna(row["ema20"]):
                ema_d = float(row["ema20"])
            if ema_d is not None and ema_d > 0 and math.isfinite(close_d):
                dev = (close_d - ema_d) / ema_d
                ctx["daily_trend"] = "up" if dev > 0.005 else "down" if dev < -0.005 else "flat"
        except (TypeError, ValueError, KeyError, IndexError):
            pass

    close_60 = None
    atr_60 = None
    zone_pos = None
    if isinstance(df_60m_win, pd.DataFrame) and not df_60m_win.empty:
        try:
            last = df_60m_win.iloc[-1]
            close_60 = float(last["close"])
        except (TypeError, ValueError, KeyError, IndexError):
            close_60 = None
        if "atr" in df_60m_win.columns and pd.notna(df_60m_win["atr"].iloc[-1]):
            try:
                atr_60 = float(df_60m_win["atr"].iloc[-1])
            except (TypeError, ValueError):
                atr_60 = None
        ema_60 = None
        if "ema20" in df_60m_win.columns and pd.notna(df_60m_win["ema20"].iloc[-1]):
            try:
                ema_60 = float(df_60m_win["ema20"].iloc[-1])
            except (TypeError, ValueError):
                ema_60 = None
        if close_60 is not None and ema_60 is not None and atr_60 and atr_60 > 0:
            ctx["dist_ema20_atr"] = round((close_60 - ema_60) / atr_60, 3)
        if isinstance(zone, dict) and close_60 is not None:
            try:
                up = float(zone.get("upper"))
                lo = float(zone.get("lower"))
            except (TypeError, ValueError):
                up = lo = None
            if up is not None and lo is not None and up > lo:
                raw_pos = (close_60 - lo) / (up - lo)
                zone_pos = round(min(2.5, max(-1.5, raw_pos)), 3)
                ctx["zone_pos"] = zone_pos
        if "volume" in df_60m_win.columns:
            vols = pd.to_numeric(df_60m_win["volume"], errors="coerce").tail(20).dropna()
            if len(vols) > 0:
                mean_vol = float(vols.mean())
                cur_vol = float(vols.iloc[-1])
                if mean_vol > 0 and math.isfinite(cur_vol):
                    ctx["vol_ratio"] = round(cur_vol / mean_vol, 3)

    pre = pre_state if isinstance(pre_state, dict) else {}
    pos = pre.get("position") if isinstance(pre.get("position"), dict) else None
    pend = pre.get("pending") if isinstance(pre.get("pending"), dict) else None
    if pos is None and pend is None and any(
        k in pre for k in ("entry", "sl", "tp1", "tp2")
    ):
        if str(pre.get("kind") or "").strip():
            pend = pre
        else:
            pos = pre
    ctx["has_position"] = pos is not None
    ctx["half_closed"] = bool(pre.get("half_closed") or (pos and pos.get("half_closed")))
    t1 = pre.get("t1_locked")
    ctx["t1_locked"] = bool(t1) if isinstance(t1, bool) else False
    ctx["has_pending"] = pend is not None
    slot = _session_slot_from_label(rel_label)
    if slot:
        ctx["session_slot"] = slot
    return ctx


def ashare_context_similarity(query: dict | None, candidate: dict | None) -> float:
    """Group-averaged similarity in [0, 1]; empty context never matches."""
    if not isinstance(query, dict) or not isinstance(candidate, dict):
        return 0.0
    if not query or not candidate:
        return 0.0
    groups: dict[str, list[float]] = {"numeric": [], "categorical": []}
    for key, target in query.items():
        if target is None:
            continue
        other = candidate.get(key)
        if isinstance(target, bool) or isinstance(other, bool):
            groups["categorical"].append(1.0 if target == other else 0.0)
        elif isinstance(target, (int, float)) and isinstance(other, (int, float)):
            scale = _ASHARE_CONTEXT_SCALES.get(key, 1.0)
            groups["numeric"].append(
                max(0.0, 1.0 - abs(float(target) - float(other)) / scale)
            )
        else:
            groups["categorical"].append(1.0 if target == other else 0.0)
    parts = [sum(v) / len(v) for v in groups.values() if v]
    if not parts:
        return 0.0
    return sum(parts) / len(parts)


def _indent_text(text: str) -> str:
    return "\n".join("  " + x for x in str(text).splitlines())


def _fallback_keep_ashare(
    side_cards: list[dict],
    keep_n: int,
) -> tuple[list[dict], list[dict], str]:
    """Deterministic diversity fallback: attributed > action diversity > |score|."""
    keep_n = max(0, int(keep_n))
    if len(side_cards) <= keep_n:
        return list(side_cards), [], "fallback(全留)"

    def _attr(c: dict) -> bool:
        return _card_action_credit(c) is not None

    def _abs_score(c: dict) -> float:
        score = _ashare_selection_score(c)
        return abs(float(score)) if score is not None else 0.0

    ordered = sorted(side_cards, key=lambda c: (_attr(c), _abs_score(c)), reverse=True)
    kept: list[dict] = []
    seen: set[Any] = set()

    def _take(c: dict) -> None:
        cid = c.get("card_id")
        if cid in seen:
            return
        seen.add(cid)
        kept.append(c)

    # 1) 每个动作类型至少保留一个代表（attributed 优先、|score| 更强优先）。
    for action in ("place_stop", "place_limit", "modify", "cancel"):
        if len(kept) >= keep_n:
            break
        for c in ordered:
            if (c.get("decision") or {}).get("action") == action:
                _take(c)
                break
    # 2) 其余名额在剩余卡里按 |score| 排序后均匀取，避免只留同一撮时间段。
    if len(kept) < keep_n:
        rest = [c for c in ordered if c.get("card_id") not in seen]
        need = keep_n - len(kept)
        if need >= len(rest):
            for c in rest:
                _take(c)
        elif need > 0:
            if need == 1:
                idxs = [0]
            else:
                idxs = [round(i * (len(rest) - 1) / (need - 1)) for i in range(need)]
            for i in idxs:
                _take(rest[i])
    # 3) 兜底填满。
    for c in ordered:
        if len(kept) >= keep_n:
            break
        _take(c)
    kept = kept[:keep_n]
    kept_ids = {c.get("card_id") for c in kept}
    dropped = [c for c in side_cards if c.get("card_id") not in kept_ids]
    return kept, dropped, "fallback(多样性|score)"


def _card_source(card: dict) -> str:
    """Normalized card source: ``"ai"`` / ``"dummy"`` / ``""`` (legacy/unknown)."""
    if not isinstance(card, dict):
        return ""
    meta = card.get("meta") if isinstance(card.get("meta"), dict) else {}
    return str(card.get("source") or meta.get("source") or "").strip().lower()


def _card_source_state(card: dict) -> str:
    """三态来源：``ai`` / ``dummy`` / ``legacy``（空来源与显式 legacy 同义）。"""
    src = _card_source(card)
    if src in ("ai", "dummy"):
        return src
    return "legacy"


def _card_source_allowed(
    card: dict,
    source_filter: str | None,
    *,
    allow_legacy: bool = False,
) -> bool:
    """严格来源隔离：显式过滤时只接受同源；legacy 仅 allow_legacy=True 放行。"""
    if source_filter is None:
        return True
    src = _card_source_state(card)
    if src == source_filter:
        return True
    return bool(allow_legacy and src == "legacy")


def _load_active_trading_cards(cards_dir: Path, cycle: str) -> list[dict]:
    """读取活跃交易卡，并过滤掉已经归档的 card_id（防崩溃后残影“复活”）。"""
    cards_dir = Path(cards_dir)
    safe = _safe_cycle(cycle)
    rows = [
        c for c in _load_jsonl(cards_dir / f"{safe}.jsonl")
        if isinstance(c, dict)
    ]
    archived = {
        c.get("card_id")
        for c in _load_jsonl(cards_dir / "compressed_out" / f"{safe}.jsonl")
        if isinstance(c, dict)
    }
    if not archived:
        return rows
    return [c for c in rows if c.get("card_id") not in archived]


def _ashare_card_available_for_compression(
    card: dict,
    as_of_date: int | None = None,
) -> bool:
    """True only if the card is a matured, causally-provably-available train card.

    Requires a valid ``_trading_card_available_at`` <= ``TRAIN_END`` and, when
    ``as_of_date`` is given, strictly before it (not yet matured cards must never
    enter compression nor be sent to the model).
    """
    if not isinstance(card, dict):
        return False
    meta = card.get("meta") if isinstance(card.get("meta"), dict) else {}
    split = card.get("split") if card.get("split") is not None else meta.get("split")
    if split is not None and str(split) != "train":
        return False
    avail = _trading_card_available_at(card)
    if avail is None or avail > int(TRAIN_END):
        return False
    if as_of_date is not None and avail >= int(as_of_date):
        return False
    return True


def _ashare_card_compress_eligible(
    card: dict,
    *,
    as_of_date: int | None = None,
    source_filter: str | None = None,
    allow_legacy: bool | None = None,
    forbidden_codes: list[str] | None = None,
    forbidden_names: list[str] | None = None,
) -> bool:
    """Eligibility gate for the compression / AI-keeping pool."""
    if not _ashare_card_available_for_compression(card, as_of_date):
        return False
    # 兼容历史卡：无来源标记的旧卡在 AI 侧默认可信（当年只有 AI 写卡），
    # dummy 侧则必须显式 allow_legacy=True 才放行。
    if allow_legacy is None:
        allow_legacy = source_filter == "ai"
    if not _card_source_allowed(card, source_filter, allow_legacy=allow_legacy):
        return False
    if audit_card_payload(
        card,
        _render_single_trading_card(card, 1),
        forbidden_codes=forbidden_codes,
        forbidden_names=forbidden_names,
    ):
        return False
    return True


def _ask_ai_keep_ashare(
    side_cards: list[dict],
    keep_n: int,
    side_name: str,
    *,
    forbidden_codes: list[str] | None = None,
    forbidden_names: list[str] | None = None,
    as_of_date: int | None = None,
    allow_legacy: bool | None = None,
) -> list[str] | None:
    """Ask the model to keep representative cards; leaks/errors => None (fallback)."""
    try:
        from sim import llm
    except Exception:
        return None
    lines: list[str] = []
    for n, c in enumerate(side_cards, 1):
        # Double-check every card right before the outbound call: an unavailable
        # (not matured / past TRAIN_END / not yet known as of as_of_date) or Dummy
        # card aborts the whole AI call so the deterministic fallback runs instead.
        if not _ashare_card_available_for_compression(c, as_of_date):
            return None
        if _card_source_state(c) == "dummy":
            return None
        if _card_source_state(c) == "legacy" and allow_legacy is False:
            return None
        try:
            rendered = _render_single_trading_card(c, n)
            if audit_card_payload(
                c,
                rendered,
                forbidden_codes=forbidden_codes,
                forbidden_names=forbidden_names,
            ):
                return None
        except Exception:
            # 单张卡渲染/审计异常同样整体降级为确定性保留。
            return None
        lines.append(rendered[:1400])
    system = (
        f"下面是同一市场周期的 {len(side_cards)} 个{side_name}交易例子(编号 1 到 "
        f"{len(side_cards)})。请选出 {keep_n} 个最有代表性、互相最不雷同的保留："
        "优先保留入场方式不同、理由不同、结果大小不同的；扔掉几乎重复的。\n"
        f'只输出 JSON: {{"keep": [选{keep_n}个编号数字], "reason": "为什么"}}'
    )
    try:
        txt, _ = llm.chat(system, "\n\n".join(lines), max_tokens=2048, temperature=0.3)
        data = llm.extract_json(txt)
    except Exception:
        return None
    # R2-P0-3: keep 必须是“非空合法整数列表”。旧代码在 try 之外直接迭代
    # ``data.get("keep", [])``，遇到 ``{"keep": null}`` 会抛 TypeError 并中断
    # 整个压缩流程；这里任何非法形态都整体降级为确定性保留。
    if not isinstance(data, dict):
        return None
    nums = data.get("keep")
    if not isinstance(nums, list) or not nums:
        return None
    ids: list[Any] = []
    for x in nums:
        if isinstance(x, bool) or not isinstance(x, int):
            return None
        idx = int(x) - 1
        if not (0 <= idx < len(side_cards)):
            return None
        cid = side_cards[idx].get("card_id")
        if cid is None:
            return None
        if cid not in ids:
            ids.append(cid)
    return ids or None


def _keep_ashare_side(
    side_cards: list[dict],
    keep_n: int,
    side_name: str,
    *,
    allow_ai: bool = False,
    forbidden_codes: list[str] | None = None,
    forbidden_names: list[str] | None = None,
    as_of_date: int | None = None,
    allow_legacy: bool | None = None,
) -> tuple[list[dict], list[dict], str]:
    keep_ids = None
    if allow_ai:
        keep_ids = _ask_ai_keep_ashare(
            side_cards, keep_n, side_name,
            forbidden_codes=forbidden_codes,
            forbidden_names=forbidden_names,
            as_of_date=as_of_date,
            allow_legacy=allow_legacy,
        )
    if keep_ids is None:
        return _fallback_keep_ashare(side_cards, keep_n)
    kept = [c for c in side_cards if c.get("card_id") in keep_ids]
    if len(kept) < keep_n:
        rest = [c for c in side_cards if c.get("card_id") not in keep_ids]
        rest.sort(
            key=lambda c: abs(float(_ashare_selection_score(c) or 0.0)),
            reverse=True,
        )
        kept += rest[: keep_n - len(kept)]
        how = "ai+补齐"
    elif len(kept) > keep_n:
        kept = kept[:keep_n]
        how = "ai+截断"
    else:
        how = "ai"
    kept_ids_set = {c.get("card_id") for c in kept}
    dropped = [c for c in side_cards if c.get("card_id") not in kept_ids_set]
    return kept, dropped, how


def maybe_compress_ashare_cards(
    cycle: str,
    cards_dir: Path,
    *,
    trigger: int = COMPRESS_TRIGGER,
    keep: int = COMPRESS_KEEP,
    allow_ai: bool = False,
    as_of_date: int | None = None,
    source_filter: str | None = None,
    allow_legacy: bool | None = None,
    forbidden_codes: list[str] | None = None,
    forbidden_names: list[str] | None = None,
) -> dict:
    """P0-4: compress a side to ``keep`` when it reaches ``trigger``, archiving drops.

    Cards are first partitioned into an ``eligible_pool`` (matured train cards that
    are provably available before ``as_of_date``, match ``source_filter`` and pass
    the content audit) and an ``untouched_pool``. Only eligible cards may be
    compressed, archived or sent to the model -- everything else stays untouched,
    so a not-yet-matured card or a Dummy card can never evict a matured AI card.
    """
    cards_dir = Path(cards_dir)
    safe = _safe_cycle(cycle)
    path = cards_dir / f"{safe}.jsonl"
    # R2-P0-3：调用方可能传入 None/非法值；严格收敛为安全整数，绝不抛异常。
    trigger = _coerce_int(trigger, COMPRESS_TRIGGER, minimum=1)
    keep = _coerce_int(keep, COMPRESS_KEEP, minimum=0)
    as_of = int(as_of_date) if as_of_date is not None else None
    source_filter = str(source_filter).strip().lower() if source_filter else None
    # AI compression must never receive Dummy cards: an explicit allow_ai run
    # without a source filter behaves exactly like source_filter="ai".
    effective_filter = "ai" if (source_filter is None and allow_ai) else source_filter
    if allow_legacy is None:
        # 兼容历史卡：AI 压缩默认信任无来源标记的旧卡；dummy 侧严格。
        allow_legacy = effective_filter == "ai"
    with _cards_lock:
        # 活跃文件里已归档的 card_id 必须过滤掉，否则崩溃残影会重新参与压缩。
        cards = _load_active_trading_cards(cards_dir, safe)
        # 若活跃文件里确实混入了已归档残影，顺手原子重写清理掉，保证落盘一致。
        raw_cards = [
            c for c in _load_jsonl(path) if isinstance(c, dict)
        ]
        if len(raw_cards) != len(cards):
            _write_jsonl(path, cards)
        base = {
            "cycle": safe,
            "trigger": trigger,
            "keep": keep,
            "compressed": False,
            "sides": {},
            "kept": len(cards),
            "untouched": 0,
            "dropped": 0,
        }
        if not cards:
            return base
        # 1) Partition: only eligible cards may enter compression / AI keeping.
        eligible: list[dict] = []
        untouched: list[dict] = []
        for c in cards:
            if _ashare_card_compress_eligible(
                c,
                as_of_date=as_of,
                source_filter=effective_filter,
                allow_legacy=allow_legacy,
                forbidden_codes=forbidden_codes,
                forbidden_names=forbidden_names,
            ):
                eligible.append(c)
            else:
                untouched.append(c)
        base["untouched"] = len(untouched)
        if not eligible:
            return base
        # 2) Fallback compression never mixes sources: partition per source bucket
        #    so Dummy cards can never evict AI cards (and vice versa).
        buckets: dict[str | None, list[dict]] = {}
        if source_filter is None and not allow_ai:
            for c in eligible:
                buckets.setdefault(_card_source(c) or "legacy", []).append(c)
        else:
            buckets[None] = eligible
        dropped_ids: set[int] = set()
        archive_rows: list[dict] = []
        logs: list[dict] = []
        sides: dict[str, dict] = {}
        changed = False
        for bucket in sorted(buckets, key=lambda b: b or ""):
            bucket_cards = buckets[bucket]
            wins, losses, _neutral = _split_ashare_cards_by_score(bucket_cards)
            prefix = f"{bucket}:" if bucket else ""
            for name, side_cards in (("正向", wins), ("负向", losses)):
                side_key = f"{prefix}{name}"
                if len(side_cards) < trigger:
                    sides[side_key] = {"before": len(side_cards), "kept": len(side_cards)}
                    continue
                try:
                    kept, dropped, how = _keep_ashare_side(
                        side_cards, keep, name, allow_ai=allow_ai,
                        forbidden_codes=forbidden_codes,
                        forbidden_names=forbidden_names,
                        as_of_date=as_of,
                        allow_legacy=allow_legacy,
                    )
                except Exception as exc:
                    # R2-P0-3：AI 压缩任何异常都降级为确定性保留，绝不中断写卡。
                    kept, dropped, how = _fallback_keep_ashare(side_cards, keep)
                    how = f"fallback(异常:{type(exc).__name__})"
                for c in dropped:
                    dropped_ids.add(id(c))
                for c in dropped:
                    archived = dict(c)
                    # R2-P0-9: 记录触发压缩的截面，供更早截面按时间视图回溯检索。
                    if as_of is not None:
                        archived["archived_at_as_of"] = int(as_of)
                    archive_rows.append(archived)
                changed = True
                sides[side_key] = {"before": len(side_cards), "kept": len(kept),
                                   "dropped": len(dropped), "how": how}
                logs.append({
                    "cycle": safe,
                    "source": bucket or "",
                    "side": name,
                    "how": how,
                    "trigger": trigger,
                    "keep": keep,
                    "kept": [c.get("card_id") for c in kept],
                    "dropped": [c.get("card_id") for c in dropped],
                })
        kept_cards = [c for c in cards if id(c) not in dropped_ids]
        archived_count = 0
        if archive_rows:
            # 归档按已有 card_id 去重：同一张卡绝不重复追加，避免崩溃重放后
            # compressed_out 里出现多份同 id 记录。
            archive_path = cards_dir / "compressed_out" / f"{safe}.jsonl"
            existing_archive_ids = {
                c.get("card_id")
                for c in _load_jsonl(archive_path)
                if isinstance(c, dict)
            }
            new_rows = []
            for row in archive_rows:
                cid = row.get("card_id") if isinstance(row, dict) else None
                if cid in existing_archive_ids:
                    continue
                existing_archive_ids.add(cid)
                new_rows.append(row)
            _append_jsonl(archive_path, new_rows)
            archived_count = len(new_rows)
        if logs:
            _append_jsonl(cards_dir / "_compress_log.jsonl", logs)
        if changed:
            _write_jsonl(path, kept_cards)
        base.update({
            "compressed": changed,
            "sides": sides,
            "kept": len(kept_cards),
            "dropped": archived_count,
        })
        return base


def _pick_ashare_trading_cards_text(
    cycle: str,
    as_of_date: int,
    cards_dir: Path,
    max_per_side: int = CARDS_PER_SIDE,
    source_filter: str | None = None,
    overlap_exclude_days: int = OVERLAP_EXCLUDE_DAYS,
    market_context: dict | None = None,
    *,
    allow_legacy: bool | None = None,
    forbidden_codes: list[str] | None = None,
    forbidden_names: list[str] | None = None,
) -> str:
    """严格无未来函数检索归一化 A 股交易经验卡，渲染完整双周期结构。"""
    cutoff = _to_date_int(as_of_date)
    if cutoff is None:
        return ""
    cards_dir = Path(cards_dir)
    # 活跃卡读取必须过滤已归档 card_id，防止崩溃残影复活。
    raw = _load_active_trading_cards(cards_dir, cycle)
    # R2-P0-9：更晚截面触发的压缩归档，在更早截面检索时必须仍可见。
    # 只纳入 archived_at_as_of 严格晚于查询 cutoff 的原卡，并按 card_id 去重。
    seen_raw_ids = {
        c.get("card_id") for c in raw if isinstance(c, dict) and c.get("card_id") is not None
    }
    archive_path = cards_dir / "compressed_out" / f"{_safe_cycle(cycle)}.jsonl"
    for archived in _load_jsonl(archive_path):
        if not isinstance(archived, dict):
            continue
        archived_at = _to_date_int(archived.get("archived_at_as_of"))
        if archived_at is None or archived_at <= cutoff:
            continue
        cid = archived.get("card_id")
        if cid is not None:
            if cid in seen_raw_ids:
                continue
            seen_raw_ids.add(cid)
        raw.append(archived)
    source_filter = str(source_filter).strip().lower() if source_filter else None
    if allow_legacy is None:
        # 兼容历史卡：无来源标记的旧卡只有 AI 侧默认可信；dummy 侧严格拒绝。
        allow_legacy = source_filter == "ai"
    eligible: list[dict] = []
    for c in raw:
        if not isinstance(c, dict):
            continue
        meta = c.get("meta") or {}
        if not isinstance(meta, dict):
            meta = {}
        split = c.get("split") if c.get("split") is not None else meta.get("split")
        if split is not None and str(split) != "train":
            continue
        # 三态来源隔离：ai 只吃 ai，dummy 只吃 dummy；空来源/legacy 默认拒绝，
        # 仅 allow_legacy=True 放行。
        if not _card_source_allowed(c, source_filter, allow_legacy=allow_legacy):
            continue
        if int(overlap_exclude_days or 0) > 0:
            dist = _days_between(meta.get("as_of_date"), cutoff)
            if dist is not None and dist <= int(overlap_exclude_days):
                continue
        # 有效可得日 = 所有已出现日期的最大值（available_at / end_trade_date / label_end）。
        avail = _trading_card_available_at(c)
        if avail is None:
            continue
        if avail >= cutoff:
            continue
        if avail > int(TRAIN_END):
            continue
        # P0-2: 内容泄露审计，任何代码/名称/日期/年份泄露都不得进入提示词。
        if audit_card_payload(
            c,
            _render_single_trading_card(c, 1),
            forbidden_codes=forbidden_codes,
            forbidden_names=forbidden_names,
        ):
            continue
        eligible.append(c)
    if not eligible:
        return ""

    wins, losses, _neutral = _split_ashare_cards_by_score(eligible)

    def _rank_key(c: dict) -> tuple[int, float, float]:
        attributed = 1 if _card_action_credit(c) is not None else 0
        sim = (
            ashare_context_similarity(market_context, c.get("ashare_context"))
            if market_context
            else 0.0
        )
        score = _ashare_selection_score(c)
        return (attributed, sim, abs(float(score)) if score is not None else 0.0)

    limit = max(0, int(max_per_side))
    wins = sorted(wins, key=_rank_key, reverse=True)[:limit]
    losses = sorted(losses, key=_rank_key, reverse=True)[:limit]
    picked = wins + losses

    blocks: list[str] = []
    for i, c in enumerate(picked, 1):
        blocks.append(_render_single_trading_card(c, i))
    return "\n\n".join(blocks)


def _review_end_trade_date(
    extra: dict,
    key: str,
    end_trade_date: int,
    df_60m: pd.DataFrame | None,
) -> int | None:
    """P0-1: when did this review (counterfactual/reaction) stop observing bars?"""
    if not isinstance(extra, dict):
        return None
    block = extra.get(key)
    if not isinstance(block, dict) or not block:
        return None
    if key == "counterfactual":
        d = _to_date_int(block.get("end_trade_date"))
        if d is not None:
            return d
        d = _map_timestamp_to_trade_date(block.get("end_time"), df_60m)
        if d is not None:
            return d
        # 反事实通常与 reaction 共用同一段观察窗口。
        react = extra.get("reaction") if isinstance(extra.get("reaction"), dict) else {}
        if react:
            d = _to_date_int(react.get("through_trade_date"))
            if d is not None:
                return d
            d = _map_timestamp_to_trade_date(react.get("through"), df_60m)
            if d is not None:
                return d
    else:
        d = _to_date_int(block.get("through_trade_date"))
        if d is not None:
            return d
        d = _map_timestamp_to_trade_date(block.get("through"), df_60m)
        if d is not None:
            return d
    return _to_date_int(end_trade_date)


def _extract_ashare_trading_cards(
    ep_dict: dict,
    df_60m: pd.DataFrame,
    df_1d: pd.DataFrame,
    anonymizer: EpisodeAnonymizer,
    *,
    as_of_date: int,
    end_trade_date: int,
    trading_dates: list[int] | None = None,
    split: str = "train",
    source: str = "dummy",
    sector_ctx: dict | None = None,
    forbidden_codes: list[str] | None = None,
    forbidden_names: list[str] | None = None,
) -> list[dict]:
    """抽取归一化价格的 A 股交易经验卡（不含真实代码/名称/日期/绝对价位）。"""
    steps = ep_dict.get("steps") or []
    actionable = [
        (idx, s) for idx, s in enumerate(steps)
        if isinstance(s, dict)
        and (s.get("decision") or {}).get("action") in ("place_stop", "place_limit", "modify", "cancel")
        and (s.get("extra") or {}).get("applied") is not False
    ]
    if not actionable or df_60m is None or df_60m.empty:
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

    # 随事件推进的 zone_reason（开局 + 换区间）。
    zone_reason = str(ep_dict.get("zone_plan_reason") or "")
    zone_reason_by_idx: dict[int, str] = {}
    for idx, s in enumerate(steps):
        if not isinstance(s, dict):
            continue
        if s.get("event") in ("init_zone", "rezone") and s.get("reason"):
            zone_reason = str(s["reason"])
        if isinstance(s.get("decision"), dict):
            zone_reason_by_idx[idx] = zone_reason
    norm_steps = _norm_steps_for_card(steps, anonymizer)

    # P0: 卡片标签必须严格截断到「本局实际走过的最后一根」，绝不允许退场后的行情
    # 把 MFE/MAE 抬成 10R 之类的未来函数证据。
    end_bar_idx = min(
        max(
            (int(s["bar_index"]) for s in steps
             if isinstance(s, dict) and s.get("bar_index") is not None),
            default=int(ep_dict.get("start_index") or 0),
        ),
        len(df_60m) - 1,
    )
    card_labels = SLabels.compute_labels(ep_dict, df_60m, max_bar_index=end_bar_idx)
    ep_for_after = dict(ep_dict)
    ep_for_after["labels"] = card_labels
    label_end_td = _to_date_int(card_labels.get("end_trade_date"))

    def _previous_state(idx: int) -> dict:
        """Pre-action state fallback: latest earlier snapshot's position/pending."""
        for k in range(idx - 1, -1, -1):
            prev = steps[k]
            if not isinstance(prev, dict):
                continue
            if "position" in prev or "pending" in prev:
                return {"position": prev.get("position"), "pending": prev.get("pending")}
        return {}

    cards = []
    for idx, s in actionable:
        j = int(s["bar_index"])
        if j < 0 or j >= len(df_norm):
            continue
        dec = s["decision"]
        extra = s.get("extra") or {}
        credit = SCards.action_credit(extra)
        # P0-4: 完全未归因（动作贡献未知 + 整局无收益）的步骤没有可学的信息。
        if credit is None and result["R"] is None:
            continue
        cf_end_td = _review_end_trade_date(extra, "counterfactual", end_trade_date, df_60m)
        react_end_td = _review_end_trade_date(extra, "reaction", end_trade_date, df_60m)
        avail_dates = [int(end_trade_date)]
        if label_end_td is not None:
            avail_dates.append(int(label_end_td))
        if cf_end_td is not None:
            avail_dates.append(int(cf_end_td))
        if react_end_td is not None:
            avail_dates.append(int(react_end_td))
        card_avail = max(avail_dates)

        win = df_norm.iloc[max(0, j - hist_n + 1):j + 1]
        ref_close_ts = int(df_norm["close_time"].iloc[j]) if "close_time" in df_norm.columns else int(df_norm["time"].iloc[j]) + 3600
        d1_win = daily_closed_before(d1_norm, ref_close_ts, HIGH_CONTEXT_BARS) if not d1_norm.empty and "close_time" in d1_norm.columns else pd.DataFrame()

        raw_pre = extra.get("pre_state")
        if not (isinstance(raw_pre, dict) and raw_pre):
            raw_pre = _previous_state(idx)
        norm_pre_state = _norm_pre_state_for_card(raw_pre, anonymizer, extra)

        scaled_dec = _norm_decision_for_card(dec, anonymizer)
        # B-P1-3：决策发生时引擎的“当前有效区间”在 extra.pre_zone；
        # extra.zone 是决策后的快照，仅在缺少 pre_zone 的旧局里回退。
        zone_raw = extra.get("pre_zone") or extra.get("zone") or {}
        zone = {}
        if zone_raw.get("upper") and zone_raw.get("lower"):
            zone = {
                "upper": _scale_optional_price(anonymizer, zone_raw["upper"]),
                "lower": _scale_optional_price(anonymizer, zone_raw["lower"]),
            }
        close_norm = float(df_norm["close"].iloc[j])
        atr_norm = 0.0
        if "atr" in df_norm.columns and pd.notna(df_norm["atr"].iloc[j]):
            try:
                atr_norm = float(df_norm["atr"].iloc[j])
            except (TypeError, ValueError):
                atr_norm = 0.0

        rel_label = ""
        if "rel_label" in df_norm.columns:
            try:
                rel_label = str(df_norm["rel_label"].iloc[j] or "")
            except (KeyError, IndexError):
                rel_label = ""
        card_context = extract_ashare_card_context(
            win, d1_win,
            zone=zone,
            sector_ctx=sector_ctx,
            pre_state=raw_pre,
            rel_label=rel_label,
        )

        step_cycle = _safe_cycle(str(dec.get("cycle") or ep_dict.get("cycle") or "震荡区间"))
        cards.append({
            "card_id": f"{ep_dict['episode_id']}_b{j}",
            "cycle": step_cycle,
            "fmt": 4,
            "credit_R": credit,
            "counterfactual": _norm_counterfactual_for_card(extra.get("counterfactual"), anonymizer),
            "reaction": _norm_reaction_for_card(extra.get("reaction"), anonymizer),
            "pre_state": norm_pre_state,
            "ashare_context": card_context,
            "source": source,
            "bars": SCards._bars_text(win.tail(raw_n)) if not win.empty else "",
            "bars_struct": SCards.structure_text(win.iloc[:-raw_n], len(win)) if len(win) > raw_n else "",
            "h1_bars": SCards._bars_text(d1_win.tail(raw_n)) if not d1_win.empty else "",
            "h1_struct": SCards.structure_text(d1_win.iloc[:-raw_n], len(d1_win)) if len(d1_win) > raw_n else "",
            "zone": zone,
            "zone_text": _zone_text_for_card(zone, close_norm, atr_norm),
            "zone_reason": zone_reason_by_idx.get(idx, zone_reason),
            "reason": _sanitize_ashare_reason(dec.get("reason", ""), anonymizer),
            "decision": scaled_dec,
            "after": SCards._after_text(norm_steps, idx, j, ep_for_after),
            "result": result.copy(),
            "split": split,
            "available_at": int(card_avail),
            "meta": {
                "episode": ep_dict["episode_id"],
                "bar_index": j,
                "as_of_date": int(as_of_date),
                "end_trade_date": int(end_trade_date),
                "available_at": int(card_avail),
                "label_end_trade_date": label_end_td,
                "counterfactual_end_trade_date": cf_end_td,
                "reaction_end_trade_date": react_end_td,
                "end_bar_index": int(end_bar_idx),
                "split": split,
                "source": source,
                "ashare": True,
                "timeframe": "60m",
                "high_timeframe": "1d",
                "price_normalized": True,
            },
        })
    return cards


def _compute_forward_eval(
    cache: AShareCache,
    code: str,
    as_of_date: int,
    *,
    split_end: int | None = None,
) -> dict:
    """计算选股后 5/10/20 个交易日股票收益、基准收益与超额收益（百分点）。

    股票与基准必须落在完全相同的目标交易日；基准缺失时 excess 记为 None，
    绝不用股票绝对收益冒充超额收益。
    ``split_end`` 用来把训练/测试切片的未来窗口截断：目标日越过 split_end 的
    horizon 一律置 None，绝不把测试期收益泄漏进训练期（反之亦然）。
    """
    horizons = (5, 10, 20)
    end_cut = _to_date_int(split_end) if split_end is not None else None
    stock_rets: dict[str, Any] = {}
    try:
        stock_rets = cache.get_forward_daily_returns(code, int(as_of_date), horizons)
    except Exception:
        stock_rets = {}

    target_dates: dict[int, int] = {}
    for h in horizons:
        td = _to_date_int(stock_rets.get(f"date_{h}d"))
        if td is not None and end_cut is not None and td > end_cut:
            # 目标日越过切片末尾：该 horizon 尚未揭晓，日期与收益全部置 None。
            td = None
        if td is not None:
            target_dates[int(h)] = td

    bench_rets: dict[int, float | None] = {int(h): None for h in horizons}
    idx_code = MAIN_INDICES[0] if MAIN_INDICES else "000001.SH"
    try:
        if target_dates:
            bench_rets.update(
                cache.get_index_forward_returns_by_dates(idx_code, int(as_of_date), target_dates)
            )
    except Exception:
        pass

    out: dict[str, Any] = {"benchmark": idx_code}
    for h in horizons:
        sr = stock_rets.get(f"ret_{h}d")
        br = bench_rets.get(int(h))
        date_h = _to_date_int(stock_rets.get(f"date_{h}d"))
        if end_cut is not None and date_h is not None and date_h > end_cut:
            date_h = None
        out[f"date_{h}d"] = date_h
        sr_ok = sr if date_h is not None else None
        br_ok = br if date_h is not None else None
        out[f"stock_{h}d"] = (
            round(float(sr_ok) * 100.0, 2)
            if sr_ok is not None and math.isfinite(float(sr_ok)) else None
        )
        out[f"bench_{h}d"] = (
            round(float(br_ok) * 100.0, 2)
            if br_ok is not None and math.isfinite(float(br_ok)) else None
        )
        if out[f"stock_{h}d"] is not None and out[f"bench_{h}d"] is not None:
            out[f"excess_{h}d"] = round(
                float(out[f"stock_{h}d"]) - float(out[f"bench_{h}d"]), 2,
            )
        else:
            # 基准缺失 -> 超额未知；绝不拿股票绝对收益顶替。
            out[f"excess_{h}d"] = None
    max_mat = _to_date_int(stock_rets.get("max_maturity_date"))
    if max_mat is not None and end_cut is not None and max_mat > end_cut:
        max_mat = None
    if max_mat is None and target_dates:
        max_mat = max(target_dates.values())
    out["max_maturity_date"] = max_mat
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
        # B-P1-5：显式声明坐标口径为真实价，前端不再对 84~92 元真实价做启发式误判。
        "price_unit": "real",
    }


def _episode_csv_row(ep_dict: dict) -> dict:
    """把一局合法 episode JSON 映射为 episodes.csv 的固定列行。"""
    meta = ep_dict.get("meta") or {}
    fe = meta.get("forward_eval") or {}
    steps = ep_dict.get("steps") or []
    return {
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


def _resolve_episodes_csv(episodes_dir: Path, episodes_csv: Path | None) -> Path:
    """CSV 路径跟随产物目录：显式传入优先，否则默认落在该目录下。

    避免测试/调用方只 patch ``EPISODES_DIR`` 时把 CSV 写回模块级默认的
    生产目录；生产环境两者本就同目录，行为不变。
    """
    if episodes_csv is not None:
        return Path(episodes_csv)
    default_csv = Path(EPISODES_CSV)
    episode_root = Path(episodes_dir)
    if default_csv.parent == episode_root:
        return default_csv
    return episode_root / "episodes.csv"


def _read_episode_csv_rows(csv_path: Path) -> tuple[dict[str, dict], list[str]]:
    """读取现有 CSV（按 episode_id 幂等去重，保留首次出现顺序）。"""
    rows_by_id: dict[str, dict] = {}
    order: list[str] = []
    if not Path(csv_path).exists():
        return rows_by_id, order
    try:
        with Path(csv_path).open("r", encoding="utf-8-sig", newline="") as fh:
            for old in csv.DictReader(fh):
                if not isinstance(old, dict):
                    continue
                old_id = str(old.get("episode_id") or "").strip()
                if not old_id:
                    continue
                if old_id not in rows_by_id:
                    order.append(old_id)
                rows_by_id[old_id] = old
    except (OSError, UnicodeError, csv.Error):
        return {}, []
    return rows_by_id, order


def _write_episode_csv(
    csv_path: Path,
    rows_by_id: dict[str, dict],
    order: list[str],
) -> None:
    """唯一临时文件 + flush/fsync + os.replace 原子重写整份 CSV。"""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = csv_path.with_name(
        f".{csv_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    try:
        with tmp.open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
            # 幂等重写：完整文件始终输出且只输出一份表头。
            w.writeheader()
            for old_id in order:
                w.writerow(rows_by_id[old_id])
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, csv_path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _backfill_episode_csv(episodes_dir: Path, csv_path: Path) -> int:
    """P0-1：用已提交的合法 episode JSON 补齐 CSV 缺失行。

    先验证 episode 结构和 CSV 行，再按 episode_id 去重。
    批量启动（持锁）与 ``update_summary_json`` 都调用本函数，确保进程在
    “JSON 已落盘、CSV 尚未写入”之间中断后，下一次启动自动补齐。
    """
    episodes_dir = Path(episodes_dir)
    csv_path = Path(csv_path)
    valid: dict[str, dict] = {}
    if episodes_dir.exists():
        for path in sorted(episodes_dir.glob("*.json")):
            if not path.is_file() or path.name.startswith("."):
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, UnicodeDecodeError):
                continue
            if not isinstance(data, dict):
                continue
            ep_id = data.get("episode_id")
            if not isinstance(ep_id, str) or not ep_id.strip():
                continue
            if not isinstance(data.get("steps"), list) or not isinstance(data.get("meta"), dict):
                continue
            try:
                row = _episode_csv_row(data)
                numeric_fields = (
                    "upper", "lower", "atr", "gross_R", "cost_R", "net_R", "result_R",
                    "excess_5d", "excess_10d", "excess_20d",
                    "prompt_tokens", "completion_tokens", "calls",
                )
                if any(row[key] != "" and not math.isfinite(float(row[key])) for key in numeric_fields):
                    continue
            except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
                continue
            ep_id = ep_id.strip()
            row["episode_id"] = ep_id
            valid[ep_id] = row
    with _csv_lock:
        rows_by_id, order = _read_episode_csv_rows(csv_path)
        added = 0
        for ep_id, row in valid.items():
            if ep_id in rows_by_id:
                continue
            rows_by_id[ep_id] = row
            order.append(ep_id)
            added += 1
        if added:
            _write_episode_csv(csv_path, rows_by_id, order)
    return added


def _append_episode_csv(ep_dict: dict, csv_path: Path) -> None:
    row = _episode_csv_row(ep_dict)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with _csv_lock:
        # R2-P0-8：按 episode_id 幂等去重 + 原子重写，同 ID 绝不落两条记录。
        rows_by_id, order = _read_episode_csv_rows(csv_path)
        ep_id = str(row["episode_id"])
        if ep_id not in rows_by_id:
            order.append(ep_id)
        rows_by_id[ep_id] = row
        _write_episode_csv(csv_path, rows_by_id, order)


def _log_selection_skip(
    episodes_dir: Path,
    *,
    as_of_date: int,
    split: str,
    regime: str,
    reason: str,
    decider: str,
    candidates_seen: int,
) -> None:
    """P1-B: keep an auditable record when the selector decides to skip."""
    rec = {
        "as_of_date": int(as_of_date),
        "split": str(split),
        "regime": str(regime or ""),
        "reason": str(reason or ""),
        "decider": str(decider or ""),
        "candidates_seen": int(candidates_seen or 0),
    }
    try:
        with _skip_lock:
            _append_jsonl(Path(episodes_dir) / "selection_skips.jsonl", [rec])
    except OSError:
        pass


def _episode_entry_decision(ep: dict) -> dict | None:
    """The pending order that eventually filled (mirrors sim/environment_stats)."""
    pending: dict | None = None
    for step in ep.get("steps") or []:
        if not isinstance(step, dict):
            continue
        decision = step.get("decision") if isinstance(step.get("decision"), dict) else {}
        action = decision.get("action")
        if action == "filled":
            return pending
        if (step.get("extra") or {}).get("applied") is False:
            continue
        if action in ("place_limit", "place_stop"):
            pending = decision
        elif action == "cancel":
            pending = None
    return None


def _episode_market_regime(ep: dict) -> str:
    meta = ep.get("meta") if isinstance(ep.get("meta"), dict) else {}
    val = meta.get("market_regime")
    if val:
        return str(val)
    sel = meta.get("selection") if isinstance(meta.get("selection"), dict) else {}
    for key in ("market_regime", "model_regime", "regime"):
        if sel.get(key):
            return str(sel[key])
    return ""


def _episode_sector_bucket(ep: dict) -> str:
    meta = ep.get("meta") if isinstance(ep.get("meta"), dict) else {}
    if meta.get("sector_rank_bucket"):
        return str(meta["sector_rank_bucket"])
    sel = meta.get("selection") if isinstance(meta.get("selection"), dict) else {}
    if sel.get("sector_rank_bucket"):
        return str(sel["sector_rank_bucket"])
    rank = meta.get("sector_rank", sel.get("sector_rank"))
    total = meta.get("sector_total", sel.get("sector_total"))
    return _sector_rank_bucket(rank, total)


def _is_unsellable_deferred(ep: dict) -> bool:
    meta = ep.get("meta") if isinstance(ep.get("meta"), dict) else {}
    if meta.get("unsellable_deferred"):
        return True
    outcome = str(ep.get("outcome") or "")
    return outcome in ("跌停无法卖出", "数据结束未平仓(不可卖)") or "不可卖" in outcome


def _terminal_position_display(
    terminal_status: Any,
    outcome: Any,
    net_r: Any,
) -> tuple[str, int, str]:
    """终态持仓展示口径：直接消费 terminal_status，绝不把所有 done 都当已平仓。"""
    terminal = str(terminal_status or "").strip().lower()
    outcome_text = str(outcome or "完成")
    nr = net_r
    nr_txt = (
        f" ({float(nr):+.2f}R)"
        if isinstance(nr, (int, float)) and not isinstance(nr, bool) and math.isfinite(float(nr))
        else ""
    )
    if terminal == "open_unsellable":
        return "unsellable", 100, f"持仓不可卖 · {outcome_text}{nr_txt}"
    if terminal == "unfilled":
        return "flat", 0, f"未成交结束 · {outcome_text}{nr_txt}"
    if terminal == "exited":
        return "closed", 0, f"已平仓 · {outcome_text}{nr_txt}"
    return "flat", 0, outcome_text


def ashare_environment_stats(episodes: list[dict]) -> list[dict]:
    """P2: group traded episodes by decider/split/measure/cycle/action/regime/bucket.

    ``measure``（``net_R`` 或 ``result_R``）进入分组键与输出字典：两种口径绝不
    混进同一个均值。同一 ``(decider, split, code, episode_id)`` 只统计一次。
    """
    groups: dict[tuple, list[float]] = {}
    gross_groups: dict[tuple, list[float]] = {}
    seen: set[tuple[str, str, str, str]] = set()
    for ep in episodes or []:
        if not isinstance(ep, dict):
            continue
        entry = _episode_entry_decision(ep)
        if not entry:
            continue
        measure_key = None
        measure = None
        for key in ("net_R", "result_R"):
            val = ep.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                measure_key = key
                measure = float(val)
                break
        if measure is None or measure_key is None:
            continue
        meta = ep.get("meta") if isinstance(ep.get("meta"), dict) else {}
        dedup_key = (
            str(meta.get("decider") or "unknown"),
            str(meta.get("split") or "unknown"),
            str(meta.get("code") or ""),
            str(ep.get("episode_id") or id(ep)),
        )
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        key = (
            str(meta.get("decider") or "unknown"),
            str(meta.get("split") or "unknown"),
            measure_key,
            str(entry.get("cycle") or ep.get("cycle") or "unknown"),
            str(entry.get("action") or "unknown"),
            _episode_market_regime(ep) or "unknown",
            _episode_sector_bucket(ep) or "unknown",
        )
        groups.setdefault(key, []).append(measure)
        gross = ep.get("gross_R")
        if isinstance(gross, (int, float)) and not isinstance(gross, bool) and math.isfinite(float(gross)):
            gross_groups.setdefault(key, []).append(float(gross))
    rows: list[dict] = []
    for key in sorted(groups):
        rs = groups[key]
        gs = gross_groups.get(key, [])
        decider, split, measure_key, cycle, action, regime, bucket = key
        rows.append({
            "decider": decider,
            "split": split,
            "measure": measure_key,
            "cycle": cycle,
            "action": action,
            "market_regime": regime,
            "sector_rank_bucket": bucket,
            "count": len(rs),
            "win_rate": round(sum(1 for r in rs if r > 0) / len(rs), 6),
            "mean_net_R": round(sum(rs) / len(rs), 6),
            "mean_measure_R": round(sum(rs) / len(rs), 6),
            "mean_gross_R": round(sum(gs) / len(gs), 6) if gs else None,
        })
    return rows


def update_summary_json(
    episodes_dir: Path | None = None,
    summary_path: Path | None = None,
    cards_dir: Path | None = None,
    selection_cards_dir: Path | None = None,
    episodes_csv: Path | None = None,
) -> dict:
    """汇总全部已落盘 A 股回测局（Train vs Test 对比与经验卡数量）。"""
    # 默认值必须在调用时解析：若在 def 时绑定模块全局，运行期 patch
    # EPISODES_DIR/CARDS_DIR/SELECTION_CARDS_DIR 会被旧对象覆盖，误写生产目录。
    episodes_dir = Path(episodes_dir) if episodes_dir is not None else EPISODES_DIR
    summary_path = Path(summary_path) if summary_path is not None else SUMMARY_JSON
    cards_dir = Path(cards_dir) if cards_dir is not None else CARDS_DIR
    selection_cards_dir = (
        Path(selection_cards_dir) if selection_cards_dir is not None
        else SELECTION_CARDS_DIR
    )
    episodes_csv = (
        Path(episodes_csv) if episodes_csv is not None
        else Path(episodes_dir) / "episodes.csv"
    )
    with _summary_lock:
        # P0-1：JSON 已落盘但进程在写 CSV 前中断时，汇总刷新顺带补齐缺行；
        # 严格按 episode_id 幂等去重，多次调用不会产生重复记录。
        try:
            _backfill_episode_csv(episodes_dir, episodes_csv)
        except Exception:
            _LOG.exception("补齐 episodes.csv 失败（已隔离）：%s", episodes_dir)
        episodes: list[dict] = []
        seen_episode_ids: set[str] = set()
        if episodes_dir.exists():
            for p in sorted(episodes_dir.glob("*.json")):
                if p.name == summary_path.name:
                    continue
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                    if not isinstance(data, dict) or not data.get("episode_id"):
                        continue
                    # 同一 episode_id 只统计一次（幂等重跑/复制文件都不重复计数）。
                    ep_id = str(data["episode_id"])
                    if ep_id in seen_episode_ids:
                        continue
                    seen_episode_ids.add(ep_id)
                    episodes.append(data)
                except (OSError, json.JSONDecodeError, UnicodeDecodeError):
                    continue

        def _has_measure(x: dict) -> bool:
            for key in ("net_R", "result_R"):
                val = x.get(key)
                if (
                    isinstance(val, (int, float))
                    and not isinstance(val, bool)
                    and math.isfinite(float(val))
                ):
                    return True
            return False

        def _entries(items: list[dict]) -> int:
            # entry 以真实成交的挂单为准（_episode_entry_decision），不再用 net_R
            # 是否存在冒充“有没有进场”。
            return sum(
                1 for x in items
                if _episode_entry_decision(x) is not None and _has_measure(x)
            )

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
            entries = _entries(items)
            censored = sum(1 for x in items if _is_unsellable_deferred(x))
            return {
                "episodes": len(items),
                "traded": len(nets),
                "entry_rate": round(entries / len(items), 4) if items else None,
                "unsellable_deferred": censored,
                "censored_count": censored,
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
        attributed_cards = 0
        if cards_dir.exists():
            for p in cards_dir.glob("*.jsonl"):
                # 下划线开头是压缩日志等辅助文件，绝不是经验卡。
                if p.name.startswith("_"):
                    continue
                for c in _load_jsonl(p):
                    trading_cards_total += 1
                    if isinstance(c, dict) and _card_action_credit(c) is not None:
                        attributed_cards += 1
        sel_stats = SelectionCardStore(selection_cards_dir).stats()

        by_decider_items: dict[str, list[dict]] = {"ai": [], "dummy": []}
        for e in episodes:
            meta = e.get("meta") if isinstance(e.get("meta"), dict) else {}
            dec = str(meta.get("decider") or "unknown")
            by_decider_items.setdefault(dec, []).append(e)
        by_decider = {dec: _agg(items) for dec, items in sorted(by_decider_items.items())}

        # A-P1-7：训练/测试 × AI/Dummy 分开聚合，避免样本外测试把
        # Dummy 与 AI 混在同一个胜率/净R 里。
        by_split_decider_items: dict[str, list[dict]] = {}
        for e in episodes:
            meta = e.get("meta") if isinstance(e.get("meta"), dict) else {}
            split_name = str(meta.get("split") or "unknown").strip() or "unknown"
            dec_name = str(meta.get("decider") or "unknown").strip() or "unknown"
            by_split_decider_items.setdefault(
                f"{split_name}_{dec_name}", [],
            ).append(e)
        by_split_decider = {
            name: _agg(items)
            for name, items in sorted(by_split_decider_items.items())
        }

        entered_total = _entries(episodes)
        censored_total = sum(1 for e in episodes if _is_unsellable_deferred(e))
        summary = {
            "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "total_episodes": len(episodes),
            "overall": _agg(episodes),
            "train": _agg(train_eps),
            "test": _agg(test_eps),
            "by_decider": by_decider,
            "by_split_decider": by_split_decider,
            "ashare_environment_stats": ashare_environment_stats(episodes),
            "entry_rate": round(entered_total / len(episodes), 4) if episodes else None,
            "unsellable_deferred": censored_total,
            "censored_count": censored_total,
            "attributed_card_ratio": (
                round(attributed_cards / trading_cards_total, 4)
                if trading_cards_total else None
            ),
            "cards": {
                "trading_cards": trading_cards_total,
                "selection_cards": sel_stats["total"],
                "selection_by_regime": sel_stats["by_regime"],
            },
        }
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        # 唯一 pid/uuid 后缀临时文件 + flush/fsync + os.replace：并发写不会互相踩，
        # 中途崩溃也只会留下 .tmp 垃圾，绝不产生半截 summary.json。
        tmp = summary_path.with_name(
            f".{summary_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        )
        try:
            with tmp.open("w", encoding="utf-8") as fh:
                fh.write(json.dumps(
                    _json_safe(summary), ensure_ascii=False, indent=2, allow_nan=False,
                ))
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, summary_path)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
        return summary


def _run_ashare_episode_inner(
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
    episodes_dir: Path | None = None,
    cards_dir: Path | None = None,
    selection_cards_dir: Path | None = None,
    episodes_csv: Path | None = None,
    summary_json: Path | None = None,
    save_cards_flag: bool | None = None,
    status_out: dict | None = None,
    live_cb: Callable[[dict], None] | None = None,
    stop_event: threading.Event | None = None,
) -> dict | None:
    """单局主体（异常隔离/汇总刷新由外层 ``run_ashare_episode`` 负责）。"""
    # 运行时解析模块目录，确保 mock/patch 或显式传入的目录始终优先生效。
    episodes_dir = Path(episodes_dir) if episodes_dir is not None else EPISODES_DIR
    cards_dir = Path(cards_dir) if cards_dir is not None else CARDS_DIR
    selection_cards_dir = (
        Path(selection_cards_dir) if selection_cards_dir is not None
        else SELECTION_CARDS_DIR
    )
    episodes_csv = _resolve_episodes_csv(episodes_dir, episodes_csv)
    summary_json = Path(summary_json) if summary_json is not None else SUMMARY_JSON

    def _stop(status: str) -> None:
        if status_out is not None:
            status_out["status"] = status

    def _emit_live(payload: dict) -> None:
        if live_cb is None:
            return
        try:
            # R2-P0-5：所有实时回调在发布前递归清洗 NaN/Inf，保证浏览器端
            # JSON 严格可解析（net_R/ATR/收益在极端行情下可能是非有限浮点）。
            live_cb(_clean_live_payload(payload))
        except Exception:
            pass

    def _check_stopped() -> bool:
        return bool(stop_event is not None and stop_event.is_set())

    if _check_stopped():
        raise InterruptedError("training stop requested")

    as_of = int(as_of_date)
    # B-P1-2 / C-P1-7：选股（含数据加载）前都先响应停止请求。
    if _check_stopped():
        raise InterruptedError("training stop requested")
    pool = build_candidate_pool(cache, as_of, rng)
    raw_pool_candidates = [
        {
            "alias": c["alias"],
            "code": c.get("code"),
            "name": c.get("name"),
            "sector": c["sector"],
            "sector_rank": c.get("sector_rank"),
            "sector_ret_20d": c.get("sector_ret_20d"),
            "ret_5d": c["ret_5d"],
            "ret_20d": c["ret_20d"],
            "vol_ratio": c["vol_ratio"],
            "dist_ema20_atr": c["dist_ema20_atr"],
            "avg_amount_yi": c["avg_amount_yi"],
            "close_pos_20d": c["close_pos_20d"],
            "slice_tag": c["slice_tag"],
            "selected": False,
        }
        for c in (pool.get("candidates") or [])
    ]
    _emit_live({
        "stage": "selecting",
        "stage_label": f"AI 选股中（{len(raw_pool_candidates)} 只候选 · {pool.get('market_regime') or '大盘'}）",
        "episode_id": episode_id,
        "as_of_date": as_of,
        "symbol": "",
        "cycle": "",
        "step_count": 0,
        "bar_step": 0,
        "max_bars": int(MAX_BARS),
        "last_action": "select",
        "last_reason": f"正在分析 {as_of} 截面的 {len(raw_pool_candidates)} 只脱敏候选股...",
        "live_episode": {
            "episode_id": episode_id,
            "start_index": 0,
            "real_time_start": str(as_of),
            "cycle": "",
            "steps": [],
            "outcome": "",
            "net_R": None,
            "meta": {
                "ashare": True,
                "live": True,
                "live_stage": "selecting",
                "split": split,
                "as_of_date": as_of,
                "decider": decider_name,
                "model": model_name,
                "market_regime": pool.get("market_regime") or "",
                "selection": {
                    "as_of_date": as_of,
                    "regime": pool.get("market_regime") or "",
                    "thesis": f"AI 正在评估 {len(raw_pool_candidates)} 只脱敏候选股与行业强弱...",
                    "candidates_seen": len(raw_pool_candidates),
                    "candidates": raw_pool_candidates,
                    "market_summary": pool.get("market_summary") or {},
                },
                "audit": {"passed": True, "violations": [], "checks_run": 0},
                "chart": {
                    "bars_60m": [], "bars_1d": [], "start_index": 0,
                    "warmup_len": 0, "price_unit": "real",
                },
            },
        },
    })
    # P0-2: 候选池（含最终选中股）的真实代码/名称全部作为泄露审计黑名单。
    forbidden_codes: list[str] = []
    forbidden_names: list[str] = []
    for c in list(pool.get("candidates") or []):
        c_code = str(c.get("code") or "").strip()
        c_name = str(c.get("name") or "").strip()
        if c_code and c_code not in forbidden_codes:
            forbidden_codes.append(c_code)
        if c_name and c_name not in forbidden_names:
            forbidden_names.append(c_name)
    # 已知股票名也作为黑名单：旧卡里写死真实股票名同样会泄露。
    # 代码无需全量加入——裸 6 位代码正则已是 O(text_len)，全量 3193 个
    # 代码逐条 re.search 反而会拖慢每张卡的审计。
    _known_codes, known_names = _load_known_stock_identities(cache)
    audit_names = list(forbidden_names)
    _seen_names = set(audit_names)
    for n in known_names:
        if n not in _seen_names:
            _seen_names.add(n)
            audit_names.append(n)
    sel_store = SelectionCardStore(
        selection_cards_dir,
        forbidden_codes=forbidden_codes,
        forbidden_names=audit_names,
    )
    sel_cards = sel_store.pick_cards(
        pool["market_regime"], as_of, max_cards=10,
        forbidden_codes=forbidden_codes,
        forbidden_names=audit_names,
        # 三态来源隔离：dummy 模式显式传 "dummy"（不再传 None 混吃 legacy 卡）。
        source_filter=("ai" if decider_name != "dummy" else "dummy"),
    )
    sel_cards_txt = sel_store.format_cards_text(
        sel_cards,
        forbidden_codes=forbidden_codes,
        forbidden_names=audit_names,
    )
    if _check_stopped():
        raise InterruptedError("training stop requested")
    sel_res = selector.select(pool, sel_cards_txt)

    chosen_alias = str(sel_res.get("select", "skip"))
    sel_status = str(sel_res.get("status") or "").strip().lower()
    if chosen_alias == "skip":
        # C-P1-8：模型调用/解析/审计失败绝不能被当成“AI 主动跳过”静默吞掉。
        if sel_status in ("llm_error", "parse_error", "audit_blocked"):
            detail = str(
                sel_res.get("error_detail")
                or sel_res.get("thesis")
                or sel_status
            )
            violations = sel_res.get("audit_violations") or []
            if violations:
                detail = f"{detail} | violations={violations[:5]}"
            _log_selection_skip(
                episodes_dir,
                as_of_date=as_of,
                split=split,
                regime=pool.get("market_regime") or "",
                reason=f"[{sel_status}] {detail}",
                decider=decider_name,
                candidates_seen=len(pool.get("candidates") or []),
            )
            if status_out is not None:
                status_out["status"] = "selector_error"
                status_out["errors"] = int(status_out.get("errors", 0) or 0) + 1
                status_out["selector_status"] = sel_status
                status_out["last_error"] = f"selector {sel_status}: {detail}"
                status_out["error"] = status_out["last_error"]
            _stop("selector_error")
            return None
        _log_selection_skip(
            episodes_dir,
            as_of_date=as_of,
            split=split,
            regime=pool.get("market_regime") or "",
            reason=str(sel_res.get("thesis") or ""),
            decider=decider_name,
            candidates_seen=len(pool.get("candidates") or []),
        )
        _stop("skipped")
        return None
    chosen = next((c for c in pool["candidates"] if c["alias"] == chosen_alias), None)
    if chosen is None:
        _log_selection_skip(
            episodes_dir,
            as_of_date=as_of,
            split=split,
            regime=pool.get("market_regime") or "",
            reason=f"未知选股代号: {chosen_alias}",
            decider=decider_name,
            candidates_seen=len(pool.get("candidates") or []),
        )
        _stop("skipped")
        return None
    chosen["selected"] = True

    code = chosen["code"]
    name = chosen["name"]
    sector = chosen["sector"]
    sel_usage = sel_res.get("usage") or {}
    symbol_label = f"{chosen_alias} · {code} {name} · {sector}"
    safe_pool_candidates_preview = [
        {
            "alias": c["alias"],
            "code": c.get("code"),
            "name": c.get("name"),
            "sector": c["sector"],
            "sector_rank": c.get("sector_rank"),
            "sector_ret_20d": c.get("sector_ret_20d"),
            "ret_5d": c["ret_5d"],
            "ret_20d": c["ret_20d"],
            "vol_ratio": c["vol_ratio"],
            "dist_ema20_atr": c["dist_ema20_atr"],
            "avg_amount_yi": c["avg_amount_yi"],
            "close_pos_20d": c["close_pos_20d"],
            "slice_tag": c["slice_tag"],
            "selected": bool(c.get("selected", False)),
        }
        for c in (pool.get("candidates") or [])
    ]
    _emit_live({
        "stage": "loading_data",
        "stage_label": f"已选中 {chosen_alias}（{name}）· 加载 60m/1d 行情",
        "episode_id": episode_id,
        "as_of_date": as_of,
        "symbol": symbol_label,
        "cycle": "",
        "step_count": 0,
        "bar_step": 0,
        "max_bars": int(MAX_BARS),
        "last_action": "selected",
        "last_reason": str(sel_res.get("thesis") or ""),
        "episode_calls": int(sel_usage.get("calls", 0)),
        "episode_prompt_tokens": int(sel_usage.get("prompt_tokens", 0)),
        "episode_completion_tokens": int(sel_usage.get("completion_tokens", 0)),
        "live_episode": {
            "episode_id": episode_id,
            "start_index": 0,
            "real_time_start": str(as_of),
            "cycle": "",
            "steps": [],
            "outcome": "",
            "net_R": None,
            "meta": {
                "ashare": True,
                "live": True,
                "live_stage": "loading_data",
                "split": split,
                "as_of_date": as_of,
                "code": code,
                "name": name,
                "alias": chosen_alias,
                "sector": sector,
                "decider": decider_name,
                "model": model_name,
                "market_regime": pool.get("market_regime") or "",
                "selection": {
                    "select": chosen_alias,
                    "as_of_date": as_of,
                    "regime": sel_res.get("regime") or pool["market_regime"],
                    "thesis": sel_res.get("thesis", ""),
                    "candidates_seen": len(safe_pool_candidates_preview),
                    "candidates": safe_pool_candidates_preview,
                    "market_summary": pool.get("market_summary") or {},
                    "trace": _trim_trace(sel_res.get("trace")),
                },
                "audit": {"passed": True, "violations": [], "checks_run": 1},
                "chart": {
                    "bars_60m": [], "bars_1d": [], "start_index": 0,
                    "warmup_len": 0, "price_unit": "real",
                },
            },
        },
    })
    # 选中股一定在候选池里；极端兜底再补一次，绝不漏掉最终标的。
    if str(code or "").strip() and code not in forbidden_codes:
        forbidden_codes.append(str(code).strip())
    if str(name or "").strip() and name not in forbidden_names:
        forbidden_names.append(str(name).strip())
        if name not in _seen_names:
            _seen_names.add(name)
            audit_names.append(str(name).strip())

    # 定位前后交易日边界
    all_tds = cache.get_trading_dates(0, 99991231)
    if not all_tds:
        _stop("data_missing")
        return None
    after_tds = [d for d in all_tds if d > as_of]
    if split == "train":
        after_tds = [d for d in after_tds if d <= TRAIN_END]
    elif split == "test":
        # 测试价格路径同样截断到 TEST_END：绝不越过测试期末尾取未来行情。
        after_tds = [d for d in after_tds if d <= TEST_END]
    if not after_tds:
        _stop("data_missing")
        return None
    n_fwd_days = max(25, math.ceil(MAX_BARS / 4) + 8)
    end_date = after_tds[min(len(after_tds) - 1, n_fwd_days - 1)]

    before_tds = [d for d in all_tds if d <= as_of]
    n_back_days = max(60, math.ceil(WARMUP_BARS / 4) + 25)
    start_date = before_tds[max(0, len(before_tds) - n_back_days)]
    daily_start = before_tds[max(0, len(before_tds) - max(HIGH_CONTEXT_BARS + 50, 120))]

    if _check_stopped():
        raise InterruptedError("training stop requested")
    if sync_fn is not None:
        sync_fn(code, start_date, end_date)

    df_60m = cache.load_60m_adjusted(code, as_of, start_date=start_date, end_date=end_date)
    df_1d = cache.load_daily_adjusted(code, as_of, start_date=daily_start, end_date=end_date)
    if df_60m is None or df_60m.empty:
        _stop("data_missing")
        return None
    # A-P1-5/P1-1-offline：离线/no_sync 路径同样严格校验交易日历覆盖，缺数据
    # 明确标 data_missing，而不是让残缺 60m 数据静默产出“完成局”。
    if sync_fn is None:
        expected_tds = [
            int(d) for d in all_tds
            if int(start_date) <= int(d) <= int(end_date)
        ]
        coverage_ok, coverage_reason = _offline_60m_coverage_ok(
            cache, code, int(start_date), int(end_date),
            expected_tds, df_60m,
        )
        if not coverage_ok:
            if status_out is not None:
                status_out["data_missing_reason"] = coverage_reason
            _stop("data_missing")
            return None

    # 找到 as_of_date 收盘后的第一根 60m K 线作为 start_index
    after_mask = df_60m["trade_date"].astype(int) > as_of
    if not after_mask.any():
        _stop("data_missing")
        return None
    start_index = int(np.flatnonzero(after_mask.to_numpy())[0])
    if start_index < 20 or len(df_60m) - start_index < 2:
        _stop("data_missing")
        return None

    anchor_close = float(df_60m["close"].iloc[start_index - 1])
    if not math.isfinite(anchor_close) or anchor_close <= 0:
        _stop("data_missing")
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
        "sector": sector,
        "sector_name": sector,
        "sector_rank": sec_rank,
        "sector_total": len(ind_ranks) if ind_ranks else None,
        "sector_ret_20d": round(sec_ret_20d, 2) if sec_ret_20d is not None else None,
        "thesis": sel_res.get("thesis", ""),
    }
    save_cards_effective = (split == "train") if save_cards_flag is None else bool(save_cards_flag)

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

    # 开局/换区间的真实 ZonePlan 会由 _install_plan_trace_capture 写入这里，
    # 供 _card_provider 用“真实有效区间”而不是 20 根滚动高低点做检索上下文。
    plan_trace_holder: dict[str, Any] = {}

    def _card_provider(
        cycle: str,
        around_time: int | None = None,
        *,
        market_context: dict | None = None,
        ctx: pd.DataFrame | None = None,
        state: Any = None,
    ) -> str:
        live_ctx = market_context if isinstance(market_context, dict) and market_context else None
        if live_ctx is None and isinstance(ctx, pd.DataFrame) and not ctx.empty:
            try:
                win60 = ctx
                d1 = _daily_provider(win60)
                # B-P1-3：优先使用引擎当前有效区间（pre_zone 同步值），
                # 只有缺失时才回退到 plan() 结果/滚动高低点。
                # P1-3：引擎回调的 pre_zone 是真实元价，必须先归一化到 100
                # 基准；episode step.extra[pre_zone] 本身仍保留真实价供回放。
                zone = _card_provider_zone(
                    plan_trace_holder.get("current_zone"),
                    plan_trace_holder.get("plan"),
                    win60,
                    anonymizer,
                )
                pre_state = None
                if state is not None:
                    pos = getattr(state, "position", None)
                    pend = getattr(state, "pending", None)
                    # EpisodeState 没有 t1_locked 属性：持仓在场时按真实规则现算，
                    # 否则同日买入的仓位会被误判为"已解锁"而漏掉 T+1 约束。
                    t1_locked_val = getattr(state, "t1_locked", None)
                    if (
                        t1_locked_val is None
                        and pos is not None
                        and win60 is not None
                        and not win60.empty
                    ):
                        try:
                            t1_locked_val = bool(
                                AShareRules().is_locked_t1(pos, win60.iloc[-1])
                            )
                        except Exception:
                            t1_locked_val = True
                    pre_state = {
                        "position": asdict(pos) if pos is not None else None,
                        "pending": asdict(pend) if pend is not None else None,
                        "t1_locked": t1_locked_val,
                        "limit_down_locked": getattr(state, "limit_down_locked", None),
                    }
                rel_label = ""
                if win60 is not None and "rel_label" in win60.columns and not win60.empty:
                    rel_label = str(win60["rel_label"].iloc[-1] or "")
                live_ctx = extract_ashare_card_context(
                    win60, d1,
                    zone=zone,
                    sector_ctx=sector_ctx,
                    pre_state=pre_state,
                    rel_label=rel_label,
                )
            except Exception:
                live_ctx = None
        return _pick_ashare_trading_cards_text(
            cycle, as_of, cards_dir,
            # dummy 模式显式声明来源，绝不再用 None 混吃 legacy 卡。
            source_filter=("ai" if decider_name != "dummy" else "dummy"),
            # 生产检索严格三态隔离：空来源/legacy 一律拒绝。
            allow_legacy=False,
            market_context=live_ctx,
            forbidden_codes=forbidden_codes,
            forbidden_names=audit_names,
        )


    inner = decider_factory(
        anonymizer=anonymizer,
        daily_provider=_daily_provider,
        sector_ctx=sector_ctx,
        as_of_date=as_of,
        card_provider=_card_provider,
    )
    # 把同一锚点与完整交易日历传给提示词构造器（Dummy 直接用属性；AI 用 builder 对象）。
    for attr, val in (("anchor_trade_date", as_of), ("trading_dates", all_tds)):
        try:
            setattr(inner, attr, val)
        except Exception:
            pass
    prompt_builder = getattr(inner, "prompt_builder", None)
    if prompt_builder is not None and hasattr(prompt_builder, "anchor_trade_date"):
        try:
            prompt_builder.anchor_trade_date = as_of
            prompt_builder.trading_dates = all_tds
        except Exception:
            pass
    # 捕获开局 plan 的 trace（之前创建的 holder 同时保存真实 ZonePlan）。
    _install_plan_trace_capture(inner, plan_trace_holder)
    wrapper = AnonymizedDeciderWrapper(
        inner,
        anonymizer,
        trading_dates=all_tds,
        forbidden_codes=forbidden_codes,
        # P1-8: 选股 thesis 会经 sector_context_text 进入 plan/decide 提示词，
        # 因此出站审计必须使用“候选池 + 全市场已知股票名”的完整黑名单，
        # 而不只是候选池名字；否则池外真实股票名（如「贵州茅台」）会漏网。
        forbidden_names=audit_names,
    )
    costs = AShareCosts(
        buy_commission=BUY_COMMISSION_BPS,
        sell_commission=SELL_COMMISSION_BPS,
        sell_stamp_duty=SELL_STAMP_DUTY_BPS,
        transfer_fee=TRANSFER_FEE_BPS,
        slippage=SLIPPAGE_BPS,
    )
    # A-P1-7：显式使用 A 股跳空成交 RR 风控下限。
    rules = AShareRules(min_gap_fill_rr=MIN_GAP_FILL_RR)

    full_chart_payload = _build_chart_payload(df_60m, df_1d, start_index, as_of, trading_dates=all_tds)
    full_bars_60m = full_chart_payload.get("bars_60m") or []
    full_bars_1d = full_chart_payload.get("bars_1d") or []
    sel_audit = sel_res.get("prompt_audit") or {"ok": True, "leaks": []}

    def _build_live_episode_snapshot(
        bar_idx: int,
        steps_raw: list[dict],
        *,
        live_stage: str,
        cycle: str = "",
        upper: float | None = None,
        lower: float | None = None,
        atr: float | None = None,
        zone_reason: str = "",
        outcome: str = "",
        net_r: float | None = None,
        gross_r: float | None = None,
        cost_r: float | None = None,
    ) -> dict:
        vis_count = max(0, min(int(bar_idx) + 1, len(full_bars_60m)))
        vis_60m = full_bars_60m[:vis_count]
        ref_close_t = int(vis_60m[-1]["close_t"]) if vis_60m else 0
        vis_1d = [b for b in full_bars_1d if int(b.get("close_t") or b.get("t") or 0) <= ref_close_t] if ref_close_t else []
        trimmed_steps: list[dict] = []
        for s in steps_raw:
            if not isinstance(s, dict):
                continue
            s_copy = dict(s)
            ex = s.get("extra")
            if isinstance(ex, dict) and ex.get("trace") is not None:
                ex_copy = dict(ex)
                ex_copy["trace"] = _trim_trace(ex["trace"])
                s_copy["extra"] = ex_copy
            trimmed_steps.append(s_copy)
        dec_usage = getattr(wrapper, "usage", {}) or {}
        w_audit = wrapper.audit_summary()
        viols = list(sel_audit.get("leaks") or []) + list(w_audit.get("violations") or [])
        snapshot = {
            "episode_id": episode_id,
            "start_index": int(start_index),
            "real_time_start": str(as_of),
            "cycle": cycle,
            "upper": upper,
            "lower": lower,
            "atr": atr,
            "zone_plan_reason": zone_reason,
            "steps": trimmed_steps,
            "outcome": outcome,
            "net_R": net_r,
            "gross_R": gross_r,
            "cost_R": cost_r,
            "result_R": net_r,
            "cost_bps": {
                "buy_commission": BUY_COMMISSION_BPS,
                "sell_commission": SELL_COMMISSION_BPS,
                "sell_stamp_duty": SELL_STAMP_DUTY_BPS,
                "transfer_fee": TRANSFER_FEE_BPS,
                "slippage": SLIPPAGE_BPS,
            },
            "meta": {
                "ashare": True,
                "live": live_stage != "done",
                "live_stage": live_stage,
                "split": split,
                "as_of_date": as_of,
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
                # B-P1-3：实时跟随以“引擎已观察到的真实 K 线”推进行情游标，
                # 即使当前棒没有产生新决策步骤也不会卡在上一根。
                "observed_bar_index": int(bar_idx),
                "market_regime": pool.get("market_regime") or "",
                "model_regime": sel_res.get("regime") or pool.get("market_regime") or "",
                "calls": int(sel_usage.get("calls", 0)) + int(dec_usage.get("calls", 0)),
                "prompt_tokens": int(sel_usage.get("prompt_tokens", 0)) + int(dec_usage.get("prompt", 0)),
                "completion_tokens": int(sel_usage.get("completion_tokens", 0)) + int(dec_usage.get("completion", 0)),
                "selection": {
                    "select": chosen_alias,
                    "as_of_date": as_of,
                    "regime": sel_res.get("regime") or pool["market_regime"],
                    "thesis": sel_res.get("thesis", ""),
                    "candidates_seen": len(safe_pool_candidates_preview),
                    "candidates": safe_pool_candidates_preview,
                    "market_summary": pool.get("market_summary") or {},
                    "trace": _trim_trace(sel_res.get("trace")),
                },
                "plan_trace": plan_trace_holder.get("initial"),
                "rezone_traces": list(plan_trace_holder.get("rezones", [])),
                "audit": {
                    "passed": len(viols) == 0,
                    "violations": viols,
                    "checks_run": int(w_audit.get("checks_run", 0)) + (1 if sel_audit else 0),
                },
                "labels": {},
                "chart": {
                    "bars_60m": vis_60m,
                    "bars_1d": vis_1d,
                    "start_index": int(start_index),
                    "warmup_len": int(start_index),
                    "price_unit": "real",
                },
            },
        }
        _attach_rezone_trace_bar_indices(snapshot)
        return snapshot

    if live_cb is not None:
        _emit_live({
            "stage": "planning",
            "stage_label": f"AI 开局定区 (plan) · {chosen_alias} {name}",
            "episode_id": episode_id,
            "as_of_date": as_of,
            "symbol": symbol_label,
            "cycle": "",
            "step_count": 0,
            "bar_step": 0,
            "max_bars": int(MAX_BARS),
            "last_action": "plan",
            "last_reason": "正在分析 60m 预热段与 1d 日线大周期，判断市场周期与支撑/阻力带...",
            "episode_calls": int(sel_usage.get("calls", 0)),
            "episode_prompt_tokens": int(sel_usage.get("prompt_tokens", 0)),
            "episode_completion_tokens": int(sel_usage.get("completion_tokens", 0)),
            "live_episode": _build_live_episode_snapshot(
                max(0, start_index - 1),
                [],
                live_stage="planning",
            ),
        })

    def _on_engine_step(info: dict) -> None:
        # B-P1-3：每次引擎步进后把“当前有效区间”同步给抽卡 provider。
        # pre_zone 是决策发生前的真实区间，比 plan() 缓存更贴近引擎状态。
        try:
            # 只消费本次步进新增的步骤：旧步骤的 pre_zone 会覆盖刚刚生效的
            # rezone/补定区，造成抽卡上下文滞后。
            steps_seen = info.get("new_steps") or []
            for step_seen in reversed(steps_seen):
                if not isinstance(step_seen, dict):
                    continue
                extra_seen = step_seen.get("extra")
                pre_zone = extra_seen.get("pre_zone") if isinstance(extra_seen, dict) else None
                if isinstance(pre_zone, dict):
                    up_sync = pre_zone.get("upper")
                    lo_sync = pre_zone.get("lower")
                    if (
                        isinstance(up_sync, (int, float))
                        and isinstance(lo_sync, (int, float))
                        and not isinstance(up_sync, bool)
                        and not isinstance(lo_sync, bool)
                        and math.isfinite(float(up_sync))
                        and math.isfinite(float(lo_sync))
                        and float(up_sync) > float(lo_sync) > 0
                    ):
                        plan_trace_holder["current_zone"] = {
                            "upper": float(up_sync),
                            "lower": float(lo_sync),
                            # pre_zone 是真实元价；_card_provider 会先 scale_price。
                            "price_unit": "real",
                        }
                    break
        except Exception:
            pass
        if live_cb is None:
            return
        ev = str(info.get("event") or "")
        bar_idx = int(info.get("bar_index", start_index))
        step_num = int(info.get("step_num", 0))
        max_b = int(info.get("max_bars", MAX_BARS))
        steps_now = info.get("steps") or []
        last_step = steps_now[-1] if steps_now else {}
        dec_obj = last_step.get("decision") if isinstance(last_step.get("decision"), dict) else {}
        last_act = str(dec_obj.get("action") or last_step.get("event") or ev)
        last_rsn = str(dec_obj.get("reason") or last_step.get("reason") or info.get("zone_plan_reason") or "")
        cyc = str(info.get("cycle") or "")
        dec_usage = getattr(wrapper, "usage", {}) or {}
        if ev == "plan":
            lbl = f"开局定区完成（{cyc or '待定'}）· 开始逐棒推演"
        elif ev == "done":
            lbl = f"本局推演结束（{info.get('outcome') or '完成'}）"
        elif ev == "bar":
            if info.get("skip_left", 0) > 0:
                lbl = f"观望跳过中 · 第 {step_num}/{max_b} 棒（剩余 {info['skip_left']} 棒）"
            else:
                lbl = f"等待价格触区 · 第 {step_num}/{max_b} 棒"
        else:
            lbl = f"逐棒决策 · 第 {step_num}/{max_b} 棒 · {last_act}"

        rel_lbl = ""
        cur_bar_obj = None
        if 0 <= bar_idx < len(full_bars_60m):
            cur_bar_obj = full_bars_60m[bar_idx]
            rel_lbl = str(cur_bar_obj.get("rel_label") or "")

        pos_now = info.get("position") if isinstance(info.get("position"), dict) else None
        pend_now = info.get("pending") if isinstance(info.get("pending"), dict) else None
        new_steps_now = info.get("new_steps") or []
        tp1_events = [
            s for s in new_steps_now
            if isinstance(s, dict) and s.get("event") == "tp1_partial"
        ]
        tp1_event_msg = str(tp1_events[-1].get("reason") or "") if tp1_events else ""

        t1_locked_now = False
        if pos_now is not None and cur_bar_obj is not None:
            entry_td = _to_date_int(pos_now.get("entry_trade_date"))
            bar_td = _to_date_int(cur_bar_obj.get("trade_date"))
            if entry_td is not None and bar_td is not None:
                t1_locked_now = bar_td <= entry_td

        if info.get("done") and info.get("outcome"):
            pos_status, pos_pct, pos_summary = _terminal_position_display(
                info.get("terminal_status"),
                info.get("outcome"),
                info.get("net_R"),
            )
        elif pos_now is not None:
            half = bool(pos_now.get("half_closed"))
            pos_status = "half" if half else "full"
            pos_pct = 50 if half else 100
            entry_v = float(pos_now.get("entry") or 0.0)
            sl_v = float(pos_now.get("sl") or 0.0)
            risk_v = float(pos_now.get("initial_risk") or abs(entry_v - sl_v) or 0.0)
            realized_v = float(pos_now.get("realized_R") or 0.0)
            cur_c = float(cur_bar_obj.get("c") or 0.0) if cur_bar_obj else 0.0
            parts_ps = [f"持仓 {pos_pct}%"]
            if half:
                tp1_px_v = pos_now.get("tp1_exit_px") or pos_now.get("tp1")
                tp1_px_s = f"@{float(tp1_px_v):.2f}" if tp1_px_v else ""
                parts_ps.append(f"TP1已平半仓{tp1_px_s}({realized_v:+.2f}R)")
            elif t1_locked_now:
                parts_ps.append("T+1锁仓")
            else:
                parts_ps.append("T+1已解锁")
            if risk_v > 0 and cur_c > 0 and entry_v > 0:
                leg_r = (cur_c - entry_v) / risk_v if pos_now.get("side") == "buy" else (entry_v - cur_c) / risk_v
                rem_w = 0.5 if half else 1.0
                comb_r = realized_v + rem_w * leg_r
                parts_ps.append(f"浮盈{rem_w * leg_r:+.2f}R" + (f" · 合计{comb_r:+.2f}R" if half else ""))
            if pend_now is not None and pend_now.get("side") != pos_now.get("side"):
                parts_ps.append(f"挂反向平仓@{float(pend_now.get('entry') or 0.0):.2f}")
            pos_summary = " · ".join(parts_ps)
        elif pend_now is not None:
            pos_status = "pending"
            pos_pct = 0
            kind_zh = "突破多" if pend_now.get("kind") == "stop" else "限价多"
            pos_summary = f"挂单中 · {kind_zh} @ ¥{float(pend_now.get('entry') or 0.0):.2f}"
        else:
            pos_status = "flat"
            pos_pct = 0
            pos_summary = "空仓"

        _emit_live({
            "stage": "trading",
            "stage_label": lbl,
            "episode_id": episode_id,
            "as_of_date": as_of,
            "symbol": symbol_label,
            "cycle": cyc,
            "rel_label": rel_lbl,
            "step_count": len(steps_now),
            "bar_step": step_num,
            "max_bars": max_b,
            "last_action": last_act,
            "last_reason": last_rsn[:240],
            "position_status": pos_status,
            "position_pct": pos_pct,
            "position_summary": pos_summary,
            "position_t1_locked": t1_locked_now,
            "tp1_event_msg": tp1_event_msg,
            "episode_calls": int(sel_usage.get("calls", 0)) + int(dec_usage.get("calls", 0)),
            "episode_prompt_tokens": int(sel_usage.get("prompt_tokens", 0)) + int(dec_usage.get("prompt", 0)),
            "episode_completion_tokens": int(sel_usage.get("completion_tokens", 0)) + int(dec_usage.get("completion", 0)),
            "terminal_status": str(info.get("terminal_status") or ""),
            "live_episode": _build_live_episode_snapshot(
                bar_idx,
                steps_now,
                live_stage="trading",
                cycle=cyc,
                upper=info.get("upper"),
                lower=info.get("lower"),
                atr=info.get("atr"),
                zone_reason=str(info.get("zone_plan_reason") or ""),
                outcome=str(info.get("outcome") or ""),
                net_r=info.get("net_R"),
                gross_r=info.get("gross_R"),
                cost_r=info.get("cost_R"),
            ),
        })

    # A 股运行时配置显式下传，绝不改写任何 sim.config 全局属性（含 CARDS_DIR）。
    run_cfg = {
        "warmup_bars": min(WARMUP_BARS, start_index),
        "context_bars": min(CONTEXT_BARS, start_index),
        "max_bars": MAX_BARS,
        "use_tick_for_same_bar": False,
        "base_tf_sec": 3600,
        "high_tf_sec": 86400,
        "base_tf_label": "60m",
        "high_tf_label": "1d",
    }
    # AI 决策反算成真实价格后再复验一次：开启 enforce_min_tp1 时把真实 ATR 与
    # 最小 TP1 距离传进去，防止反算/取整把多单结构压塌。
    is_ai = str(decider_name or "").strip().lower() == "ai"
    enforce_min_tp1 = bool(getattr(inner, "enforce_min_tp1", False))
    guarded_decider = _UnscaleValidationDecider(
        wrapper,
        check_atr=bool(is_ai and enforce_min_tp1),
        min_tp1_atr=float(SC.MIN_TP1_ATR),
    )
    ep = run_episode(
        df_60m,
        guarded_decider,
        episode_id,
        rng,
        train_only=(split == "train"),
        start_index=start_index,
        costs=costs,
        market_rules=rules,
        run_cfg=run_cfg,
        # 即使没有前端实时回调，也要通过 on_step 同步引擎当前区间给抽卡 provider。
        on_step=_on_engine_step,
        stop_check=_check_stopped if stop_event is not None else None,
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
    fallback_td = int(df_60m["trade_date"].iloc[end_bar_idx])
    # P0-1: reviews (counterfactual/reaction) may have observed bars past the
    # last indexed step; the true end date must include them.
    end_trade_date = _episode_observed_end_trade_date(ep_dict, df_60m, fallback_td)

    split_end = TRAIN_END if split == "train" else TEST_END
    forward_eval = _compute_forward_eval(cache, code, as_of, split_end=split_end)
    available_at = max(
        int(end_trade_date),
        _to_date_int(forward_eval.get("max_maturity_date")) or int(end_trade_date),
    )
    # 匿名化候选池记录（给 UI 选股审计展示）
    safe_pool_candidates = [
        {
            "alias": c["alias"],
            # 仅保存在人类查看的存档里，绝不进入任何 LLM 提示词。
            "code": c.get("code"),
            "name": c.get("name"),
            "sector": c["sector"],
            "sector_rank": c.get("sector_rank"),
            "sector_ret_20d": c.get("sector_ret_20d"),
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
        "available_at": available_at,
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
        "market_regime": pool.get("market_regime") or "",
        "model_regime": sel_res.get("regime") or pool.get("market_regime") or "",
        "sector_rank": chosen.get("sector_rank"),
        "sector_total": len(pool.get("industry_ranks") or []) or None,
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
        "plan_trace": plan_trace_holder.get("initial"),
        "rezone_traces": plan_trace_holder.get("rezones", []),
        "audit": audit_summary,
        "labels": {},
        "chart": full_chart_payload,
    }
    # P2-rezone-gate: 落盘前补齐每条 rezone trace 的因果 bar_index。
    _attach_rezone_trace_bar_indices(ep_dict)

    # 标签口径与经验卡完全一致：截断到本局实际走过的最后一根 end_bar_idx，
    # 绝不看退场后的 K 线（否则 MFE/MAE 会变成未来函数）。
    ep_labels = SLabels.compute_labels(ep_dict, df_60m, max_bar_index=end_bar_idx)
    ep_dict["labels"] = ep_labels
    ep_dict["meta"]["labels"] = ep_labels

    if live_cb is not None:
        _emit_live({
            "stage": "saving_cards",
            "stage_label": f"复盘总结与提炼经验卡 · 结局={ep_dict.get('outcome') or '完成'}",
            "episode_id": episode_id,
            "as_of_date": as_of,
            "symbol": symbol_label,
            "cycle": str(ep_dict.get("cycle") or ""),
            "step_count": len(ep_dict.get("steps") or []),
            "bar_step": int(MAX_BARS),
            "max_bars": int(MAX_BARS),
            "last_action": "saving_cards",
            "last_reason": f"结局: {ep_dict.get('outcome') or '—'} · 净R: {ep_dict.get('net_R')}",
            "episode_calls": total_calls,
            "episode_prompt_tokens": total_prompt_tokens,
            "episode_completion_tokens": total_comp_tokens,
            "live_episode": ep_dict,
        })

    # 落盘 JSON & CSV：唯一后缀临时文件 + flush/fsync + os.replace 原子写，
    # 严格 JSON（allow_nan=False），半截文件/NaN/Inf 都不会污染 episodes 目录。
    episodes_dir.mkdir(parents=True, exist_ok=True)
    ep_path = episodes_dir / f"{episode_id}.json"
    _atomic_write_json(ep_path, ep_dict)
    _append_episode_csv(ep_dict, episodes_csv)
    if status_out is not None:
        # 只要 episode 已落盘，后续即使写卡失败也要刷新 summary。
        status_out["summary_dirty"] = True

    # 保存交易经验卡与选股经验卡：只有 train + 审计通过 + 未越过训练期末尾才允许写卡。
    saved_trading_cards = 0
    saved_selection_cards = 0
    can_save_cards = (
        save_cards_effective
        and split == "train"
        and bool(audit_summary.get("passed"))
        and int(end_trade_date) <= int(TRAIN_END)
    )
    if can_save_cards:
        # R2-P0-3：交易卡与选股卡写入各自容错——任何一侧（含压缩/归档）异常
        # 都不得跳过另一侧写卡。
        try:
            t_cards = _extract_ashare_trading_cards(
                ep_dict, df_60m, df_1d, anonymizer,
                as_of_date=as_of, end_trade_date=end_trade_date, trading_dates=all_tds,
                split=split,
                source=decider_name,
                sector_ctx=sector_ctx,
                forbidden_codes=forbidden_codes,
                forbidden_names=audit_names,
            )
            saved_trading_cards = _save_ashare_trading_cards(
                t_cards, cards_dir,
                allow_ai_compress=is_ai,
                forbidden_codes=forbidden_codes,
                forbidden_names=audit_names,
                as_of_date=as_of,
                source_filter=("ai" if is_ai else "dummy"),
            )
        except Exception:
            _LOG.exception("保存/压缩交易经验卡失败（已隔离）：%s", episode_id)

        # 选股卡额外要求未来收益已揭晓日期不超过训练期末尾。
        if int(available_at) <= int(TRAIN_END):
            try:
                saved_ok = sel_store.save_card({
                    "card_id": f"selcard_{episode_id}",
                    "episode_id": episode_id,
                    # P1-B: read & write always bucket by the pool regime; the model's
                    # own regime is metadata only, so retrieval never misses the card.
                    "regime": pool["market_regime"],
                    "model_regime": sel_res.get("regime") or pool["market_regime"],
                    "source": decider_name,
                    "as_of_date": as_of,
                    "end_trade_date": end_trade_date,
                    "available_at": available_at,
                    "split": split,
                    "thesis": sel_res.get("thesis", ""),
                    "features": {
                        "sector": sector,
                        "sector_rank": sec_rank,
                        "sector_total": len(pool.get("industry_ranks") or []) or None,
                        "sector_ret_20d": sector_ctx.get("sector_ret_20d"),
                        "slice_tag": chosen.get("slice_tag"),
                        "ret_5d": chosen.get("ret_5d"),
                        "ret_20d": chosen.get("ret_20d"),
                        "vol_ratio": chosen.get("vol_ratio"),
                        "dist_ema20_atr": chosen.get("dist_ema20_atr"),
                        "avg_amount_yi": chosen.get("avg_amount_yi"),
                        "close_pos_20d": chosen.get("close_pos_20d"),
                    },
                    # 行业强弱与大盘摘要随卡持久化，检索时直接渲染，不再重算。
                    "sector_rank": sec_rank,
                    "sector_total": len(pool.get("industry_ranks") or []) or None,
                    "sector_ret_20d": sector_ctx.get("sector_ret_20d"),
                    "market_summary": pool.get("market_summary") or {},
                    "forward_eval": forward_eval,
                    "excess_return_5d": forward_eval.get("excess_5d"),
                    "excess_return_20d": forward_eval.get("excess_20d"),
                    "net_R": ep_dict.get("net_R"),
                }, compress_as_of_date=as_of,
                   forbidden_codes=forbidden_codes,
                   forbidden_names=audit_names)
                if saved_ok:
                    saved_selection_cards = 1
            except Exception:
                _LOG.exception("保存/压缩选股经验卡失败（已隔离）：%s", episode_id)

    if status_out is not None:
        status_out["status"] = "completed"
        status_out["saved_trading_cards"] = int(saved_trading_cards or 0)
        status_out["saved_selection_cards"] = int(saved_selection_cards or 0)
        # 通知外层 finally：本局已落盘，需要刷新 summary.json。
        status_out["summary_dirty"] = True
    return ep_dict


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
    episodes_dir: Path | None = None,
    cards_dir: Path | None = None,
    selection_cards_dir: Path | None = None,
    episodes_csv: Path | None = None,
    summary_json: Path | None = None,
    save_cards_flag: bool | None = None,
    status_out: dict | None = None,
    live_cb: Callable[[dict], None] | None = None,
    stop_event: threading.Event | None = None,
) -> dict | None:
    """单局入口：异常隔离 + 资源清理 + summary 刷新全部收敛到这一层。

    - 训练停止请求（InterruptedError）原样上抛，批量循环据此优雅退出；
    - 其余异常记录日志、写 ``errors`` 计数并返回 None，绝不让一局坏数据打断整批；
    - 只要本局完成落盘（或已写卡）就在 finally 刷新 summary.json。
    """
    # 默认目录绝不在 def 时固化：运行期 patch 或显式自定义目录必须生效。
    episodes_dir = Path(episodes_dir) if episodes_dir is not None else EPISODES_DIR
    cards_dir = Path(cards_dir) if cards_dir is not None else CARDS_DIR
    selection_cards_dir = (
        Path(selection_cards_dir) if selection_cards_dir is not None
        else SELECTION_CARDS_DIR
    )
    episodes_csv = _resolve_episodes_csv(episodes_dir, episodes_csv)
    summary_json = Path(summary_json) if summary_json is not None else SUMMARY_JSON
    status = status_out if status_out is not None else {}
    status.setdefault("errors", 0)
    summary_dirty = False
    try:
        # R2-P0-7：整局 AI 执行固定在 A 股独立模型配置的 contextvar 内，
        # 与同进程原版实盘的全局覆盖彻底隔离。
        with _ashare_model_scope():
            result = _run_ashare_episode_inner(
                cache,
                as_of_date,
                split=split,
                episode_id=episode_id,
                selector=selector,
                decider_factory=decider_factory,
                rng=rng,
                sync_fn=sync_fn,
                decider_name=decider_name,
                model_name=model_name,
                episodes_dir=episodes_dir,
                cards_dir=cards_dir,
                selection_cards_dir=selection_cards_dir,
                episodes_csv=episodes_csv,
                summary_json=summary_json,
                save_cards_flag=save_cards_flag,
                status_out=status,
                live_cb=live_cb,
                stop_event=stop_event,
            )
        summary_dirty = bool(status.get("summary_dirty")) or result is not None
        return result
    except InterruptedError:
        # 训练停止是正常控制流：不记错误、不改状态，直接上抛。
        raise
    except Exception as exc:
        _LOG.exception("A 股回测单局异常（已隔离继续）：%s", episode_id)
        status["status"] = "error"
        status["errors"] = int(status.get("errors", 0) or 0) + 1
        status["error"] = f"{type(exc).__name__}: {exc}"
        status["last_error"] = status["error"]
        summary_dirty = summary_dirty or bool(status.get("summary_dirty"))
        return None
    finally:
        if summary_dirty:
            try:
                update_summary_json(
                    episodes_dir, summary_json, cards_dir, selection_cards_dir,
                    episodes_csv,
                )
            except Exception:                       # 汇总失败绝不能掩盖本局结果
                _LOG.exception("刷新 summary.json 失败：%s", episode_id)


class _AsharePromptBuilder:
    """把统一锚点/交易日历注入 A 股提示词，同时保持 AIDecider 的签名探测可识别。"""

    def __init__(self) -> None:
        self.anchor_trade_date: int | None = None
        self.trading_dates: list[int] | None = None

    def build_plan_prompt(self, warmup: pd.DataFrame, min_gap: float = 0.0,
                          atr: float = 0.0, extra: str = "", *,
                          include_flow: bool = False,
                          daily_df: pd.DataFrame | None = None,
                          sector_ctx: dict | None = None) -> tuple[str, str]:
        return AP.build_plan_prompt(
            warmup, min_gap=min_gap, atr=atr, extra=extra,
            include_flow=include_flow, daily_df=daily_df, sector_ctx=sector_ctx,
            anchor_trade_date=self.anchor_trade_date, trading_dates=self.trading_dates,
        )

    def build_decide_prompt(self, ctx: pd.DataFrame, state_text: str, cycle: str,
                            cards_text: str, min_tp1_pts: float = 0.0,
                            atr: float = 0.0, extra: str = "", *,
                            include_flow: bool = False,
                            daily_df: pd.DataFrame | None = None,
                            sector_ctx: dict | None = None) -> tuple[str, str]:
        return AP.build_decide_prompt(
            ctx, state_text, cycle, cards_text, min_tp1_pts=min_tp1_pts,
            atr=atr, extra=extra, include_flow=include_flow,
            daily_df=daily_df, sector_ctx=sector_ctx,
            anchor_trade_date=self.anchor_trade_date, trading_dates=self.trading_dates,
        )


def _default_decider_factory(decider_type: str):
    if decider_type == "ai":
        def _factory(*, anonymizer, daily_provider, sector_ctx, as_of_date, card_provider):
            builder = _AsharePromptBuilder()
            kwargs: dict[str, Any] = dict(
                card_provider=card_provider,
                around_time=as_of_date,
                prompt_builder=builder,
                state_formatter=AP.state_to_text,
                daily_provider=daily_provider,
                sector_context=sector_ctx,
            )
            # Track A owns sim/ai_decider.py; only pass the kwarg when it exists.
            try:
                params = inspect.signature(AIDecider.__init__).parameters
            except (TypeError, ValueError):
                params = {}
            if "enforce_min_tp1" in params:
                kwargs["enforce_min_tp1"] = True
            return AIDecider(**kwargs)
        return _factory

    def _dummy_factory(*, anonymizer, daily_provider, sector_ctx, as_of_date, card_provider):
        return AShareDummyDecider(
            daily_provider=daily_provider,
            sector_context=sector_ctx,
            anchor_trade_date=as_of_date,
        )
    return _dummy_factory


def run_backtest_batch(
    split: str,
    episodes: int,
    decider: str = "dummy",
    seed: int = 42,
    cache_db: Path | str = CACHE_DB,
    no_sync: bool = False,
    progress_cb: Callable[[dict], None] | None = None,
    live_cb: Callable[[dict], None] | None = None,
    stop_event: threading.Event | None = None,
) -> dict:
    """批量入口：跨进程锁 + 独立模型配置 + 无论成败都关闭 AShareCache。"""
    episodes_dir = Path(EPISODES_DIR)
    # P1-4-cfg：任务开始前一次性固定完整 A 股模型配置快照，整批复用。
    model_snapshot = _ashare_model_config_snapshot()
    lock = acquire_run_lock(episodes_dir)
    if lock is None:
        raise RuntimeError(
            f"A 股回测产物目录已被其他进程占用：{episodes_dir}（{ASHARE_RUN_LOCK_NAME}）"
        )
    try:
        # P0-1：持锁启动时先补齐“JSON 已提交、CSV 缺行”的历史记录。
        try:
            _backfill_episode_csv(
                episodes_dir, _resolve_episodes_csv(episodes_dir, None),
            )
        except Exception:
            _LOG.exception("批量启动补齐 episodes.csv 失败（已隔离）")
        cache = AShareCache(cache_db)
        try:
            with _ashare_model_scope(model_snapshot):
                return _run_backtest_batch_impl(
                    cache,
                    split,
                    episodes,
                    decider=decider,
                    seed=seed,
                    no_sync=no_sync,
                    progress_cb=progress_cb,
                    live_cb=live_cb,
                    stop_event=stop_event,
                )
        finally:
            try:
                cache.close()
            except Exception:                   # pragma: no cover - 已关闭/驱动异常
                _LOG.exception("关闭 AShareCache 失败")
    finally:
        lock.release()


def _run_backtest_batch_impl(
    cache: AShareCache,
    split: str,
    episodes: int,
    decider: str = "dummy",
    seed: int = 42,
    no_sync: bool = False,
    progress_cb: Callable[[dict], None] | None = None,
    live_cb: Callable[[dict], None] | None = None,
    stop_event: threading.Event | None = None,
) -> dict:
    """批量运行 A 股回测局（Train 或 Test）。"""
    if split not in ("train", "test"):
        raise ValueError(f"split 必须是 train 或 test，收到 {split!r}")
    # 产物目录在运行时解析：测试/patch 或显式环境覆盖必须生效。
    episodes_dir = Path(EPISODES_DIR)
    rng = random.Random(seed)

    def _emit_batch_live(payload: dict) -> None:
        if live_cb is None:
            return
        try:
            live_cb(_clean_live_payload(payload))
        except Exception:
            pass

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
        _emit_batch_live({
            "stage": "connecting",
            "stage_label": "连接银河行情服务并校验本地缓存...",
            "done": 0,
            "target": episodes,
            "attempted": 0,
            "skipped": 0,
            "data_missing": 0,
        })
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
    data_missing = 0
    errors = 0
    last_error: str | None = None
    already_completed = 0
    attempts = 0
    stopped = False
    cum_calls = 0
    cum_prompt_tokens = 0
    cum_comp_tokens = 0
    cum_trading_cards = 0
    cum_selection_cards = 0
    existing_ids: set[str] = set()
    completed_keys: set[tuple[str, int, str]] = set()
    if EPISODES_DIR.exists():
        for p in sorted(EPISODES_DIR.glob("*.json")):
            existing_ids.add(p.stem)
            # 半截/损坏的 JSON 绝不算“已完成”：解析失败直接跳过。
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, UnicodeDecodeError):
                continue
            if not isinstance(data, dict) or not data.get("episode_id"):
                continue
            meta = data.get("meta") if isinstance(data.get("meta"), dict) else {}
            sp = str(meta.get("split") or "").strip()
            dec = str(meta.get("decider") or "").strip()
            as_of_done = _to_date_int(meta.get("as_of_date"))
            if sp and dec and as_of_done is not None:
                completed_keys.add((sp, int(as_of_done), dec))

    try:
        seq = 1
        max_attempts = max(episodes * 5, 20)
        while len(results) < episodes and attempts < max_attempts:
            if stop_event is not None and stop_event.is_set():
                stopped = True
                break
            # 同 seed 重跑：样本截面已经全部完成 -> 直接结束，绝不重复生成样本。
            if sample_dates and all(
                (split, int(d), decider) in completed_keys for d in sample_dates
            ):
                break
            attempts += 1
            as_of = rng.choice(sample_dates)
            if (split, int(as_of), decider) in completed_keys:
                # 已完成截面直接跳过，避免同一 as_of_date 生成重复样本。
                already_completed += 1
                if progress_cb:
                    progress_cb({
                        "done": len(results), "target": episodes,
                        "attempted": attempts, "skipped": skipped,
                        "data_missing": data_missing, "errors": errors,
                        "as_of_date": as_of, "status": "already_completed",
                        "elapsed_sec": 0.0,
                    })
                continue
            # R2-P0-8：episode_id 必须跨进程原子占位，避免两个回测进程
            # 同时分配到同一编号并互相覆盖产物。
            ep_id = None
            reserved = None
            for _ in range(10000):
                while f"ashare_{split}_{seq:04d}" in existing_ids:
                    seq += 1
                candidate = f"ashare_{split}_{seq:04d}"
                slot = _reserve_episode_slot(episodes_dir, candidate)
                if slot is not None:
                    ep_id = candidate
                    reserved = slot
                    existing_ids.add(candidate)
                    seq += 1
                    break
                seq += 1
            if ep_id is None or reserved is None:
                errors += 1
                last_error = f"无法为 {split} 分配空闲 episode_id（产物目录被占用）"
                if progress_cb:
                    progress_cb({
                        "done": len(results), "target": episodes,
                        "attempted": attempts, "skipped": skipped,
                        "data_missing": data_missing, "errors": errors,
                        "as_of_date": as_of, "status": "error",
                        "last_error": last_error,
                        "elapsed_sec": 0.0,
                    })
                break

            t0 = time.time()
            status: dict = {}

            def _ep_live(ev: dict) -> None:
                merged = dict(ev)
                ep_c = int(merged.get("episode_calls", 0) or 0)
                ep_pt = int(merged.get("episode_prompt_tokens", 0) or 0)
                ep_ct = int(merged.get("episode_completion_tokens", 0) or 0)
                merged.update({
                    "done": len(results),
                    "target": episodes,
                    "attempted": attempts,
                    "skipped": skipped,
                    "data_missing": data_missing,
                    "calls": cum_calls + ep_c,
                    "prompt_tokens": cum_prompt_tokens + ep_pt,
                    "completion_tokens": cum_comp_tokens + ep_ct,
                    "cards_added_trading": cum_trading_cards,
                    "cards_added_selection": cum_selection_cards,
                    "errors": errors,
                    "last_error": last_error,
                })
                _emit_batch_live(merged)

            try:
                try:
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
                        save_cards_flag=None,
                        status_out=status,
                        live_cb=_ep_live if live_cb is not None else None,
                        stop_event=stop_event,
                    )
                except InterruptedError:
                    stopped = True
                    break

                # P1-2: 已完成/已跳过/缺数据的截面立刻登记，防止同一批内
                # rng.choice 再次抽中相同 as_of。C-P1-8：选股器失败（llm/parse/
                # audit）不登记，允许后续重试或换截面补足局数。
                ep_status = str(status.get("status") or ("skip" if ep is None else "completed"))
                ep_errors = int(status.get("errors", 0) or 0)
                errors += ep_errors
                if status.get("last_error"):
                    last_error = str(status.get("last_error"))
                elif status.get("error"):
                    last_error = str(status.get("error"))
                if ep_status != "selector_error":
                    completed_keys.add((split, int(as_of), decider))
                if ep is None:
                    if ep_status == "data_missing":
                        data_missing += 1
                    elif ep_status not in ("error", "selector_error"):
                        skipped += 1
                    if progress_cb:
                        progress_cb({
                            "done": len(results), "target": episodes, "attempted": attempts,
                            "skipped": skipped, "data_missing": data_missing,
                            "errors": errors,
                            "last_error": last_error,
                            "as_of_date": as_of, "status": ep_status,
                            "elapsed_sec": round(time.time() - t0, 2),
                        })
                    continue
            finally:
                _release_episode_slot(reserved)

            results.append(ep)
            ep_meta = ep.get("meta") if isinstance(ep.get("meta"), dict) else {}
            cum_calls += int(ep_meta.get("calls", 0) or 0)
            cum_prompt_tokens += int(ep_meta.get("prompt_tokens", 0) or 0)
            cum_comp_tokens += int(ep_meta.get("completion_tokens", 0) or 0)
            cum_trading_cards += int(status.get("saved_trading_cards", 0) or 0)
            cum_selection_cards += int(status.get("saved_selection_cards", 0) or 0)
            elapsed_ep = round(time.time() - t0, 2)
            _emit_batch_live({
                "stage": "episode_done",
                "stage_label": f"完成第 {len(results)}/{episodes} 局 · {ep_id}（{ep.get('outcome') or '完成'}）",
                "episode_id": ep_id,
                "as_of_date": as_of,
                "symbol": f"{ep_meta.get('alias') or ''} · {ep_meta.get('code') or ''} {ep_meta.get('name') or ''} · {ep_meta.get('sector') or ''}".strip(" ·"),
                "cycle": str(ep.get("cycle") or ""),
                "done": len(results),
                "target": episodes,
                "attempted": attempts,
                "skipped": skipped,
                "data_missing": data_missing,
                "errors": errors,
                "last_error": last_error,
                "calls": cum_calls,
                "prompt_tokens": cum_prompt_tokens,
                "completion_tokens": cum_comp_tokens,
                "cards_added_trading": cum_trading_cards,
                "cards_added_selection": cum_selection_cards,
                "live_episode": ep,
            })
            if progress_cb:
                progress_cb({
                    "done": len(results),
                    "target": episodes,
                    "attempted": attempts,
                    "skipped": skipped,
                    "data_missing": data_missing,
                    "errors": errors,
                    "last_error": last_error,
                    "episode_id": ep_id,
                    "as_of_date": as_of,
                    "symbol": f"{ep_meta.get('alias') or ''} {ep_meta.get('name') or ep_meta.get('code') or ''}".strip(),
                    "cycle": ep.get("cycle") or "",
                    "outcome": ep.get("outcome"),
                    "net_R": ep.get("net_R"),
                    "calls": cum_calls,
                    "prompt_tokens": cum_prompt_tokens,
                    "completion_tokens": cum_comp_tokens,
                    "cards_added_trading": cum_trading_cards,
                    "cards_added_selection": cum_selection_cards,
                    "elapsed_sec": elapsed_ep,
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
        "attempted": attempts,
        "completed": len(results),
        "skipped": skipped,
        "data_missing": data_missing,
        "errors": errors,
        "last_error": last_error,
        "already_completed": already_completed,
        "stopped": stopped,
        "calls": cum_calls,
        "prompt_tokens": cum_prompt_tokens,
        "completion_tokens": cum_comp_tokens,
        "cards_added_trading": cum_trading_cards,
        "cards_added_selection": cum_selection_cards,
        "episodes": results,
        "latest_episode": results[-1].get("episode_id") if results else None,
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
