"""一局引擎：抽行情、画区间、逐根推进、挂单/撤单/成交、算 R。

AI 决策通过 Decider 接口注入，引擎不关心 AI 怎么来的。
"""
from __future__ import annotations
import logging
import random
import math
from copy import deepcopy
from dataclasses import dataclass, field, asdict
from typing import Protocol
import numpy as np
import pandas as pd

from . import config as C
from . import data as D

_LOG = logging.getLogger(__name__)


# ---------- 决策协议 ----------

def _safe_finite_float(val) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) else None


def _positive_finite_number(val) -> float | None:
    """Strict positive finite number; strings/NaN/booleans are rejected (fail-closed)."""
    if val is None or isinstance(val, (bool, str, bytes)):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) and f > 0.0 else None


def _bar_invalid_reason(bar) -> str | None:
    """Return the first reason a bar cannot be trusted, or None when OHLC is valid."""
    if bar is None:
        return "K线为空"
    for key in ("open", "high", "low", "close"):
        try:
            raw = bar.get(key) if hasattr(bar, "get") else bar[key]
        except (KeyError, TypeError, IndexError):
            return f"缺少{key}"
        if _positive_finite_number(raw) is None:
            return f"{key}不是正有限数"
    try:
        raw_time = bar.get("time") if hasattr(bar, "get") else bar["time"]
    except (KeyError, TypeError, IndexError):
        return "缺少time"
    if _safe_finite_float(raw_time) is None:
        return "time不是有限数"
    return None


def _tick_same_bar_enabled(override: bool | None) -> bool:
    return bool(C.USE_TICK_FOR_SAME_BAR if override is None else override)


def _cfg_int(cfg: dict, key: str, default: int, *, minimum: int = 1) -> int:
    raw = cfg.get(key, default)
    if isinstance(raw, bool):
        raw = default
    try:
        val = int(raw)
    except (TypeError, ValueError, OverflowError):
        val = int(default)
    return max(minimum, val)


def _cfg_bool(cfg: dict, key: str, default: bool) -> bool:
    raw = cfg.get(key, default)
    if isinstance(raw, str):
        return raw.strip().lower() in ("1", "true", "yes", "y", "t", "on")
    if raw is None:
        return bool(default)
    return bool(raw)


def _cfg_str(cfg: dict, key: str, default: str) -> str:
    raw = cfg.get(key, default)
    text = str(raw).strip() if raw is not None else ""
    return text or str(default)

@dataclass
class ZonePlan:
    """开局 AI 给出的上下价和周期。skip>0 表示这段没机会、快进 skip 根再重判。"""
    cycle: str
    upper: float          # 上方价（阻力）
    lower: float          # 下方价（支撑）
    reason: str = ""
    skip: int = 0         # 0=正常做；>0=跳过这么多根 K 线再重新判


@dataclass
class BarDecision:
    """逐根决策。action 之一：
    hold（不动）/ place_stop（挂突破单）/ place_limit（挂限价单）/
    cancel（撤单）/ modify（仅延伸未触发的止盈）。
    下单必须给 tp1 和 tp2（tp1 可等于 tp2）；盈亏比由 rules 锁在 [1.0,1.5]。
    """
    action: str
    side: str = ""        # buy / sell（下单时必填）
    entry: float = 0.0
    sl: float = 0.0
    tp1: float = 0.0
    tp2: float = 0.0
    reason: str = ""
    cycle: str = ""       # 这一根 AI 判断的周期
    upper: float = 0.0    # 这一根 AI 重判的上方阻力（0=没给，不更新）
    lower: float = 0.0    # 这一根 AI 重判的下方支撑（0=没给，不更新）
    market_context: dict = field(default_factory=dict)
    flow_effect: str = ""


class Decider(Protocol):
    def plan(self, warmup: pd.DataFrame) -> ZonePlan: ...
    def decide(self, ctx: pd.DataFrame, state: "EpisodeState") -> BarDecision: ...


# ---------- 订单与持仓 ----------

@dataclass
class Order:
    kind: str             # stop / limit
    side: str             # buy / sell
    entry: float
    sl: float
    tp1: float
    tp2: float

@dataclass
class Position:
    side: str
    entry: float
    sl: float
    tp1: float
    tp2: float
    half_closed: bool = False   # tp1 是否已平掉一半
    realized_R: float = 0.0     # 已平部分贡献的 R（半仓口径）
    initial_risk: float = 0.0   # 入场风险，延伸目标不改变 R 的分母
    tp1_t: int | None = None          # TP1 平半仓所在 K 线开盘时间戳
    tp1_settled_at: int | None = None # 盘中实时触发 TP1 平半仓的时间戳
    entry_trade_date: int | None = None  # A 股 T+1 买入交易日 YYYYMMDD
    tp1_exit_px: float | None = None  # TP1 半仓实际成交价（A 股成本按实际成交价算）


@dataclass
class EpisodeState:
    pending: Order | None = None
    position: Position | None = None
    risk: float = 0.0     # 入场时 |entry-sl|，用于算 R


# ---------- 一局 ----------

@dataclass
class Episode:
    episode_id: str
    start_index: int
    real_time_start: int
    cycle: str
    upper: float
    lower: float
    atr: float
    zone_plan_reason: str = ""
    steps: list = field(default_factory=list)
    result_R: float | None = None
    outcome: str = ""     # 止盈 / 止损 / 超时平仓 / 未触发作废
    review: str = ""
    gross_R: float | None = None
    cost_R: float | None = None
    net_R: float | None = None
    cost_bps: dict = field(default_factory=dict)
    # 终态：exited（已成交出场）/ unfilled（从未成交超时或结束）/ open_unsellable
    # （仍持仓但 T+1/跌停/末尾坏棒导致不可卖）。未终结时为空串。
    terminal_status: str = ""


@dataclass(frozen=True)
class ExecutionCosts:
    """每笔成交按名义金额估算摩擦，不改变原有 OHLC 触发规则。"""
    spread: float = field(default_factory=lambda: C.SPREAD_BPS)
    slippage: float = field(default_factory=lambda: C.SLIPPAGE_BPS)
    commission: float = field(default_factory=lambda: C.COMMISSION_BPS)

    def __post_init__(self):
        if any(not math.isfinite(x) or x < 0 for x in asdict(self).values()):
            raise ValueError("交易成本必须为有限非负基点数")

    def cost_R(self, pos: Position, exit_px: float, risk: float) -> float:
        if risk <= 0:
            return 0.0
        avg_exit = (pos.tp1 + exit_px) / 2 if pos.half_closed else exit_px
        rate = (self.spread / 2 + self.slippage + self.commission) / 10000
        return (pos.entry + avg_exit) * rate / risk


def _touches_zone(bar, upper_band, lower_band) -> bool:
    """K 线是否进入上带或下带区间。"""
    lo, hi = bar["low"], bar["high"]
    up_lo, up_hi = upper_band
    dn_lo, dn_hi = lower_band
    hit_up = lo <= up_hi and hi >= up_lo
    hit_dn = lo <= dn_hi and hi >= dn_lo
    return hit_up or hit_dn


def _entry_triggers_up(order: Order) -> bool:
    return (order.kind == "stop") == (order.side == "buy")


def _fill_pending(order: Order, bar) -> bool:
    """挂单在这根 K 线是否成交（用 OHLC 判断）。"""
    if _entry_triggers_up(order):
        return bar["high"] >= order.entry
    return bar["low"] <= order.entry


def _entry_bar_exit(pos: Position, order: Order, bar, bar_time: int, *,
                    use_ticks: bool, settled_at: int | None = None,
                    use_tick_for_same_bar: bool | None = None):
    """成交当根只用确知不早于成交的价格推进出场。"""
    up = _entry_triggers_up(order)

    buy = pos.side == "buy"

    def triggered(price):
        return price >= order.entry if up else price <= order.entry

    def at_price(price):
        return _exit_hit(pos, {"low": price, "high": price}, bar_time,
                         use_ticks=False, settled_at=settled_at)

    lo, hi, close = bar["low"], bar["high"], bar["close"]
    at_open = triggered(bar["open"])
    if at_open:
        # 开盘已成交：先处理开盘就越过的出场价，剩下整根都在成交之后。
        result = at_price(bar["open"])
        if result[0]:
            return result
        after_lo, after_hi = lo, hi
    else:
        # 只有触发方向的极值必然不早于成交；另一侧只用确定在之后的收盘价。
        after_lo, after_hi = (close, hi) if up else (lo, close)

    target = pos.tp2 if pos.half_closed else pos.tp1
    sl_certain = after_lo <= pos.sl if buy else after_hi >= pos.sl
    if at_open:
        needs_ticks = sl_certain and (hi >= target if buy else lo <= target)
    else:
        opposite = pos.sl if order.kind == "stop" else target
        needs_ticks = lo <= opposite if up else hi >= opposite
    if needs_ticks and use_ticks and _tick_same_bar_enabled(use_tick_for_same_bar):
        seg = D.ticks_in_bar(bar_time)
        if seg is not None:
            prices = seg["bid"].values  # ticks_in_bar 按时间升序
            prices = prices[(lo <= prices) & (prices <= hi)]
            if not at_open:
                hits = np.flatnonzero(triggered(prices))
                prices = prices[hits[0]:] if len(hits) else prices[:0]
            stops = prices <= pos.sl if buy else prices >= pos.sl
            # 缺失的 tick 不能把 K 线已证实的止损排到止盈之后。
            if not sl_certain or stops.any():
                targets = prices >= target if buy else prices <= target
                for price in prices[stops | targets]:
                    result = at_price(price)
                    if result[0]:
                        return result

    if not at_open:
        # 先处理触发方向极值，再处理收盘；不假定另一侧极值在成交之后。
        result = at_price(hi if up else lo)
        return result if result[0] else at_price(close)

    # 开盘之后两侧都确认触及却无法排序时，沿用止损优先。
    return _exit_hit(pos, bar, bar_time, use_ticks=False, settled_at=settled_at,
                     use_tick_for_same_bar=use_tick_for_same_bar)


def _reverse_exit_price(exit_order: Order, bar) -> float:
    """反向平仓单的实际触发价：突破单若开盘已越过触发价，按开盘价成交，避免虚优成交。"""
    px = float(exit_order.entry)
    if exit_order.kind == "stop" and "open" in bar:
        bar_open = float(bar["open"])
        if _entry_triggers_up(exit_order):
            return max(px, bar_open)
        return min(px, bar_open)
    return px


def _exit_hit(pos: Position, bar, bar_time: int, *, use_ticks: bool = True,
              exit_order: Order | None = None, settled_at: int | None = None,
              use_tick_for_same_bar: bool | None = None):
    """处理持仓在这根 K 线的出场推进，支持半仓 tp1 + tp2 及持仓反向平仓挂单。
    返回 (done, exit_price_for_log, outcome)：
      done=True 表示整单已出场；done=False 表示还有半仓在场（已平 tp1）。
    """
    lo, hi = bar["low"], bar["high"]
    buy = pos.side == "buy"

    # 若存在反向平仓挂单，按触发方向并入对应一侧（仅平仓，不反手开新仓）：
    # - 反向突破单（stop）与止损同侧：更靠近现价的那一个先触发；
    # - 反向限价单（limit）与止盈同侧：更靠近现价的那一个先触发。
    sl_px, sl_outcome = pos.sl, "止损"
    rev_target_px = None
    if exit_order is not None and exit_order.side != pos.side:
        rev_px = _reverse_exit_price(exit_order, bar)
        if exit_order.kind == "stop":
            if (buy and rev_px > pos.sl) or (not buy and rev_px < pos.sl):
                sl_px, sl_outcome = rev_px, "反向平仓"
        else:
            rev_target_px = rev_px

    # 未平半仓前：可能本根同时碰保护侧（止损/反向突破平仓）和目标侧（TP1/反向限价平仓）
    if not pos.half_closed:
        hit_sl = (lo <= sl_px) if buy else (hi >= sl_px)
        rev_before_tp1 = (
            rev_target_px is not None
            and ((rev_target_px <= pos.tp1) if buy else (rev_target_px >= pos.tp1))
        )
        if rev_before_tp1:
            hit_rev = (hi >= rev_target_px) if buy else (lo <= rev_target_px)
            if hit_sl and hit_rev:
                first = (_which_first(pos, bar_time, sl_px, rev_target_px,
                                      use_tick_for_same_bar=use_tick_for_same_bar)
                         if use_ticks else "sl")
                if first == "sl":
                    return True, sl_px, sl_outcome
                return True, rev_target_px, "反向平仓"
            if hit_sl:
                return True, sl_px, sl_outcome
            if hit_rev:
                return True, rev_target_px, "反向平仓"
            return False, None, ""

        hit_tp1 = (hi >= pos.tp1) if buy else (lo <= pos.tp1)
        if hit_sl and hit_tp1:
            first = (_which_first(pos, bar_time, sl_px, pos.tp1,
                                  use_tick_for_same_bar=use_tick_for_same_bar)
                     if use_ticks else "sl")
            if first == "sl":
                return True, sl_px, sl_outcome
            # tp1 先到：平半仓，继续看剩半仓
            _do_half_tp1(pos, bar_time=bar_time, settled_at=settled_at)
        elif hit_sl:
            return True, sl_px, sl_outcome
        elif hit_tp1:
            _do_half_tp1(pos, bar_time=bar_time, settled_at=settled_at)
        else:
            return False, None, ""

    # 已平半仓（或本根刚平）：剩半仓不移保本,用保护侧（原止损/反向突破平仓）扛到目标侧（tp2/反向限价平仓）
    # (回测: "扛原止损到tp2" 平均R最高 0.193 vs 现状保本 0.156)
    hit_sl = (lo <= sl_px) if buy else (hi >= sl_px)
    if pos.tp2 == pos.tp1:
        # tp2 等于 tp1：剩半仓也在 tp1 出，本根若已到 tp1 直接全平
        return True, pos.tp2, "止盈"

    tp_px, tp_outcome = pos.tp2, "止盈"
    if rev_target_px is not None:
        if (buy and rev_target_px < pos.tp2) or (not buy and rev_target_px > pos.tp2):
            tp_px, tp_outcome = rev_target_px, "反向平仓"

    hit_tp = (hi >= tp_px) if buy else (lo <= tp_px)
    if hit_sl and hit_tp:
        first = (_which_first(pos, bar_time, sl_px, tp_px,
                              use_tick_for_same_bar=use_tick_for_same_bar)
                 if use_ticks else "sl")
        if first == "sl":
            return True, sl_px, sl_outcome
        return True, tp_px, tp_outcome
    if hit_tp:
        return True, tp_px, tp_outcome
    if hit_sl:
        return True, sl_px, sl_outcome
    return False, None, ""


def _do_half_tp1(pos: Position, *, bar_time: int | None = None,
                 settled_at: int | None = None, exit_px: float | None = None):
    """tp1 平半仓：记 0.5 * rr1 的 R。剩半仓不移保本,仍用原始止损扛到 tp2。"""
    risk = pos.initial_risk or abs(pos.entry - pos.sl)
    px = float(exit_px) if exit_px is not None else pos.tp1
    # 有符号 R：做多 exit_px < entry 时必须是负 R，不能取绝对值丢掉方向。
    if risk > 0:
        rr1 = ((px - pos.entry) / risk) if pos.side == "buy" else ((pos.entry - px) / risk)
    else:
        rr1 = 0.0
    pos.realized_R += 0.5 * rr1
    pos.tp1_exit_px = float(px)
    pos.half_closed = True
    if bar_time is not None and pos.tp1_t is None:
        pos.tp1_t = int(bar_time)
    if settled_at is not None and pos.tp1_settled_at is None:
        pos.tp1_settled_at = int(settled_at)
    # 止损保持不动（原始结构位止损）


def _which_first(pos: Position, bar_time: int, sl_price: float, tp_price: float,
                 *, use_tick_for_same_bar: bool | None = None) -> str:
    """同根 K 线同时触及两价，用 tick 找先到的。缺 tick 保守按 sl 先。"""
    if not _tick_same_bar_enabled(use_tick_for_same_bar):
        return "sl"
    seg = D.ticks_in_bar(bar_time)
    if seg is None:
        return "sl"
    for p in seg["bid"].values:
        if pos.side == "buy":
            if p <= sl_price:
                return "sl"
            if p >= tp_price:
                return "tp"
        else:
            if p >= sl_price:
                return "sl"
            if p <= tp_price:
                return "tp"
    return "sl"


def pick_start(df: pd.DataFrame, rng: random.Random, train_only=True,
               *, warmup_bars: int | None = None, max_bars: int | None = None) -> int:
    """随机挑一个开局点（warmup 之后还要留够推进空间）。
    开局时间限定在配置的左闭右开采样窗口内。"""
    warmup = int(C.WARMUP_BARS if warmup_bars is None else warmup_bars)
    horizon = int(C.MAX_BARS if max_bars is None else max_bars)
    lo = warmup + C.ATR_PERIOD + 1
    hi = len(df) - horizon - 2
    s_lo = getattr(C, "SAMPLE_START", None)
    s_hi = getattr(C, "SAMPLE_END", None)
    for _ in range(500):
        i = rng.randint(lo, hi)
        ts = int(df["time"].iloc[i])
        if s_lo is not None and not (s_lo <= ts < s_hi):
            continue
        if train_only and not D.is_train(ts):
            continue
        if np.isnan(df["atr"].iloc[i]):
            continue
        return i
    raise RuntimeError("找不到合适的开局点（检查 SAMPLE_START/END 是否在数据范围内）")


class EpisodeRunner:
    """逐根推进的一局。回测和实盘共用这一套逻辑，保证规则完全一样。

    用法：
        r = EpisodeRunner(decider, episode_id)
        r.begin(df, last_idx)          # last_idx = 当前最新已收盘那根的下标
        每收盘一根新 K 线 j：r.feed(df, j)   # 返回 True 表示这局结束
    df 必须含到 j 为止的全部已收盘 K 线（含 atr/ema20 列），下标单调递增不变。
    """

    def __init__(self, decider: Decider, episode_id: str, *, use_ticks: bool = True,
                 costs: ExecutionCosts | None = None, market_rules=None,
                 run_cfg: dict | None = None):
        cfg = dict(run_cfg) if isinstance(run_cfg, dict) else {}
        # 运行时配置：缺省全部回退到 sim.config，保证原版 market_rules=None 路径不变。
        self.run_cfg = cfg
        self.warmup_bars = _cfg_int(cfg, "warmup_bars", C.WARMUP_BARS)
        self.context_bars = _cfg_int(cfg, "context_bars", C.CONTEXT_BARS)
        self.max_bars = _cfg_int(cfg, "max_bars", C.MAX_BARS)
        self.use_tick_for_same_bar = _cfg_bool(
            cfg, "use_tick_for_same_bar", C.USE_TICK_FOR_SAME_BAR)
        self.base_tf_sec = _cfg_int(cfg, "base_tf_sec", C.BASE_TF_SEC)
        self.high_tf_sec = _cfg_int(cfg, "high_tf_sec", C.HIGH_TF_SEC)
        self.base_tf_label = _cfg_str(cfg, "base_tf_label", C.BASE_TF_LABEL)
        self.high_tf_label = _cfg_str(cfg, "high_tf_label", C.HIGH_TF_LABEL)
        self.costs = costs or ExecutionCosts()
        self.market_rules = market_rules
        self._reviews = []
        self._bars = []
        self._invalid_bar_events: list[dict] = []
        self._last_sell_block = ""
        self._last_bar_invalid = False
        self.decider = decider
        self.use_ticks = use_ticks
        self.episode_id = episode_id
        self.ep: Episode | None = None
        self.done = False
        self.plan: ZonePlan | None = None
        self.skip_events: list = []
        self.skip_count = 0
        self.skip_left = 0
        self.active = False          # 区间已激活(不在跳过中)
        self.i0: int | None = None   # 激活后的开局根下标
        self.step = 0                # 激活后已处理的根数(对应回测的 MAX_BARS 计数)
        self.state = EpisodeState()
        self.rezone_count = 0
        self.engaged = False
        self.atr: float | None = None
        self.upper_band = None
        self.lower_band = None

    # ---------- 阶段 ----------
    @property
    def phase(self) -> str:
        if self.done:
            return "done"
        if self.plan is None:
            return "planning"
        if self.skip_left > 0:
            return "skipping"
        if not self.engaged:
            return "waiting"
        return "engaged"

    def begin(self, df: pd.DataFrame, last_idx: int):
        warmup = df.iloc[last_idx + 1 - self.warmup_bars:last_idx + 1].reset_index(drop=True)
        self.plan = self.decider.plan(warmup)
        self._after_plan(df, last_idx)

    def _after_plan(self, df: pd.DataFrame, last_idx: int):
        nxt = last_idx + 1
        last_bar_time = int(df["time"].iloc[last_idx]) + self.base_tf_sec
        skip_event = self._skip_event(
            last_idx, nxt, int(self.plan.skip), self.plan.reason, last_bar_time)
        if self.plan.skip > 0 and self.skip_count < C.MAX_SKIP:
            self.skip_count += 1
            self.skip_left = int(self.plan.skip)
            self.skip_events.append(skip_event)
            if self.ep is not None:
                # 局内跳过：跳过事件必须进本局 steps，复盘才有完整时间线。
                self.ep.steps.append(dict(skip_event))
            return
        if self.plan.skip > 0:      # 跳满 MAX_SKIP 次还在说跳 -> 作废
            if self.ep is not None:
                self.ep.steps.append(skip_event)
                self._finish("多次跳过无机会")
                return
            # 只使用最后已观察到的这一根，绝不超前读取下一根建局。
            row_idx = last_idx
            row = df.iloc[row_idx]
            self._make_ep(row_idx, int(row["time"]), float(row["atr"]))
            self.ep.outcome = "多次跳过无机会"
            self.ep.terminal_status = "unfilled"
            self.ep.steps.append(self._zone_event(int(row["time"]), bar_index=row_idx))
            self.done = True
            return
        if self.ep is not None:
            # 局内跳过期结束且新计划不再跳过 -> 采用新区间并重算带宽。
            try:
                new_atr = float(df["atr"].iloc[last_idx])
            except (KeyError, TypeError, ValueError):
                new_atr = self.atr
            if new_atr is None or not math.isfinite(new_atr) or new_atr <= 0:
                new_atr = self.atr
            self.atr = new_atr
            half = C.ATR_MULT * float(self.atr or 0.0)
            self.upper_band = (self.plan.upper - half, self.plan.upper + half)
            self.lower_band = (self.plan.lower - half, self.plan.lower + half)
            self.rezone_count += 1
            self.engaged = False
            self.ep.steps.append({
                "event": "rezone", "bar_index": int(last_idx),
                "upper": self.plan.upper, "lower": self.plan.lower,
                "cycle": self.plan.cycle, "reason": self.plan.reason,
                "count": self.rezone_count, "t": last_bar_time,
                "zone": self._zone_snapshot(),
            })
            return
        self.active = True          # 区间在下一根到来时激活

    def _make_ep(self, i0: int, t0: int, atr: float):
        self.i0 = i0
        self.atr = atr
        half = C.ATR_MULT * atr
        self.upper_band = (self.plan.upper - half, self.plan.upper + half)
        self.lower_band = (self.plan.lower - half, self.plan.lower + half)
        self.ep = Episode(
            episode_id=self.episode_id, start_index=i0, real_time_start=t0,
            cycle=self.plan.cycle, upper=self.plan.upper, lower=self.plan.lower,
            atr=atr, zone_plan_reason=self.plan.reason, cost_bps=asdict(self.costs),
        )
        self.ep.steps.extend(self.skip_events)
        self.ep.steps.extend(self._invalid_bar_events)

    def _zone_snapshot(self) -> dict:
        """当前有效区间的完整快照；跳过计划缺价时回落到本局已建立的区间。"""
        plan = self.plan
        upper = _safe_finite_float(getattr(plan, "upper", None))
        lower = _safe_finite_float(getattr(plan, "lower", None))
        cycle = getattr(plan, "cycle", "") if plan is not None else ""
        reason = getattr(plan, "reason", "") if plan is not None else ""
        atr = _safe_finite_float(self.atr)
        if (upper is None or lower is None or upper <= 0.0 or lower <= 0.0
                or upper <= lower):
            if self.ep is not None:
                upper = _safe_finite_float(getattr(self.ep, "upper", None))
                lower = _safe_finite_float(getattr(self.ep, "lower", None))
                cycle = cycle or getattr(self.ep, "cycle", "")
                atr = atr if atr is not None else _safe_finite_float(
                    getattr(self.ep, "atr", None))
                reason = reason or getattr(self.ep, "zone_plan_reason", "")
        if upper is None or upper <= 0.0:
            upper = 0.0
        if lower is None or lower <= 0.0:
            lower = 0.0
        half = C.ATR_MULT * atr if atr is not None and atr > 0.0 else 0.0

        def _band(raw, center: float) -> list[float]:
            try:
                lo, hi = float(raw[0]), float(raw[1])
            except (TypeError, ValueError, IndexError, OverflowError):
                lo = hi = None
            if lo is not None and hi is not None and math.isfinite(lo) and math.isfinite(hi) and lo <= hi:
                return [lo, hi]
            if center > 0.0 and half > 0.0:
                return [center - half, center + half]
            return [0.0, 0.0]

        return {
            "upper": float(upper),
            "lower": float(lower),
            "upper_band": _band(self.upper_band, float(upper)),
            "lower_band": _band(self.lower_band, float(lower)),
            "atr": float(atr) if atr is not None and atr > 0.0 else 0.0,
            "cycle": str(cycle or ""),
            "reason": str(reason or ""),
        }

    def _skip_event(self, trigger_index: int, from_bar: int, n: int,
                    reason: str, t: int) -> dict:
        return {
            "event": "skip", "bar_index": int(trigger_index),
            "from_bar": int(from_bar), "n": int(n),
            "to_bar": int(from_bar + n), "reason": reason,
            "t": t, "zone": self._zone_snapshot(),
        }

    def _zone_event(self, t: int, *, bar_index: int | None = None) -> dict:
        event = {"event": "init_zone", "upper": self.plan.upper, "lower": self.plan.lower,
                 "cycle": self.plan.cycle, "reason": self.plan.reason, "t": t,
                 "zone": self._zone_snapshot()}
        if bar_index is not None:
            event["bar_index"] = int(bar_index)
        return event

    def _finish(self, outcome: str, *, exit_px: float | None = None):
        self.ep.outcome = outcome
        if exit_px is not None:
            st = self.state
            self.ep.gross_R = _final_R(st.position, exit_px, st.risk, outcome)
            self.ep.cost_R = self.costs.cost_R(st.position, exit_px, st.risk)
            self.ep.result_R = self.ep.net_R = self.ep.gross_R - self.ep.cost_R
            self.ep.terminal_status = "exited"
        elif self.state.position is not None:
            # 仍持仓却无法按可证明的价格平仓：标记不可卖，绝不伪造已实现收益。
            self.ep.terminal_status = "open_unsellable"
        else:
            self.ep.terminal_status = "unfilled"
        self.done = True
        if self.state.position is None or exit_px is not None:
            self._review_actions()

    def _review_actions(self):
        """局末复盘单动作 vs 不动；两支此后均不再决策，截止本局末根。"""
        for i, (offset, step, before, after) in enumerate(self._reviews):
            bars = self._bars[offset:]
            if not bars:
                continue
            last_td = _bar_trade_date(bars[-1])
            try:
                last_close_ts = int(bars[-1].get(
                    'close_time', int(bars[-1]['time']) + self.base_tf_sec))
            except (TypeError, ValueError, OverflowError):
                # close_time 缺失/非法时退回本根时间+周期，绝不因复盘元数据中断整局。
                last_close_ts = int(bars[-1]['time']) + self.base_tf_sec
            # 行情反应相对决策收盘价，不等于实际持仓浮盈。只看下一次决策前的行情。
            origin = step['bar'][3]
            # 任一行情值缺失/非有限时不得写入 NaN reaction（例如末根 close=NaN）。
            origin_f = _safe_finite_float(origin)
            c0 = _safe_finite_float(bars[0].get('close'))
            h0 = _safe_finite_float(bars[0].get('high'))
            l0 = _safe_finite_float(bars[0].get('low'))
            if (origin_f is not None and c0 is not None
                    and h0 is not None and l0 is not None):
                dc, dh, dl = c0 - origin_f, h0 - origin_f, l0 - origin_f
                if math.isfinite(dc) and math.isfinite(dh) and math.isfinite(dl):
                    step['extra']['reaction'] = {
                        'next_close_change': dc,
                        'next_high_change': dh,
                        'next_low_change': dl,
                        'through': last_close_ts,
                    }
                    if last_td is not None:
                        step['extra']['reaction']['through_trade_date'] = last_td
            hold = self._passive_R(before, bars)
            # 最后一次有效动作后未再干预，直接复用实际净值（仅当净值存在），
            # 避免重复读取同根 tick；不可卖尾部 net_R=None 时按被动口径计算。
            if i == len(self._reviews) - 1 and self.ep.net_R is not None:
                action = self.ep.net_R
            else:
                action = self._passive_R(after, bars)
            if (hold is None or action is None
                    or not (math.isfinite(hold) and math.isfinite(action))):
                # 无法平仓的尾部不伪造已实现反事实。
                continue
            step['extra']['counterfactual'] = {
                'action_R': action, 'hold_R': hold, 'delta_R': action - hold,
                'bars': len(bars), 'end_time': last_close_ts}
            if last_td is not None:
                step['extra']['counterfactual']['end_trade_date'] = last_td
            if after.pending and not before.pending and len(bars) > 1:
                delayed = self._passive_R(after, bars[1:])
                if delayed is not None and math.isfinite(delayed):
                    step['extra']['counterfactual'].update(delayed_R=delayed, timing_delta_R=action - delayed)
            if before.position and after.position:
                step['extra']['counterfactual']['changes'] = {
                    field: [getattr(before.position, field), getattr(after.position, field)]
                    for field in ('sl', 'tp1', 'tp2') if getattr(before.position, field) != getattr(after.position, field)}

    def _passive_R(self, st, bars):
        st = deepcopy(st)  # 分支间不能共享半仓和风险状态
        pos, order = st.position, st.pending
        if not (pos or order):
            return 0.0
        if not bars:
            return 0.0
        for bar in bars:
            # 行情不可证明有效时不得撮合/出场（fail-closed）：即使没有 market_rules，
            # 也不允许坏 close 触发 _exit_hit 伪造 -1.0R。
            bar_ok = True
            for key in ("open", "high", "low", "close"):
                try:
                    raw = bar.get(key) if hasattr(bar, "get") else bar[key]
                except (KeyError, TypeError, IndexError):
                    raw = None
                val = _safe_finite_float(raw)
                if val is None or val <= 0:
                    bar_ok = False
                    break
            if not bar_ok:
                return None
            t = int(bar['time'])
            if pos is None:
                if self.market_rules is not None:
                    try:
                        fill_px = self.market_rules.fill_price(order, bar)
                    except Exception:
                        # 规则异常无法证明可成交 -> fail-closed，不伪造已实现平仓。
                        return None
                    if fill_px is None:
                        try:
                            invalidated = bool(
                                hasattr(self.market_rules, "is_order_gap_invalidated")
                                and self.market_rules.is_order_gap_invalidated(order, bar)[0]
                            )
                        except Exception:
                            # 无法证明挂单是否失效 -> fail-closed。
                            return None
                        if invalidated:
                            # 挂单已因跳空失效 -> 之后任何 K 线都不得再成交。
                            order = None
                            break
                        continue
                    planned_risk = abs(order.entry - order.sl)
                    real_risk = abs(fill_px - order.sl) if (
                        (order.side == "buy" and fill_px > order.sl)
                        or (order.side == "sell" and fill_px < order.sl)
                    ) else planned_risk
                    st.risk = real_risk if real_risk > 0 else planned_risk
                    td = _bar_trade_date(bar)
                    pos = Position(order.side, float(fill_px), order.sl, order.tp1, order.tp2,
                                   initial_risk=st.risk, entry_trade_date=td)
                    entry_order, order = order, None
                    if self.market_rules.t_plus_1:
                        result = (False, None, "")
                    else:
                        try:
                            result = self.market_rules.exit_check(
                                pos, bar, t, use_ticks=self.use_ticks)
                        except Exception:
                            # 规则异常无法证明可平仓 -> fail-closed。
                            return None
                else:
                    if not _fill_pending(order, bar):
                        continue
                    st.risk = abs(order.entry - order.sl)
                    pos = Position(order.side, order.entry, order.sl, order.tp1, order.tp2,
                                   initial_risk=st.risk)
                    entry_order, order = order, None
                    result = _entry_bar_exit(
                        pos, entry_order, bar, t, use_ticks=self.use_ticks,
                        use_tick_for_same_bar=self.use_tick_for_same_bar)
            else:
                exit_order = order if (order is not None and order.side != pos.side) else None
                if self.market_rules is not None:
                    try:
                        result = self.market_rules.exit_check(
                            pos, bar, t, use_ticks=self.use_ticks, exit_order=exit_order)
                    except Exception:
                        # 规则异常无法证明可平仓 -> fail-closed。
                        return None
                else:
                    result = _exit_hit(
                        pos, bar, t, use_ticks=self.use_ticks, exit_order=exit_order,
                        use_tick_for_same_bar=self.use_tick_for_same_bar)
            done, px, outcome = result
            if done:
                break
        else:
            if pos is None:
                return 0.0
            if self.market_rules is not None:
                # T+1 锁仓/跌停/停牌到数据末尾都无法卖出：不伪造已实现平仓。
                last_bar = bars[-1]
                try:
                    locked = self.market_rules.is_locked_t1(pos, last_bar)
                    sell_blocked = self.market_rules.is_sell_blocked(last_bar)[0]
                    close_blocked = self._close_sell_blocked(last_bar)
                except Exception:
                    # 规则异常无法证明可卖 -> fail-closed，不伪造已实现平仓。
                    locked = sell_blocked = close_blocked = True
                if locked or sell_blocked or close_blocked:
                    return None
            px = _safe_finite_float(
                bars[-1].get('close') if hasattr(bars[-1], 'get') else bars[-1]['close']
            )
            if px is None or px <= 0:
                # 收盘价不可证明有效 -> fail-closed，不伪造已实现平仓。
                return None
            outcome = '超时平仓'
        if pos is None:
            return 0.0
        res_r = _final_R(pos, px, st.risk, outcome) - self.costs.cost_R(pos, px, st.risk)
        if not math.isfinite(res_r):
            return None
        return res_r

    def _record_tp1_partial(self, j: int, bar, bar_time: int):
        """记录 TP1 半仓止盈事件（market_rules 路径专用，不阻塞同棒 AI 决策）。"""
        st = self.state
        pos = st.position
        if self.ep is None or pos is None:
            return
        exit_px = float(pos.tp1_exit_px) if pos.tp1_exit_px is not None else float(pos.tp1)
        realized = round(float(pos.realized_R), 4)
        gap_fill = abs(exit_px - float(pos.tp1)) > 1e-6
        gap_tag = "（跳空开盘价成交）" if gap_fill else ""
        reason = (
            f"触及 TP1 {float(pos.tp1):.2f} 自动平半仓(50%) @ {exit_px:.2f}{gap_tag}，"
            f"已锁 {realized:+.2f}R；剩余 50% 仓位保留原止损 {float(pos.sl):.2f} 持有至 TP2 {float(pos.tp2):.2f}。"
        )
        self.ep.steps.append({
            "event": "tp1_partial",
            "bar_index": int(j),
            "t": int(bar_time),
            "bar": [float(bar["open"]), float(bar["high"]), float(bar["low"]), float(bar["close"])],
            "position": asdict(pos),
            "pending": asdict(st.pending) if st.pending is not None else None,
            "exit": exit_px,
            "tp1": float(pos.tp1),
            "tp2": float(pos.tp2),
            "sl": float(pos.sl),
            "realized_R": realized,
            "closed_pct": 50,
            "remaining_pct": 50,
            "gap_fill": gap_fill,
            "reason": reason,
        })

    def _finish_auto_exit(self, j, bar, exit_px, outcome, *, intrabar: bool = False):
        import time as _time
        st = self.state
        extra = {"exit": exit_px, "outcome": outcome,
                 "half_closed": st.position.half_closed}
        if intrabar:
            extra["intrabar"] = True
            extra["settled_at"] = int(_time.time())
        self.ep.steps.append(_snap(j, bar, st, BarDecision("auto_exit"), extra=extra))
        self._finish(outcome, exit_px=exit_px)

    def fill_live_pending(self, j: int, bar: dict) -> bool:
        """实盘盘中检测开仓挂单触价成交，并按成交后可确认行情立即检查盘中止盈止损。"""
        import time as _time
        st = self.state
        if (not self.active or self.done or self.skip_left or self.ep is None
                or st.position is not None or st.pending is None):
            return False
        if not _fill_pending(st.pending, bar):
            return False
        o = st.pending
        st.risk = abs(o.entry - o.sl)
        st.position = Position(o.side, o.entry, o.sl, o.tp1, o.tp2, initial_risk=st.risk)
        st.pending = None
        now_ts = int(_time.time())
        fill = _snap(j, bar, st, BarDecision("filled"),
                     extra={"filled_at": o.entry, "intrabar": True, "settled_at": now_ts})
        self.ep.steps.append(fill)
        done, exit_px, outcome = _entry_bar_exit(
            st.position, o, bar, int(bar["time"]), use_ticks=False, settled_at=now_ts,
            use_tick_for_same_bar=self.use_tick_for_same_bar,
        )
        if done:
            self._bars.append(_bar_record(bar))
            self._finish_auto_exit(j, bar, exit_px, outcome, intrabar=True)
        elif st.position.half_closed:
            fill["position"] = asdict(st.position)
        return True

    def check_live_exit(self, j: int, bar: dict, *, allow_exit_order: bool = True) -> bool:
        """实盘盘中检测止盈/止损/反向平仓触发，不等当前 K 线收盘。返回是否有状态变化。"""
        st = self.state
        if not self.active or self.done or self.skip_left or self.ep is None or st.position is None:
            return False
        prev_half = st.position.half_closed
        exit_order = (st.pending if (allow_exit_order and st.pending is not None
                                     and st.pending.side != st.position.side) else None)
        import time as _time
        bar_time = int(bar["time"])
        done, exit_px, outcome = _exit_hit(
            st.position, bar, bar_time, use_ticks=False,
            exit_order=exit_order, settled_at=int(_time.time()),
            use_tick_for_same_bar=self.use_tick_for_same_bar,
        )
        if done:
            st.pending = None
            self._bars.append(_bar_record(bar))
            self._finish_auto_exit(j, bar, exit_px, outcome, intrabar=True)
            return True
        if st.position.half_closed and not prev_half:
            for step in reversed(self.ep.steps):
                dec = step.get("decision") or {}
                ex = step.get("extra") or {}
                if dec.get("action") == "filled" and ex.get("intrabar") and step.get("t") == bar_time:
                    step["position"] = asdict(st.position)
                    break
            return True
        return False

    def _do_rezone(self, df, j, bar_time):
        # A 股路径含触发棒 j；原版 crypto/live 路径保持迁移前的 [j-window, j) 切片。
        new_plan, upper_band, lower_band, new_atr = _rezone(
            df.iloc[:j + 1], self.decider, j, self.atr,
            warmup_bars=self.warmup_bars,
            include_trigger=self.market_rules is not None)
        if new_plan.skip > 0:
            # 绝不把区间改写成 (0, 0)：进入跳过模式，等跳过期结束后重新规划。
            self.ep.steps.append(self._skip_event(
                j, j + 1, int(new_plan.skip), new_plan.reason, bar_time))
            if self.skip_count < C.MAX_SKIP:
                self.skip_count += 1
                self.skip_left = int(new_plan.skip)
                self.engaged = False
                return
            self._finish("多次跳过无机会")
            return
        self.plan, self.upper_band, self.lower_band, self.atr = new_plan, upper_band, lower_band, new_atr
        self.rezone_count += 1
        self.ep.steps.append({"event": "rezone", "bar_index": int(j),
                              "upper": self.plan.upper, "lower": self.plan.lower,
                              "cycle": self.plan.cycle, "reason": self.plan.reason,
                              "count": self.rezone_count, "t": bar_time,
                              "zone": self._zone_snapshot()})

    def _record_invalid_bar(self, j, bar, reason: str):
        """Record a fail-closed skip for an invalid OHLC bar without raising."""
        event = {"event": "invalid_bar", "bar_index": int(j), "reason": reason}
        try:
            raw_t = bar.get("time") if hasattr(bar, "get") else bar["time"]
        except (KeyError, TypeError, IndexError):
            raw_t = None
        t_val = _safe_finite_float(raw_t)
        if t_val is not None:
            event["t"] = int(t_val)
        self._invalid_bar_events.append(event)
        if self.ep is not None:
            self.ep.steps.append(dict(event))
        _LOG.warning("跳过无效 K 线 bar_index=%s: %s", j, reason)

    def _close_sell_blocked(self, bar) -> bool:
        """Prefer A-share close-limit-down hook; fall back to is_sell_blocked."""
        rules = self.market_rules
        if rules is None:
            return False
        hook = getattr(rules, "is_close_sell_blocked", None)
        if callable(hook):
            try:
                return bool(hook(bar)[0])
            except Exception:
                # 规则异常无法证明可卖 -> fail-closed。
                return True
        try:
            return bool(rules.is_sell_blocked(bar)[0])
        except Exception:
            return True

    # ---------- 喂一根已收盘 K 线 ----------
    def feed(self, df: pd.DataFrame, j: int, *, execution_bar=None, passive=False,
             already_filled: bool = False) -> bool:
        if self.done:
            return True
        # 跳过中：只数根数，数满就重新判
        if self.skip_left > 0:
            self.skip_left -= 1
            if self.skip_left == 0 and passive:
                self.skip_left = 1  # 恢复在线后再重新规划
            elif self.skip_left == 0:
                warmup = df.iloc[j + 1 - self.warmup_bars:j + 1].reset_index(drop=True)
                self.plan = self.decider.plan(warmup)
                self._after_plan(df, j)
            return self.done
        if not self.active:
            return self.done
        # 盘中手动挂单的首根仅用挂单后观测到的行情撮合，AI 仍看完整收盘线。
        closed_bar = df.iloc[j]
        bar = closed_bar if execution_bar is None else execution_bar
        rec_bar = closed_bar if already_filled else bar
        # 入口先校验 OHLC，再调用 _bar_record：字符串/NaN/非正价格一律 fail-closed
        # 记事件并跳过，绝不把 ValueError 抛给回测主循环。
        invalid_reason = _bar_invalid_reason(rec_bar)
        if invalid_reason is None and rec_bar is not closed_bar:
            invalid_reason = _bar_invalid_reason(closed_bar)
        if invalid_reason is None and bar is not rec_bar:
            invalid_reason = _bar_invalid_reason(bar)
        if invalid_reason is not None:
            self._last_bar_invalid = True
            self._record_invalid_bar(j, rec_bar, invalid_reason)
            return self.done
        self._last_bar_invalid = False
        bar_rec = {k: rec_bar[k] for k in ('time', 'open', 'high', 'low', 'close')}
        for opt_k in ('trade_date', 'close_time', 'limit_up', 'limit_down',
                      'high_limited', 'low_limited', 'pre_close', 'is_st',
                      'is_suspended', 'volume', 'tick_volume'):
            if opt_k in rec_bar:
                bar_rec[opt_k] = rec_bar[opt_k]
        self._bars.append(_bar_record(bar_rec))
        bar_time = int(bar["time"])
        if self.ep is None:         # 激活后的第一根：建局，画区间
            self._make_ep(j, bar_time, float(closed_bar["atr"]))
            self.ep.steps.append(self._zone_event(bar_time, bar_index=j))
        self._last_sell_block = ""
        if not passive or self.state.position or self.state.pending:
            self._process(df, j, bar, bar_time, passive=passive, already_filled=already_filled)
        if not self.done:
            self.step += 1
            if self.step >= self.max_bars:
                if self.state.position is not None:
                    blocked = False
                    if self.market_rules is not None:
                        if self.market_rules.is_locked_t1(self.state.position, bar):
                            blocked = True
                        elif self._close_sell_blocked(bar):
                            blocked = True
                    if not blocked:
                        exit_px = _positive_finite_number(closed_bar.get("close"))
                        if exit_px is None:
                            # 收盘价不可证明有效 -> 顺延，绝不计算 NaN 净值。
                            blocked = True
                    if not blocked:
                        self._finish("超时平仓", exit_px=exit_px)
                else:
                    self._finish("未成交超时")
        return self.done

    def _process(self, df, j, bar, bar_time, *, passive=False, already_filled: bool = False):
        st = self.state
        plan = self.plan
        if not self.engaged:
            if _touches_zone(bar, self.upper_band, self.lower_band):
                self.engaged = True
            else:
                # 还没碰到区间、价格已走远且无单无仓 -> 换区间
                mid = (plan.upper + plan.lower) / 2
                half_span = abs(plan.upper - plan.lower) / 2
                if abs(bar["close"] - mid) > (half_span + C.REZONE_LEAVE_ATR * self.atr) \
                        and st.pending is None and st.position is None:
                    if self.rezone_count >= C.MAX_REZONE:
                        self._finish("多次换区间未触发")
                        return
                    self._do_rezone(df, j, bar_time)
                return

        # 已碰过区间：若无单无仓且价格又走远，也让 AI 换区间
        if self.engaged and st.pending is None and st.position is None:
            mid = (plan.upper + plan.lower) / 2
            half_span = abs(plan.upper - plan.lower) / 2
            if abs(bar["close"] - mid) > (half_span + C.REZONE_LEAVE_ATR * self.atr):
                if self.rezone_count >= C.MAX_REZONE:
                    self._finish("多次换区间未成交")
                    return
                self._do_rezone(df, j, bar_time)
                self.engaged = False  # 换了新区间，重新等它被碰到
                return

        fill_step = None
        if already_filled and self.ep is not None:
            closed_bar = df.iloc[j]
            for step in reversed(self.ep.steps):
                dec = step.get("decision") or {}
                ex = step.get("extra") or {}
                if dec.get("action") == "filled" and ex.get("intrabar") and step.get("t") == bar_time:
                    step["bar_index"] = int(j)
                    step["bar"] = [float(closed_bar["open"]), float(closed_bar["high"]),
                                   float(closed_bar["low"]), float(closed_bar["close"])]
                    fill_step = step
                    break

        # 先判已有持仓是否出场（持仓本根之前已存在，本根极值可判；含反向平仓挂单）
        if st.position is not None:
            prev_half = bool(st.position.half_closed)
            exit_order = st.pending if (st.pending is not None and st.pending.side != st.position.side) else None
            if self.market_rules is not None:
                done, exit_px, outcome = self.market_rules.exit_check(
                    st.position, bar, bar_time, use_ticks=self.use_ticks, exit_order=exit_order
                )
                if not done and outcome in ("跌停无法卖出", "停牌或无成交"):
                    self._last_sell_block = outcome
                if (not prev_half and st.position.half_closed
                        and st.position.tp2 != st.position.tp1):
                    self._record_tp1_partial(j, bar, bar_time)
            else:
                done, exit_px, outcome = _exit_hit(
                    st.position, bar, bar_time, use_ticks=self.use_ticks,
                    exit_order=exit_order,
                    use_tick_for_same_bar=self.use_tick_for_same_bar,
                )
            if done:
                st.pending = None
                self._finish_auto_exit(j, df.iloc[j] if already_filled else bar, exit_px, outcome)
                return
            if already_filled:
                if fill_step is not None and st.position.half_closed:
                    fill_step["position"] = asdict(st.position)
                return

        # 再判挂单是否成交；只用成交后可确认的走势推进当根出场。
        if st.position is None and st.pending is not None:
            if self.market_rules is not None:
                fill_px = self.market_rules.fill_price(st.pending, bar)
                if fill_px is None and hasattr(self.market_rules, "is_order_gap_invalidated"):
                    # P1-8: 开盘直接跳过 TP1/止损 -> 撤单，不再等后续 K 线成交。
                    inv, inv_reason = self.market_rules.is_order_gap_invalidated(st.pending, bar)
                    if inv:
                        st.pending = None
                        self.ep.steps.append({
                            "event": "order_invalidated", "bar_index": int(j),
                            "t": bar_time, "reason": inv_reason,
                        })
                if fill_px is not None:
                    o = st.pending
                    planned_risk = abs(o.entry - o.sl)
                    real_risk = abs(fill_px - o.sl) if (
                        (o.side == "buy" and fill_px > o.sl)
                        or (o.side == "sell" and fill_px < o.sl)
                    ) else planned_risk
                    st.risk = real_risk if real_risk > 0 else planned_risk
                    td = _bar_trade_date(bar)
                    st.position = Position(o.side, float(fill_px), o.sl, o.tp1, o.tp2,
                                           initial_risk=st.risk, entry_trade_date=td)
                    st.pending = None
                    fill = _snap(j, bar, st, BarDecision("filled"), extra={"filled_at": float(fill_px)})
                    self.ep.steps.append(fill)
                    if not self.market_rules.t_plus_1:
                        done, exit_px, outcome = self.market_rules.exit_check(
                            st.position, bar, bar_time, use_ticks=self.use_ticks)
                        if st.position.half_closed and st.position.tp2 != st.position.tp1:
                            self._record_tp1_partial(j, bar, bar_time)
                        if done:
                            self._finish_auto_exit(j, bar, exit_px, outcome)
                        elif st.position.half_closed:
                            fill["position"] = asdict(st.position)
                    return
            elif _fill_pending(st.pending, bar):
                o = st.pending
                st.risk = abs(o.entry - o.sl)
                st.position = Position(o.side, o.entry, o.sl, o.tp1, o.tp2, initial_risk=st.risk)
                st.pending = None
                fill = _snap(j, bar, st, BarDecision("filled"), extra={"filled_at": o.entry})
                self.ep.steps.append(fill)
                done, exit_px, outcome = _entry_bar_exit(
                    st.position, o, bar, bar_time, use_ticks=self.use_ticks,
                    use_tick_for_same_bar=self.use_tick_for_same_bar)
                if done:
                    self._finish_auto_exit(j, bar, exit_px, outcome)
                elif st.position.half_closed:
                    # 本根没有单独的出场步，成交步保留收盘时剩半仓的状态。
                    fill["position"] = asdict(st.position)
                return

        if passive:
            # 停机时只执行已有指令，不用事后行情伪造当时的 AI 决策。
            p_extra = {'offline': True}
            if self._last_sell_block == "跌停无法卖出":
                p_extra["limit_down_locked"] = True
            self.ep.steps.append(_snap(j, bar, st, BarDecision('hold', reason='离线补算，仅执行原订单'),
                                       extra=p_extra))
            return
        # 逐根决策（基于到当前根为止的上下文）
        ctx = df.iloc[max(0, j - self.context_bars + 1):j + 1].reset_index(drop=True)
        # 决策前区间快照：抽卡/回放要能区分“决策前”和“决策后重画”的区间。
        pre_zone = self._zone_snapshot()
        dec = self.decider.decide(ctx, st)
        self.commit_decision(df, j, dec, pre_zone=pre_zone)

    def commit_decision(self, df, j, dec, *, manual=False, pre_zone=None):
        """手动和自动共用同一个动作入口。手动决策不重复撮合、计时或推进跳过期。"""
        if not self.active or self.done or self.skip_left:
            return False
        bar = df.iloc[j]
        # 行情不可证明有效时不得修改状态、不得抛异常（fail-closed）。
        # 不再依赖 market_rules：即使没有规则，坏 K 线也必须在改 st / _snap 之前拒绝。
        bar_ok = True
        try:
            int(bar["time"])
        except (KeyError, TypeError, ValueError, OverflowError):
            bar_ok = False
        if bar_ok:
            for key in ("open", "high", "low", "close"):
                try:
                    raw = bar.get(key) if hasattr(bar, "get") else bar[key]
                except (KeyError, TypeError, IndexError):
                    raw = None
                val = _safe_finite_float(raw)
                if val is None or val <= 0:
                    bar_ok = False
                    break
        if not bar_ok:
            return False
        if self.ep is None:
            self._make_ep(j, int(bar['time']), float(bar['atr']))
            self.ep.steps.append(self._zone_event(int(bar['time']), bar_index=j))
        if any(s.get('bar_index') == j and 'decision' in s for s in reversed(self.ep.steps)):
            return False
        st = self.state
        before = deepcopy(st)
        if pre_zone is None:
            pre_zone = self._zone_snapshot()
        _apply_decision(dec, st, market_rules=self.market_rules, current_bar=bar)
        # 每根用 AI 重判的支撑/阻力更新区间带（只更新显示参考，不动已有挂单/持仓）。
        self._update_zone(dec, bar)
        trace = getattr(self.decider, "last_trace", None)
        reverse_exit = (
            before.position is not None
            and dec.action in ("place_stop", "place_limit")
            and st.pending is not None
            and st.pending.side != before.position.side
            and before != st
        )
        step_extra = {
            "pre_zone": pre_zone,
            "zone": self._zone_snapshot(),
            "trace": trace, "manual": manual, "applied": before != st,
            "reverse_exit": reverse_exit,
        }
        pre_t1_locked = False
        if (self.market_rules is not None and before.position is not None
                and getattr(self.market_rules, "t_plus_1", False)):
            try:
                pre_t1_locked = bool(self.market_rules.is_locked_t1(before.position, bar))
            except Exception:
                # 规则异常无法证明已解锁 -> fail-closed 按锁仓记录。
                pre_t1_locked = True
        step_extra["pre_state"] = {
            "position": asdict(before.position) if before.position is not None else None,
            "pending": asdict(before.pending) if before.pending is not None else None,
            "t1_locked": pre_t1_locked,
            "limit_down_locked": self._last_sell_block == "跌停无法卖出",
        }
        if self._last_sell_block == "跌停无法卖出":
            step_extra["limit_down_locked"] = True
        if self.market_rules is not None:
            try:
                step_extra["t1_locked"] = bool(
                    st.position is not None
                    and self.market_rules.t_plus_1
                    and self.market_rules.is_locked_t1(st.position, bar)
                )
            except Exception:
                step_extra["t1_locked"] = bool(
                    st.position is not None and self.market_rules.t_plus_1
                )
        self.ep.steps.append(_snap(j, bar, st, dec, extra=step_extra))
        if before != st:
            self.engaged = True
            self._reviews.append((len(self._bars), self.ep.steps[-1], before, deepcopy(st)))
        return True

    def _update_zone(self, dec: "BarDecision", bar):
        """AI 每根给的 upper/lower 重判支撑阻力：更新 plan 和区间带（显示用）。
        两个价都要有效(>0)、上>下、且宽度 >= MIN_TP1_ATR*ATR 才更新；
        否则保持上一根（和开局 plan 的区间宽度下限一致，避免突然变得太窄）。
        不碰 st.pending/st.position。"""
        up, lo = dec.upper, dec.lower
        if up and lo:
            if up < lo:
                up, lo = lo, up
            if up == lo:
                return
            atr = self.atr or float(bar["atr"])
            min_width = C.MIN_TP1_ATR * atr
            if atr > 0 and (up - lo) < min_width:
                return                      # 太窄，不足 2 个 ATR -> 保持上一根
            half = C.ATR_MULT * atr
            self.plan.upper, self.plan.lower = up, lo
            self.upper_band = (up - half, up + half)
            self.lower_band = (lo - half, lo + half)

    def finish_data_end(self):
        """数据用完还没结束（回测尾部边界）。"""
        if self.done:
            return
        if self.ep is None:
            return
        if self._last_bar_invalid and self.state.position is not None:
            # 最后接收的一根 K 线是坏棒：不能倒回 _bars[-1] 用旧收盘价强平记收益。
            self._finish("数据结束未平仓(不可卖)", exit_px=None)
            return
        if self.state.position is not None and self._bars:
            last_bar = self._bars[-1]
            if self.market_rules is not None:
                try:
                    locked = self.market_rules.is_locked_t1(self.state.position, last_bar)
                except Exception:
                    # 规则异常无法证明可卖 -> fail-closed，不伪造已实现平仓。
                    locked = True
                sell_blocked = self._close_sell_blocked(last_bar)
                if locked or sell_blocked:
                    # 数据结束仍不可卖：不伪造已实现平仓，仅记录估值参考价。
                    # last_bar["close"] 可能是字符串/None/NaN/超大数，绝不能让它抛异常
                    # 或让 self.done 保持 False。
                    close_px = last_bar.get("close") if hasattr(last_bar, "get") else None
                    close_f = _safe_finite_float(close_px)
                    if close_f is not None and close_f > 0:
                        note = f"未平仓估值参考价={close_f:.2f}"
                        self.ep.review = f"{self.ep.review}\n{note}" if self.ep.review else note
                    self._finish("数据结束未平仓(不可卖)", exit_px=None)
                    return
            close_f = _safe_finite_float(
                last_bar.get("close") if hasattr(last_bar, "get") else last_bar["close"]
            )
            if close_f is None or close_f <= 0:
                # 收盘价不可证明有效 -> fail-closed，绝不计算 NaN net_R。
                self._finish("数据结束未平仓(不可卖)", exit_px=None)
                return
            self._finish("数据结束平仓", exit_px=close_f)
        else:
            self._finish("未成交超时")


def run_episode(df: pd.DataFrame, decider: Decider, episode_id: str,
                rng: random.Random, train_only=True, start_index: int | None = None,
                *, costs: ExecutionCosts | None = None, market_rules=None,
                on_step=None, stop_check=None, run_cfg: dict | None = None) -> Episode:
    """回测一局：用 EpisodeRunner 逐根喂历史 K 线（与实盘同一套逻辑）。

    可选回调：
    - on_step(info: dict): 开局 plan 后及每根 K 线处理后回调，用于实时训练进度展示。
    - stop_check() -> bool: 若返回 True，在下一根 K 线前抛出 InterruptedError 中止本局。
    """
    cfg = dict(run_cfg) if isinstance(run_cfg, dict) else {}
    r = EpisodeRunner(decider, episode_id, costs=costs, market_rules=market_rules,
                      run_cfg=cfg)
    i0 = (start_index if start_index is not None
          else pick_start(df, rng, train_only,
                          warmup_bars=r.warmup_bars, max_bars=r.max_bars))

    def _emit(event: str, bar_idx: int, new_steps: list[dict]) -> None:
        if on_step is None:
            return
        try:
            on_step({
                "event": event,
                "bar_index": int(bar_idx),
                # 当前已观察到的真实 K 线索引（plan 事件为开局前最后一根）。
                "observed_bar_index": int(bar_idx),
                "step_num": int(r.step),
                "max_bars": int(r.max_bars),
                "engaged": bool(r.engaged),
                "skip_left": int(r.skip_left),
                "done": bool(r.done),
                "cycle": r.plan.cycle if r.plan is not None else "",
                "upper": float(r.plan.upper) if r.plan is not None else None,
                "lower": float(r.plan.lower) if r.plan is not None else None,
                "zone_plan_reason": r.plan.reason if r.plan is not None else "",
                "atr": float(r.atr) if r.atr else None,
                "position": asdict(r.state.position) if r.state.position is not None else None,
                "pending": asdict(r.state.pending) if r.state.pending is not None else None,
                "steps": list(r.ep.steps) if r.ep is not None else [],
                "new_steps": list(new_steps),
                "outcome": r.ep.outcome if r.ep is not None else "",
                "terminal_status": (r.ep.terminal_status
                                    if r.ep is not None else ""),
                "net_R": r.ep.net_R if r.ep is not None else None,
                "gross_R": r.ep.gross_R if r.ep is not None else None,
                "cost_R": r.ep.cost_R if r.ep is not None else None,
            })
        except Exception:
            pass

    if stop_check is not None and stop_check():
        raise InterruptedError("training stop requested")
    r.begin(df, i0 - 1)
    _emit("plan", max(0, i0 - 1), list(r.ep.steps) if r.ep is not None else [])
    j = i0
    while not r.done and j < len(df):
        if stop_check is not None and stop_check():
            raise InterruptedError("training stop requested")
        prev_len = len(r.ep.steps) if r.ep is not None else 0
        r.feed(df, j)
        new_steps = list(r.ep.steps[prev_len:]) if r.ep is not None else []
        _emit("step" if new_steps else "bar", j, new_steps)
        j += 1
    r.finish_data_end()
    if r.ep is None:                 # 极端边界：一直在跳过直到数据尽头
        row = df.iloc[min(i0, len(df) - 1)]
        r._make_ep(i0, int(row["time"]), float(row["atr"]))
        r._finish("多次跳过无机会")
    _emit("done", min(max(0, j - 1), len(df) - 1), [])
    return r.ep


def _rezone(df, decider, j, prev_atr, *, warmup_bars: int | None = None,
            include_trigger: bool = False):
    """价格走远时让 AI 重新给上下价。

    ``include_trigger=True``（A 股）用 [j-window+1, j] 含触发棒；默认 False
    保持原版 crypto/live 的 [j-window, j) 切片，行为 100% 不变。
    """
    window = int(C.WARMUP_BARS if warmup_bars is None else warmup_bars)
    if include_trigger:
        # A 股：触发重规划的这一根已收盘，必须包含进 warmup。
        recent = df.iloc[max(0, j + 1 - window):j + 1].reset_index(drop=True)
    else:
        # 原版 crypto/live：严格恢复历史切片（不含触发棒 j），保证行为 100% 一致。
        recent = df.iloc[max(0, j - window):j].reset_index(drop=True)
    new_plan = decider.plan(recent)
    try:
        atr_val = float(df["atr"].iloc[j])
    except (KeyError, TypeError, ValueError, IndexError):
        atr_val = float("nan")
    new_atr = atr_val if math.isfinite(atr_val) and atr_val > 0 else prev_atr
    half = C.ATR_MULT * new_atr
    upper_band = (new_plan.upper - half, new_plan.upper + half)
    lower_band = (new_plan.lower - half, new_plan.lower + half)
    return new_plan, upper_band, lower_band, new_atr


def _bar_trade_date(bar) -> int | None:
    try:
        if "trade_date" not in bar:
            return None
        val = bar["trade_date"]
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return None
        return int(val)
    except (TypeError, ValueError):
        return None


_BAR_META_KEYS = (
    "trade_date", "close_time", "limit_up", "limit_down", "high_limited",
    "low_limited", "pre_close", "is_st", "is_suspended", "volume", "tick_volume",
)


def _bar_record(bar) -> dict:
    """Snapshot one bar for review/passive paths, keeping A-share rule metadata."""
    rec: dict = {}
    for key in ("time", "open", "high", "low", "close"):
        val = bar[key]
        rec[key] = int(val) if key == "time" else float(val)
    for opt in _BAR_META_KEYS:
        try:
            if opt not in bar:
                continue
            val = bar[opt]
        except (TypeError, KeyError):
            continue
        # 缺失值也必须保留：下游 AShareRules 靠 volume=None 判不可成交（fail-closed）。
        rec[opt] = val
    return rec


def _round_ashare_order(side: str, entry: float, sl: float,
                        tp1: float, tp2: float):
    """A 股：enforce 后按 0.01 取整并复验，必要时在 tick 档位内微调止损。

    返回 (sl, entry, tp1, tp2)；找不到满足 sl>0、sl<entry<tp1<=tp2 且
    盈亏比仍在 [RR_MIN, RR_MAX] 的档位时返回 None（调用方拒单）。
    """
    from ashare.calendar import round_price
    from . import rules as _rules

    try:
        e = round_price(entry)
        s = round_price(sl)
        t1 = round_price(tp1)
        t2 = round_price(tp2)
    except (TypeError, ValueError, OverflowError):
        return None
    if not all(math.isfinite(v) for v in (e, s, t1, t2)):
        return None
    tick = 0.01
    # 最多 20 个 tick 的搜索：只微调止损，不移动 entry/tp1/tp2。
    for _ in range(20):
        if not (s > 0.0 and s < e < t1 <= t2):
            return None
        risk = abs(e - s)
        if risk <= 0.0:
            return None
        rr = abs(t1 - e) / risk
        if _rules.RR_MIN - 1e-9 <= rr <= _rules.RR_MAX + 1e-9:
            return s, e, t1, t2
        if side == "buy":
            s = round_price(s + tick) if rr < _rules.RR_MIN else round_price(s - tick)
        else:
            s = round_price(s - tick) if rr < _rules.RR_MIN else round_price(s + tick)
    return None


def _apply_decision(dec: BarDecision, state: EpisodeState, *, market_rules=None,
                    current_bar=None):
    from . import rules
    a = dec.action
    if a in ("place_stop", "place_limit") and state.position is None:
        if market_rules is not None:
            try:
                allowed = bool(market_rules.can_open(dec.side))
            except Exception:
                # 规则异常无法证明允许开仓 -> fail-closed 直接阻断，绝不下单。
                allowed = False
            if not allowed:
                dec.reason = "A股现货仅支持做多，禁止做空开仓。" + (dec.reason or "")
                return
        if market_rules is not None and current_bar is not None:
            # 无法证明行情有效/交易日合法时绝不下单（fail-closed）。
            from .ashare_rules import _ohlc_invalid, _valid_trade_date

            bar_ok = True
            for key in ("open", "high", "low", "close"):
                try:
                    raw = current_bar.get(key) if hasattr(current_bar, "get") else current_bar[key]
                except (KeyError, TypeError, IndexError):
                    raw = None
                val = _safe_finite_float(raw)
                if val is None or val <= 0:
                    bar_ok = False
                    break
            if not bar_ok or _ohlc_invalid(current_bar):
                dec.reason = "行情OHLC无效，拒绝开仓。" + (dec.reason or "")
                return
            if getattr(market_rules, "t_plus_1", False):
                try:
                    raw_td = current_bar.get("trade_date") if hasattr(current_bar, "get") else None
                except (KeyError, TypeError, IndexError):
                    raw_td = None
                if _valid_trade_date(raw_td) is None:
                    dec.reason = "缺合法交易日，拒绝开仓。" + (dec.reason or "")
                    return
        if market_rules is None and current_bar is not None:
            # 即使没有 A 股规则，只要 K 线明确带 trade_date 列，非法交易日也必须拒绝下单；
            # 完全不带该列的历史 crypto K 线不受影响（保持 100% 兼容）。
            try:
                has_trade_date = "trade_date" in current_bar
            except TypeError:
                has_trade_date = False
            if has_trade_date:
                # 只在真的需要校验交易日时才 import，避免无 trade_date 的热路径开销。
                from .ashare_rules import _valid_trade_date

                try:
                    raw_td = (current_bar.get("trade_date")
                              if hasattr(current_bar, "get") else current_bar["trade_date"])
                except (KeyError, TypeError, IndexError):
                    raw_td = None
                if _valid_trade_date(raw_td) is None:
                    dec.reason = "缺合法交易日，拒绝开仓。" + (dec.reason or "")
                    return
        try:
            sl, tp1, tp2 = rules.enforce(dec.side, dec.entry, dec.sl, dec.tp1, dec.tp2)
        except rules.RuleError:
            return  # 非法下单 -> 当作不动
        if market_rules is not None:
            # A 股真实报价必须落在 0.01 元档位；取整后再复验结构与最小 RR。
            rounded = _round_ashare_order(dec.side, dec.entry, sl, tp1, tp2)
            if rounded is None:
                dec.reason = ("A股规则修正后入场/止损/止盈价位无法按0.01取整并通过"
                              "最小盈亏比复验，拒绝下单。") + (dec.reason or "")
                return
            sl, entry, tp1, tp2 = rounded
        else:
            # enforce 可能为了修正盈亏比把止损拉到 <=0（例如 entry=100, sl=97,
            # tp1=300 会得到 sl=-33.33）。此类负/非有限止损绝不能进入挂单。
            if _positive_finite_number(sl) is None:
                dec.reason = "规则修正后止损价非正/非有限，拒绝下单。" + (dec.reason or "")
                return
            entry = dec.entry
        dec.entry, dec.sl, dec.tp1, dec.tp2 = entry, sl, tp1, tp2  # 回写修正后的值
        kind = "stop" if a == "place_stop" else "limit"
        state.pending = Order(kind, dec.side, entry, sl, tp1, tp2)
    elif a in ("place_stop", "place_limit") and state.position is not None:
        p = state.position
        if market_rules is None and current_bar is not None:
            # 与开仓支路一致：无 A 股规则但 K 线明确带 trade_date 时，
            # 非法交易日必须拒绝挂反向平仓单（fail-closed）。
            try:
                has_trade_date = "trade_date" in current_bar
            except TypeError:
                has_trade_date = False
            if has_trade_date:
                # 无 trade_date 的历史 crypto K 线不触发 ashare_rules 热路径 import。
                from .ashare_rules import _valid_trade_date

                try:
                    raw_td = (current_bar.get("trade_date")
                              if hasattr(current_bar, "get") else current_bar["trade_date"])
                except (KeyError, TypeError, IndexError):
                    raw_td = None
                if _valid_trade_date(raw_td) is None:
                    dec.reason = "缺合法交易日，拒绝挂反向平仓单。" + (dec.reason or "")
                    return
        if market_rules is not None and current_bar is not None and getattr(market_rules, "t_plus_1", False):
            try:
                locked = market_rules.is_locked_t1(p, current_bar)
            except Exception:
                # 无法证明 T+1 已解锁 -> fail-closed 继续锁仓。
                locked = True
            if locked:
                # P0-3: T+1 锁仓期连反向卖出平仓单都不能挂。
                dec.reason = "T+1锁仓期不可挂卖出平仓单。" + (dec.reason or "")
                return
        if dec.side not in ("buy", "sell") or dec.side == p.side:
            return  # 持仓同向不加仓 -> 当作不动
        if not math.isfinite(dec.entry) or dec.entry <= 0:
            return
        kind = "stop" if a == "place_stop" else "limit"
        # 持仓期间收到反向单：转为平仓触发单，触发后直接平仓结束本局，不反手开新仓。
        state.pending = Order(kind, dec.side, dec.entry, 0.0, 0.0, 0.0)
        dec.sl = dec.tp1 = dec.tp2 = 0.0
        tag = f"反向{'突破' if kind == 'stop' else '限价'}单转为平仓触发 @ {dec.entry:g}（仅平仓，不反手开仓）。"
        dec.reason = tag + dec.reason
    elif a == "cancel":
        state.pending = None
    elif a == "modify":
        # 不再调用开仓的盈亏比修正，否则延伸 TP1 会连带移动止损。
        p = state.position
        requested = {'tp1': dec.tp1, 'tp2': dec.tp2}
        notes = []
        if p and dec.sl and dec.sl != p.sl:
            notes.append('止损已锁定')
        # 快照和经验卡只记录实际变更；模型原始请求另存在 trace 中。
        dec.entry = dec.sl = dec.tp1 = dec.tp2 = 0.0
        if p is None:
            dec.reason = '未持仓，不能延伸止盈。' + dec.reason
            return
        dec.side = p.side
        direction = 1 if p.side == 'buy' else -1
        # 先处理远端，允许一次将两个目标一起外移，但不自动移动未指定的目标。
        for field in ('tp2', 'tp1'):
            price = requested[field]
            old = getattr(p, field)
            if not price or price == old:
                continue
            label = field.upper()
            if field == 'tp1' and p.half_closed:
                notes.append('TP1 已触发')
            elif not math.isfinite(price) or price <= 0 or direction * (price - old) <= 0:
                notes.append(f'{label} 只能向盈利方向延伸')
            elif field == 'tp1' and direction * (price - p.tp2) > 0:
                notes.append('TP1 不可越过 TP2')
            else:
                setattr(p, field, price)
                setattr(dec, field, price)
                notes.append(f'{label} {old} → {price}')
        dec.reason = ('；'.join(notes) or '未提供更远的止盈目标') + '。' + dec.reason
    # close / hold: close 的即时平仓先不支持（用 auto_exit 出场），hold 不动


def _final_R(pos: Position, exit_px: float, risk: float, outcome: str) -> float:
    """总 R。半仓口径：
    - 未平半仓就止损/保本出场：全仓按 exit_px 算。
    - 已平半仓（tp1 命中）：realized_R(0.5*rr1) + 剩半仓 0.5 * 剩仓 R。
    """
    if risk <= 0:
        return 0.0

    def leg_R(px):
        if pos.side == "buy":
            return (px - pos.entry) / risk
        return (pos.entry - px) / risk

    if not pos.half_closed:
        return leg_R(exit_px)
    # 已平半仓：前半仓已记 realized_R；剩半仓按 exit_px
    return pos.realized_R + 0.5 * leg_R(exit_px)


def _snap(j, bar, state, dec: BarDecision, extra=None):
    e = extra or {}
    e.setdefault("cards_used", [])
    return {
        "bar_index": int(j),
        "t": int(bar["time"]),
        "bar": [float(bar["open"]), float(bar["high"]), float(bar["low"]), float(bar["close"])],
        "pending": asdict(state.pending) if state.pending else None,
        "position": asdict(state.position) if state.position else None,
        "decision": asdict(dec),
        "extra": e,
    }
