"""A 股主板现货执行规则与交易成本模型。

规则要点：
- 仅做多（long_only=True），禁止融券/做空开仓
- T+1 交收：买入当日（trade_date <= entry_trade_date）禁止任何平仓（止损/TP1/TP2/反向平仓/超时）
- 涨跌停与停牌检查：一字涨停或成交价超涨停禁止买入；一字跌停或停牌无成交禁止卖出
- 隔夜/开盘跳空按真实开盘价成交（更差止损或更优止盈）
- 非对称交易成本：买入佣金+过户费+滑点；卖出佣金+印花税+过户费+滑点
"""
from __future__ import annotations

import math
from datetime import date as _date
from dataclasses import asdict, dataclass
from typing import Any


def _has_field(bar: Any, key: str) -> bool:
    try:
        return key in bar
    except TypeError:
        return False


def _get_field(bar: Any, key: str, default=None):
    if not _has_field(bar, key):
        return default
    return bar[key]


def _get_float(bar: Any, key: str) -> float | None:
    val = _get_field(bar, key, None)
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _get_int(bar: Any, key: str) -> int | None:
    f = _get_float(bar, key)
    return int(f) if f is not None else None


def _valid_trade_date(val: Any) -> int | None:
    """严格解析真实的 YYYYMMDD 交易日；0/NaN/非法日历日一律返回 None。"""
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f) or f != int(f):
        return None
    d = int(f)
    if not (19900101 <= d <= 21001231):
        return None
    y, m, dd = d // 10000, (d // 100) % 100, d % 100
    if not (1990 <= y <= 2100):
        return None
    try:
        _date(y, m, dd)
    except ValueError:
        return None
    return d


@dataclass(frozen=True)
class AShareCosts:
    """A 股主板现货交易成本（单位：bp = 0.01%）。"""
    buy_commission: float = 2.5
    sell_commission: float = 2.5
    sell_stamp_duty: float = 5.0
    transfer_fee: float = 0.1
    slippage: float = 5.0

    def __post_init__(self):
        if any(not math.isfinite(x) or x < 0 for x in asdict(self).values()):
            raise ValueError("A股交易成本必须为有限非负基点数")

    @property
    def buy_rate(self) -> float:
        return (self.buy_commission + self.transfer_fee + self.slippage) / 10000.0

    @property
    def sell_rate(self) -> float:
        return (self.sell_commission + self.sell_stamp_duty + self.transfer_fee + self.slippage) / 10000.0

    def cost_R(self, pos, exit_px: float, risk: float) -> float:
        """按非对称费率计算整笔交易成本折算的 R 值。"""
        if risk <= 0:
            return 0.0
        buy_cost = float(pos.entry) * self.buy_rate
        if pos.half_closed:
            # 半仓成本必须按 TP1 的实际成交价，而不是计划价（跳空时两者不同）。
            tp1_px = getattr(pos, "tp1_exit_px", None)
            tp1_px = float(tp1_px) if tp1_px is not None else float(pos.tp1)
            sell_notional = 0.5 * tp1_px + 0.5 * float(exit_px)
        else:
            sell_notional = float(exit_px)
        sell_cost = sell_notional * self.sell_rate
        return (buy_cost + sell_cost) / float(risk)


def _is_suspended_or_no_vol(bar: Any) -> bool:
    if _has_field(bar, "is_suspended"):
        susp = _get_field(bar, "is_suspended", False)
        if susp is not None:
            try:
                if not (isinstance(susp, float) and math.isnan(susp)) and bool(susp):
                    return True
            except (TypeError, ValueError):
                pass
    for col in ("volume", "tick_volume"):
        if _has_field(bar, col):
            raw = _get_field(bar, col, None)
            if raw is None:
                # 有量能列但缺值视同 NaN -> 不可成交（fail-closed）。
                return True
            try:
                v = float(raw)
            except (TypeError, ValueError):
                return True
            if not math.isfinite(v) or v <= 0:
                return True
    return False


def _ohlc_invalid(bar: Any) -> bool:
    """A 股撮合必须有完整且为正的 OHLC，缺失/NaN 一律 fail-closed。"""
    for col in ("open", "high", "low", "close"):
        v = _get_float(bar, col)
        if v is None or v <= 0:
            return True
    return False


def _get_limit_up(bar: Any) -> float | None:
    for key in ("limit_up", "high_limited"):
        val = _get_float(bar, key)
        if val is not None and val > 0:
            return val
    return None


def _get_limit_down(bar: Any) -> float | None:
    for key in ("limit_down", "low_limited"):
        val = _get_float(bar, key)
        if val is not None and val > 0:
            return val
    return None


def _flat_ohlc(bar: Any) -> tuple[bool, float | None, float | None]:
    """平价一字板（open==high==low==close）判定；返回 (是否平价, 收盘价, 昨收)。"""
    bar_open = _get_float(bar, "open")
    bar_high = _get_float(bar, "high")
    bar_low = _get_float(bar, "low")
    bar_close = _get_float(bar, "close")
    if not all(v is not None for v in (bar_open, bar_high, bar_low, bar_close)):
        return False, bar_close, _get_float(bar, "pre_close")
    flat = (
        abs(bar_open - bar_high) < 1e-6
        and abs(bar_high - bar_low) < 1e-6
        and abs(bar_low - bar_close) < 1e-6
    )
    return flat, bar_close, _get_float(bar, "pre_close")


def _st_flag(bar: Any) -> bool | None:
    """三态解析 ST 标记：True=ST，False=确认非 ST，None=未知/缺值。

    平价板缺涨跌停价时，未知 ST 状态必须按 5% 更保守的阈值 fail-closed，
    不能当成普通主板 10% 放行。
    """
    raw = _get_field(bar, "is_st", None)
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, float) and math.isnan(raw):
        return None
    if isinstance(raw, str):
        text = raw.strip().lower()
        if text in ("1", "1.0", "true", "yes", "y", "t"):
            return True
        if text in ("0", "0.0", "false", "no", "n", "f"):
            return False
        return None
    try:
        st_val = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(st_val):
        return None
    return st_val != 0.0


def _is_st_bar(bar: Any) -> bool:
    """兼容旧调用：未知 ST 状态按非 ST 返回（阈值判断请用 _st_flag）。"""
    return _st_flag(bar) is True


class AShareRules:
    """A 股主板现货撮合与风控规则适配器。"""
    long_only: bool = True
    t_plus_1: bool = True
    limit_check: bool = True
    gap_open_fill: bool = True
    # 跳空开盘成交后的实际 TP1 盈亏比下限：低于该值说明挂单已被跳空毁掉，
    # 不再按更差的跳空价开仓（真实执行与反事实共用同一条规则）。
    min_gap_fill_rr: float = 0.5

    def __init__(self, *, min_gap_fill_rr: float = 0.5):
        try:
            rr = float(min_gap_fill_rr)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("min_gap_fill_rr 必须为有限非负数") from exc
        if not math.isfinite(rr) or rr < 0:
            raise ValueError("min_gap_fill_rr 必须为有限非负数")
        self.min_gap_fill_rr = rr

    def _gap_invalidation_reason(self, order, bar_open: float) -> str:
        """开盘跳空后挂单是否已失去风控意义；返回撤单原因，空串表示仍有效。

        统一真实执行（_process）与反事实（_passive_R）的失效口径，避免两套规则。
        """
        if order is None:
            return ""
        try:
            kind = order.kind
            entry = float(order.entry)
            sl = float(order.sl)
            tp1 = float(order.tp1)
        except (AttributeError, TypeError, ValueError):
            return ""
        if kind == "stop" and bar_open >= entry:
            if tp1 > 0 and bar_open >= tp1:
                return "开盘跳空越过TP1，挂单失效撤单"
            if bar_open > entry and sl > 0 and tp1 > 0:
                risk = bar_open - sl
                reward = tp1 - bar_open
                if risk <= 0 or (reward / risk) < float(self.min_gap_fill_rr):
                    actual_rr = (reward / risk) if risk > 0 else 0.0
                    return (f"开盘跳空后实际TP1盈亏比({actual_rr:.2f})"
                            f"低于风控下限({self.min_gap_fill_rr:g})，挂单失效撤单")
        if kind == "limit" and bar_open <= entry:
            if sl > 0 and bar_open <= sl:
                return "开盘跳空跌破止损，挂单失效撤单"
        return ""

    def can_open(self, side: str) -> bool:
        return side == "buy"

    def is_locked_t1(self, pos, bar: Any) -> bool:
        entry_td = _valid_trade_date(getattr(pos, "entry_trade_date", None))
        if entry_td is None:
            # 未知/非法买入交易日无法证明 T+1 已解锁 -> fail-closed 继续锁仓。
            return True
        bar_td = _valid_trade_date(_get_field(bar, "trade_date", None))
        if bar_td is None:
            # 缺/非法交易日无法证明已解锁 -> fail-closed 继续锁仓。
            return True
        return bar_td <= entry_td

    def is_buy_blocked(self, order, bar: Any) -> tuple[bool, str]:
        if _ohlc_invalid(bar):
            return True, "行情缺失或无有效价格"
        if _is_suspended_or_no_vol(bar):
            return True, "停牌或无成交"
        if self.t_plus_1:
            # 没有交易日就无法在成交时记录 T+1 买入日 -> fail-closed 拒绝买入。
            if _valid_trade_date(_get_field(bar, "trade_date", None)) is None:
                return True, "缺交易日无法记录T+1买入日"
        if not self.limit_check:
            return False, ""
        hi_lim = _get_limit_up(bar)
        if hi_lim is not None:
            bar_open = _get_float(bar, "open")
            bar_low = _get_float(bar, "low")
            if bar_open is not None and bar_low is not None:
                if bar_open >= hi_lim - 1e-6 and bar_low >= hi_lim - 1e-6:
                    return True, "一字涨停无法买入"
            if float(order.entry) > hi_lim + 1e-6:
                return True, "挂单价超过涨停价"
        else:
            # 平价一字板 + 缺涨停价 + 缺昨收：无法证明不是一字涨停，fail-closed。
            bar_open = _get_float(bar, "open")
            bar_high = _get_float(bar, "high")
            bar_low = _get_float(bar, "low")
            bar_close = _get_float(bar, "close")
            if all(v is not None for v in (bar_open, bar_high, bar_low, bar_close)):
                flat = (
                    abs(bar_open - bar_high) < 1e-6
                    and abs(bar_high - bar_low) < 1e-6
                    and abs(bar_low - bar_close) < 1e-6
                )
                pre_close = _get_float(bar, "pre_close")
                if flat:
                    if pre_close is None or pre_close <= 0.0:
                        return True, "平价一字板且缺涨停价/昨收，无法证明可买入"
                    # 有昨收也不代表安全：平价且接近涨停价仍是买不进的一字板。
                    # ST 主板 5% 涨停、普通主板 10% 涨停，统一留 0.5% 容差。
                    gain = bar_close / pre_close - 1.0
                    # is_st 未知时按 ST 5% 保守判定，绝不把未知状态当普通股放行。
                    threshold = 0.095 if _st_flag(bar) is False else 0.045
                    if gain >= threshold - 1e-9:
                        return True, "疑似一字涨停无法买入"
        return False, ""

    def is_sell_blocked(self, bar: Any) -> tuple[bool, str]:
        if _ohlc_invalid(bar):
            return True, "行情缺失或无有效价格"
        if _is_suspended_or_no_vol(bar):
            return True, "停牌或无成交"
        if not self.limit_check:
            return False, ""
        lo_lim = _get_limit_down(bar)
        if lo_lim is not None:
            bar_open = _get_float(bar, "open")
            bar_high = _get_float(bar, "high")
            if bar_open is not None and bar_high is not None:
                if bar_open <= lo_lim + 1e-6 and bar_high <= lo_lim + 1e-6:
                    return True, "跌停无法卖出"
        else:
            # 缺跌停价时与买入平价一字板对称 fail-closed：平价且无昨收无法证明
            # 不是一字跌停；有昨收则按 -9.5%/-4.5%(ST) 阈值判断。
            flat, bar_close, pre_close = _flat_ohlc(bar)
            if flat:
                if pre_close is None or pre_close <= 0.0:
                    return True, "平价一字板且缺跌停价/昨收，无法证明可卖出"
                gain = bar_close / pre_close - 1.0
                # 已知非 ST 用 -9.5%；ST 或未知状态都按 -4.5% 保守拦截。
                threshold = 0.095 if _st_flag(bar) is False else 0.045
                if gain <= -(threshold - 1e-9):
                    return True, "疑似一字跌停无法卖出"
        return False, ""

    def is_close_sell_blocked(self, bar: Any) -> tuple[bool, str]:
        """收盘时刻是否无法卖出（跌停封死/停牌/行情无效）。

        与 ``is_sell_blocked`` 的区别：只要收盘价已经贴住跌停价，即使盘中曾打开，
        收盘集合竞价也无法按当前收盘价卖出，应顺延到下一可成交 K 线。
        """
        blocked, _reason = self.is_sell_blocked(bar)
        if blocked:
            return True, "收盘跌停无法卖出"
        lo_lim = _get_limit_down(bar)
        close_px = _get_float(bar, "close")
        if lo_lim is not None and close_px is not None and close_px <= lo_lim + 1e-6:
            return True, "收盘跌停无法卖出"
        return False, ""

    def fill_price(self, order, bar: Any) -> float | None:
        if not self.can_open(order.side):
            return None
        blocked, _ = self.is_buy_blocked(order, bar)
        if blocked:
            return None
        bar_open = float(bar["open"])
        bar_high = float(bar["high"])
        bar_low = float(bar["low"])
        entry = float(order.entry)
        if order.kind == "stop":
            if bar_open >= entry:
                fill = bar_open
            elif bar_high >= entry:
                fill = entry
            else:
                return None
        elif order.kind == "limit":
            if bar_open <= entry:
                fill = bar_open
            elif bar_low <= entry:
                fill = entry
            else:
                return None
        else:
            return None
        # 跳空越过结构位 / 跳空成交后 TP1 实际盈亏比低于风控下限：
        # 开仓即失效，不按更差价格成交（与 is_order_gap_invalidated 同一口径）。
        if self._gap_invalidation_reason(order, bar_open):
            return None
        # 非法挂单（entry 已在 TP1 之上/止损之下）即使盘中成交也不接受。
        if order.kind == "stop" and order.tp1 > 0 and fill >= float(order.tp1):
            return None
        if order.kind == "limit" and order.sl > 0 and fill <= float(order.sl):
            return None
        if self.limit_check:
            hi_lim = _get_limit_up(bar)
            if hi_lim is not None and fill > hi_lim + 1e-6:
                return None
        return float(fill)

    def is_order_gap_invalidated(self, order, bar: Any) -> tuple[bool, str]:
        """开盘跳空直接越过 TP1/止损时，挂单已失去风控意义 -> 撤单失效。"""
        if order is None or not self.can_open(order.side) or _ohlc_invalid(bar):
            return False, ""
        if _is_suspended_or_no_vol(bar):
            return False, ""
        bar_open = float(bar["open"])
        reason = self._gap_invalidation_reason(order, bar_open)
        if reason:
            return True, reason
        return False, ""

    def exit_check(self, pos, bar: Any, bar_time: int, *, exit_order=None,
                   use_ticks: bool = False, settled_at: int | None = None) -> tuple[bool, float | None, str]:
        from .engine import _do_half_tp1

        if self.t_plus_1 and self.is_locked_t1(pos, bar):
            return False, None, "T+1锁仓"
        sell_blocked, sell_reason = self.is_sell_blocked(bar)
        if sell_blocked:
            return False, None, sell_reason

        bar_open = float(bar["open"])
        bar_high = float(bar["high"])
        bar_low = float(bar["low"])

        sl_px = float(pos.sl)
        sl_outcome = "止损"
        rev_target_px: float | None = None

        # A股仅做多：只允许 sell 方向反向平仓挂单
        if exit_order is not None and pos.side == "buy" and exit_order.side == "sell":
            rev_entry = float(exit_order.entry)
            if exit_order.kind == "stop":
                # 卖出突破止损：开盘若已跌破触发价，按开盘价成交；否则按触发价
                rev_px = min(rev_entry, bar_open) if self.gap_open_fill else rev_entry
                if rev_px > pos.sl:
                    sl_px, sl_outcome = rev_px, "反向平仓"
            elif exit_order.kind == "limit":
                rev_target_px = rev_entry

        rev_before_tp1 = (rev_target_px is not None and rev_target_px <= pos.tp1)

        # 1) 开盘/隔夜跳空检查
        if self.gap_open_fill:
            if bar_open <= sl_px:
                return True, bar_open, ("隔夜跳空止损" if bar_open < pos.sl else sl_outcome)
            if not pos.half_closed and rev_before_tp1 and bar_open >= rev_target_px:
                return True, bar_open, "反向平仓"
            if not pos.half_closed and bar_open >= pos.tp1:
                _do_half_tp1(pos, bar_time=bar_time, settled_at=settled_at, exit_px=bar_open)
                # 同一根开盘已越过 TP1：剩半仓若开盘也已满足目标，立即按开盘价出场。
                # 跳空时同一根 K 线的盘中低点发生在成交之后，绝不能回头再判 SL。
                if pos.tp2 == pos.tp1:
                    return True, bar_open, "跳空止盈"
                rem_px, rem_outcome = float(pos.tp2), "跳空止盈"
                if rev_target_px is not None and rev_target_px <= pos.tp2:
                    rem_px, rem_outcome = float(rev_target_px), "反向平仓"
                if bar_open >= rem_px:
                    return True, bar_open, rem_outcome
            elif pos.half_closed:
                tp_px, tp_outcome = float(pos.tp2), "跳空止盈"
                if rev_target_px is not None and rev_target_px <= pos.tp2:
                    tp_px, tp_outcome = float(rev_target_px), "反向平仓"
                if bar_open >= tp_px:
                    return True, bar_open, tp_outcome

        # 2) 盘中极值检查（同根保守止损优先）
        if not pos.half_closed:
            hit_sl = bar_low <= sl_px
            if rev_before_tp1:
                hit_rev = bar_high >= rev_target_px
                if hit_sl:
                    return True, sl_px, sl_outcome
                if hit_rev:
                    return True, rev_target_px, "反向平仓"
                return False, None, ""
            hit_tp1 = bar_high >= pos.tp1
            if hit_sl:
                return True, sl_px, sl_outcome
            if hit_tp1:
                _do_half_tp1(pos, bar_time=bar_time, settled_at=settled_at)
            else:
                return False, None, ""

        # 已平半仓（或本根开盘/盘中刚平 TP1）
        if pos.tp2 == pos.tp1:
            return True, float(pos.tp2), "止盈"

        tp_px, tp_outcome = float(pos.tp2), "止盈"
        if rev_target_px is not None and rev_target_px <= pos.tp2:
            tp_px, tp_outcome = rev_target_px, "反向平仓"

        hit_sl = bar_low <= sl_px
        hit_tp = bar_high >= tp_px
        if hit_sl:
            return True, sl_px, sl_outcome
        if hit_tp:
            return True, tp_px, tp_outcome
        return False, None, ""
