"""A 股主板提示词组装（零泄露：严禁出现股票代码、股票名称、真实日历日期）。

特点：
- 仅做多（Long-Only）、T+1 交收、±10% 涨跌停与停牌、隔夜跳空、非对称印花税与佣金
- 60m 主图 + 1d 日线双周期共振
- 所有 K 线统一使用相对日期+时段标签（如 D-10 10:30 .. D0 15:00）
- 最新 60m K 线固定放在 user 提示词最底部，保证模型注意力最高
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd

from .config import CONTEXT_BARS, CYCLES, HIGH_CONTEXT_BARS, SEED_DIR, SELECTION_REGIMES
from .calendar import format_relative_labels

SEED_ORDER = [
    "00_A股人设与思维.txt",
    "01_A股逐棒检查单.txt",
    "02_EMA20与日线共振.txt",
    "cycle_极速上涨.txt",
    "cycle_极速下跌.txt",
    "cycle_上涨通道.txt",
    "cycle_下跌通道.txt",
    "cycle_震荡区间.txt",
]


def fmt_vol(v: Any) -> str:
    """紧凑格式化成交量，避免极值破坏排版。"""
    if v is None or pd.isna(v):
        return "-"
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "-"
    if not math.isfinite(x):
        return "-"
    ax = abs(x)
    if ax == 0:
        return "0"
    if ax >= 10000:
        return f"{x / 10000:.1f}w"
    if ax >= 10:
        return f"{x:.0f}"
    if ax >= 0.01:
        return f"{x:.2f}".rstrip("0").rstrip(".")
    return f"{x:.2g}"


def _read_seed(name: str) -> str:
    p = Path(SEED_DIR) / name
    return p.read_text(encoding="utf-8") if p.exists() else ""


def all_seed() -> str:
    """拼装全部 8 份 A 股 seed 参考资料。"""
    parts = []
    for name in SEED_ORDER:
        txt = _read_seed(name)
        if txt:
            parts.append(f"===== {name} =====\n{txt}")
    return "\n\n".join(parts)


def _vol_col(df: pd.DataFrame) -> str | None:
    if "volume" in df.columns:
        return "volume"
    if "tick_volume" in df.columns:
        return "tick_volume"
    return None


def _rel_labels_60m(df: pd.DataFrame) -> list[str]:
    """生成不含任何真实日期的相对标签（优先复用 rel_label 列，其次调用 calendar.format_relative_labels）。"""
    if len(df) == 0:
        return []
    if "rel_label" in df.columns and df["rel_label"].notna().all():
        return [str(x) for x in df["rel_label"].tolist()]
    if "trade_date" in df.columns and df["trade_date"].notna().any():
        try:
            anchor_td = int(df["trade_date"].dropna().iloc[-1])
            labels = format_relative_labels(df, anchor_td)
            if isinstance(labels, (list, tuple)) and len(labels) == len(df):
                return [str(x) for x in labels]
        except Exception:
            pass

    slot_map = {0: "10:30", 1: "11:30", 2: "14:00", 3: "15:00"}
    if "trade_date" in df.columns:
        tds = list(df["trade_date"])
        uniq_dates = []
        seen = set()
        for td in tds:
            itd = int(td)
            if itd not in seen:
                seen.add(itd)
                uniq_dates.append(itd)
        last_idx = len(uniq_dates) - 1
        d_map = {td: idx - last_idx for idx, td in enumerate(uniq_dates)}
        out = []
        slots = list(df["slot"]) if "slot" in df.columns else [None] * len(df)
        per_day_count: dict[int, int] = {}
        for td, sl in zip(tds, slots):
            itd = int(td)
            d_rel = d_map[itd]
            if sl is not None and not pd.isna(sl):
                if isinstance(sl, str) and ":" in sl:
                    s_lbl = sl
                else:
                    s_lbl = slot_map.get(int(sl), str(sl))
            else:
                k = per_day_count.get(itd, 0)
                per_day_count[itd] = k + 1
                s_lbl = slot_map.get(k, f"B{k+1}")
            out.append(f"D{d_rel} {s_lbl}")
        return out

    n = len(df)
    return [f"B{i - n + 1}" for i in range(n)]


def _rel_labels_1d(df: pd.DataFrame) -> list[str]:
    """日线相对标签 D-k .. D0（绝不含真实 YYYYMMDD）。"""
    n = len(df)
    return [f"D{i - n + 1}" for i in range(n)]


def bars_to_text_60m(df: pd.DataFrame, last_n: int | None = None) -> str:
    if df is None or len(df) == 0:
        return ""
    seg = df.tail(last_n).reset_index(drop=True) if last_n else df.reset_index(drop=True)
    labels = _rel_labels_60m(seg)
    has_ema = "ema20" in seg.columns
    vcol = _vol_col(seg)
    has_lim_up = "limit_up" in seg.columns or "high_limited" in seg.columns
    has_lim_dn = "limit_down" in seg.columns or "low_limited" in seg.columns
    up_col = "limit_up" if "limit_up" in seg.columns else ("high_limited" if "high_limited" in seg.columns else None)
    dn_col = "limit_down" if "limit_down" in seg.columns else ("low_limited" if "low_limited" in seg.columns else None)

    head = "时段 开 高 低 收" + (" ema20" if has_ema else "") + (" 量" if vcol else "")
    if has_lim_up or has_lim_dn:
        head += " 状态"
    lines = [head]
    for i, r in seg.iterrows():
        c = float(r["close"])
        o = float(r["open"])
        h = float(r["high"])
        l = float(r["low"])
        row = f"{labels[i]} {o:.2f} {h:.2f} {l:.2f} {c:.2f}"
        if has_ema:
            em = r["ema20"]
            row += f" {float(em):.2f}" if pd.notna(em) else " -"
        if vcol:
            row += f" {fmt_vol(r[vcol])}"
        if has_lim_up or has_lim_dn:
            tag = ""
            if up_col and pd.notna(r[up_col]) and float(r[up_col]) > 0:
                hi_l = float(r[up_col])
                if o >= hi_l - 1e-6 and l >= hi_l - 1e-6:
                    tag = "一字涨停"
                elif c >= hi_l - 1e-6:
                    tag = "涨停"
            if not tag and dn_col and pd.notna(r[dn_col]) and float(r[dn_col]) > 0:
                lo_l = float(r[dn_col])
                if o <= lo_l + 1e-6 and h <= lo_l + 1e-6:
                    tag = "一字跌停"
                elif c <= lo_l + 1e-6:
                    tag = "跌停"
            if not tag and "is_suspended" in seg.columns and bool(r["is_suspended"]):
                tag = "停牌"
            if tag:
                row += f" {tag}"
        lines.append(row)
    return "\n".join(lines)


def bars_to_text_1d(daily_df: pd.DataFrame | None, last_n: int | None = None) -> str:
    if daily_df is None or len(daily_df) == 0:
        return ""
    seg = daily_df.tail(last_n or HIGH_CONTEXT_BARS).reset_index(drop=True)
    labels = _rel_labels_1d(seg)
    has_ema = "ema20" in seg.columns
    vcol = _vol_col(seg)
    head = "日 开 高 低 收" + (" ema20" if has_ema else "") + (" 量" if vcol else "")
    lines = [head]
    for i, r in seg.iterrows():
        row = f"{labels[i]} {float(r['open']):.2f} {float(r['high']):.2f} {float(r['low']):.2f} {float(r['close']):.2f}"
        if has_ema:
            em = r["ema20"]
            row += f" {float(em):.2f}" if pd.notna(em) else " -"
        if vcol:
            row += f" {fmt_vol(r[vcol])}"
        lines.append(row)
    return "\n".join(lines)


def sector_context_text(sector_ctx: dict | None) -> str:
    """格式化匿名后的大势与板块相对强弱摘要（不含股票代码/名称/日期）。"""
    if not sector_ctx:
        return ""
    parts = []
    if sector_ctx.get("market_regime"):
        parts.append(f"市场环境: {sector_ctx['market_regime']}")
    if sector_ctx.get("market_summary"):
        ms = sector_ctx["market_summary"]
        if isinstance(ms, dict):
            kv = " ".join(f"{k}={v}" for k, v in ms.items() if k not in ("as_of_date", "date", "trade_date"))
            if kv:
                parts.append(f"大盘特征: {kv}")
        elif isinstance(ms, str):
            parts.append(f"大盘特征: {ms}")
    if sector_ctx.get("sector_rank") is not None:
        total = sector_ctx.get("sector_total")
        rk = f"{sector_ctx['sector_rank']}/{total}" if total else str(sector_ctx["sector_rank"])
        extra = ""
        if sector_ctx.get("sector_ret_20d") is not None:
            extra = f" (20日相对强度 {float(sector_ctx['sector_ret_20d']):+.1f}%)"
        parts.append(f"所属板块排名: 第{rk}名{extra}")
    if sector_ctx.get("thesis"):
        parts.append(f"选股逻辑摘要: {sector_ctx['thesis']}")
    return "\n".join(parts)


PLAN_SYSTEM_ASHARE = """你是 A 股主板价格行为波段交易分析师。标的代码、名称与真实日历日期已全部隐藏，价格已做等比归一化缩放。

核心市场规则（必须严守）：
1. 仅做多（Long-Only）：A 股主板现货不允许做空开仓。
2. T+1 交收：当日买入筹码锁定，次一交易日方可卖出止损/止盈。
3. ±10% 涨跌停与停牌：一字涨停无法买入，一字跌停无法卖出。
4. 隔夜跳空：每日 15:00 至次日 09:30 有隔夜风险，开盘跳空按真实开盘价成交。
5. 非对称成本：买入有佣金+过户费+滑点，卖出额外加收印花税，因此不适合频繁剥头皮。
6. 双周期：大周期为已收盘日线（1d），主图为 60m（每日 4 根：10:30 / 11:30 / 14:00 / 15:00）。

你的任务：
先结合已收盘日线（1d）和市场/板块背景判断大方向，再观察 60m 结构与 20EMA，
判定当前 60m 的市场周期（五选一：极速上涨、极速下跌、上涨通道、下跌通道、震荡区间），
并给出上下两个关键价格（上方阻力 upper、下方支撑 lower）。

重要要求：
- upper 与 lower 的间距至少达到 {MIN_TP1_ATR} 个 ATR。
- 若当前为窄幅铁丝网（barbwire）、方向混乱、日线与 60m 强烈空头压制无买点、或连续一字涨跌停失真，
  不要硬画区间，请把 skip 设为 5~50（快进跳过这么多根 60m K线后再重判）。
- 有清晰结构、值得等待做多机会时，skip 填 0。

只输出一个 JSON，不要任何别的文字：
{"cycle":"五选一","upper":上方价(数字),"lower":下方价(数字),"skip":0或要跳过的根数,"reason":"一两句说清1d方向、60m结构、是否跳过及原因"}
"""


DECIDE_SYSTEM_ASHARE = """你是 A 股主板价格行为波段交易分析师，正在逐根 60m K线做决策。标的代码、名称与真实日历日期已全部隐藏，价格已做等比归一化缩放。

核心市场规则（必须严守）：
1. 仅做多（Long-Only）：空仓时只能挂买单（side="buy"），禁止做空开仓（place_stop/place_limit 的 side="sell" 仅允许在已持多单且未处于 T+1 锁仓时作为反向平仓触发单）。
2. T+1 交收：买入当天（显示“T+1锁仓中”）禁止一切卖出（止损、TP1、TP2、反向平仓均延后至次一交易日）。
3. ±10% 涨跌停与停牌：一字涨停买不进，挂单价不得高于涨停价；一字跌停卖不出，止损将被迫顺延。
4. 隔夜跳空：尾盘（15:00）开仓将立刻暴露在次日 09:30 隔夜跳空风险下，须格外严格评估日线共振与信号棒强度。
5. 非对称交易成本：卖出叠加印花税，禁止剥头皮和窄止盈频繁进出。
6. 双周期：已收盘日线（1d）定大方向，60m 主图（10:30 / 11:30 / 14:00 / 15:00）找右侧入场。

可选动作（action）：
- hold：本根不动（下跌趋势、信号棒差、尾盘无共振、T+1 锁仓观望时优先 hold）。
- place_stop：挂突破单（趋势周期中右侧顺势追突破信号棒高点，最推荐）。
- place_limit：挂限价单（仅限边界清晰且防守有效的震荡区间下沿/强支撑低吸，并在 reason 中说明理由；趋势下跌严禁接飞刀）。
- cancel：撤掉当前挂单。
- modify：仅持仓时可用，只能将尚未触发的 TP1/TP2 向更高盈利价延伸，不可移动止损。

开仓与风控规则：
- 空仓开多必须给 entry、sl、tp1、tp2（tp1<=tp2），sl < entry < tp1，tp1 距入场至少 {MIN_TP1_ATR} 个 ATR。
- 程序会把 tp1 的盈亏比锁在 [1.0, 1.5]，请按 K 线结构位置设定（止损放在波段低点/信号棒之外，TP1/TP2 放在前高、日线阻力或测量目标）。
- TP1 已平半仓且日线结构未破坏时，默认 hold 扛原止损去博 TP2，禁止挂贴近现价的反向限价单微利逃跑。
- 每根都须重新给出当前看到的上方阻力 upper 与下方支撑 lower（间距 >= {MIN_TP1_ATR} 个 ATR）。

只输出一个 JSON，不要任何别的文字：
{"action":"五选一","side":"buy或sell(空仓开仓只能buy)","entry":数字,"sl":数字,"tp1":数字,"tp2":数字,"upper":当前阻力价,"lower":当前支撑价,"cycle":"当前五类周期之一","reason":"说明1d共振、时段/T+1/隔夜风险、止损止盈与支撑阻力结构位"}
不下单（hold/cancel）时 entry/sl/tp1/tp2 填 0；modify 时 entry/sl 填 0，只填要延伸的新 tp1/tp2。
"""


def _min_tp1_atr() -> float:
    from sim import config as SC
    return float(SC.MIN_TP1_ATR)


def build_plan_prompt(warmup: pd.DataFrame, min_gap: float = 0.0,
                      atr: float = 0.0, extra: str = "", *,
                      include_flow: bool = False,
                      daily_df: pd.DataFrame | None = None,
                      sector_ctx: dict | None = None) -> tuple[str, str]:
    min_atr = _min_tp1_atr()
    system = (
        PLAN_SYSTEM_ASHARE.replace("{MIN_TP1_ATR}", f"{min_atr:g}")
        + "\n\n【A股价格行为参考资料（非死规则，自主判断）】\n"
        + all_seed()
    )
    parts = []
    if min_gap > 0:
        parts.append(
            f"【硬性要求】阻力与支撑的距离（upper − lower）至少 {min_gap:.2f}"
            f"（当前归一化 ATR≈{atr:.2f}，={min_atr:g} 个 ATR）。"
            f"达不到或无清晰多头机会时，请直接给 skip 跳过。"
        )
    sec_txt = sector_context_text(sector_ctx)
    if sec_txt:
        parts.append("【匿名大势与板块强弱背景】\n" + sec_txt)
    d_txt = bars_to_text_1d(daily_df, HIGH_CONTEXT_BARS)
    if d_txt:
        parts.append("【大周期 1d（已收盘，定大方向；D0=最新已收盘日）】\n" + d_txt)
    if extra:
        parts.append("【补充上下文】\n" + extra)
    # 最新 60m K 线固定放在最底部
    parts.append(
        "【当前周期 60m（相对日期+时段，最底部为最新已收盘 K 线）】\n"
        + bars_to_text_60m(warmup, CONTEXT_BARS)
    )
    return system, "\n\n".join(parts)


def build_decide_prompt(ctx: pd.DataFrame, state_text: str, cycle: str,
                        cards_text: str, min_tp1_pts: float = 0.0,
                        atr: float = 0.0, extra: str = "", *,
                        include_flow: bool = False,
                        daily_df: pd.DataFrame | None = None,
                        sector_ctx: dict | None = None) -> tuple[str, str]:
    min_atr = _min_tp1_atr()
    system = (
        DECIDE_SYSTEM_ASHARE.replace("{MIN_TP1_ATR}", f"{min_atr:g}")
        + "\n\n【A股价格行为参考资料（非死规则，自主判断）】\n"
        + all_seed()
    )
    parts = []
    if min_tp1_pts > 0:
        parts.append(
            f"【硬性要求】空仓开多时 TP1 距入场至少 {min_tp1_pts:.2f}"
            f"（当前归一化 ATR≈{atr:.2f}，={min_atr:g} 个 ATR），且只允许 side=\"buy\"。"
        )
    if cards_text:
        parts.append(
            "【历史交易经验卡（按动作相对不动的模拟净差评估，仅供参考，不保证重现）】\n"
            + cards_text
        )
    sec_txt = sector_context_text(sector_ctx)
    if sec_txt:
        parts.append("【匿名大势与板块强弱背景】\n" + sec_txt)
    d_txt = bars_to_text_1d(daily_df, HIGH_CONTEXT_BARS)
    if d_txt:
        parts.append("【大周期 1d（已收盘，定大方向；D0=最新已收盘日）】\n" + d_txt)
    parts.append("【当前持仓/挂单与 T+1 状态】\n" + state_text)
    if extra:
        parts.append("【补充上下文】\n" + extra)
    # 最新 60m K 线固定放在最底部
    parts.append(
        "【当前周期 60m（相对日期+时段，最底部为最新已收盘 K 线）】\n"
        + bars_to_text_60m(ctx, CONTEXT_BARS)
    )
    return system, "\n\n".join(parts)


def state_to_text(state, current_trade_date: int | None = None) -> str:
    """格式化持仓与挂单状态，明确标示 A 股 T+1 锁仓状态（不暴露真实交易日数字）。"""
    if state.position is not None:
        p = state.position
        locked = False
        if p.entry_trade_date is not None and current_trade_date is not None:
            locked = int(current_trade_date) <= int(p.entry_trade_date)
        lock_txt = "【T+1锁仓中：今日不可卖出/止损/止盈，须次日解锁】" if locked else "【可卖出(已解锁)】"
        half_txt = "(TP1已平半仓，止损锁定，只能延伸TP2)" if p.half_closed else "(止损锁定，只能延伸TP1或TP2)"
        text = (
            f"持仓: {p.side} 入场{p.entry:.2f} 止损{p.sl:.2f} "
            f"tp1={p.tp1:.2f} tp2={p.tp2:.2f} {lock_txt} {half_txt}"
        )
        if state.pending is not None and state.pending.side != p.side:
            o = state.pending
            text += (
                f"\n已挂反向平仓单: {o.kind} {o.side} 触发价{o.entry:.2f}"
                "（仅平仓不开空；T+1锁仓期间不会成交，解锁后触及即平仓；可 cancel 撤销）"
            )
        return text
    if state.pending is not None:
        o = state.pending
        return (
            f"挂单: {o.kind} {o.side} 入场{o.entry:.2f} 止损{o.sl:.2f} "
            f"tp1={o.tp1:.2f} tp2={o.tp2:.2f}（成交当日将进入 T+1 锁仓）"
        )
    return "空仓，无挂单（仅可挂 buy 买单或 hold 观望）。"


SELECT_SYSTEM_ASHARE = """你是 A 股主板量化选股分析师。所有候选股票的代码、名称和真实日历日期均已严格匿名化，只提供匿名代号（如 S01..S20）和相对量化特征。

你的任务：
在当前大盘环境与板块相对强弱背景下，从候选池中挑选 1 只最具备「多头波段价格行为交易价值」的标的（要求流动性良好、趋势健康或回踩 EMA20 企稳、未极端透支、符合当前大盘环境），或者若整体环境极差/无合适标的则输出 "skip"。

环境分类（regime）可选：
{REGIMES}

只输出一个 JSON，不要任何别的文字：
{"select":"S03或skip","regime":"从上面选一个最贴切的大盘环境","thesis":"两到三句匿名选股理由：为何优于其他候选、风险点是什么（禁止提及任何真实代码/名称/日期）"}
"""


def build_select_prompt(market_ctx: dict, candidates: list[dict],
                        selection_cards_text: str = "") -> tuple[str, str]:
    """构建零泄露选股提示词。自动剥离 code、name 与任何日历日期字段。"""
    regimes_str = " / ".join(SELECTION_REGIMES) if SELECTION_REGIMES else "震荡轮动"
    system = SELECT_SYSTEM_ASHARE.replace("{REGIMES}", regimes_str)

    parts = []
    if selection_cards_text:
        parts.append("【历史选股经验卡（匿名，仅作参考，不保证重现）】\n" + selection_cards_text)

    # 匿名市场摘要
    m_lines = []
    if market_ctx.get("market_regime"):
        m_lines.append(f"初步大盘环境判定: {market_ctx['market_regime']}")
    ms = market_ctx.get("market_summary") or {}
    if isinstance(ms, dict):
        for k, v in ms.items():
            if k in ("as_of_date", "date", "trade_date"):
                continue
            if isinstance(v, float):
                m_lines.append(f"{k}: {v:.2f}")
            else:
                m_lines.append(f"{k}: {v}")
    elif ms:
        m_lines.append(str(ms))

    ind_ranks = market_ctx.get("industry_ranks") or []
    if ind_ranks:
        top_strs = []
        for idx, item in enumerate(ind_ranks[:8], 1):
            if isinstance(item, dict):
                ret = item.get("ret_20d", item.get("ret", item.get("return", 0.0)))
                lbl = f"板块#{idx}"
                if item.get("sector") or item.get("industry") or item.get("name"):
                    lbl = str(item.get("sector") or item.get("industry") or item.get("name"))
                try:
                    rv = float(ret)
                    if not math.isfinite(rv):
                        top_strs.append(lbl)
                    else:
                        # cache.get_industry_ranks 返回小数收益率（0.05 = +5%）
                        if abs(rv) <= 1.0 and "ret_20d_pct" not in item:
                            rv *= 100.0
                        top_strs.append(f"{lbl}({rv:+.1f}%)")
                except (TypeError, ValueError):
                    top_strs.append(lbl)
        if top_strs:
            m_lines.append("近期强势板块参考: " + "，".join(top_strs))
    if m_lines:
        parts.append("【当前匿名大盘与板块摘要】\n" + "\n".join(m_lines))

    # 匿名候选表（绝对剥离 code / name / 日期）
    header = "代号 | 切片来源 | 5日涨跌% | 20日涨跌% | 量比 | 距EMA20(ATR) | 20日均额(亿) | 20日收盘位置"
    rows = [header]
    for c in candidates:
        alias = str(c.get("alias", ""))
        stag = str(c.get("slice_tag", "-"))
        r5 = float(c.get("ret_5d", 0.0))
        r20 = float(c.get("ret_20d", 0.0))
        vr = float(c.get("vol_ratio", 1.0))
        dist = float(c.get("dist_ema20_atr", 0.0))
        amt = float(c.get("avg_amount_yi", 0.0))
        pos = float(c.get("close_pos_20d", 0.5))
        rows.append(
            f"{alias} | {stag} | {r5:+.2f} | {r20:+.2f} | {vr:.2f} | {dist:+.2f} | {amt:.2f} | {pos:.2f}"
        )
    parts.append("【匿名候选股票池（最新截面，放最底部便于聚焦比较）】\n" + "\n".join(rows))
    return system, "\n\n".join(parts)
