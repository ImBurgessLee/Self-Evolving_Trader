"""A 股主板提示词组装（零泄露：严禁出现股票代码、股票名称、真实日历日期）。

特点：
- 仅做多（Long-Only）、T+1 交收、±10% 涨跌停与停牌、隔夜跳空、非对称印花税与佣金
- 60m 主图 + 1d 日线双周期共振
- 所有 K 线统一使用相对日期+时段标签（如 D-10 10:30 .. D0 15:00）
- 最新 60m K 线固定放在 user 提示词最底部，保证模型注意力最高
"""
from __future__ import annotations

import math
import re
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


_DAY_LABEL_RE = re.compile(r"^(D[+-]?\d+)")


def _strip_day_slot(label: Any) -> str:
    """把 'D+2 15:00 跳空+1.2%' 压成 'D+2'：日线只保留相对交易日，不带时段。"""
    if label is None or (isinstance(label, float) and pd.isna(label)):
        return ""
    text = str(label).strip()
    m = _DAY_LABEL_RE.match(text)
    if m:
        return m.group(1)
    return text.split()[0] if text else ""


def _rel_labels_1d(
    df: pd.DataFrame,
    *,
    anchor_trade_date: int | None = None,
    trading_dates: list[int] | None = None,
) -> list[str]:
    """日线相对标签，始终与 60m 用同一个 anchor_trade_date。

    优先使用 anonymizer.scale_df 已写好的 rel_label（其中已按锚点算好 D-k/D0/D+k），
    去掉时段后只留 D 标签；没有 rel_label 时用 trade_date + anchor 现算；
    两者都没有才退回"窗口内 D-(n-1)..D0"的旧口径。
    """
    n = len(df)
    fallback = [f"D{i - n + 1}" for i in range(n)]
    if n == 0:
        return []

    if anchor_trade_date is not None and "trade_date" in df.columns and df["trade_date"].notna().any():
        try:
            labels = format_relative_labels(df, int(anchor_trade_date), trading_dates=trading_dates)
            out = [_strip_day_slot(x) for x in labels]
            if len(out) == n and any(out):
                return [lbl or fallback[i] for i, lbl in enumerate(out)]
        except Exception:
            pass

    if "rel_label" in df.columns and df["rel_label"].notna().any():
        out: list[str] = []
        for i, val in enumerate(df["rel_label"].tolist()):
            lbl = _strip_day_slot(val)
            out.append(lbl or fallback[i])
        return out

    return fallback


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


def bars_to_text_1d(
    daily_df: pd.DataFrame | None,
    last_n: int | None = None,
    *,
    anchor_trade_date: int | None = None,
    trading_dates: list[int] | None = None,
) -> str:
    """日线文本：D 标签与 60m 共用同一 anchor，最新已收盘日可以是 D0 之后的 D+k。"""
    if daily_df is None or len(daily_df) == 0:
        return ""
    seg = daily_df.tail(last_n or HIGH_CONTEXT_BARS).reset_index(drop=True)
    labels = _rel_labels_1d(
        seg,
        anchor_trade_date=anchor_trade_date,
        trading_dates=trading_dates,
    )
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


_RE_SECTOR_CODE = re.compile(
    r"(?<![\d.])\d{6}(?:\.(?:SH|SZ|BJ|SI))?(?![\d.]|\.[A-Za-z])",
    re.IGNORECASE,
)


def _is_bool_value(value: Any) -> bool:
    return isinstance(value, bool) or type(value).__name__ == "bool_"


def _finite_positive(value: Any) -> float | None:
    if value is None or _is_bool_value(value):
        return None
    try:
        val = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return val if math.isfinite(val) and val > 0.0 else None


def _sanitize_sector_name(value: Any) -> str:
    """行业名只能展示真实申万一级名称；任何 6 位代码（含 801010.SI）一律替换。"""
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    if _RE_SECTOR_CODE.search(text):
        return "未知行业"
    return text


def _fmt_sector_ret(value: Any) -> str:
    """统一口径：生产端 sector_ret_20d 已是百分数（2.0 == +2.0%）。"""
    if value is None or _is_bool_value(value):
        return "-"
    try:
        val = float(value)
    except (TypeError, ValueError, OverflowError):
        return "-"
    if not math.isfinite(val):
        return "-"
    return f"{val:+.1f}%"


def _frame_price_scale(df: pd.DataFrame | None, price_scale: float | None = None) -> float | None:
    for raw in (price_scale, (df.attrs.get("price_scale") if df is not None else None)):
        val = _finite_positive(raw)
        if val is not None:
            return val
    return None


def _row_limit_prices(row: Any) -> tuple[float | None, float | None]:
    def _col(name: str) -> Any:
        try:
            return row.get(name) if hasattr(row, "get") else row[name]
        except Exception:
            return None

    hi = _finite_positive(_col("limit_up")) or _finite_positive(_col("high_limited"))
    lo = _finite_positive(_col("limit_down")) or _finite_positive(_col("low_limited"))
    return hi, lo


def _price_reference_text(df: pd.DataFrame | None, price_scale: float | None = None) -> str:
    """归一化涨跌停带 + 1 tick 参考；不暴露真实价格或真实代码。"""
    if df is None or len(df) == 0:
        return ""
    scale = _frame_price_scale(df, price_scale)
    parts: list[str] = []
    try:
        hi, lo = _row_limit_prices(df.iloc[-1])
    except Exception:
        hi, lo = None, None
    if hi is not None and lo is not None:
        parts.append(f"本棒归一化涨跌停带: 涨停 {hi:.2f} / 跌停 {lo:.2f}")
    elif hi is not None:
        parts.append(f"本棒归一化涨停价: {hi:.2f}（跌停价缺失）")
    elif lo is not None:
        parts.append(f"本棒归一化跌停价: {lo:.2f}（涨停价缺失）")
    if scale is not None:
        parts.append(
            f"归一化最小变动单位: 1 tick = 0.01 * scale = {0.01 * scale:.6g} 归一化点"
            f"（scale={scale:.6g}）"
        )
    else:
        parts.append(
            "归一化最小变动单位: 1 tick = 0.01 * scale 归一化点"
            "（scale 为价格归一化比例，真实最小价位为 0.01 元）"
        )
    return "；".join(parts)


def _valid_trade_date(value: Any) -> bool:
    if value is None or _is_bool_value(value):
        return False
    try:
        val = float(value)
    except (TypeError, ValueError, OverflowError):
        return False
    if not math.isfinite(val) or val != int(val):
        return False
    d = int(val)
    if not (19900101 <= d <= 21001231):
        return False
    y, m, day = d // 10000, (d // 100) % 100, d % 100
    try:
        import datetime as _dt
        _dt.date(y, m, day)
    except ValueError:
        return False
    return True


def _bar_trade_date(bar: Any) -> int | None:
    if bar is None:
        return None
    try:
        raw = bar.get("trade_date") if hasattr(bar, "get") else bar["trade_date"]
    except Exception:
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(val) or val != int(val):
        return None
    d = int(val)
    return d if _valid_trade_date(d) else None


def sector_context_text(sector_ctx: dict | None) -> str:
    """格式化匿名后的大势与板块相对强弱摘要（不含股票代码/名称/日期）。"""
    if not sector_ctx:
        return ""
    parts = []
    sector_name = sector_ctx.get("sector_name") or sector_ctx.get("sector")
    if sector_name:
        parts.append(f"所属行业(申万一级): {_sanitize_sector_name(sector_name) or '未知行业'}")
    if sector_ctx.get("sector_rank") is not None:
        total = sector_ctx.get("sector_total")
        rk = f"{sector_ctx['sector_rank']}/{total}" if total else str(sector_ctx["sector_rank"])
        parts.append(f"所属行业排名(申万一级): 第{rk}名")
    parts.append(f"所属行业20日涨跌: {_fmt_sector_ret(sector_ctx.get('sector_ret_20d'))}")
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
    if sector_ctx.get("thesis"):
        parts.append(f"选股逻辑摘要: {sector_ctx['thesis']}")
    return "\n".join(parts)


PLAN_SYSTEM_ASHARE = """你是 A 股主板价格行为波段交易分析师。标的代码、名称与真实日历日期已全部隐藏，价格已做等比归一化缩放。

核心市场规则（必须严守）：
1. 仅做多（Long-Only）：A 股主板现货不允许做空开仓。下跌周期空仓观望或直接跳过，不做任何空头动作。
2. T+1 交收：当日买入筹码锁定，次一交易日方可卖出止损/止盈；不存在当日止损出逃。
3. ±10% 涨跌停与停牌：一字涨停无法买入，一字跌停无法卖出，止损可能被连续锁定到更差位置。
4. 隔夜跳空：每日 15:00 至次日 09:30 有隔夜风险，跳空按真实开盘价成交，可能直接越过止损。
5. 非对称成本：买入有佣金+过户费+滑点，卖出额外加收印花税，卖单整体成本明显高于买单，不适合频繁剥头皮。
6. 双周期：大周期为已收盘日线（1d），主图为 60m（每日 4 根：10:30 / 11:30 / 14:00 / 15:00）。

行情表读法：
- ema20 是 20 根指数移动平均线，只用该根及之前已收盘的收盘价递推计算（因果计算，无未来函数）；
  它只是动态参考，直线趋势线与水平结构位通常更可靠。
- 量 只用于同一标的与前后几根做相对放量/缩量比较，不同股票、不同单位不要比绝对值。
- 1d 与 60m 共用同一相对日期锚点：D0 是选股基准日，D+k / D-k 是其后/前第 k 个交易日；
  60m 的标签还带时段。已收盘日线可能已经走到 D+1、D+2，不代表偷看未来。

你的任务：
先结合已收盘日线（1d）和市场/板块背景判断大方向，再观察 60m 结构与 20EMA，
判定当前 60m 的市场周期（五选一：极速上涨、极速下跌、上涨通道、下跌通道、震荡区间），
并给出上下两个关键价格（上方阻力 upper、下方支撑 lower）。

重要要求：
- upper 与 lower 的间距至少达到 {MIN_TP1_ATR} 个 ATR。窄区间容纳不了一次合格的 TP1，
  不要为了凑单把区间画窄。
- 若当前为窄幅铁丝网（barbwire）：价格贴着走平的 20EMA 来回缠绕、连续小实体与十字星、
  K 线边界高度重叠、上下沿几乎分不开；或方向混乱、日线与 60m 强烈空头压制无买点、
  连续一字涨跌停导致价格失真 —— 不要硬画交易区间，把 skip 设为 5~50
  （快进跳过这么多根 60m K线后再重判）。此时 upper 与 lower 可填 0
  （与程序独立 skip 分支一致，不会因为缺价位被打回）。
- 有清晰结构、值得等待做多机会时，skip 填 0，并给出真实可用的 upper/lower。

JSON 契约（plan）：
- 只输出一个 JSON 对象；upper/lower 等全部价位一律使用归一化点，不是真实元。
- skip 仅用于 plan（5~50 根）；decide 不允许输出 skip。

下面的资料和例子都只是参考，不是规则，按你对这段行情的判断来。

只输出一个 JSON，不要任何别的文字：
{"cycle":"五选一","upper":上方价(数字),"lower":下方价(数字),"skip":0或要跳过的根数,"reason":"一两句说清1d方向、60m结构、是否跳过及原因"}
"""


DECIDE_SYSTEM_ASHARE = """你是 A 股主板价格行为波段交易分析师，正在逐根 60m K线做决策。标的代码、名称与真实日历日期已全部隐藏，价格已做等比归一化缩放。

核心市场规则（必须严守）：
1. 仅做多（Long-Only）：空仓时只能挂买单（side="buy"），禁止做空开仓（place_stop/place_limit 的 side="sell" 仅允许在已持多单且未处于 T+1 锁仓时作为反向平仓触发单）。
2. T+1 交收：买入当天（显示“T+1锁仓中”）禁止一切卖出（止损、TP1、TP2、反向平仓均延后至次一交易日）；
   锁仓期间即使盘中触及止损/止盈，也不会排队形成“次日必成交”的订单；解锁/开板后按届时实时行情重新判价，
   不能假设次日一定按计划价成交。
3. ±10% 涨跌停与停牌：一字涨停买不进，挂单价不得高于涨停价；一字跌停卖不出，止损将被迫顺延到开板后更差价格。
4. 隔夜跳空：15:00 尾盘新单从次日开盘开始参与撮合，并立刻暴露在 09:30 隔夜跳空风险下；盘中已有挂单若当日成交，则按当日规则成交并进入 T+1 锁仓。两者要分开评估。
5. 非对称交易成本：卖出叠加单边印花税与佣金、滑点，禁止剥头皮和窄止盈频繁进出。
6. 双周期：已收盘日线（1d）定大方向，60m 主图（10:30 / 11:30 / 14:00 / 15:00）找右侧入场。

行情表读法：
- ema20 是 20 根指数移动平均线，只用该根及之前已收盘的收盘价递推计算（因果计算，无未来函数）；它只是动态参考，
  直线的趋势线、通道线与水平结构位通常更可靠。
- 量 只用于同一标的与前后几根做相对放量/缩量比较，不同股票、不同单位不要比绝对值。
- 1d 与 60m 共用同一相对日期锚点：D0 是选股基准日，D+k / D-k 是其后/前第 k 个交易日；已收盘日线可能已经
  走到 D+1、D+2，不代表偷看未来。
- 先看 1d 的背景（多头/空头/震荡），再看 60m 这根 K 线扮演什么角色；同一根 K 线在不同背景里含义完全不同。

可选动作（action）：
- hold：本根不动（下跌趋势、信号棒差、尾盘无共振、T+1 锁仓观望时优先 hold）。
- place_stop：挂突破单（价格突破某价才成交，趋势周期右侧确认的首选）。
- place_limit：挂限价单（价格回到某价才成交；仅限边界清晰且防守有效的震荡区间下沿/强支撑低吸，并在 reason 中说明理由）。
- cancel：撤掉当前挂单。
- modify：仅持仓时可用，只能将尚未触发的 TP1/TP2 向更高盈利价延伸，不可移动止损。
- 未成交挂单如需改价，使用 cancel 撤单或直接重新下 place_stop/place_limit 覆盖原挂单；modify 仅用于已持仓时向盈利方向延伸尚未触发的 TP1/TP2，未改动的目标填 0。

新开仓订单类型偏好（仅针对空仓开新单；持仓期间的反向平仓触发单不受此限）：
- 趋势周期（极速上涨、上涨通道）：优先用突破单 place_stop，等价格突破信号棒高点或关键结构确认再右侧成交；
  尽量少用逆势限价单，不要为了拿更好价格或照搬资料里的“回调/均线挂限价”而接飞刀，没有清晰突破信号宁可 hold。
- 震荡区间：区间内部不追突破，也不追区间上沿。只有当边界清晰、支撑防守有效且不易被跌破时，
  才在区间下沿用限价单接多。若出现以下任一情况：边界被反复测试、价格贴边蓄力不回落、
  高低点单边挤压逼近边界、强趋势棒饱满收在边界且缺少长影线拒绝、日线强空头顺推该边界，
  则严禁挂限价单，改为 hold，或等真突破出现跟随/回踩确认后再用突破单 place_stop 顺势做多。
- 破例（趋势里用限价单，或震荡里挂限价单）必须在 reason 里说明理由：为何不用突破单、为何判断边界不易被突破。

明确出场机制与 T+1 / 仓位生命周期 / 反向单语义：
- 仓位生命周期：开仓固定 100% 满仓（不可加仓、不可手动部分减仓）。次日起已解锁状态下，价格触及 TP1 时系统自动平仓 50% 落袋（若 TP1 == TP2 则一次性全平 100%），剩余 50% 仓位保持原止损不变，等待触及 TP2、原止损、反向平仓触发单或超时自动平仓。
- 你不能主动市价平仓。有持仓时，出场只能靠止盈（tp1/tp2）、止损、反向平仓触发单或到时间自动出场。
- 成交后原止损永久锁定，不得通过 modify 移动、保本或追踪。即使历史案例做过，也不能照做。
- T+1 锁仓期间禁止挂反向卖出平仓单（系统会拒绝）。只有在已解锁（次一交易日起）持有买单时，
  才可挂反向 sell 触发单：该单仅平仓、不开空，可以 cancel 撤销或重新挂单改价。
- 持仓期间给出反向挂单会被系统转为当前持仓的反向平仓触发单：价格触及即平仓结束本局，不会反手开新仓。
- 多单目标必须高于该目标当前价，TP1 不得比 TP2 更远；TP1 平半仓后只能延伸 TP2。

完整持仓管理纪律（严控反向平仓、延伸 TP2 与反复挂撤）：
- 严禁用反向平仓单变相“拉近止盈”或“微利保本”。
- TP1 已平半仓且日线（1d）大周期结构未破坏时，默认 hold 扛原止损去博 TP2，容忍 60m 的正常两腿回调
  和短时跌破 EMA20，不要被小级别噪声洗出去。
- 禁止在回踩第一道均线或小阻力位挂微利反向限价平仓单（价格重回均线顺势一侧往往是趋势恢复的起点，
  不是离场点）。真需要防守离场，必须等日线结构真正破坏或关键波段低点失守，
  并优先使用跌破关键结构的反向突破单（place_stop），而不是贴着现价的限价单。
- 收紧 modify 延伸 TP2 的时机：只有价格顺势推进、接近原 TP2 且动能强劲时，才允许向下一个真实可达的
  结构位延伸 TP2；价格处于回调阶段或跌破 EMA20 期间，禁止盲目把 TP2 拉远。
- 减少反复挂撤：不要因为单根十字星、小停顿或小背离就匆忙挂平仓单、下一两根又推翻撤单；
  没有明确的趋势结构破坏信号时优先 hold。

止损止盈结构分层定位（按 K 线结构，不要剥头皮）：
- 止损放在“结构位”：信号棒另一侧、最近摆动高/低点之外、或关键支撑阻力之外，给正常波动与隔夜跳空留空间；
  不要把止损贴着入场价放成剥头皮单。
- TP1 尽量往远挑：优先选前一个摆动高点、测量移动目标或区间对侧，让这一单吃到一段像样的行情；
  在允许的盈亏比范围内靠近上限，而不是下限。TP1 距入场至少 {MIN_TP1_ATR} 个 ATR 是硬底线。
- 趋势周期（极速上涨/上涨通道）的 TP2 放远端大目标：更远的摆动高点、测量目标、前高或日线阻力，
  让顺势单吃到一大段；TP1 平半仓后，剩半仓靠的就是 TP2。
- 震荡区间的 TP2 收在区间对侧上沿附近，不要幻想无限趋势。
- 程序会把 TP1 的盈亏比锁在 [1.0, 1.5]，你不用自己卡；但止损与目标必须落在你判断的结构位上。

开仓规则（仅 place_stop / place_limit）：
1. 空仓开多必须给 entry、sl、tp1、tp2 四个价，且 sl < entry < tp1 <= tp2。
2. tp1 距入场至少 {MIN_TP1_ATR} 个 ATR；不够程序会打回让你重挑更远的结构目标。
3. 只允许 side="buy" 开仓；sell 仅在已解锁持多时作为反向平仓触发单。

每根都要重判支撑阻力：
- 每一根都重新给出当前看到的上方阻力 upper 与下方支撑 lower；不要照搬开局或上一根。
- 价格突破原阻力就把 upper 上移，跌破原支撑就把 lower 下移；只更新页面参考，不动已有挂单或持仓。
- upper 与 lower 的间距至少要 {MIN_TP1_ATR} 个 ATR（太窄不会被采用，会保持上一根）。
- 在 reason 里说明 upper/lower 为什么放在这些位置，以及参考了哪条原则/相似案例；
  若没有参考任何资料，也要写清忽略的原因。

自进化元指令：
下面的资料和历史案例都只是参考，不是规则。在 reason 里写清楚你参考了什么（哪条原则、哪个相似案例），
或者为什么没参考（背景不符、信号棒太差、方程不成立等）。不要编造 A 股胜率数字。

只输出一个 JSON，不要任何别的文字：
{"action":"hold/place_stop/place_limit/cancel/modify 五选一","side":"buy或sell(空仓开仓只能buy)","entry":数字,"sl":数字,"tp1":数字,"tp2":数字,"upper":当前阻力价,"lower":当前支撑价,"cycle":"当前五类周期之一","reason":"说明1d共振、时段/T+1/隔夜风险、止损止盈与支撑阻力结构位"}
不下单（hold/cancel）时 entry/sl/tp1/tp2 填 0；modify 时 entry/sl 填 0，只填要延伸的新 tp1/tp2。

JSON 契约（decide，必须严格遵守）：
- action 只能是 hold / place_stop / place_limit / cancel / modify 五个有效动作之一；绝不允许 skip
  （skip 只用于开局 plan）。close 已禁用，不能主动市价平仓。
- entry/sl/tp1/tp2/upper/lower 全部使用归一化点，不是真实元；禁止输出 NaN/Inf/负数或空字符串。
- 开仓多单必须满足 sl < entry < tp1 <= tp2；tp2 缺失或不合法时程序会回退为 tp1，不会替你猜目标。
"""


def _min_tp1_atr() -> float:
    from sim import config as SC
    return float(SC.MIN_TP1_ATR)


def build_plan_prompt(warmup: pd.DataFrame, min_gap: float = 0.0,
                      atr: float = 0.0, extra: str = "", *,
                      include_flow: bool = False,
                      daily_df: pd.DataFrame | None = None,
                      sector_ctx: dict | None = None,
                      anchor_trade_date: int | None = None,
                      trading_dates: list[int] | None = None,
                      price_scale: float | None = None) -> tuple[str, str]:
    min_atr = _min_tp1_atr()
    system = (
        PLAN_SYSTEM_ASHARE.replace("{MIN_TP1_ATR}", f"{min_atr:g}")
        + "\n\n【A股价格行为参考资料（非死规则，自主判断）】\n"
        + all_seed()
    )
    parts = []
    if min_gap > 0:
        parts.append(
            f"【硬性要求】阻力与支撑的距离（upper − lower）至少 {min_gap:.2f} 归一化点"
            f"（当前归一化 ATR≈{atr:.2f}，={min_atr:g} 个 ATR）。"
            f"达不到或无清晰多头机会时，请直接给 skip 跳过。"
        )
    sec_txt = sector_context_text(sector_ctx)
    if sec_txt:
        parts.append("【匿名大势与板块强弱背景】\n" + sec_txt)
    d_txt = bars_to_text_1d(
        daily_df, HIGH_CONTEXT_BARS,
        anchor_trade_date=anchor_trade_date,
        trading_dates=trading_dates,
    )
    if d_txt:
        parts.append(
            "【大周期 1d（已收盘，定大方向；与 60m 共用 D0 锚点：D0=选股基准日，"
            "D+k/D-k=其后/前第 k 个交易日；日线可能已到 D+1、D+2）】\n" + d_txt
        )
    if extra:
        parts.append("【补充上下文】\n" + extra)
    ref_txt = _price_reference_text(warmup, price_scale)
    if ref_txt:
        parts.append("【归一化价格参考】\n" + ref_txt)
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
                        sector_ctx: dict | None = None,
                        anchor_trade_date: int | None = None,
                        trading_dates: list[int] | None = None,
                        price_scale: float | None = None) -> tuple[str, str]:
    min_atr = _min_tp1_atr()
    system = (
        DECIDE_SYSTEM_ASHARE.replace("{MIN_TP1_ATR}", f"{min_atr:g}")
        + "\n\n【A股价格行为参考资料（非死规则，自主判断）】\n"
        + all_seed()
    )
    parts = []
    if min_tp1_pts > 0:
        parts.append(
            f"【硬性要求】空仓开多时 TP1 距入场至少 {min_tp1_pts:.2f} 归一化点"
            f"（当前归一化 ATR≈{atr:.2f}，={min_atr:g} 个 ATR），且只允许 side=\"buy\"。"
        )
    if cards_text:
        parts.append(
            "【历史交易案例：按动作相对不动的模拟净差评估，不把整局盈亏归给单步。"
            "旧例或未平仓动作贡献未知；各步净差不可相加，也不保证重现。】\n"
            + cards_text
        )
    sec_txt = sector_context_text(sector_ctx)
    if sec_txt:
        parts.append("【匿名大势与板块强弱背景】\n" + sec_txt)
    d_txt = bars_to_text_1d(
        daily_df, HIGH_CONTEXT_BARS,
        anchor_trade_date=anchor_trade_date,
        trading_dates=trading_dates,
    )
    if d_txt:
        parts.append(
            "【大周期 1d（已收盘，定大方向；与 60m 共用 D0 锚点：D0=选股基准日，"
            "D+k/D-k=其后/前第 k 个交易日；日线可能已到 D+1、D+2）】\n" + d_txt
        )
    parts.append("【当前持仓/挂单与 T+1 状态】\n" + state_text)
    if extra:
        parts.append("【补充上下文】\n" + extra)
    ref_txt = _price_reference_text(ctx, price_scale)
    if ref_txt:
        parts.append("【归一化价格参考】\n" + ref_txt)
    # 最新 60m K 线固定放在最底部
    parts.append(
        "【当前周期 60m（相对日期+时段，最底部为最新已收盘 K 线）】\n"
        + bars_to_text_60m(ctx, CONTEXT_BARS)
    )
    return system, "\n\n".join(parts)


def _sell_block_status(rules: Any, bar: Any) -> str:
    """Explicitly describe this bar's limit-down / suspension sell obstruction."""
    if bar is None:
        return "本棒跌停/停牌卖出受阻状态: 无法确认（缺最新K线）"
    try:
        blocked, reason = rules.is_sell_blocked(bar)
    except Exception:
        blocked, reason = True, "规则校验异常，按卖出受阻处理"
    if blocked:
        return f"本棒卖出受阻: {reason or '跌停/停牌'}（即使已解锁本棒也无法卖出）"
    try:
        close_blocked, close_reason = rules.is_close_sell_blocked(bar)
    except Exception:
        close_blocked, close_reason = False, ""
    if close_blocked:
        return f"本棒收盘卖出受阻: {close_reason or '收盘跌停/停牌'}"
    return "本棒卖出不受跌停/停牌限制"


def format_ashare_state(
    state,
    current_trade_date: int | None = None,
    latest_bar: Any = None,
    price_scale: float | None = None,
) -> str:
    """格式化持仓与挂单状态，T+1 判定与撮合引擎共用 AShareRules.is_locked_t1。"""
    from sim.ashare_rules import AShareRules

    rules = AShareRules()
    lock_bar = latest_bar
    if lock_bar is None and current_trade_date is not None:
        lock_bar = {"trade_date": current_trade_date}

    def _price_ref() -> str:
        if latest_bar is None:
            return ""
        try:
            one = pd.DataFrame([latest_bar])
            return _price_reference_text(one, price_scale)
        except Exception:
            return ""

    sell_txt = _sell_block_status(rules, latest_bar)
    ref_txt = _price_ref()
    if state.position is not None:
        p = state.position
        if not _valid_trade_date(p.entry_trade_date):
            lock_txt = "【T+1锁仓中：买入交易日无法确认，按锁仓处理】"
        elif _bar_trade_date(lock_bar) is None:
            lock_txt = "【T+1锁仓中：无法确认最新交易日，按锁仓处理】"
        else:
            try:
                locked = bool(rules.is_locked_t1(p, lock_bar))
            except Exception:
                locked = True
            lock_txt = (
                "【T+1锁仓中：今日不可卖出/止损/止盈，解锁后按届时行情重判】"
                if locked else "【已解锁：可按实时行情卖出/止损/止盈】"
            )
        half_txt = "(TP1已平半仓，止损锁定，只能延伸TP2)" if p.half_closed else "(止损锁定，只能延伸TP1或TP2)"
        risk = _finite_positive(getattr(p, "initial_risk", None))
        if risk is None:
            diff = abs(float(p.entry) - float(p.sl))
            risk = diff if math.isfinite(diff) and diff > 0.0 else None
        realized_r = 0.0
        try:
            rv = float(getattr(p, "realized_R", 0.0) or 0.0)
            if math.isfinite(rv):
                realized_r = rv
        except (TypeError, ValueError, OverflowError):
            realized_r = 0.0
        if p.half_closed:
            tp1_px = _finite_positive(getattr(p, "tp1_exit_px", None)) or float(p.tp1)
            size_txt = (
                f"剩余仓位: 50%（TP1已于 {tp1_px:.2f} 自动平仓50%，已锁定 {realized_r:+.2f}R；"
                f"剩50%等待 TP2={p.tp2:.2f} 或原止损 {p.sl:.2f}）"
            )
            rem_weight = 0.5
        else:
            size_txt = f"剩余仓位: 100%（TP1={p.tp1:.2f} 尚未触发，触及后自动平50%）"
            rem_weight = 1.0
        pnl_txt = ""
        cur_close = None
        if latest_bar is not None:
            try:
                raw_c = latest_bar.get("close") if hasattr(latest_bar, "get") else latest_bar["close"]
            except Exception:
                raw_c = None
            cur_close = _finite_positive(raw_c)
        if risk is not None:
            if cur_close is not None:
                leg_r = ((cur_close - float(p.entry)) / risk) if p.side == "buy" else ((float(p.entry) - cur_close) / risk)
                rem_r = rem_weight * leg_r
                comb_r = realized_r + rem_r
                floor_r = realized_r - rem_weight
                pct_chg = ((cur_close - float(p.entry)) / float(p.entry) * 100.0) if float(p.entry) > 0 else 0.0
                if p.half_closed:
                    pnl_txt = (
                        f"\n盈亏快照: 初始1R风险={risk:.2f}，当前收={cur_close:.2f}({pct_chg:+.1f}%)，"
                        f"已落袋 {realized_r:+.2f}R + 剩半仓浮盈 {rem_r:+.2f}R = 合计约 {comb_r:+.2f}R"
                        f"（若打原止损总毛收益约 {floor_r:+.2f}R）"
                    )
                else:
                    pnl_txt = (
                        f"\n盈亏快照: 初始1R风险={risk:.2f}，当前收={cur_close:.2f}({pct_chg:+.1f}%)，"
                        f"整仓浮盈 {leg_r:+.2f}R"
                    )
            else:
                pnl_txt = f"\n盈亏快照: 初始1R风险={risk:.2f}"
        text = (
            f"持仓: {p.side} 入场{p.entry:.2f} 止损{p.sl:.2f} "
            f"tp1={p.tp1:.2f} tp2={p.tp2:.2f} {lock_txt} {half_txt}\n"
            f"{size_txt}{pnl_txt}\n"
            f"T+1语义: 锁仓期间即使盘中触及止损/止盈，也不会排队形成次日必成交订单；"
            f"解锁/开板后按届时实时行情重新判断是否成交。\n{sell_txt}"
        )
        if state.pending is not None and state.pending.side != p.side:
            o = state.pending
            text += (
                f"\n已挂反向平仓单: {o.kind} {o.side} 触发价{o.entry:.2f}"
                "（仅平仓不开空；T+1锁仓期间不会成交，解锁后触及即平仓；可 cancel 撤销）"
            )
        if ref_txt:
            text += "\n" + ref_txt
        return text
    if state.pending is not None:
        o = state.pending
        text = (
            f"挂单: {o.kind} {o.side} 入场{o.entry:.2f} 止损{o.sl:.2f} "
            f"tp1={o.tp1:.2f} tp2={o.tp2:.2f}（成交当日将进入 T+1 锁仓；"
            f"成交前不承诺次日一定成交）\n{sell_txt}"
        )
        if ref_txt:
            text += "\n" + ref_txt
        return text
    text = f"空仓，无挂单（仅可挂 buy 买单或 hold 观望）。\n{sell_txt}"
    if ref_txt:
        text += "\n" + ref_txt
    return text


def state_to_text(
    state,
    current_trade_date: int | None = None,
    latest_bar: Any = None,
    price_scale: float | None = None,
) -> str:
    """Backward-compatible alias for :func:`format_ashare_state`."""
    return format_ashare_state(
        state,
        current_trade_date=current_trade_date,
        latest_bar=latest_bar,
        price_scale=price_scale,
    )


SELECT_SYSTEM_ASHARE = """你是 A 股主板量化选股分析师。所有候选股票的代码、名称和真实日历日期均已严格匿名化，只提供匿名代号（如 S01..S20）和相对量化特征。行业列给的是申万一级行业真实名称（不是股票名称，也不含代码）。

你的任务：
在当前大盘环境与板块相对强弱背景下，从候选池中挑选 1 只最具备「多头波段价格行为交易价值」的标的（要求流动性良好、趋势健康或回踩 EMA20 企稳、未极端透支、符合当前大盘环境），
或者若整体环境极差/无合适标的则输出 "skip"。

候选表每一列的定义（务必按此理解，不要自行编造）：
- 代号：匿名代号，仅用于本次比较。
- 行业：该股票所属的申万一级行业真实名称，用于判断板块顺风/逆风与行业排名。
- 切片来源：该候选进入候选池的量化切片（sector-leaders 行业龙头 / ema20-pullback 均线回踩 / volume-breakout 放量突破 / random-exploration 随机探索）。
- 5日涨跌% / 20日涨跌%：最近 5 / 20 个交易日的涨跌幅，正数为上涨。
- 量比：当日成交量 / 过去 20 日平均成交量；大于 1 表示放量，小于 1 表示缩量。
- 距EMA20(ATR)： (最新收盘价 − 日线EMA20) / 日线ATR；正值表示在均线上方，负值表示在下方，绝对值越大偏离越远。
- 20日均额(亿)：过去 20 个交易日成交额均值，单位亿元，用来衡量流动性。
- 20日位置：0 = 处于近 20 日最低点，1 = 处于近 20 日最高点。
- "-" 表示该字段样本不足或数据缺失，代表未知；绝对不要把 "-" 当作 0 参与判断。

要求：
1. 至少认真比较两只候选（比较行业强弱、动量、量比、距均线位置与流动性），不要只看第一行。
2. 优先选择：行业排名靠前或板块相对强度为正、趋势健康或回踩 EMA20 企稳、量价配合、流动性充足且未极端透支的标的。
3. 如果 skip，必须在 thesis 中给出归类后的原因，例如：大盘环境极差 / 流动性不足 / 行业逆风 / 结构过度透支 / 无合适回踩或右侧结构 / 候选池整体质量不足。
4. 你只能从候选池里选或选 skip，不得编造代号，也不得提及任何真实代码、名称或日历日期。

环境分类（regime）可选：
{REGIMES}

只输出一个 JSON，不要任何别的文字：
{"select":"S03或skip","regime":"从上面选一个最贴切的大盘环境","thesis":"两到三句匿名选股理由：为何优于其他候选、风险点是什么（禁止提及任何真实代码/名称/日期）"}
"""


def _num_or_none(val: Any) -> float | None:
    if val is None or _is_bool_value(val):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) else None


def _fmt_num(val: Any, spec: str = ".2f", *, signed: bool = False) -> str:
    """缺失值统一显示 '-'，绝不伪装成 0.00。"""
    f = _num_or_none(val)
    if f is None:
        return "-"
    try:
        return format(f, ("+" if signed else "") + spec)
    except (ValueError, TypeError):
        return "-"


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
                lbl = "板块"
                if item.get("sector") or item.get("industry") or item.get("name"):
                    lbl = _sanitize_sector_name(
                        item.get("sector") or item.get("industry") or item.get("name")
                    ) or "未知行业"
                try:
                    rv = float(ret)
                    if not math.isfinite(rv):
                        top_strs.append(f"#{idx} {lbl}")
                    else:
                        # 统一口径：ret_20d 是小数收益率（0.05 = +5%），不再猜测。
                        rv *= 100.0
                        top_strs.append(f"#{idx} {lbl}({rv:+.1f}%)")
                except (TypeError, ValueError):
                    top_strs.append(f"#{idx} {lbl}")
        if top_strs:
            m_lines.append("近期强势板块参考: " + "，".join(top_strs))
    if m_lines:
        parts.append("【当前匿名大盘与板块摘要】\n" + "\n".join(m_lines))

    # 匿名候选表（绝对剥离 code / name / 日期；保留申万一级行业真实名称）
    header = "代号 | 行业 | 板块排名 | 切片来源 | 5日涨跌% | 20日涨跌% | 量比 | 距EMA20(ATR) | 20日均额(亿) | 20日位置"
    rows = [header]
    for c in candidates:
        alias = str(c.get("alias", ""))
        sector = _sanitize_sector_name(
            c.get("sector") or c.get("industry") or c.get("industry_name")
        ) or "-"
        stag = str(c.get("slice_tag", "-"))
        sector_rank_txt = "-"
        raw_rank = c.get("sector_rank")
        if raw_rank is not None and not isinstance(raw_rank, bool):
            try:
                rank_int = int(raw_rank)
            except (TypeError, ValueError):
                rank_int = None
            if rank_int is not None:
                sector_ret = _num_or_none(c.get("sector_ret_20d"))
                sector_rank_txt = (
                    f"#{rank_int}({sector_ret:+.1f}%)"
                    if sector_ret is not None else f"#{rank_int}"
                )
        r5 = _fmt_num(c.get("ret_5d"), ".2f", signed=True)
        r20 = _fmt_num(c.get("ret_20d"), ".2f", signed=True)
        vr = _fmt_num(c.get("vol_ratio"), ".2f")
        dist = _fmt_num(c.get("dist_ema20_atr"), ".2f", signed=True)
        amt = _fmt_num(c.get("avg_amount_yi"), ".2f")
        pos = _fmt_num(c.get("close_pos_20d"), ".2f")
        rows.append(
            f"{alias} | {sector} | {sector_rank_txt} | {stag} | {r5} | {r20} | {vr} | {dist} | {amt} | {pos}"
        )
    parts.append("【匿名候选股票池（最新截面，放最底部便于聚焦比较）】\n" + "\n".join(rows))
    return system, "\n\n".join(parts)
