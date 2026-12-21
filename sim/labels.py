"""三重障碍标签：对每局的成交，用 K 线客观算出复盘标签。
程序算，不靠 AI。打进每局 JSON 的 labels 字段。

标签（都以 R 为单位，R=初始风险 |entry-sl|）：
- tb_label: 三重障碍先碰哪个 tp/sl/time（以 tp1 为止盈障碍）
- mfe_R: 入场后最大浮盈（R）
- mae_R: 入场后最大浮亏（R，负数）
- mfe_bar: 第几根 K 线到最大浮盈（相对入场后）
- hold_to_time_R: 一直拿到时间障碍（局末）那一刻的 R
时间障碍 = 局内剩余 K 线走到 MAX_BARS 为止，不引入新数据。
"""
from __future__ import annotations
import math
import pandas as pd
from . import config as C, data as D
from .ashare_rules import _valid_trade_date


def _find_fill(ep: dict):
    """找成交步：优先读成交步的 position 快照。

    返回 (side, entry, sl, tp1, tp2, fill_bar_index, initial_risk,
          entry_trade_date, has_snapshot) 或 None。
    position 快照缺失时才回落到先前挂单。
    """
    side = entry = sl = tp1 = tp2 = None
    initial_risk = None
    entry_td = None
    fill_bar = None
    has_snapshot = False
    for s in ep["steps"]:
        if "decision" not in s:
            continue
        d = s["decision"]
        if d["action"] in ("place_stop", "place_limit") and d.get("entry"):
            side, entry, sl, tp1, tp2 = d["side"], d["entry"], d["sl"], d["tp1"], d["tp2"]
        if d["action"] == "filled":
            fill_bar = s["bar_index"]
            pos = s.get("position")
            if isinstance(pos, dict) and pos.get("entry") is not None:
                # 成交快照才是真实成交价/实际风险/买入交易日（可能被滑点改写）。
                has_snapshot = True
                side = pos.get("side", side)
                entry = pos.get("entry", entry)
                sl = pos.get("sl", sl)
                tp1 = pos.get("tp1", tp1)
                tp2 = pos.get("tp2", tp2)
                initial_risk = pos.get("initial_risk", initial_risk)
                entry_td = pos.get("entry_trade_date", entry_td)
            # 用成交价（extra.filled_at）当真实入场
            fa = (s.get("extra") or {}).get("filled_at")
            if fa and not has_snapshot:
                entry = fa
            break
    if fill_bar is None or entry is None or side is None:
        return None
    return (side, float(entry), float(sl), float(tp1), float(tp2), int(fill_bar),
            initial_risk, entry_td, has_snapshot)


def _bar_limit_down(bar) -> float | None:
    for key in ("limit_down", "low_limited"):
        try:
            if key not in bar:
                continue
            val = bar[key]
        except TypeError:
            continue
        try:
            f = float(val)
        except (TypeError, ValueError):
            continue
        if pd.notna(f) and f > 0:
            return f
    return None


def _bar_pre_close(bar) -> float | None:
    try:
        if "pre_close" not in bar:
            return None
        val = bar["pre_close"]
    except TypeError:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) and f > 0 else None


def _strict_bool_flag(val) -> bool:
    """严格解析 0/1、true/false 字符串；无法识别的非空值按不可执行 fail-closed。"""
    if val is None:
        return False
    try:
        if pd.isna(val):
            return False
    except (TypeError, ValueError):
        return True
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return float(val) != 0.0
    s = str(val).strip().lower()
    if s in ("1", "1.0", "true", "yes", "y", "t"):
        return True
    if s in ("0", "0.0", "false", "no", "n", "f", ""):
        return False
    # 未知取值无法证明可成交 -> fail-closed。
    return True


def _st_tristate(bar) -> bool | None:
    """三态解析 is_st：True=ST，False=确认非 ST，None=未知/缺值。

    平价板缺跌停价时，未知 ST 必须按 5% 保守阈值判定，不能按普通股 10%
    放行，否则 5% 一字跌停会被错误标成可执行。
    """
    try:
        if "is_st" not in bar:
            return None
        raw = bar["is_st"]
    except (KeyError, TypeError):
        return None
    if raw is None:
        return None
    try:
        if pd.isna(raw):
            return None
    except (TypeError, ValueError):
        return None
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return float(raw) != 0.0
    text = str(raw).strip().lower()
    if text in ("1", "1.0", "true", "yes", "y", "t"):
        return True
    if text in ("0", "0.0", "false", "no", "n", "f"):
        return False
    return None


def _bar_not_executable(bar) -> bool:
    """一字跌停或停牌无成交的 K 线无法卖出，不能作为可执行标签证据。"""
    # OHLC 缺失/NaN/非正 -> 无法证明成交，按不可执行处理（与 AShareRules 对齐）。
    for col in ("open", "high", "low", "close"):
        try:
            val = bar[col]
        except (KeyError, TypeError):
            return True
        try:
            f = float(val)
        except (TypeError, ValueError):
            return True
        if not math.isfinite(f) or f <= 0:
            return True
    susp = None
    try:
        if "is_suspended" in bar:
            susp = bar["is_suspended"]
    except TypeError:
        susp = None
    if _strict_bool_flag(susp):
        return True
    for col in ("volume", "tick_volume"):
        try:
            if col not in bar:
                continue
            val = bar[col]
        except TypeError:
            continue
        try:
            if pd.isna(val):
                return True
            f = float(val)
            if not math.isfinite(f) or f <= 0:
                return True
        except (TypeError, ValueError):
            # None / 非数值量能 -> fail-closed，绝不当作可执行。
            return True
    lo_lim = _bar_limit_down(bar)
    if lo_lim is not None:
        try:
            o, h = float(bar["open"]), float(bar["high"])
        except (KeyError, TypeError, ValueError):
            return True
        if o <= lo_lim + 1e-6 and h <= lo_lim + 1e-6:
            return True
    else:
        # 缺跌停价时与 AShareRules.is_sell_blocked 对称 fail-closed：
        # 平价一字板 + 无昨收无法证明非跌停；有昨收按 -9.5%/-4.5%(ST) 判断。
        try:
            o, h, lo, c = (float(bar["open"]), float(bar["high"]),
                           float(bar["low"]), float(bar["close"]))
        except (KeyError, TypeError, ValueError):
            return True
        flat = (abs(o - h) < 1e-6 and abs(h - lo) < 1e-6 and abs(lo - c) < 1e-6)
        if flat:
            pre_close = _bar_pre_close(bar)
            if pre_close is None:
                return True
            gain = c / pre_close - 1.0
            # 已知非 ST 用 -9.5%；ST 或未知状态都按 -4.5% 保守判定。
            threshold = 0.095 if _st_tristate(bar) is False else 0.045
            if gain <= -(threshold - 1e-9):
                return True
    return False


def compute_labels(ep: dict, df: pd.DataFrame, *, max_bar_index: int | None = None) -> dict:
    """算一局的三重障碍标签。没成交返回 {}。"""
    f = _find_fill(ep)
    if f is None:
        return {}
    side, entry, sl, tp1, tp2, fill_bar, snap_risk, snap_td, has_snapshot = f
    risk = float(snap_risk) if snap_risk is not None and pd.notna(snap_risk) and float(snap_risk) > 0 else abs(entry - sl)
    if risk <= 0:
        return {}

    # 时间障碍：入场后到局末（start_index + MAX_BARS）。
    # 实盘里实时 K 线可能还没走到第 start+MAX_BARS 根，这时用"已有的最后一根"当时间障碍，
    # 不死等未来数据（回测里 df 足够长，min 不改变结果）。
    start_index = int(ep.get("start_index") or 0)
    meta = ep.get("meta") if isinstance(ep.get("meta"), dict) else {}
    is_ashare_t1 = bool(meta.get("ashare"))
    if is_ashare_t1 and max_bar_index is not None:
        # A 股 T+1 / 跌停顺延会让实际退场晚于 MAX_BARS：允许时间障碍延伸到真实退场棒。
        end_bar = min(int(max_bar_index), len(df) - 1)
    elif max_bar_index is not None:
        end_bar = min(start_index + C.MAX_BARS, int(max_bar_index), len(df) - 1)
    else:
        end_bar = min(start_index + C.MAX_BARS, len(df) - 1)
    seg = df.iloc[fill_bar + 1:end_bar + 1]
    fill_trade_date = None
    if is_ashare_t1:
        if "trade_date" not in df.columns:
            # A 股 T+1 但没有交易日列 -> 无法证明任何一根已解锁，fail-closed。
            return {}
        if has_snapshot:
            # 成交快照明确写入（或明确为 None）的买入交易日才是唯一可信来源，
            # 绝不在 entry_trade_date=None 时用 df 回填伪造解锁证据。
            fill_trade_date = _valid_trade_date(snap_td)
        elif 0 <= fill_bar < len(df):
            fill_trade_date = _valid_trade_date(df["trade_date"].iloc[fill_bar])
        if fill_trade_date is None:
            # 无法证明 T+1 已解锁 -> fail-closed，绝不用当日行情伪造可执行证据。
            return {}
        # 只用真实日历日过滤：NaN/0/20240230 等非法交易日一律丢弃，
        # 保留严格晚于买入日的行（T+1 解锁）。
        keep = []
        for raw_td in seg["trade_date"]:
            td = _valid_trade_date(raw_td)
            keep.append(td is not None and td > fill_trade_date)
        seg = seg[keep]
    if len(seg) == 0:
        return {}

    def r_of(px):
        return (px - entry) / risk if side == "buy" else (entry - px) / risk

    mfe_R = mae_R = 0.0
    mfe_bar = 0
    tb_label = "time"       # 默认走到时间障碍
    tb_bar = len(seg)
    for k, (_, bar) in enumerate(seg.iterrows(), start=1):
        try:
            hi = float(bar["high"])
            lo = float(bar["low"])
            open_px = float(bar["open"])
            close_px = float(bar["close"])
        except (KeyError, TypeError, ValueError, OverflowError):
            # 坏 bar（None/对象/非数值）安全跳过，绝不让标签计算抛 TypeError。
            continue
        if not all(math.isfinite(v) for v in (hi, lo, open_px, close_px)):
            continue
        # 零价/负价是坏数据，不能当作真实极值：否则 low=0 会把 mae_R 污染成 -10R。
        if hi <= 0.0 or lo <= 0.0 or open_px <= 0.0 or close_px <= 0.0:
            continue
        # 浮盈浮亏：买单高点是最大浮盈、低点是最大浮亏；卖单相反
        up_R = r_of(hi) if side == "buy" else r_of(lo)
        dn_R = r_of(lo) if side == "buy" else r_of(hi)
        if up_R > mfe_R:
            mfe_R, mfe_bar = up_R, k
        if dn_R < mae_R:
            mae_R = dn_R
        # 三重障碍：先碰 tp1 还是 sl（只记第一次）
        if tb_label == "time":
            executable = not (is_ashare_t1 and _bar_not_executable(bar))
            if executable:
                if is_ashare_t1:
                    # 跳空开盘先判（开盘价已经越过障碍，盘中高低点不再有先后意义）。
                    # 必须严格限定在 A 股 T+1 分支内，原版 market_rules=None 路径保持迁移前行为。
                    if side == "buy":
                        if open_px <= sl:
                            tb_label, tb_bar = "sl", k
                        elif open_px >= tp1:
                            tb_label, tb_bar = "tp", k
                    else:
                        if open_px >= sl:
                            tb_label, tb_bar = "sl", k
                        elif open_px <= tp1:
                            tb_label, tb_bar = "tp", k
                if tb_label == "time":
                    hit_tp = (hi >= tp1) if side == "buy" else (lo <= tp1)
                    hit_sl = (lo <= sl) if side == "buy" else (hi >= sl)
                    if hit_tp and hit_sl:
                        tb_label, tb_bar = "sl", k      # 同根保守算止损先
                    elif hit_tp:
                        tb_label, tb_bar = "tp", k
                    elif hit_sl:
                        tb_label, tb_bar = "sl", k

    # 一直拿到时间障碍那一刻的 R（用局末最后一个有效收盘价；坏 bar 跳过）。
    last_close = None
    for _, bar in seg.iloc[::-1].iterrows():
        try:
            close_px = float(bar["close"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(close_px) and close_px > 0.0:
            last_close = close_px
            break
    if last_close is None:
        return {}
    hold_to_time_R = r_of(last_close)

    out = {
        "tb_label": tb_label,
        "tb_bar": tb_bar,
        "mfe_R": round(mfe_R, 3),
        "mae_R": round(mae_R, 3),
        "mfe_bar": mfe_bar,
        "hold_to_time_R": round(hold_to_time_R, 3),
        "entry": round(entry, 3),
        "risk": round(risk, 3),
        "end_bar": int(end_bar),
    }
    if "trade_date" in seg.columns and pd.notna(seg["trade_date"].iloc[-1]):
        out["end_trade_date"] = int(seg["trade_date"].iloc[-1])
    return out


if __name__ == "__main__":
    import json, glob
    df = D.load_m15()
    n = 0
    for p in sorted(glob.glob(str(C.EPISODES_DIR / "ep_*.json"))):
        ep = json.loads(open(p, encoding="utf-8").read())
        lab = compute_labels(ep, df)
        if lab:
            ep["labels"] = lab
            open(p, "w", encoding="utf-8").write(json.dumps(ep, ensure_ascii=False, indent=2))
            n += 1
    print(f"补打标签: {n} 局")
