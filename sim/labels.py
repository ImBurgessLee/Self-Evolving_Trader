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
import pandas as pd
from . import config as C, data as D


def _find_fill(ep: dict):
    """找成交步：返回 (entry, side, sl, tp1, tp2, fill_bar_index) 或 None。"""
    side = entry = sl = tp1 = tp2 = None
    fill_bar = None
    for s in ep["steps"]:
        if "decision" not in s:
            continue
        d = s["decision"]
        if d["action"] in ("place_stop", "place_limit") and d.get("entry"):
            side, entry, sl, tp1, tp2 = d["side"], d["entry"], d["sl"], d["tp1"], d["tp2"]
        if d["action"] == "filled":
            fill_bar = s["bar_index"]
            # 用成交价（extra.filled_at）当真实入场
            fa = s.get("extra", {}).get("filled_at")
            if fa:
                entry = fa
            break
    if fill_bar is None or entry is None or side is None:
        return None
    return side, float(entry), float(sl), float(tp1), float(tp2), int(fill_bar)


def compute_labels(ep: dict, df: pd.DataFrame) -> dict:
    """算一局的三重障碍标签。没成交返回 {}。"""
    f = _find_fill(ep)
    if f is None:
        return {}
    side, entry, sl, tp1, tp2, fill_bar = f
    risk = abs(entry - sl)
    if risk <= 0:
        return {}

    # 时间障碍：入场后到局末（start_index + MAX_BARS）。
    # 实盘里实时 K 线可能还没走到第 start+MAX_BARS 根，这时用"已有的最后一根"当时间障碍，
    # 不死等未来数据（回测里 df 足够长，min 不改变结果）。
    end_bar = min(ep["start_index"] + C.MAX_BARS, len(df) - 1)
    seg = df.iloc[fill_bar + 1:end_bar + 1]
    is_ashare_t1 = bool(ep.get("meta", {}).get("ashare")) and "trade_date" in df.columns
    fill_trade_date = None
    if is_ashare_t1 and 0 <= fill_bar < len(df):
        raw_td = df["trade_date"].iloc[fill_bar]
        if pd.notna(raw_td):
            fill_trade_date = int(raw_td)
            seg = seg[seg["trade_date"].astype(int) > fill_trade_date]
    if len(seg) == 0:
        return {}

    def r_of(px):
        return (px - entry) / risk if side == "buy" else (entry - px) / risk

    mfe_R = mae_R = 0.0
    mfe_bar = 0
    tb_label = "time"       # 默认走到时间障碍
    tb_bar = len(seg)
    for k, (_, bar) in enumerate(seg.iterrows(), start=1):
        hi, lo = float(bar["high"]), float(bar["low"])
        # 浮盈浮亏：买单高点是最大浮盈、低点是最大浮亏；卖单相反
        up_R = r_of(hi) if side == "buy" else r_of(lo)
        dn_R = r_of(lo) if side == "buy" else r_of(hi)
        if up_R > mfe_R:
            mfe_R, mfe_bar = up_R, k
        if dn_R < mae_R:
            mae_R = dn_R
        # 三重障碍：先碰 tp1 还是 sl（只记第一次）
        if tb_label == "time":
            hit_tp = (hi >= tp1) if side == "buy" else (lo <= tp1)
            hit_sl = (lo <= sl) if side == "buy" else (hi >= sl)
            if hit_tp and hit_sl:
                tb_label, tb_bar = "sl", k      # 同根保守算止损先
            elif hit_tp:
                tb_label, tb_bar = "tp", k
            elif hit_sl:
                tb_label, tb_bar = "sl", k

    # 一直拿到时间障碍那一刻的 R（用局末收盘）
    last_close = float(seg.iloc[-1]["close"])
    hold_to_time_R = r_of(last_close)

    return {
        "tb_label": tb_label,
        "tb_bar": tb_bar,
        "mfe_R": round(mfe_R, 3),
        "mae_R": round(mae_R, 3),
        "mfe_bar": mfe_bar,
        "hold_to_time_R": round(hold_to_time_R, 3),
        "entry": round(entry, 3),
        "risk": round(risk, 3),
    }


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
