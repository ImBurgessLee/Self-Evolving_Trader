"""A 股选股经验卡存储（按市场环境 JSONL，严格无未来函数）。"""
from __future__ import annotations

import json
import math
import os
import threading
from datetime import date as _date
from pathlib import Path
from typing import Any

from .anonymizer import audit_card_payload
from .config import SELECTION_CARDS_DIR, SELECTION_REGIMES, TRAIN_END

_lock = threading.RLock()


def _date_to_int(val: Any) -> int | None:
    """严格解析真实存在的 YYYYMMDD 日历日；任何非法值返回 None（fail-closed）。"""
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
        s = str(val).strip().replace("-", "").replace("/", "")
        if len(s) != 8 or not s.isdigit():
            return None
        d = int(s)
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


def _safe_regime(regime: str) -> str:
    if SELECTION_REGIMES and regime in SELECTION_REGIMES:
        return regime
    if regime:
        # 防止路径注入
        clean = "".join(ch for ch in str(regime) if ch.isalnum() or ch in ("_", "-", " "))
        if clean and clean in (SELECTION_REGIMES or ()):
            return clean
    return SELECTION_REGIMES[0] if SELECTION_REGIMES else "震荡轮动"


def _finite_number(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _forward_value(card: dict, key: str) -> float | None:
    ev = card.get("forward_eval") or {}
    if isinstance(ev, dict):
        val = _finite_number(ev.get(key))
        if val is not None:
            return val
    return _finite_number(card.get(key))


_SCORE_KEYS: tuple[tuple[str, str], ...] = (
    ("excess_20d", "20日超额"),
    ("excess_return_20d", "20日超额"),
    ("excess_10d", "10日超额"),
    ("excess_return_10d", "10日超额"),
    ("excess_5d", "5日超额"),
    ("excess_return_5d", "5日超额"),
    ("excess_return", "超额"),
)


def _primary_score(card: dict) -> tuple[float, str]:
    """统一主评分与其显式标签：20 日超额 > 10 日超额 > 其它 > 交易净 R。"""
    for key, label in _SCORE_KEYS:
        val = _forward_value(card, key)
        if val is not None:
            return val, label
    nr = _finite_number(card.get("net_R"))
    if nr is not None:
        return float(nr), "交易净R"
    return 0.0, "综合评分"


def _score_of(card: dict) -> float:
    return _primary_score(card)[0]


def _maturity_date(card: dict) -> int | None:
    """卡片可被安全使用的最晚日期：所有可能揭晓结果的日期取最大值。"""
    if _has_unprovable_maturity(card):
        # 有结果数字却没有揭晓日期 -> 无法证明已成熟，绝不返回可训练日期。
        return None
    dates: list[int] = []
    for key in ("available_at", "end_trade_date"):
        d = _date_to_int(card.get(key))
        if d is not None:
            dates.append(d)
    ev = card.get("forward_eval") or {}
    if isinstance(ev, dict):
        for key in ("date_5d", "date_10d", "date_20d", "max_maturity_date"):
            d = _date_to_int(ev.get(key))
            if d is not None:
                dates.append(d)
    return max(dates) if dates else None


_MATURITY_HORIZONS: tuple[int, ...] = (5, 10, 20)


def _has_unprovable_maturity(card: dict) -> bool:
    """True 表示卡片带着收益数字却缺少对应的揭晓日期（无法证明已成熟）。"""
    if not isinstance(card, dict):
        return True
    raw_ev = card.get("forward_eval")
    if raw_ev is not None and not isinstance(raw_ev, dict):
        # forward_eval 结构非法 -> 无法证明成熟。
        return True
    ev = raw_ev or {}

    def _has_any(*vals: Any) -> bool:
        return any(_finite_number(v) is not None for v in vals)

    # 1) 任何非空原始日期字段都必须是真实日历日，否则 fail-closed。
    for raw in (
        card.get("as_of_date"),
        card.get("available_at"),
        card.get("end_trade_date"),
        ev.get("date_5d"),
        ev.get("date_10d"),
        ev.get("date_20d"),
        ev.get("max_maturity_date"),
    ):
        if raw is not None and raw != "" and _date_to_int(raw) is None:
            return True

    # 2) 每个 horizon 的 8 个槽位（ev + 顶层）只要有一个有限数字，
    #    就必须有对应的有效 date_{h}d。
    for h in _MATURITY_HORIZONS:
        if _has_any(
            ev.get(f"excess_{h}d"),
            ev.get(f"excess_return_{h}d"),
            ev.get(f"stock_{h}d"),
            ev.get(f"bench_{h}d"),
            card.get(f"excess_{h}d"),
            card.get(f"excess_return_{h}d"),
            card.get(f"stock_{h}d"),
            card.get(f"bench_{h}d"),
        ) and _date_to_int(ev.get(f"date_{h}d")) is None:
            return True
    # 3) 整体超额（ev + 顶层）必须带有效 max_maturity_date。
    if _has_any(ev.get("excess_return"), card.get("excess_return")) \
            and _date_to_int(ev.get("max_maturity_date")) is None:
        return True
    # 4) 交易净 R 必须带有效 end_trade_date。
    if _finite_number(card.get("net_R")) is not None \
            and _date_to_int(card.get("end_trade_date")) is None:
        return True
    return False


def _render_card_block(c: dict, i: int = 1) -> str:
    """Render one anonymized selection card block (no code/name/date)."""
    sc, score_label = _primary_score(c)
    tag = "正向" if sc > 0 else "负向"
    feats = c.get("features") or {}
    if not isinstance(feats, dict):
        feats = {}
    ev = c.get("forward_eval") or {}
    if not isinstance(ev, dict):
        ev = {}

    # 主评分口径统一、显式标注（与 _score_of 同一优先级）。
    if score_label == "综合评分":
        primary = f"{score_label}{sc:+.2f}"
    elif score_label == "交易净R":
        primary = f"{score_label}={sc:+.3f}"
    else:
        primary = f"{score_label}{sc:+.2f}%"

    sector = c.get("sector") or feats.get("sector")
    avg_amount = c.get("avg_amount_yi")
    if avg_amount is None:
        avg_amount = feats.get("avg_amount_yi")
    avg_amount = _finite_number(avg_amount)

    feat_str = ""
    if feats:
        f_items = []
        for k, label in (
            ("slice_tag", "切片"),
            ("ret_5d", "5日%"),
            ("ret_20d", "20日%"),
            ("vol_ratio", "量比"),
            ("dist_ema20_atr", "距EMA20(ATR)"),
            ("close_pos_20d", "20日位置"),
        ):
            if k in feats and feats[k] is not None:
                v = feats[k]
                v_num = _finite_number(v)
                if v_num is not None:
                    f_items.append(f"{label}={v_num:.2f}")
        feat_str = " ".join(f_items)

    parts = [f"[选股例{i} {tag} 环境={c.get('regime', '')} 主评分={primary}]"]
    if sector:
        parts.append(f"  板块: {sector}")
    if feat_str:
        parts.append(f"  匿名特征: {feat_str}")
    if avg_amount is not None:
        parts.append(f"  流动性: 20日均额={avg_amount:.2f}亿")
    if c.get("thesis"):
        parts.append(f"  当时逻辑: {str(c['thesis'])[:160]}")
    r_parts = []
    for k, lbl in (("excess_5d", "5日超额"), ("excess_10d", "10日超额"), ("excess_20d", "20日超额")):
        val = _finite_number(ev.get(k))
        if val is not None:
            r_parts.append(f"{lbl}{val:+.2f}%")
    net_r = _finite_number(c.get("net_R"))
    if net_r is not None:
        r_parts.append(f"交易净R={net_r:+.3f}")
    if r_parts:
        parts.append("  后续结果: " + "，".join(r_parts))
    return "\n".join(parts)


class SelectionCardStore:
    """按市场环境（regime）分文件存储选股经验卡。"""

    def __init__(
        self,
        cards_dir: Path | str = SELECTION_CARDS_DIR,
        *,
        forbidden_codes: list[str] | None = None,
        forbidden_names: list[str] | None = None,
    ):
        self.cards_dir = Path(cards_dir)
        self.forbidden_codes: list[str] = list(forbidden_codes or [])
        self.forbidden_names: list[str] = list(forbidden_names or [])

    def _merge_forbidden(
        self,
        forbidden_codes: list[str] | None = None,
        forbidden_names: list[str] | None = None,
    ) -> tuple[list[str], list[str]]:
        """合并 store 级默认黑名单与调用级黑名单（去重保序）。"""
        codes = list(self.forbidden_codes)
        seen_codes = set(codes)
        for raw in (forbidden_codes or []):
            code = str(raw).strip()
            if code and code not in seen_codes:
                seen_codes.add(code)
                codes.append(code)
        names = list(self.forbidden_names)
        seen_names = set(names)
        for raw in (forbidden_names or []):
            name = str(raw).strip()
            if name and name not in seen_names:
                seen_names.add(name)
                names.append(name)
        return codes, names

    def _path(self, regime: str) -> Path:
        return self.cards_dir / f"{_safe_regime(regime)}.jsonl"

    def _read_file(self, path: Path) -> list[dict]:
        if not path.exists():
            return []
        out = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out

    def _write_file(self, path: Path, cards: list[dict]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            for c in cards:
                fh.write(json.dumps(c, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)

    def save_card(self, card: dict, *, forbidden_codes: list[str] | None = None,
                  forbidden_names: list[str] | None = None) -> dict | bool:
        """幂等保存一张选股经验卡（按 card_id 去重）；训练期安全违规返回 False。"""
        codes, names = self._merge_forbidden(forbidden_codes, forbidden_names)
        regime = _safe_regime(str(card.get("regime", "")))
        rec = dict(card)
        rec["regime"] = regime
        if not rec.get("card_id"):
            ep = rec.get("episode_id") or "sel"
            dt = _date_to_int(rec.get("as_of_date")) or 0
            rec["card_id"] = f"selcard_{ep}_{dt}"
        # P0-1: 持久化可训练日期（未来结果揭晓之后才允许作为训练样本）。
        available_at = _maturity_date(rec)
        if available_at is None:
            # 无法证明成熟（缺揭晓日期）-> 拒绝写卡。
            return False
        rec["available_at"] = available_at
        train_end = _date_to_int(TRAIN_END)
        split = rec.get("split")
        if split is not None and str(split) != "train":
            return False
        if train_end is not None and available_at > train_end:
            return False
        # P0-2: 写卡前审计叙述字段与渲染文本，任何代码/名称/日期/年份泄露都拒绝。
        if audit_card_payload(
            rec,
            _render_card_block(rec, 1),
            forbidden_codes=codes,
            forbidden_names=names,
        ):
            return False
        path = self._path(regime)
        with _lock:
            existing = self._read_file(path)
            if any(c.get("card_id") == rec["card_id"] for c in existing):
                return rec
            existing.append(rec)
            self._write_file(path, existing)
        return rec

    def load_cards(self, regime: str | None = None) -> list[dict]:
        with _lock:
            if regime is not None:
                return self._read_file(self._path(regime))
            if not self.cards_dir.exists():
                return []
            out: list[dict] = []
            for p in sorted(self.cards_dir.glob("*.jsonl")):
                out.extend(self._read_file(p))
            return out

    def pick_cards(
        self,
        regime: str,
        as_of_date: int,
        max_cards: int = 10,
        *,
        forbidden_codes: list[str] | None = None,
        forbidden_names: list[str] | None = None,
    ) -> list[dict]:
        """严格无未来函数检索：仅返回 train 且 available_at < as_of_date 且 <= TRAIN_END 的卡。"""
        codes, names = self._merge_forbidden(forbidden_codes, forbidden_names)
        cutoff = _date_to_int(as_of_date)
        train_end = _date_to_int(TRAIN_END)
        if cutoff is None:
            return []
        raw = self.load_cards(regime)
        eligible = []
        for c in raw:
            if not isinstance(c, dict):
                continue
            split = c.get("split")
            if split is not None and str(split) != "train":
                continue
            # P0-1: 绝不信任存储的 available_at，每次都按实际揭晓日期重算。
            avail = _maturity_date(c)
            if avail is None:
                continue
            if avail >= cutoff:
                continue
            if train_end is not None and avail > train_end:
                continue
            # P0-2: 读取时再次审计，泄露卡绝不进入提示词。
            if audit_card_payload(
                c,
                _render_card_block(c, 1),
                forbidden_codes=codes,
                forbidden_names=names,
            ):
                continue
            eligible.append(c)

        wins = sorted((c for c in eligible if _score_of(c) > 0), key=_score_of, reverse=True)
        losses = sorted((c for c in eligible if _score_of(c) <= 0), key=_score_of)

        half = max(1, max_cards // 2)
        picked = wins[:half] + losses[:max_cards - half]
        if len(picked) < max_cards:
            used = {c.get("card_id") for c in picked}
            rest = [c for c in wins + losses if c.get("card_id") not in used]
            picked.extend(rest[:max_cards - len(picked)])
        return picked[:max_cards]

    def format_cards_text(
        self,
        cards: list[dict],
        *,
        forbidden_codes: list[str] | None = None,
        forbidden_names: list[str] | None = None,
    ) -> str:
        """输出匿名选股经验卡文本（绝不含代码/名称/日期）。"""
        if not cards:
            return ""
        codes, names = self._merge_forbidden(forbidden_codes, forbidden_names)
        lines = []
        for i, c in enumerate(cards, 1):
            if not isinstance(c, dict):
                continue
            # 无法证明成熟的卡（非法 as_of_date/date_20d 或缺失揭晓日期）绝不渲染。
            if _has_unprovable_maturity(c):
                continue
            block = _render_card_block(c, i)
            # P0-2: 渲染前 + 渲染后双重审计，泄露文本绝不进入提示词。
            if audit_card_payload(
                c,
                block,
                forbidden_codes=codes,
                forbidden_names=names,
            ):
                continue
            lines.append(block)
        return "\n\n".join(lines)

    def stats(self) -> dict:
        cards = self.load_cards()
        by_regime: dict[str, int] = {}
        wins = 0
        losses = 0
        for c in cards:
            reg = str(c.get("regime", "unknown"))
            by_regime[reg] = by_regime.get(reg, 0) + 1
            if _score_of(c) > 0:
                wins += 1
            elif _score_of(c) < 0:
                losses += 1
        return {
            "total": len(cards),
            "by_regime": by_regime,
            "wins": wins,
            "losses": losses,
        }
