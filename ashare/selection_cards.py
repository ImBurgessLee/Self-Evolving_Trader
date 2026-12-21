"""A 股选股经验卡存储（按市场环境 JSONL，严格无未来函数）。"""
from __future__ import annotations

import json
import math
import os
import threading
from pathlib import Path
from typing import Any

from .config import SELECTION_CARDS_DIR, SELECTION_REGIMES, TRAIN_END

_lock = threading.RLock()


def _date_to_int(val: Any) -> int | None:
    if val is None:
        return None
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    s = str(val).strip().replace("-", "").replace("/", "")
    if len(s) >= 8 and s[:8].isdigit():
        return int(s[:8])
    return None


def _safe_regime(regime: str) -> str:
    if SELECTION_REGIMES and regime in SELECTION_REGIMES:
        return regime
    if regime:
        # 防止路径注入
        clean = "".join(ch for ch in str(regime) if ch.isalnum() or ch in ("_", "-", " "))
        if clean and clean in (SELECTION_REGIMES or ()):
            return clean
    return SELECTION_REGIMES[0] if SELECTION_REGIMES else "震荡轮动"


def _score_of(card: dict) -> float:
    for key in ("excess_return_20d", "excess_return_5d", "excess_return"):
        val = card.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            return float(val)
    ev = card.get("forward_eval") or {}
    for key in ("excess_20d", "excess_5d", "excess_return", "excess_10d"):
        val = ev.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            return float(val)
    nr = card.get("net_R")
    if isinstance(nr, (int, float)) and not isinstance(nr, bool) and math.isfinite(nr):
        return float(nr)
    return 0.0


class SelectionCardStore:
    """按市场环境（regime）分文件存储选股经验卡。"""

    def __init__(self, cards_dir: Path | str = SELECTION_CARDS_DIR):
        self.cards_dir = Path(cards_dir)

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

    def save_card(self, card: dict) -> dict:
        """幂等保存一张选股经验卡（按 card_id 去重）。"""
        regime = _safe_regime(str(card.get("regime", "")))
        rec = dict(card)
        rec["regime"] = regime
        if not rec.get("card_id"):
            ep = rec.get("episode_id") or "sel"
            dt = _date_to_int(rec.get("as_of_date")) or 0
            rec["card_id"] = f"selcard_{ep}_{dt}"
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

    def pick_cards(self, regime: str, as_of_date: int, max_cards: int = 10) -> list[dict]:
        """严格无未来函数检索：仅返回 end_trade_date < as_of_date 且 <= TRAIN_END 的卡。"""
        cutoff = _date_to_int(as_of_date)
        train_end = _date_to_int(TRAIN_END)
        if cutoff is None:
            return []
        raw = self.load_cards(regime)
        eligible = []
        for c in raw:
            end_td = _date_to_int(c.get("end_trade_date"))
            if end_td is None:
                continue
            if end_td >= cutoff:
                continue
            if train_end is not None and end_td > train_end:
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

    def format_cards_text(self, cards: list[dict]) -> str:
        """输出匿名选股经验卡文本（绝不含代码/名称/日期）。"""
        if not cards:
            return ""
        lines = []
        for i, c in enumerate(cards, 1):
            sc = _score_of(c)
            tag = "正向" if sc > 0 else "负向"
            feats = c.get("features") or {}
            feat_str = ""
            if isinstance(feats, dict) and feats:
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
                        f_items.append(f"{label}={v:.2f}" if isinstance(v, float) else f"{label}={v}")
                feat_str = " ".join(f_items)
            parts = [f"[选股例{i} {tag} 环境={c.get('regime', '')}]"]
            if feat_str:
                parts.append(f"  匿名特征: {feat_str}")
            if c.get("thesis"):
                parts.append(f"  当时逻辑: {str(c['thesis'])[:160]}")
            ev = c.get("forward_eval") or {}
            r_parts = []
            for k, lbl in (("excess_5d", "5日超额"), ("excess_10d", "10日超额"), ("excess_20d", "20日超额")):
                if ev.get(k) is not None:
                    r_parts.append(f"{lbl}{float(ev[k]):+.2f}%")
            if c.get("net_R") is not None:
                r_parts.append(f"交易净R={float(c['net_R']):+.3f}")
            if r_parts:
                parts.append("  后续结果: " + "，".join(r_parts))
            lines.append("\n".join(parts))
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
