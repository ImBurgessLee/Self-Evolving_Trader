"""A 股选股经验卡存储（按市场环境 JSONL，严格无未来函数）。"""
from __future__ import annotations

import json
import logging
import math
import os
import threading
import uuid
from datetime import date as _date
from pathlib import Path
from typing import Any

from .anonymizer import audit_card_payload
from .config import (
    OVERLAP_EXCLUDE_DAYS,
    SELECTION_CARDS_DIR,
    SELECTION_COMPRESS_KEEP,
    SELECTION_COMPRESS_TRIGGER,
    SELECTION_REGIMES,
    TRAIN_END,
)

_lock = threading.RLock()
_logger = logging.getLogger(__name__)


def _json_safe(obj: Any) -> Any:
    """递归把 NaN/Inf 等非有限浮点转成 None，保证严格 JSON 可落盘。

    选股卡里的 forward_eval / credit_R / features 在缺失或极端行情下可能
    是 NaN/Inf；``allow_nan=False`` 会直接抛 ValueError，写卡/归档/压缩日志
    就会中断。统一在序列化前清洗，字段结构保持不变。
    """
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(v) for v in obj]
    # numpy / Decimal 等标量：优先取 Python 原生值再清洗。
    item = getattr(obj, "item", None)
    if callable(item):
        try:
            return _json_safe(item())
        except (TypeError, ValueError):
            return obj
    return obj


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
    """Return a filesystem-safe, known regime; unknown values are logged."""
    default = SELECTION_REGIMES[0] if SELECTION_REGIMES else "震荡轮动"
    if SELECTION_REGIMES and regime in SELECTION_REGIMES:
        return regime
    if regime:
        # 防止路径注入
        clean = "".join(ch for ch in str(regime) if ch.isalnum() or ch in ("_", "-", " "))
        if clean and clean in (SELECTION_REGIMES or ()):
            return clean
    _logger.warning(
        "Unknown selection regime %r; falling back to %r", regime, default,
    )
    return default


def _finite_number(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _forward_value(card: dict, key: str) -> float | None:
    if not isinstance(card, dict):
        return None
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
    score, _has_excess, label = _score_info(card)
    return (score if score is not None else 0.0, label)


def _score_info(card: dict) -> tuple[float | None, bool, str]:
    """Return ``(score, has_excess, label)``.

    ``has_excess`` distinguishes a percentage excess return from a fallback
    ``net_R`` so the two units are NEVER compared numerically in one sort key.
    """
    for key, label in _SCORE_KEYS:
        val = _forward_value(card, key)
        if val is not None:
            return float(val), True, label
    nr = _finite_number(card.get("net_R"))
    if nr is not None:
        return float(nr), False, "交易净R"
    return None, False, "综合评分"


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


def _render_slice_tag(val: Any) -> str | None:
    """Slice tags are *strings*, never numbers; render only whitelisted chars."""
    if val is None or isinstance(val, bool):
        return None
    text = str(val).strip()
    if not text:
        return None
    clean = "".join(ch for ch in text if ch.isalnum() or ch in "-_ ")
    clean = " ".join(clean.split())[:48].strip()
    return clean or None


def _int_or_none(val: Any) -> int | None:
    f = _finite_number(val)
    if f is None or f != int(f):
        return None
    return int(f)


def _feature_or_top(card: dict, feats: dict, key: str) -> Any:
    """Prefer a non-None ``features`` value, then fall back to the card root."""
    val = feats.get(key)
    if val is not None:
        return val
    return card.get(key)


def _market_summary_bits(ms: Any) -> list[str]:
    """Extract the minimum market context (5d/20d/EMA20) without any dates."""
    if not isinstance(ms, dict):
        return []

    def _pick(*keys: str) -> float | None:
        for key in keys:
            if key in ms:
                val = _finite_number(ms.get(key))
                if val is not None:
                    return val
        return None

    ret5 = _pick(
        "指数5日涨跌%", "大盘5日涨跌%", "大盘5日%", "5日涨跌%",
        "ret_5d", "index_ret_5d",
    )
    ret20 = _pick(
        "指数20日涨跌%", "大盘20日涨跌%", "大盘20日%", "20日涨跌%",
        "ret_20d", "index_ret_20d",
    )
    above: bool | None = None
    for key in ("站上20日均线", "站上EMA20", "站上ema20", "above_ema20"):
        if key not in ms:
            continue
        raw = ms.get(key)
        if isinstance(raw, bool):
            above = raw
        elif raw is not None:
            text = str(raw).strip().lower()
            if text in ("是", "true", "1", "yes", "y"):
                above = True
            elif text in ("否", "false", "0", "no", "n"):
                above = False
        if above is not None:
            break

    bits: list[str] = []
    if ret5 is not None:
        bits.append(f"5日={ret5:+.2f}%")
    if ret20 is not None:
        bits.append(f"20日={ret20:+.2f}%")
    if above is not None:
        bits.append(f"站上EMA20={'是' if above else '否'}")
    if bits:
        return bits

    # Unknown-but-harmless summary keys: keep a few numeric/string values so the
    # prompt still sees the market context.  Date-like keys are never rendered.
    for key, val in ms.items():
        if str(key).lower() in ("as_of_date", "date", "trade_date", "end_trade_date"):
            continue
        num = _finite_number(val)
        if num is not None:
            bits.append(f"{key}={num:+.2f}")
        elif isinstance(val, str) and 0 < len(val.strip()) <= 32:
            bits.append(f"{key}={val.strip()}")
        if len(bits) >= 4:
            break
    return bits


def _render_card_block(c: dict, i: int = 1) -> str:
    """Render one anonymized selection card block (no code/name/date)."""
    if not isinstance(c, dict):
        c = {}
    score, _has_excess, score_label = _score_info(c)
    sc = float(score) if score is not None else 0.0
    # Exact-zero excess or no result is neutral, never a loss.
    if score is None or sc == 0.0:
        tag = "中性"
    elif sc > 0:
        tag = "正向"
    else:
        tag = "负向"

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
    sector_text = str(sector).strip() if sector is not None else ""
    avg_amount = c.get("avg_amount_yi")
    if avg_amount is None:
        avg_amount = feats.get("avg_amount_yi")
    avg_amount = _finite_number(avg_amount)

    f_items: list[str] = []
    slice_tag = _render_slice_tag(feats.get("slice_tag") or c.get("slice_tag"))
    if slice_tag:
        f_items.append(f"切片={slice_tag}")
    for k, label in (
        ("ret_5d", "5日%"),
        ("ret_20d", "20日%"),
        ("vol_ratio", "量比"),
        ("dist_ema20_atr", "距EMA20(ATR)"),
        ("close_pos_20d", "20日位置"),
    ):
        if k in feats and feats[k] is not None:
            v_num = _finite_number(feats[k])
            if v_num is not None:
                f_items.append(f"{label}={v_num:.2f}")
    feat_str = " ".join(f_items)

    parts = [f"[选股例{i} {tag} 环境={c.get('regime', '')} 主评分={primary}]"]
    if sector_text:
        parts.append(f"  板块: {sector_text}")

    # 板块排名 / 板块总数 / 板块 20 日涨跌（持久化在 features 内）。
    rank = _int_or_none(_feature_or_top(c, feats, "sector_rank"))
    total = _int_or_none(_feature_or_top(c, feats, "sector_total"))
    sector_ret = _finite_number(_feature_or_top(c, feats, "sector_ret_20d"))
    if rank is not None or total is not None:
        rank_txt = f"#{rank}" if rank is not None else "#?"
        if total is not None:
            rank_txt += f"/{total}"
        if sector_ret is not None:
            rank_txt += f"({sector_ret:+.2f}%)"
        parts.append(f"  板块排名: {rank_txt}")
    elif sector_ret is not None:
        parts.append(f"  板块20日涨跌: {sector_ret:+.2f}%")

    if feat_str:
        parts.append(f"  匿名特征: {feat_str}")
    if avg_amount is not None:
        parts.append(f"  流动性: 20日均额={avg_amount:.2f}亿")

    ms_bits = _market_summary_bits(c.get("market_summary"))
    if ms_bits:
        parts.append("  大盘: " + " ".join(ms_bits))

    if c.get("thesis"):
        parts.append(f"  当时逻辑: {str(c['thesis'])[:160]}")
    r_parts = []
    for k, lbl in (("excess_5d", "5日超额"), ("excess_10d", "10日超额"), ("excess_20d", "20日超额")):
        val = _forward_value(c, k)
        if val is not None:
            r_parts.append(f"{lbl}{val:+.2f}%")
    net_r = _finite_number(c.get("net_R"))
    if net_r is not None:
        r_parts.append(f"交易净R={net_r:+.3f}")
    if r_parts:
        parts.append("  后续结果: " + "，".join(r_parts))
    return "\n".join(parts)


def _split_selection_cards(cards: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """Exact-zero scores are neutral and never filed as wins or losses."""
    wins: list[dict] = []
    losses: list[dict] = []
    neutral: list[dict] = []
    for c in cards or []:
        if not isinstance(c, dict):
            continue
        score, _has_excess, _label = _score_info(c)
        if score is not None and score > 0:
            wins.append(c)
        elif score is not None and score < 0:
            losses.append(c)
        else:
            neutral.append(c)
    return wins, losses, neutral


def _selection_sector(card: dict) -> str:
    feats = card.get("features") if isinstance(card.get("features"), dict) else {}
    return str(card.get("sector") or feats.get("sector") or "").strip()


def _selection_slice(card: dict) -> str:
    feats = card.get("features") if isinstance(card.get("features"), dict) else {}
    return str(card.get("slice_tag") or feats.get("slice_tag") or "").strip()


def _abs_score(card: dict) -> float:
    score, _has_excess, _label = _score_info(card)
    return abs(float(score)) if score is not None else 0.0


def _score_sort_key(card: dict) -> tuple[int, float]:
    """Scale-safe ranking key: excess-% cards always outrank fallback net_R ones.

    ``excess_20d=1.0`` (%) and ``net_R=8.0`` live in different units, so they are
    never compared as bare numbers: the unit flag dominates the abs value.
    """
    score, has_excess, _label = _score_info(card)
    return (1 if has_excess else 0, abs(float(score)) if score is not None else 0.0)


def _selection_source(card: dict) -> str:
    """Compression bucket for a card: ``"ai"`` / ``"dummy"`` / ``"legacy"``."""
    meta = card.get("meta") if isinstance(card.get("meta"), dict) else {}
    src = str(card.get("source") or meta.get("source") or "").strip().lower()
    return src or "legacy"


def _fallback_keep_selection(
    side_cards: list[dict],
    keep_n: int,
) -> tuple[list[dict], list[dict], str]:
    """Deterministic diversity fallback: sector > slice > |score|, evenly spaced.

    P0-4: excess-% cards and fallback ``net_R`` cards are never compared in one
    pool.  The top tier (excess %) is filled first, and ``net_R`` cards may only
    use the slots the excess tier could not fill.
    """
    keep_n = max(0, int(keep_n))
    if len(side_cards) <= keep_n:
        return list(side_cards), [], "fallback(全留)"

    def _diverse_pick(pool: list[dict], need: int) -> list[dict]:
        """Pick up to ``need`` cards from one same-unit pool, sector/slice first."""
        if need <= 0:
            return []
        ordered = sorted(pool, key=_score_sort_key, reverse=True)
        picked: list[dict] = []
        seen_ids: set[Any] = set()
        seen_sectors: set[str] = set()
        seen_slices: set[str] = set()

        def _take(c: dict) -> None:
            cid = c.get("card_id")
            if cid in seen_ids:
                return
            seen_ids.add(cid)
            picked.append(c)

        for c in ordered:
            if len(picked) >= need:
                break
            sec = _selection_sector(c)
            if sec and sec not in seen_sectors:
                seen_sectors.add(sec)
                _take(c)
        for c in ordered:
            if len(picked) >= need:
                break
            sl = _selection_slice(c)
            if sl and sl not in seen_slices:
                seen_slices.add(sl)
                _take(c)
        if len(picked) < need:
            rest = [c for c in ordered if c.get("card_id") not in seen_ids]
            left = need - len(picked)
            if left >= len(rest):
                for c in rest:
                    _take(c)
            elif left > 0:
                if left == 1:
                    idxs = [0]
                else:
                    idxs = [round(i * (len(rest) - 1) / (left - 1)) for i in range(left)]
                for i in idxs:
                    _take(rest[i])
        for c in ordered:
            if len(picked) >= need:
                break
            _take(c)
        return picked[:need]

    # Strict two tiers: excess-% score first, net_R fallback only fills leftovers.
    excess_cards = [c for c in side_cards if _score_info(c)[1]]
    fallback_cards = [c for c in side_cards if not _score_info(c)[1]]
    kept = _diverse_pick(excess_cards, keep_n)
    if len(kept) < keep_n:
        kept.extend(_diverse_pick(fallback_cards, keep_n - len(kept)))
    kept = kept[:keep_n]
    kept_ids = {c.get("card_id") for c in kept}
    dropped = [c for c in side_cards if c.get("card_id") not in kept_ids]
    return kept, dropped, "fallback(板块|切片|score)"


def _append_jsonl(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for r in rows:
            # 归档/压缩日志同样必须是严格 JSON：先清洗 NaN/Inf。
            fh.write(json.dumps(
                _json_safe(r), ensure_ascii=False, allow_nan=False,
            ) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _is_train_selection_card(card: Any) -> bool:
    """Compression is only ever allowed for explicit train cards."""
    return isinstance(card, dict) and str(card.get("split")) == "train"


def _selection_compress_eligible(
    card: Any,
    *,
    as_of_date: int | None = None,
    source_filter: str | None = None,
    forbidden_codes: list[str] | None = None,
    forbidden_names: list[str] | None = None,
) -> bool:
    """Eligibility gate: mature train card, matching source, audit-clean."""
    if not _is_train_selection_card(card):
        return False
    maturity = _maturity_date(card)
    if maturity is None:
        return False
    if as_of_date is not None:
        # Only cards whose result is already known strictly before the cutoff
        # may enter compression.
        if maturity >= as_of_date:
            return False
    train_end = _date_to_int(TRAIN_END)
    if train_end is not None and maturity > train_end:
        return False
    if source_filter is not None and _selection_source(card) != source_filter:
        return False
    if audit_card_payload(
        card,
        _render_card_block(card, 1),
        forbidden_codes=forbidden_codes,
        forbidden_names=forbidden_names,
    ):
        return False
    return True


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

    def _archive_path(self, regime: str) -> Path:
        return self.cards_dir / "compressed_out" / f"{_safe_regime(regime)}.jsonl"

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
        # 唯一 pid+uuid 后缀：并发写同一 regime 文件时临时文件绝不互相覆盖；
        # 写盘前清洗 NaN/Inf 并用 allow_nan=False 保证严格 JSON。
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
        try:
            with tmp.open("w", encoding="utf-8") as fh:
                for c in cards:
                    fh.write(json.dumps(
                        _json_safe(c), ensure_ascii=False, allow_nan=False,
                    ) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

    def save_card(self, card: dict, *, compress_as_of_date: int | None = None,
                  forbidden_codes: list[str] | None = None,
                  forbidden_names: list[str] | None = None) -> dict | bool:
        """幂等保存一张选股经验卡（按 card_id 去重）；训练期安全违规返回 False。"""
        if not isinstance(card, dict):
            return False
        codes, names = self._merge_forbidden(forbidden_codes, forbidden_names)
        regime = _safe_regime(str(card.get("regime", "")))
        rec = dict(card)
        rec["regime"] = regime
        if card.get("source") is not None and str(card.get("source")).strip():
            rec["source"] = str(card.get("source")).strip()
        if not rec.get("card_id"):
            ep = rec.get("episode_id") or "sel"
            dt = _date_to_int(rec.get("as_of_date")) or 0
            rec["card_id"] = f"selcard_{ep}_{dt}"
        # P1: sector context / market summary live in ``features`` and at the
        # top level respectively; persist whatever the caller supplied so
        # retrieval can render it without re-deriving.
        feats_raw = rec.get("features")
        feats = dict(feats_raw) if isinstance(feats_raw, dict) else {}
        for key in ("sector_rank", "sector_total", "sector_ret_20d"):
            if feats.get(key) is None and rec.get(key) is not None:
                feats[key] = rec[key]
        rec["features"] = feats
        if rec.get("market_summary") is None:
            meta = rec.get("meta")
            selection = meta.get("selection") if isinstance(meta, dict) else None
            if isinstance(selection, dict) and selection.get("market_summary") is not None:
                rec["market_summary"] = selection["market_summary"]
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
            # 压缩归档掉的 card_id 也不允许重新写回活跃文件。
            archived = self._read_file(self._archive_path(regime))
            if any(c.get("card_id") == rec["card_id"] for c in archived):
                return rec
            existing.append(rec)
            self._write_file(path, existing)
            effective_as_of = (
                compress_as_of_date if compress_as_of_date is not None
                else rec.get("as_of_date")
            )
            effective_source = str(rec.get("source") or "").strip().lower() or None
            self.maybe_compress(
                regime,
                as_of_date=effective_as_of,
                source_filter=effective_source,
                forbidden_codes=codes,
                forbidden_names=names,
            )
        return rec

    def _archived_ids(self, regime: str | None = None) -> set[Any]:
        """All card_ids ever archived for ``regime`` (or all regimes)."""
        if regime is not None:
            paths = [self._archive_path(regime)]
        else:
            archive_dir = self.cards_dir / "compressed_out"
            paths = sorted(archive_dir.glob("*.jsonl")) if archive_dir.exists() else []
        ids: set[Any] = set()
        for path in paths:
            for card in self._read_file(path):
                if isinstance(card, dict) and card.get("card_id") is not None:
                    ids.add(card.get("card_id"))
        return ids

    def load_cards(self, regime: str | None = None) -> list[dict]:
        with _lock:
            if regime is not None:
                path = self._path(regime)
                if path.name.startswith("_"):
                    return []
                archived = self._archived_ids(regime)
                return [
                    c for c in self._read_file(path)
                    if isinstance(c, dict) and c.get("card_id") not in archived
                ]
            if not self.cards_dir.exists():
                return []
            out: list[dict] = []
            for p in sorted(self.cards_dir.glob("*.jsonl")):
                # 下划线开头是压缩日志等辅助文件，绝不是选股卡。
                if p.name.startswith("_"):
                    continue
                archived = self._archived_ids(p.stem)
                out.extend(
                    c for c in self._read_file(p)
                    if isinstance(c, dict) and c.get("card_id") not in archived
                )
            return out

    def pick_cards(
        self,
        regime: str,
        as_of_date: int,
        max_cards: int = 10,
        *,
        forbidden_codes: list[str] | None = None,
        forbidden_names: list[str] | None = None,
        source_filter: str | None = None,
        allow_legacy: bool = False,
        overlap_exclude_days: int = OVERLAP_EXCLUDE_DAYS,
    ) -> list[dict]:
        """严格无未来函数检索：仅返回 train 且 available_at < as_of_date 且 <= TRAIN_END 的卡。"""
        codes, names = self._merge_forbidden(forbidden_codes, forbidden_names)
        cutoff = _date_to_int(as_of_date)
        train_end = _date_to_int(TRAIN_END)
        if cutoff is None:
            return []
        source_filter = str(source_filter).strip().lower() if source_filter else None
        overlap_days = max(0, int(overlap_exclude_days or 0))
        raw = self.load_cards(regime)
        # R2-P0-9: a card archived by a LATER cross-section was still active at
        # this earlier as_of_date.  Include archived originals whose
        # ``archived_at_as_of`` is strictly later than the query cutoff, then
        # dedupe by card_id so a short archive replay is never double counted.
        for archived_card in self._read_file(self._archive_path(regime)):
            if not isinstance(archived_card, dict):
                continue
            archived_at = _date_to_int(archived_card.get("archived_at_as_of"))
            if archived_at is None or archived_at <= cutoff:
                # Unknown archive time, or already compressed at this cutoff:
                # the card did not exist in that earlier cross-section.
                continue
            raw.append(archived_card)
        seen_card_ids: set[Any] = set()
        deduped_raw: list[dict] = []
        for card in raw:
            if not isinstance(card, dict):
                continue
            cid = card.get("card_id")
            if cid is not None:
                if cid in seen_card_ids:
                    continue
                seen_card_ids.add(cid)
            deduped_raw.append(card)
        raw = deduped_raw
        eligible = []
        for c in raw:
            if not isinstance(c, dict):
                continue
            split = c.get("split")
            if split is not None and str(split) != "train":
                continue
            # 三态来源隔离：ai 只吃 ai，dummy 只吃 dummy；空来源/legacy 在
            # 显式 source_filter 下默认拒绝，只有 allow_legacy=True 才放行。
            src = _selection_source(c)
            if source_filter is not None:
                if src != source_filter:
                    if not (allow_legacy and src == "legacy"):
                        continue
            if overlap_days > 0:
                as_of = _date_to_int(c.get("as_of_date"))
                if as_of is not None:
                    d1 = _date(as_of // 10000, (as_of // 100) % 100, as_of % 100)
                    d2 = _date(cutoff // 10000, (cutoff // 100) % 100, cutoff % 100)
                    if abs((d1 - d2).days) <= overlap_days:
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

        # P1-B: 分开"超额百分比"与"net_R 兜底"两个量纲，绝不放进同一个数值 key。
        excess_wins: list[dict] = []
        excess_losses: list[dict] = []
        fallback_wins: list[dict] = []
        fallback_losses: list[dict] = []
        neutral: list[dict] = []
        for c in eligible:
            score, has_excess, _label = _score_info(c)
            if score is None:
                neutral.append(c)
            elif score > 0:
                (excess_wins if has_excess else fallback_wins).append(c)
            elif score < 0:
                (excess_losses if has_excess else fallback_losses).append(c)
            else:
                neutral.append(c)
        excess_wins.sort(key=lambda c: _score_info(c)[0], reverse=True)
        excess_losses.sort(key=lambda c: _score_info(c)[0])
        fallback_wins.sort(key=lambda c: _score_info(c)[0], reverse=True)
        fallback_losses.sort(key=lambda c: _score_info(c)[0])
        wins = excess_wins + fallback_wins
        losses = excess_losses + fallback_losses

        max_cards = max(0, int(max_cards))
        half = max(1, max_cards // 2)
        picked = wins[:half] + losses[:max_cards - half]
        if len(picked) < max_cards:
            used = {id(c) for c in picked}
            rest = [c for c in wins + losses if id(c) not in used]
            picked.extend(rest[:max_cards - len(picked)])
        if len(picked) < max_cards and neutral:
            picked.extend(neutral[:max_cards - len(picked)])
        return picked[:max_cards]

    def maybe_compress(
        self,
        regime: str,
        *,
        as_of_date: int | None = None,
        source_filter: str | None = None,
        forbidden_codes: list[str] | None = None,
        forbidden_names: list[str] | None = None,
        trigger: int = SELECTION_COMPRESS_TRIGGER,
        keep: int = SELECTION_COMPRESS_KEEP,
    ) -> dict:
        """Compress an over-full side, archiving drops and logging the event.

        Cards are strictly partitioned into an ``eligible`` pool (matured train
        card, provably available strictly before ``as_of_date``, matching
        ``source_filter`` and passing the leak audit) and an ``untouched`` pool.
        Only eligible cards may be sorted, dropped or archived; immature /
        non-train / other-source / leaking cards are preserved verbatim.

        Compression always runs per ``source`` bucket (``ai`` / ``dummy`` /
        ``legacy``) independently, so Dummy selection cards never mix with or
        evict AI selection cards.
        """
        safe = _safe_regime(regime)
        trigger = max(1, int(trigger))
        keep = max(0, int(keep))
        codes, names = self._merge_forbidden(forbidden_codes, forbidden_names)
        requested_as_of = as_of_date is not None
        cutoff = _date_to_int(as_of_date) if requested_as_of else None
        source_filter = str(source_filter).strip().lower() if source_filter else None
        path = self._path(safe)
        with _lock:
            cards = self._read_file(path)
            base = {
                "regime": safe,
                "trigger": trigger,
                "keep": keep,
                "as_of_date": cutoff,
                "compressed": False,
                "sides": {},
                "kept": len(cards),
                "untouched": 0,
                "dropped": 0,
            }
            if not cards:
                return base
            # An invalid explicit cutoff cannot prove maturity: fail closed and
            # leave every card untouched.
            if requested_as_of and cutoff is None:
                base["untouched"] = len(cards)
                return base

            # 1) Strict partition.  Anything not provably eligible is untouched
            #    and must never participate in ranking, archiving or eviction.
            eligible: list[dict] = []
            untouched: list[dict] = []
            for c in cards:
                if _selection_compress_eligible(
                    c,
                    as_of_date=cutoff,
                    source_filter=source_filter,
                    forbidden_codes=codes,
                    forbidden_names=names,
                ):
                    eligible.append(c)
                else:
                    untouched.append(c)
            base["untouched"] = len(untouched)
            if not eligible:
                return base

            # 2) Compress eligible cards only, per source bucket.
            buckets: dict[str, list[dict]] = {}
            for c in eligible:
                buckets.setdefault(_selection_source(c), []).append(c)
            dropped_ids: set[int] = set()
            archive_rows: list[dict] = []
            logs: list[dict] = []
            sides: dict[str, dict] = {}
            changed = False
            for bucket in sorted(buckets):
                wins, losses, _neutral = _split_selection_cards(buckets[bucket])
                for name, side_cards in (("正向", wins), ("负向", losses)):
                    side_key = f"{bucket}:{name}"
                    if len(side_cards) < trigger:
                        sides[side_key] = {"before": len(side_cards),
                                           "kept": len(side_cards)}
                        continue
                    kept, dropped, how = _fallback_keep_selection(side_cards, keep)
                    sides[side_key] = {
                        "before": len(side_cards), "kept": len(kept),
                        "dropped": len(dropped), "how": how,
                    }
                    if not dropped:
                        # ``keep`` already covers the whole side: nothing is
                        # archived, rewritten or logged.
                        continue
                    for c in dropped:
                        dropped_ids.add(id(c))
                        # Remember the cutoff that triggered compression: an
                        # earlier backtest cross-section must still be able to
                        # retrieve this card (it was alive at that point in time).
                        archived = dict(c)
                        archived["archived_at_as_of"] = cutoff
                        archive_rows.append(archived)
                    changed = True
                    logs.append({
                        "regime": safe,
                        "source": bucket,
                        "side": name,
                        "how": how,
                        "trigger": trigger,
                        "keep": keep,
                        "as_of_date": cutoff,
                        "untouched": len(untouched),
                        "kept": [c.get("card_id") for c in kept],
                        "dropped": [c.get("card_id") for c in dropped],
                    })
            kept_cards = [c for c in cards if id(c) not in dropped_ids]
            if archive_rows:
                # 3) Archive append is idempotent by card_id; flush+fsync happen
                #    inside ``_append_jsonl`` before the active file is rewritten.
                archive_path = self._archive_path(safe)
                existing_archive = self._read_file(archive_path)
                archived_ids = {
                    c.get("card_id") for c in existing_archive
                    if isinstance(c, dict) and c.get("card_id") is not None
                }
                rows_to_append: list[dict] = []
                for row in archive_rows:
                    if not isinstance(row, dict):
                        continue
                    cid = row.get("card_id")
                    if cid is not None and cid in archived_ids:
                        continue
                    if cid is not None:
                        archived_ids.add(cid)
                    rows_to_append.append(row)
                _append_jsonl(archive_path, rows_to_append)
            if logs:
                _append_jsonl(self.cards_dir / "_compress_log.jsonl", logs)
            if changed:
                self._write_file(path, kept_cards)
            base.update({
                "compressed": changed,
                "sides": sides,
                "kept": len(kept_cards),
                "dropped": len(archive_rows),
            })
            return base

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
        # ``load_cards`` already skips underscore-prefixed helper files such as
        # ``_compress_log.jsonl`` so they are never counted as cards here.
        cards = self.load_cards()
        by_regime: dict[str, int] = {}
        wins = 0
        losses = 0
        matured_train = 0
        train_end = _date_to_int(TRAIN_END)
        for c in cards:
            if not isinstance(c, dict):
                continue
            reg = str(c.get("regime", "unknown"))
            by_regime[reg] = by_regime.get(reg, 0) + 1
            if _score_of(c) > 0:
                wins += 1
            elif _score_of(c) < 0:
                losses += 1
            if _is_train_selection_card(c):
                maturity = _maturity_date(c)
                if maturity is not None and (
                    train_end is None or maturity <= train_end
                ):
                    matured_train += 1
        return {
            "total": len(cards),
            "by_regime": by_regime,
            "wins": wins,
            "losses": losses,
            "matured_train": matured_train,
        }
