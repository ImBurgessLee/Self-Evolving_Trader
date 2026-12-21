"""Anti-memorization anonymizer, leak auditor, and Decider wrapper."""
from __future__ import annotations

import copy
import math
import re
import threading
from dataclasses import dataclass
from decimal import InvalidOperation

import pandas as pd

from sim.engine import BarDecision, EpisodeState, ZonePlan

from .calendar import format_relative_labels, round_price

_PRICE_COLS: tuple[str, ...] = (
    "open", "high", "low", "close",
    "ema20", "atr",
    "pre_close", "high_limited", "low_limited",
    "limit_up", "limit_down",
)

_RE_YEAR = re.compile(r"(?<![\d.])(201[5-9]|202[0-9])(?!\d|\.\d|[wWmMkK]\b)")
_RE_DATE_SEP = re.compile(r"(?<!\d)(20[12]\d[-/]\d{1,2}[-/]\d{1,2})(?!\d)")
_RE_DATE_COMPACT = re.compile(r"(?<!\d)(20[12]\d(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01]))(?!\d)")
_RE_EXCHANGE_CODE = re.compile(r"(?<!\d)\d{6}\.(?:SH|SZ|BJ|SI)(?![A-Za-z0-9_])", re.IGNORECASE)
# 裸代码两侧都不能紧邻数字或小数点：归一化价格 0.301205 里的 301205
# 只是小数位，不是创业板代码。尾部只排除“数字”或“小数点+数字”，
# 这样句末标点（如“代码 600519.”）仍能被准确抓到。
_RE_ASHARE_BARE_CODE = re.compile(
    r"(?<![\d.])(?:(?:60[0135]|00[0-3]|30[01]|688|689|920|430)\d{3}|8[2378]\d{4})(?!\d|\.\d)"
)
# 申万一级行业指数原始代码（如 801010 / 801010.SI）。带交易所后缀的由
# _RE_EXCHANGE_CODE 先抓；这里只抓自由文本/行业名里的裸 801xxx，OHLCV 数字行豁免。
_RE_SW_INDEX_BARE_CODE = re.compile(r"(?<!\d)801\d{3}(?!\d|\.(?:SH|SZ|BJ|SI)\b)", re.IGNORECASE)

_NUM_TOKEN = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_RE_NUM_TOKEN = re.compile(rf"^{_NUM_TOKEN}$")
_RE_NUMERIC_CSV = re.compile(rf"(?<!\d){_NUM_TOKEN}(?:\s*,\s*{_NUM_TOKEN}){{4,}}(?!\d)")
_RE_BAR_LABEL = re.compile(r"^\s*(?:D[+-]?\d+|B\d+)\b")

_MAX_UNSCALED_PRICE = 1_000_000.0
_MIN_UNSCALED_PRICE = 0.01


def _is_bool_value(value: object) -> bool:
    return isinstance(value, bool) or type(value).__name__ == "bool_"

# 全市场股票名可能多达 3000+ 个：逐条 `name in text` 每次扫描虽快，但
# audit_card_payload 会扫描多个字段 + 两条 bars，累计就慢了。按黑名单
# 列表对象缓存一条 alternation 正则，首次编译 ~5ms，之后每次扫描 <0.1ms。
_NAME_SCAN_CACHE: dict[int, tuple[list[str], "re.Pattern[str] | None"]] = {}
_NAME_SCAN_LOCK = threading.Lock()
_NAME_SCAN_CACHE_MAX = 8


def _name_scan_pattern(names: list[str] | None) -> "re.Pattern[str] | None":
    if not names:
        return None
    key = id(names)
    with _NAME_SCAN_LOCK:
        cached = _NAME_SCAN_CACHE.get(key)
        if cached is not None and cached[0] is names:
            return cached[1]
    clean = sorted(
        {str(n).strip() for n in (names or []) if len(str(n).strip()) >= 2},
        key=len,
        reverse=True,
    )
    pattern = re.compile("|".join(re.escape(name) for name in clean)) if clean else None
    with _NAME_SCAN_LOCK:
        if len(_NAME_SCAN_CACHE) >= _NAME_SCAN_CACHE_MAX:
            _NAME_SCAN_CACHE.clear()
        # 同时持有 list 引用，保证 id 不会被新对象复用后命中脏缓存。
        _NAME_SCAN_CACHE[key] = (names, pattern)
    return pattern


class PromptLeakError(RuntimeError):
    """Raised BEFORE an outbound LLM call when the prompt leaks real identifiers."""

    def __init__(self, violations: list[str]) -> None:
        self.violations: list[str] = list(violations or [])
        super().__init__("Prompt leak blocked: " + "; ".join(self.violations))


@dataclass
class EpisodeAnonymizer:
    """Re-bases an episode's prices to anchor_close = 100.0 and strips calendar dates."""

    alias: str
    sector_name: str
    real_code: str
    real_name: str
    anchor_close: float
    anchor_trade_date: int

    def __post_init__(self) -> None:
        try:
            anchor = float(self.anchor_close)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"anchor_close must be a finite positive number, got {self.anchor_close!r}") from exc
        if _is_bool_value(self.anchor_close) or not math.isfinite(anchor) or anchor <= 0.0:
            raise ValueError(f"anchor_close must be positive, got {self.anchor_close}")

    @property
    def scale(self) -> float:
        return 100.0 / float(self.anchor_close)

    def scale_price(self, px: float) -> float:
        return float(px) * self.scale

    def unscale_price(self, px: float) -> float:
        """把归一化价反算成真实价；非法/越界/取整失败一律返回 0.0。"""
        if px is None or _is_bool_value(px):
            return 0.0
        try:
            norm = float(px)
        except (TypeError, ValueError, OverflowError):
            return 0.0
        if not math.isfinite(norm) or norm <= 0.0:
            return 0.0
        try:
            real = norm / self.scale
        except (ArithmeticError, ValueError):
            return 0.0
        if (not math.isfinite(real) or real < _MIN_UNSCALED_PRICE
                or real > _MAX_UNSCALED_PRICE):
            return 0.0
        try:
            rounded = round_price(real)
        except (InvalidOperation, ValueError, TypeError, OverflowError):
            return 0.0
        if not math.isfinite(rounded) or rounded <= 0.0:
            return 0.0
        return rounded

    def scale_df(
        self,
        df: pd.DataFrame,
        *,
        trading_dates: list[int] | None = None,
    ) -> pd.DataFrame:
        """Return a copied DataFrame with price columns scaled and rel_label attached."""
        out = df.copy()
        s = self.scale
        # 提示词需要展示归一化 tick（真实 0.01 元 × scale）；把比例挂在
        # DataFrame.attrs 上，不把真实价格或真实代码带进 outbound prompt。
        try:
            out.attrs["price_scale"] = float(s)
        except Exception:
            pass
        for col in _PRICE_COLS:
            if col in out.columns:
                out[col] = pd.to_numeric(out[col], errors="coerce") * s
        if out.empty:
            out["rel_label"] = pd.Series(dtype=str)
        else:
            out["rel_label"] = format_relative_labels(
                out,
                self.anchor_trade_date,
                trading_dates=trading_dates,
            )
        return out

    def scale_state(self, state: EpisodeState) -> EpisodeState:
        """Return a deep copy of EpisodeState with all prices and risk scaled."""
        cloned = copy.deepcopy(state)
        if cloned.pending is not None:
            cloned.pending.entry = self.scale_price(cloned.pending.entry)
            cloned.pending.sl = self.scale_price(cloned.pending.sl)
            cloned.pending.tp1 = self.scale_price(cloned.pending.tp1)
            cloned.pending.tp2 = self.scale_price(cloned.pending.tp2)
        if cloned.position is not None:
            cloned.position.entry = self.scale_price(cloned.position.entry)
            cloned.position.sl = self.scale_price(cloned.position.sl)
            cloned.position.tp1 = self.scale_price(cloned.position.tp1)
            cloned.position.tp2 = self.scale_price(cloned.position.tp2)
            if cloned.position.initial_risk > 0.0:
                cloned.position.initial_risk = self.scale_price(cloned.position.initial_risk)
            if cloned.position.tp1_exit_px is not None:
                cloned.position.tp1_exit_px = self.scale_price(cloned.position.tp1_exit_px)
        if cloned.risk > 0.0:
            cloned.risk = self.scale_price(cloned.risk)
        return cloned

    def unscale_plan(self, plan: ZonePlan) -> ZonePlan:
        """Return a copy of ZonePlan with upper/lower unscaled back to real prices."""
        out = copy.copy(plan)
        # 非有限/布尔/非正数会被 unscale_price 清零，绝不留 NaN/Inf 给引擎。
        out.upper = self.unscale_price(getattr(out, "upper", 0.0))
        out.lower = self.unscale_price(getattr(out, "lower", 0.0))
        return out

    def unscale_decision(self, dec: BarDecision) -> BarDecision:
        """Return a copy of BarDecision with every price field sanitized and unscaled."""
        out = copy.copy(dec)
        for field in ("entry", "sl", "tp1", "tp2", "upper", "lower"):
            val = getattr(out, field, 0.0)
            setattr(out, field, self.unscale_price(val))
        return out


def validate_unscaled_decision(
    dec: BarDecision,
    *,
    atr: float | None = None,
    min_tp1_atr: float | None = None,
) -> tuple[bool, str]:
    """Validate a long opening decision after unscaling and 0.01 rounding.

    The check is intentionally limited to ``place_stop`` / ``place_limit`` with
    ``side="buy"``.  Hold/cancel/modify and reverse-close sell orders do not
    carry a complete long entry structure and therefore pass through unchanged.
    """
    if dec is None or not hasattr(dec, "action"):
        return False, "决策为空"
    action = str(getattr(dec, "action", "") or "")
    side = str(getattr(dec, "side", "") or "")
    if action not in ("place_stop", "place_limit") or side != "buy":
        return True, ""

    rounded: dict[str, float] = {}
    labels = {"entry": "入场价", "sl": "止损价", "tp1": "TP1", "tp2": "TP2"}
    for field in ("entry", "sl", "tp1", "tp2"):
        raw = getattr(dec, field, None)
        if raw is None or _is_bool_value(raw):
            return False, f"多单{labels[field]}不是有效有限正数"
        try:
            val = float(raw)
        except (TypeError, ValueError, OverflowError):
            return False, f"多单{labels[field]}不是有效有限正数"
        if not math.isfinite(val) or val <= 0.0:
            return False, f"多单{labels[field]}不是有效有限正数"
        try:
            val = round_price(val)
        except (InvalidOperation, ValueError, TypeError, OverflowError):
            return False, f"多单{labels[field]}取整失败"
        if not math.isfinite(val) or val <= 0.0:
            return False, f"多单{labels[field]}取整后不是有限正数"
        rounded[field] = val

    if not (rounded["sl"] < rounded["entry"]):
        return False, (
            f"反算取整后多单止损未低于入场: sl={rounded['sl']:.2f} "
            f"entry={rounded['entry']:.2f}"
        )
    if not (rounded["entry"] < rounded["tp1"]):
        return False, (
            f"反算取整后多单 TP1 未高于入场: entry={rounded['entry']:.2f} "
            f"tp1={rounded['tp1']:.2f}"
        )
    if not (rounded["tp1"] <= rounded["tp2"]):
        return False, (
            f"反算取整后多单 TP1 高于 TP2: tp1={rounded['tp1']:.2f} "
            f"tp2={rounded['tp2']:.2f}"
        )

    if atr is not None and min_tp1_atr is not None:
        if not _is_bool_value(atr) and not _is_bool_value(min_tp1_atr):
            try:
                atr_val = float(atr)
                mult = float(min_tp1_atr)
            except (TypeError, ValueError, OverflowError):
                atr_val, mult = 0.0, 0.0
            if math.isfinite(atr_val) and math.isfinite(mult) and atr_val > 0.0 and mult > 0.0:
                required = atr_val * mult
                actual = rounded["tp1"] - rounded["entry"]
                if actual + 1e-9 < required:
                    return False, (
                        f"多单 TP1 距入场仅 {actual:.2f}，不足最小要求 "
                        f"{required:.2f}（{mult:g} ATR）"
                    )
    return True, ""


def _line_at(text: str, start: int, end: int) -> str:
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", end)
    if line_end < 0:
        line_end = len(text)
    return text[line_start:line_end]


def _is_numeric_csv_field(text: str, start: int, end: int) -> bool:
    """True when the matched token is a numeric field in a >=5-column CSV row.

    Raw OHLCV payloads often end with an integer volume such as ``2024`` or
    ``801010``. Those are data, not calendar/index leaks. Only all-numeric
    comma-separated rows are exempted; prose such as ``2024 年行情`` is not.
    """
    if not text or start < 0 or end <= start:
        return False
    line = _line_at(text, start, end)
    if line.count(",") < 4:
        return False
    fields = [part.strip() for part in line.split(",")]
    if len(fields) < 5 or not all(_RE_NUM_TOKEN.fullmatch(part) for part in fields):
        return False
    token = text[start:end].strip()
    # 成交量通常是第 5/6 列；只在数字行尾部字段上豁免，避免把正文里的
    # “2024,2025,...”之类年份列表也放过。
    return any(field == token for field in fields[4:])


def _looks_like_bar_line(line: str) -> bool:
    """Recognise rendered 60m/1d bar rows so bare volumes are not audited as codes."""
    if not line or not _RE_BAR_LABEL.match(line):
        return False
    return len(re.findall(_NUM_TOKEN, line)) >= 6


def _strip_numeric_csv(text: str) -> str:
    """Remove embedded numeric CSV payloads (>=5 fields) from free text."""
    return _RE_NUMERIC_CSV.sub(" ", text or "")


def _non_bar_free_text(text: str) -> str:
    """Return only free-text portions of a prompt, excluding rendered K-line rows."""
    blocks: list[str] = []
    for line in str(text or "").splitlines():
        if _looks_like_bar_line(line):
            continue
        cleaned = _strip_numeric_csv(line)
        if cleaned.strip():
            blocks.append(cleaned)
    return "\n".join(blocks)


def audit_no_leak(
    text: str,
    forbidden_codes: list[str] | None = None,
    forbidden_names: list[str] | None = None,
) -> list[str]:
    """Scan prompt/trace text for stock identifiers or calendar dates.

    Returns a list of descriptive violation strings (empty list means PASS).
    """
    if not text:
        return []

    violations: list[str] = []
    seen: set[str] = set()

    def _add(msg: str) -> None:
        if msg not in seen:
            seen.add(msg)
            violations.append(msg)

    for raw_code in (forbidden_codes or []):
        code = str(raw_code).strip()
        if not code:
            continue
        bare = code.split(".")[0]
        is_bare_code = len(bare) == 6 and bare.isdigit() and bare == code
        # 裸 6 位黑名单代码与 _RE_ASHARE_BARE_CODE 使用完全相同的边界：
        # 小数内部（0.301205）绝不误杀，句末点号（代码 600519.）仍命中。
        if not is_bare_code and re.search(re.escape(code), text, flags=re.IGNORECASE):
            _add(f"Leaked stock code: {code}")
        if len(bare) == 6 and bare.isdigit():
            if re.search(rf"(?<![\d.]){re.escape(bare)}(?!\d|\.\d)", text):
                _add(f"Leaked bare 6-digit code: {bare}")

    name_pattern = _name_scan_pattern(forbidden_names)
    if name_pattern is not None:
        for m in name_pattern.finditer(text):
            _add(f"Leaked stock name: {m.group(0)}")

    for m in _RE_DATE_SEP.finditer(text):
        _add(f"Leaked date string: {m.group(1)}")

    for m in _RE_DATE_COMPACT.finditer(text):
        _add(f"Leaked compact date string: {m.group(1)}")

    for m in _RE_YEAR.finditer(text):
        if (_is_numeric_csv_field(text, m.start(), m.end())
                or _looks_like_bar_line(_line_at(text, m.start(), m.end()))):
            continue
        _add(f"Leaked calendar year: {m.group(1)}")

    for m in _RE_EXCHANGE_CODE.finditer(text):
        _add(f"Leaked exchange stock code: {m.group(0)}")

    for m in _RE_SW_INDEX_BARE_CODE.finditer(text):
        if (_is_numeric_csv_field(text, m.start(), m.end())
                or _looks_like_bar_line(_line_at(text, m.start(), m.end()))):
            continue
        _add(f"Leaked SW industry index code: {m.group(0)}")

    return violations


def audit_free_text(
    text: str,
    forbidden_codes: list[str] | None = None,
    forbidden_names: list[str] | None = None,
) -> list[str]:
    """Audit free-text / narrative fields for ANY identifiable A-share stock code.

    Unlike :func:`audit_no_leak`, this additionally flags bare 6-digit A-share
    codes (e.g. 600519 / 000858 / 300750 / 688981) written by an LLM into
    narrative fields.  It is meant for `thesis` / `reason` / `zone_reason` /
    `sector` / `after` / `outcome` / `zone_text`, NOT for raw OHLCV `bars` CSV
    lines where 6-digit volume integers are legitimate.
    """
    if not text:
        return []
    violations = list(
        audit_no_leak(text, forbidden_codes=forbidden_codes, forbidden_names=forbidden_names)
    )
    seen = set(violations)

    def _add(msg: str) -> None:
        if msg not in seen:
            seen.add(msg)
            violations.append(msg)

    for m in _RE_ASHARE_BARE_CODE.finditer(str(text)):
        _add(f"Leaked bare A-share code: {m.group(0)}")
    return violations


def audit_card_payload(
    card: dict,
    rendered_text: str = "",
    *,
    forbidden_codes: list[str] | None = None,
    forbidden_names: list[str] | None = None,
) -> list[str]:
    """Audit an experience card's narrative fields plus its rendered text.

    Returns a deduplicated list of violations (empty list means PASS).
    """
    if not isinstance(card, dict):
        return ["Invalid card payload"]

    violations: list[str] = []

    def _collect(items: list[str]) -> None:
        for v in items:
            if v not in violations:
                violations.append(v)

    def _text(val) -> str:
        return val if isinstance(val, str) else ("" if val is None else str(val))

    result = card.get("result") if isinstance(card.get("result"), dict) else {}
    features = card.get("features") if isinstance(card.get("features"), dict) else {}
    for field in (
        "thesis", "reason", "zone_reason", "zone_text", "after", "sector",
        "bars_struct", "h1_struct",
    ):
        _collect(audit_free_text(
            _text(card.get(field)),
            forbidden_codes=forbidden_codes,
            forbidden_names=forbidden_names,
        ))
    _collect(audit_free_text(
        _text(result.get("outcome")),
        forbidden_codes=forbidden_codes,
        forbidden_names=forbidden_names,
    ))
    _collect(audit_free_text(
        _text(features.get("sector")),
        forbidden_codes=forbidden_codes,
        forbidden_names=forbidden_names,
    ))

    if rendered_text:
        # 原始 OHLCV CSV 行里的 6 位整数成交量是合法行情数据，绝不能因为
        # 长得像裸代码而被误杀。先把 bars / h1_bars 原文从渲染文本里剥离，
        # 剩余文本按全量黑名单审计（代码 + 名称 + 日期）。
        non_bar_text = rendered_text
        bar_payloads: list[str] = []
        for raw in (card.get("bars"), card.get("h1_bars")):
            bar_str = str(raw or "")
            if not bar_str:
                continue
            bar_payloads.append(bar_str)
            if bar_str in non_bar_text:
                non_bar_text = non_bar_text.replace(bar_str, "")
        # 剥离原始 bars 后的剩余文本按全量自由文本规则审计：裸 A 股代码
        # （含北交所 920002/830799）在结构/叙述文本里出现必须被抓到。
        _collect(audit_free_text(
            non_bar_text,
            forbidden_codes=forbidden_codes,
            forbidden_names=forbidden_names,
        ))
        # 行情行本身仍要审计日期/年份/带交易所后缀的代码与股票名称；
        # 不传 forbidden_codes，避免把 6 位整数成交量当成裸代码。
        for bar_str in bar_payloads:
            _collect(audit_no_leak(
                bar_str,
                forbidden_codes=None,
                forbidden_names=forbidden_names,
            ))
    return violations


class AnonymizedDeciderWrapper:
    """Wraps any Decider to enforce price re-basing, relative dates, and leak auditing."""

    def __init__(
        self,
        inner,
        anonymizer: EpisodeAnonymizer,
        trading_dates: list[int] | None = None,
        forbidden_codes: list[str] | None = None,
        forbidden_names: list[str] | None = None,
    ) -> None:
        self.inner = inner
        self.anonymizer = anonymizer
        self.trading_dates = trading_dates
        codes = list(forbidden_codes or [])
        if anonymizer.real_code and anonymizer.real_code not in codes:
            codes.append(anonymizer.real_code)
        names = list(forbidden_names or [])
        if anonymizer.real_name and anonymizer.real_name not in names:
            names.append(anonymizer.real_name)
        self.forbidden_codes = codes
        self.forbidden_names = names
        self.audit_violations: list[str] = []
        self.audit_checks: int = 0
        # P0-2: pre-call outbound gate. AIDecider exposes `pre_call_audit`, so bind
        # our auditor before any HTTP request is issued.
        if hasattr(inner, "pre_call_audit"):
            inner.pre_call_audit = self._pre_call_audit

    @property
    def usage(self):
        return getattr(self.inner, "usage", {"prompt": 0, "completion": 0, "calls": 0})

    @property
    def last_trace(self):
        return getattr(self.inner, "last_trace", None)

    def _pre_call_audit(self, phase: str, system: str, user: str) -> None:
        """Audit both prompt halves and abort outbound calls on any leak."""
        hits: list[str] = []
        for key, content in (("system", system), ("user", user)):
            if isinstance(content, str) and content:
                self.audit_checks += 1
                # K 线原文里的 6 位整数成交量不是股票代码：先按“无禁区代码”
                # 审计整段（日期/名称/交易所后缀仍要抓），再只在非 K 线自由文本
                # 段上执行裸代码检查。
                found = audit_no_leak(
                    content,
                    forbidden_codes=None,
                    forbidden_names=self.forbidden_names,
                )
                free_text = _non_bar_free_text(content)
                found += audit_no_leak(
                    free_text,
                    forbidden_codes=self.forbidden_codes,
                    forbidden_names=self.forbidden_names,
                )
                found += audit_free_text(
                    free_text,
                    forbidden_codes=self.forbidden_codes,
                    forbidden_names=self.forbidden_names,
                )
                for hit in found:
                    if hit in hits:
                        continue
                    msg = f"[{phase}:{key}] {hit}"
                    self.audit_violations.append(msg)
                    hits.append(hit)
        if hits:
            raise PromptLeakError(hits)

    def _audit_trace(self, phase: str) -> None:
        trace = self.last_trace
        if not isinstance(trace, dict):
            return
        for key in ("system", "user"):
            content = trace.get(key)
            if isinstance(content, str) and content:
                self.audit_checks += 1
                hits = audit_no_leak(
                    content,
                    forbidden_codes=self.forbidden_codes,
                    forbidden_names=self.forbidden_names,
                )
                for h in hits:
                    self.audit_violations.append(f"[{phase}:{key}] {h}")

    def plan(self, warmup: pd.DataFrame) -> ZonePlan:
        scaled_warmup = self.anonymizer.scale_df(warmup, trading_dates=self.trading_dates)
        raw_plan = self.inner.plan(scaled_warmup)
        # Secondary check only for deciders without a pre-call hook (e.g. DummyDecider);
        # AIDecider is already audited before every outbound request.
        if not hasattr(self.inner, "pre_call_audit"):
            self._audit_trace("plan")
        return self.anonymizer.unscale_plan(raw_plan)

    def decide(self, ctx: pd.DataFrame, state: EpisodeState) -> BarDecision:
        scaled_ctx = self.anonymizer.scale_df(ctx, trading_dates=self.trading_dates)
        scaled_state = self.anonymizer.scale_state(state)
        raw_dec = self.inner.decide(scaled_ctx, scaled_state)
        if not hasattr(self.inner, "pre_call_audit"):
            self._audit_trace("decide")
        out = self.anonymizer.unscale_decision(raw_dec)
        ok, why = validate_unscaled_decision(out)
        if not ok:
            # 反算取整后若已坍缩成不可能成交的多单结构，直接降级为 hold，
            # 绝不把同价/倒挂价位交给撮合引擎。
            out = copy.copy(out)
            out.action = "hold"
            out.side = ""
            out.entry = out.sl = out.tp1 = out.tp2 = 0.0
            out.reason = (f"反算校验失败，拒绝下单：{why}；" + str(getattr(out, "reason", ""))).strip()
        return out

    def audit_summary(self) -> dict:
        return {
            "passed": len(self.audit_violations) == 0,
            "violations": list(self.audit_violations),
            "checks_run": self.audit_checks,
        }
