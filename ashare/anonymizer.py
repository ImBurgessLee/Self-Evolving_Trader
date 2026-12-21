"""Anti-memorization anonymizer, leak auditor, and Decider wrapper."""
from __future__ import annotations

import copy
import re
import threading
from dataclasses import dataclass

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
_RE_EXCHANGE_CODE = re.compile(r"(?<!\d)\d{6}\.(?:SH|SZ|BJ)(?![A-Za-z0-9_])", re.IGNORECASE)
_RE_ASHARE_BARE_CODE = re.compile(r"(?<!\d)(?:(?:60[0135]|00[0-3]|30[01]|688|689|920|430)\d{3}|8[2378]\d{4})(?!\d)")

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
        if float(self.anchor_close) <= 0.0:
            raise ValueError(f"anchor_close must be positive, got {self.anchor_close}")

    @property
    def scale(self) -> float:
        return 100.0 / float(self.anchor_close)

    def scale_price(self, px: float) -> float:
        return float(px) * self.scale

    def unscale_price(self, px: float) -> float:
        return round_price(float(px) / self.scale)

    def scale_df(
        self,
        df: pd.DataFrame,
        *,
        trading_dates: list[int] | None = None,
    ) -> pd.DataFrame:
        """Return a copied DataFrame with price columns scaled and rel_label attached."""
        out = df.copy()
        s = self.scale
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
        if cloned.risk > 0.0:
            cloned.risk = self.scale_price(cloned.risk)
        return cloned

    def unscale_plan(self, plan: ZonePlan) -> ZonePlan:
        """Return a copy of ZonePlan with upper/lower unscaled back to real prices."""
        out = copy.copy(plan)
        if out.upper > 0.0:
            out.upper = self.unscale_price(out.upper)
        if out.lower > 0.0:
            out.lower = self.unscale_price(out.lower)
        return out

    def unscale_decision(self, dec: BarDecision) -> BarDecision:
        """Return a copy of BarDecision with positive price fields unscaled."""
        out = copy.copy(dec)
        for field in ("entry", "sl", "tp1", "tp2", "upper", "lower"):
            val = getattr(out, field, 0.0)
            if val is not None and float(val) > 0.0:
                setattr(out, field, self.unscale_price(float(val)))
        return out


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
        if re.search(re.escape(code), text, flags=re.IGNORECASE):
            _add(f"Leaked stock code: {code}")
        bare = code.split(".")[0]
        if len(bare) == 6 and bare.isdigit():
            if re.search(rf"(?<!\d){re.escape(bare)}(?!\d)", text):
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
        _add(f"Leaked calendar year: {m.group(1)}")

    for m in _RE_EXCHANGE_CODE.finditer(text):
        _add(f"Leaked exchange stock code: {m.group(0)}")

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
                found = audit_no_leak(
                    content,
                    forbidden_codes=self.forbidden_codes,
                    forbidden_names=self.forbidden_names,
                )
                for hit in found:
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
        return self.anonymizer.unscale_decision(raw_dec)

    def audit_summary(self) -> dict:
        return {
            "passed": len(self.audit_violations) == 0,
            "violations": list(self.audit_violations),
            "checks_run": self.audit_checks,
        }
