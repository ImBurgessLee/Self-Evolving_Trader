"""Anti-memorization anonymizer, leak auditor, and Decider wrapper."""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass

import pandas as pd

from sim.engine import BarDecision, EpisodeState, ZonePlan

from .calendar import format_relative_labels, round_price

_PRICE_COLS: tuple[str, ...] = (
    "open", "high", "low", "close",
    "ema20", "atr",
    "pre_close", "high_limited", "low_limited",
)

_RE_YEAR = re.compile(r"(?<![\d.])(201[5-9]|202[0-9])(?!\d|\.\d|[wWmMkK]\b)")
_RE_DATE_SEP = re.compile(r"(?<!\d)(20[12]\d[-/]\d{1,2}[-/]\d{1,2})(?!\d)")
_RE_DATE_COMPACT = re.compile(r"(?<!\d)(20[12]\d(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01]))(?!\d)")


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

    for raw_name in (forbidden_names or []):
        name = str(raw_name).strip()
        if len(name) >= 2 and name in text:
            _add(f"Leaked stock name: {name}")

    for m in _RE_DATE_SEP.finditer(text):
        _add(f"Leaked date string: {m.group(1)}")

    for m in _RE_DATE_COMPACT.finditer(text):
        _add(f"Leaked compact date string: {m.group(1)}")

    for m in _RE_YEAR.finditer(text):
        _add(f"Leaked calendar year: {m.group(1)}")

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

    @property
    def usage(self):
        return getattr(self.inner, "usage", {"prompt": 0, "completion": 0, "calls": 0})

    @property
    def last_trace(self):
        return getattr(self.inner, "last_trace", None)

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
        self._audit_trace("plan")
        return self.anonymizer.unscale_plan(raw_plan)

    def decide(self, ctx: pd.DataFrame, state: EpisodeState) -> BarDecision:
        scaled_ctx = self.anonymizer.scale_df(ctx, trading_dates=self.trading_dates)
        scaled_state = self.anonymizer.scale_state(state)
        raw_dec = self.inner.decide(scaled_ctx, scaled_state)
        self._audit_trace("decide")
        return self.anonymizer.unscale_decision(raw_dec)

    def audit_summary(self) -> dict:
        return {
            "passed": len(self.audit_violations) == 0,
            "violations": list(self.audit_violations),
            "checks_run": self.audit_checks,
        }
