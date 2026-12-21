"""A 股执行引擎与规则单元测试（stdlib unittest）。"""
from __future__ import annotations

import math
import random
import unittest
from unittest.mock import patch

import pandas as pd

from sim import config as C
from sim import labels as L
from sim.ai_decider import AIDecider
from sim.ashare_rules import AShareCosts, AShareRules
from sim.engine import (
    BarDecision,
    EpisodeRunner,
    EpisodeState,
    Order,
    Position,
    ZonePlan,
    run_episode,
)


class _ScriptedDecider:
    def __init__(self, plan: ZonePlan, decisions: list[BarDecision]):
        self._plan = plan
        self._decisions = list(decisions)
        self._idx = 0
        self.last_trace = None

    def plan(self, warmup: pd.DataFrame) -> ZonePlan:
        return self._plan

    def decide(self, ctx: pd.DataFrame, state: EpisodeState) -> BarDecision:
        if self._idx < len(self._decisions):
            d = self._decisions[self._idx]
            self._idx += 1
            return d
        return BarDecision("hold", reason="default")


def _make_df(rows: list[dict], *, atr: float = 1.0, ema20: float = 10.0) -> pd.DataFrame:
    out = []
    base_ts = 1700000000
    for i, r in enumerate(rows):
        row = {
            "time": r.get("time", base_ts + i * 3600),
            "close_time": r.get("close_time", base_ts + (i + 1) * 3600),
            "open": float(r["open"]),
            "high": float(r["high"]),
            "low": float(r["low"]),
            "close": float(r["close"]),
            "volume": float(r.get("volume", 10000.0)),
            "tick_volume": float(r.get("tick_volume", r.get("volume", 10000.0))),
            "atr": float(r.get("atr", atr)),
            "ema20": float(r.get("ema20", ema20)),
        }
        for k in ("trade_date", "slot", "limit_up", "limit_down", "high_limited", "low_limited", "is_suspended"):
            if k in r:
                row[k] = r[k]
        out.append(row)
    return pd.DataFrame(out)


def _warmup_rows(n: int = 10, price: float = 10.0, trade_date: int = 20240102) -> list[dict]:
    return [
        {"open": price, "high": price + 0.5, "low": price - 0.5, "close": price, "trade_date": trade_date}
        for _ in range(n)
    ]


class TestAShareCosts(unittest.TestCase):
    def test_asymmetric_cost_full_and_half_closed(self):
        costs = AShareCosts(
            buy_commission=2.5,
            sell_commission=2.5,
            sell_stamp_duty=5.0,
            transfer_fee=0.1,
            slippage=5.0,
        )
        self.assertAlmostEqual(costs.buy_rate, 7.6 / 10000.0, places=10)
        self.assertAlmostEqual(costs.sell_rate, 12.6 / 10000.0, places=10)
        self.assertGreater(costs.sell_rate, costs.buy_rate)

        pos = Position(side="buy", entry=10.0, sl=9.0, tp1=11.5, tp2=13.0, initial_risk=1.0)
        expected_full = (10.0 * costs.buy_rate + 9.0 * costs.sell_rate) / 1.0
        self.assertAlmostEqual(costs.cost_R(pos, 9.0, 1.0), expected_full, places=10)

        pos.half_closed = True
        expected_half = (10.0 * costs.buy_rate + (0.5 * 11.5 + 0.5 * 13.0) * costs.sell_rate) / 1.0
        self.assertAlmostEqual(costs.cost_R(pos, 13.0, 1.0), expected_half, places=10)


class TestAShareRulesAndEngine(unittest.TestCase):
    def setUp(self):
        self._saved = {k: getattr(C, k) for k in ("WARMUP_BARS", "CONTEXT_BARS", "MAX_BARS", "MIN_TP1_ATR", "USE_TICK_FOR_SAME_BAR")}
        C.WARMUP_BARS = 5
        C.CONTEXT_BARS = 5
        C.MAX_BARS = 10
        C.MIN_TP1_ATR = 1.0
        C.USE_TICK_FOR_SAME_BAR = False

    def tearDown(self):
        for k, v in self._saved.items():
            setattr(C, k, v)

    def test_long_only_rejects_sell_open(self):
        rows = _warmup_rows(6, 10.0) + [
            {"open": 10.0, "high": 10.5, "low": 9.8, "close": 10.1, "trade_date": 20240103},
            {"open": 10.0, "high": 10.2, "low": 9.0, "close": 9.1, "trade_date": 20240103},
        ]
        df = _make_df(rows)
        plan = ZonePlan(cycle="下跌通道", upper=11.0, lower=9.0, reason="test")
        dec = BarDecision("place_stop", side="sell", entry=9.9, sl=10.9, tp1=8.7, tp2=8.0, reason="short")
        ep = run_episode(df, _ScriptedDecider(plan, [dec]), "t_long_only", random.Random(1),
                         train_only=False, start_index=6, costs=AShareCosts(), market_rules=AShareRules())
        self.assertIsNone(ep.result_R)
        self.assertIn("仅支持做多", ep.steps[1]["decision"]["reason"])
        self.assertIsNone(ep.steps[1]["pending"])

    def test_t1_blocks_same_day_sl_tp_and_reverse_exit_then_unlocks(self):
        rows = _warmup_rows(6, 10.0, 20240102) + [
            # idx 6: touches lower zone (9.0 ± 0.75) -> place buy stop @ 10.2
            {"open": 10.0, "high": 10.1, "low": 9.7, "close": 10.05, "trade_date": 20240103},
            # idx 7: fills @ 10.2 on 20240103
            {"open": 10.1, "high": 10.3, "low": 10.0, "close": 10.25, "trade_date": 20240103},
            # idx 8: same day breaches BOTH SL(9.2) and TP1(11.4)/TP2(12.0) -> MUST stay locked by T+1!
            {"open": 10.2, "high": 12.5, "low": 8.8, "close": 10.5, "trade_date": 20240103},
            # idx 9: same day reverse exit sell order placed -> still locked!
            {"open": 10.5, "high": 10.6, "low": 8.9, "close": 10.0, "trade_date": 20240103},
            # idx 10: next day 20240104 -> unlocked, hits SL (9.2)
            {"open": 10.0, "high": 10.1, "low": 9.0, "close": 9.1, "trade_date": 20240104},
        ]
        df = _make_df(rows)
        plan = ZonePlan("上涨通道", upper=12.0, lower=9.0)
        buy_dec = BarDecision("place_stop", side="buy", entry=10.2, sl=9.2, tp1=11.4, tp2=12.0)
        rev_dec = BarDecision("place_limit", side="sell", entry=10.4, reason="try rev exit")
        ep = run_episode(df, _ScriptedDecider(plan, [buy_dec, rev_dec]), "t_t1", random.Random(1),
                         train_only=False, start_index=6, costs=AShareCosts(), market_rules=AShareRules())
        self.assertEqual(ep.outcome, "止损")
        exit_step = [s for s in ep.steps if (s.get("decision") or {}).get("action") == "auto_exit"][0]
        self.assertEqual(exit_step["bar_index"], 10)
        self.assertAlmostEqual(exit_step["extra"]["exit"], 9.2, places=6)
        self.assertFalse(exit_step["extra"]["half_closed"])
        # Verify exact asymmetric gross/cost/net R
        costs = AShareCosts()
        self.assertAlmostEqual(ep.gross_R, (9.2 - 10.2) / 1.0, places=6)
        expected_cost = (10.2 * costs.buy_rate + 9.2 * costs.sell_rate) / 1.0
        self.assertAlmostEqual(ep.cost_R, expected_cost, places=6)
        self.assertAlmostEqual(ep.net_R, ep.gross_R - ep.cost_R, places=6)

    def test_overnight_gap_down_exits_at_real_open(self):
        rules = AShareRules()
        pos = Position("buy", entry=10.0, sl=9.0, tp1=11.2, tp2=12.5, initial_risk=1.0, entry_trade_date=20240103)
        bar = {"open": 8.4, "high": 9.5, "low": 8.2, "close": 9.1, "trade_date": 20240104, "volume": 10000}
        done, px, outcome = rules.exit_check(pos, bar, 1700010000)
        self.assertTrue(done)
        self.assertAlmostEqual(px, 8.4)
        self.assertEqual(outcome, "隔夜跳空止损")

    def test_overnight_gap_up_exits_at_real_open_and_credits_half_tp1(self):
        rules = AShareRules()
        pos = Position("buy", entry=10.0, sl=9.0, tp1=11.2, tp2=12.0, initial_risk=1.0, entry_trade_date=20240103)
        # Gap open directly above TP2
        bar = {"open": 12.6, "high": 12.8, "low": 12.2, "close": 12.5, "trade_date": 20240104, "volume": 10000}
        done, px, outcome = rules.exit_check(pos, bar, 1700010000)
        self.assertTrue(done)
        self.assertTrue(pos.half_closed)
        self.assertAlmostEqual(px, 12.6)
        self.assertEqual(outcome, "跳空止盈")
        self.assertAlmostEqual(pos.realized_R, 0.5 * ((12.6 - 10.0) / 1.0), places=6)

    def test_one_word_limit_up_blocks_buy_and_high_limited_alias(self):
        rules = AShareRules()
        order = Order("stop", "buy", entry=11.0, sl=10.0, tp1=12.2, tp2=13.0)
        bar_lim = {"open": 11.0, "high": 11.0, "low": 11.0, "close": 11.0, "high_limited": 11.0, "volume": 500}
        blocked, reason = rules.is_buy_blocked(order, bar_lim)
        self.assertTrue(blocked)
        self.assertIn("涨停", reason)
        self.assertIsNone(rules.fill_price(order, bar_lim))

        # Order above limit_up rejected
        bar_norm = {"open": 10.5, "high": 11.0, "low": 10.4, "close": 10.9, "limit_up": 11.0, "volume": 5000}
        over_order = Order("stop", "buy", entry=11.05, sl=10.0, tp1=12.5, tp2=13.0)
        self.assertIsNone(rules.fill_price(over_order, bar_norm))

    def test_one_word_limit_down_defers_stop_loss_and_timeout(self):
        C.MAX_BARS = 3
        rows = _warmup_rows(6, 10.0, 20240102) + [
            # idx 6 (step 0): touches lower zone (9.0 ± 0.75) -> place buy stop @ 10.0
            {"open": 9.9, "high": 9.95, "low": 9.6, "close": 9.9, "trade_date": 20240103},
            # idx 7 (step 1): fills @ 10.0
            {"open": 10.0, "high": 10.2, "low": 9.9, "close": 10.1, "trade_date": 20240103},
            # idx 8 (step 2): next day one-word limit-down @ 9.0 (SL is 9.2) -> deferred!
            {"open": 9.0, "high": 9.0, "low": 9.0, "close": 9.0, "trade_date": 20240104, "low_limited": 9.0},
            # idx 9 (step 3 >= MAX_BARS): still one-word limit-down @ 8.1 -> timeout deferred!
            {"open": 8.1, "high": 8.1, "low": 8.1, "close": 8.1, "trade_date": 20240105, "limit_down": 8.1},
            # idx 10 (step 4): opens tradable @ 7.9 -> exits at real open 7.9!
            {"open": 7.9, "high": 8.4, "low": 7.8, "close": 8.2, "trade_date": 20240106, "limit_down": 7.29},
        ]
        df = _make_df(rows)
        plan = ZonePlan("震荡区间", upper=11.5, lower=9.0)
        dec = BarDecision("place_stop", side="buy", entry=10.0, sl=9.2, tp1=11.0, tp2=11.5)
        ep = run_episode(df, _ScriptedDecider(plan, [dec]), "t_lim_dn", random.Random(1),
                         train_only=False, start_index=6, costs=AShareCosts(), market_rules=AShareRules())
        self.assertEqual(ep.outcome, "隔夜跳空止损")
        exit_step = [s for s in ep.steps if (s.get("decision") or {}).get("action") == "auto_exit"][0]
        self.assertEqual(exit_step["bar_index"], 10)
        self.assertAlmostEqual(exit_step["extra"]["exit"], 7.9, places=6)
        # Verify limit_down_locked flag was set on deferred bars
        locked_steps = [s for s in ep.steps if (s.get("extra") or {}).get("limit_down_locked")]
        self.assertGreaterEqual(len(locked_steps), 1)

    def test_timeout_deferred_when_t1_locked(self):
        C.MAX_BARS = 2
        rows = _warmup_rows(6, 10.0, 20240102) + [
            # idx 6: touches lower zone (9.0 ± 0.75) -> place buy stop @ 10.0
            {"open": 9.9, "high": 9.95, "low": 9.6, "close": 9.9, "trade_date": 20240103},
            # idx 7: fills @ 10.0 (same day, step reaches MAX_BARS=2 -> MUST defer timeout!)
            {"open": 10.0, "high": 10.2, "low": 9.9, "close": 10.1, "trade_date": 20240103},
            # idx 8: next day -> unlocked, closes via timeout at 10.3
            {"open": 10.2, "high": 10.4, "low": 10.0, "close": 10.3, "trade_date": 20240104},
        ]
        df = _make_df(rows)
        plan = ZonePlan("震荡区间", upper=11.5, lower=9.0)
        dec = BarDecision("place_stop", side="buy", entry=10.0, sl=9.0, tp1=11.2, tp2=12.0)
        ep = run_episode(df, _ScriptedDecider(plan, [dec]), "t_timeout_t1", random.Random(1),
                         train_only=False, start_index=6, costs=AShareCosts(), market_rules=AShareRules())
        self.assertEqual(ep.outcome, "超时平仓")
        self.assertAlmostEqual(ep.gross_R, 0.3, places=6)

    def test_passive_r_mirrors_ashare_rules(self):
        r = EpisodeRunner(_ScriptedDecider(ZonePlan("震荡区间", 12, 9), []), "t_pass",
                          costs=AShareCosts(), market_rules=AShareRules())
        st = EpisodeState(pending=Order("stop", "buy", 10.0, 9.0, 11.2, 12.0))
        bars = [
            # Fill on 20240103
            {"time": 1, "open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0, "trade_date": 20240103, "volume": 1000},
            # Same day hits SL 9.0 -> T+1 ignores!
            {"time": 2, "open": 10.0, "high": 10.1, "low": 8.5, "close": 10.0, "trade_date": 20240103, "volume": 1000},
            # Next day gaps down to 8.8 -> exits at 8.8!
            {"time": 3, "open": 8.8, "high": 9.5, "low": 8.7, "close": 9.2, "trade_date": 20240104, "volume": 1000},
        ]
        val = r._passive_R(st, bars)
        costs = AShareCosts()
        expected = (8.8 - 10.0) / 1.0 - (10.0 * costs.buy_rate + 8.8 * costs.sell_rate) / 1.0
        self.assertAlmostEqual(val, expected, places=6)

    def test_labels_respect_t1(self):
        rows = _warmup_rows(5, 10.0, 20240102) + [
            {"open": 10.0, "high": 10.2, "low": 9.9, "close": 10.0, "trade_date": 20240103},  # fill idx 5
            {"open": 10.0, "high": 12.0, "low": 8.5, "close": 10.2, "trade_date": 20240103},  # same day -> skip!
            {"open": 10.3, "high": 11.6, "low": 10.1, "close": 11.5, "trade_date": 20240104},  # next day TP!
        ]
        df = _make_df(rows)
        ep = {
            "start_index": 5,
            "meta": {"ashare": True},
            "steps": [
                {"bar_index": 5, "decision": {"action": "place_stop", "side": "buy", "entry": 10.0, "sl": 9.0, "tp1": 11.2, "tp2": 12.0}},
                {"bar_index": 5, "decision": {"action": "filled"}, "extra": {"filled_at": 10.0}},
            ],
        }
        lab = L.compute_labels(ep, df)
        self.assertEqual(lab["tb_label"], "tp")
        self.assertEqual(lab["tb_bar"], 1)
        self.assertGreaterEqual(lab["mae_R"], 0.0)

    def test_legacy_runner_without_market_rules_allows_short(self):
        rows = _warmup_rows(6, 10.0) + [
            # idx 6: touches upper zone (11.0 ± 0.75) -> place sell stop @ 9.9
            {"open": 10.0, "high": 10.4, "low": 9.8, "close": 10.0},
            {"open": 9.9, "high": 10.0, "low": 7.9, "close": 8.0},
        ]
        df = _make_df(rows)
        plan = ZonePlan("下跌通道", upper=11.0, lower=8.5)
        dec = BarDecision("place_stop", side="sell", entry=9.9, sl=10.9, tp1=8.7, tp2=8.0)
        ep = run_episode(df, _ScriptedDecider(plan, [dec]), "t_legacy", random.Random(1),
                         train_only=False, start_index=6)
        self.assertEqual(ep.outcome, "止盈")
        self.assertGreater(ep.net_R, 0.0)

    def test_ai_decider_custom_prompt_builder(self):
        from ashare import prompts as AP
        calls = []

        def fake_chat(system, user, **kwargs):
            calls.append((system, user))
            if len(calls) == 1:
                return ('{"cycle":"上涨通道","upper":105,"lower":95,"skip":0,"reason":"ok"}',
                        {"prompt_tokens": 10, "completion_tokens": 5})
            return ('{"action":"hold","side":"","entry":0,"sl":0,"tp1":0,"tp2":0,"upper":105,"lower":95,"cycle":"上涨通道","reason":"wait"}',
                    {"prompt_tokens": 12, "completion_tokens": 6})

        rows = _warmup_rows(10, 100.0, 20240102)
        df = _make_df(rows, atr=1.0, ema20=99.5)
        ai = AIDecider(
            prompt_builder=AP,
            state_formatter=AP.state_to_text,
            daily_provider=lambda f: df.tail(5),
            sector_context={"market_regime": "震荡偏强", "sector_rank": 1, "sector_total": 10},
        )
        with patch("sim.llm.chat", side_effect=fake_chat):
            plan = ai.plan(df)
            self.assertEqual(plan.cycle, "上涨通道")
            pos = Position("buy", 100.0, 97.0, 104.0, 108.0, entry_trade_date=20240102)
            dec = ai.decide(df, EpisodeState(position=pos))
            self.assertEqual(dec.action, "hold")
        self.assertIn("T+1锁仓中", calls[1][1])
        self.assertIn("大周期 1d", calls[0][1])


if __name__ == "__main__":
    unittest.main()
