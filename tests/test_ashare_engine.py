"""A 股执行引擎与规则单元测试（stdlib unittest）。"""
from __future__ import annotations

import math
import random
import threading
import unittest
from unittest.mock import patch

import pandas as pd

from sim import config as C
from sim import labels as L
from sim import llm as LLM
from sim.ai_decider import AIDecider
from sim.ashare_rules import AShareCosts, AShareRules
from sim.engine import (
    BarDecision,
    Episode,
    EpisodeRunner,
    EpisodeState,
    Order,
    Position,
    ZonePlan,
    _apply_decision,
    _bar_record,
    _do_half_tp1,
    _rezone,
    run_episode,
)
from ashare import prompts as AP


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
        for k in ("trade_date", "slot", "limit_up", "limit_down", "high_limited",
                  "low_limited", "pre_close", "is_st", "is_suspended"):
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
        bar_lim = {"open": 11.0, "high": 11.0, "low": 11.0, "close": 11.0,
                   "high_limited": 11.0, "volume": 500, "trade_date": 20240103}
        blocked, reason = rules.is_buy_blocked(order, bar_lim)
        self.assertTrue(blocked)
        self.assertIn("涨停", reason)
        self.assertIsNone(rules.fill_price(order, bar_lim))

        # Order above limit_up rejected
        bar_norm = {"open": 10.5, "high": 11.0, "low": 10.4, "close": 10.9,
                    "limit_up": 11.0, "volume": 5000, "trade_date": 20240103}
        over_order = Order("stop", "buy", entry=11.05, sl=10.0, tp1=12.5, tp2=13.0)
        self.assertIsNone(rules.fill_price(over_order, bar_norm))

    def test_flat_bar_without_limit_up_or_pre_close_fails_closed(self):
        rules = AShareRules()
        order = Order("stop", "buy", entry=10.5, sl=10.0, tp1=11.0, tp2=12.0)
        # 平价一字板 + 无涨停价 + 无昨收：无法证明不是一字涨停 -> 禁止买入。
        flat_unknown = {
            "open": 10.5, "high": 10.5, "low": 10.5, "close": 10.5,
            "volume": 1000, "trade_date": 20240103,
        }
        blocked, reason = rules.is_buy_blocked(order, flat_unknown)
        self.assertTrue(blocked)
        self.assertIn("无法证明", reason)
        self.assertIsNone(rules.fill_price(order, flat_unknown))
        # 已知非 ST + 昨收可证明 +5% 不是普通主板涨停，不能误伤平价成交。
        self.assertFalse(rules.is_buy_blocked(
            order, dict(flat_unknown, pre_close=10.0, is_st=0))[0])
        # 非平价合成 bar 不受影响。
        self.assertFalse(rules.is_buy_blocked(order, {
            "open": 10.0, "high": 10.5, "low": 9.9, "close": 10.2,
            "volume": 1000, "trade_date": 20240103,
        })[0])

    def test_flat_bar_near_limit_up_with_pre_close_is_blocked(self):
        rules = AShareRules()
        order = Order("stop", "buy", entry=10.5, sl=10.0, tp1=11.0, tp2=12.0)
        # 平价一字板 + 有昨收：收盘已接近 10% 涨停 -> 仍买不进。
        limit_board = {
            "open": 11.0, "high": 11.0, "low": 11.0, "close": 11.0,
            "pre_close": 10.0, "volume": 1000, "trade_date": 20240103,
        }
        blocked, reason = rules.is_buy_blocked(order, limit_board)
        self.assertTrue(blocked)
        self.assertIn("疑似一字涨停", reason)
        self.assertIsNone(rules.fill_price(order, limit_board))
        # 平价但仅上涨 1%：可证明不是一字涨停，正常放行。
        normal_flat = {
            "open": 10.1, "high": 10.1, "low": 10.1, "close": 10.1,
            "pre_close": 10.0, "volume": 1000, "trade_date": 20240103,
        }
        self.assertFalse(rules.is_buy_blocked(order, normal_flat)[0])

    def test_flat_bar_unknown_st_uses_conservative_5pct_threshold(self):
        rules = AShareRules()
        buy_order = Order("stop", "buy", entry=10.5, sl=10.0, tp1=11.0, tp2=12.0)
        common_buy = {
            "open": 10.5, "high": 10.5, "low": 10.5, "close": 10.5,
            "pre_close": 10.0, "volume": 1000, "trade_date": 20240103,
        }
        # is_st=None（未知）必须按 ST 5% 保守判定：+5% 平价疑似一字涨停。
        blocked, reason = rules.is_buy_blocked(
            buy_order, dict(common_buy, is_st=None))
        self.assertTrue(blocked)
        self.assertIn("疑似一字涨停", reason)
        self.assertFalse(rules.is_buy_blocked(
            buy_order, dict(common_buy, is_st=0))[0])
        self.assertTrue(rules.is_buy_blocked(
            buy_order, dict(common_buy, is_st=1))[0])

        # 略高于 4.5% 边界：未知 ST 拦截，确认普通股放行（10.45 恰好
        # 卡在浮点边界上，改用 10.46 稳定验证 5% 保守阈值）。
        edge_buy = dict(common_buy, open=10.46, high=10.46,
                        low=10.46, close=10.46)
        self.assertTrue(rules.is_buy_blocked(
            buy_order, dict(edge_buy, is_st=None))[0])
        self.assertFalse(rules.is_buy_blocked(
            buy_order, dict(edge_buy, is_st=0))[0])

        common_sell = {
            "open": 9.5, "high": 9.5, "low": 9.5, "close": 9.5,
            "pre_close": 10.0, "volume": 1000, "trade_date": 20240104,
        }
        # is_st=None 或字段缺失：-5% 平价按疑似一字跌停拦截（rules + labels）。
        for sell_bar in (dict(common_sell, is_st=None), dict(common_sell)):
            blocked, reason = rules.is_sell_blocked(sell_bar)
            self.assertTrue(blocked)
            self.assertIn("跌停", reason)
            self.assertTrue(L._bar_not_executable(sell_bar))
        self.assertTrue(rules.is_sell_blocked(
            dict(common_sell, is_st=1))[0])
        self.assertTrue(L._bar_not_executable(dict(common_sell, is_st=1)))

        # 已知 is_st=0 的普通股 -5% 平价不是跌停，绝不能误伤。
        normal_sell = dict(common_sell, is_st=0)
        self.assertFalse(rules.is_sell_blocked(normal_sell)[0])
        self.assertFalse(L._bar_not_executable(normal_sell))

    def test_enforce_negative_stop_is_rejected_without_order(self):
        # entry=100, sl=97, tp1=300 -> enforce 为锁 1.5 盈亏比会把 sl 拉到 -33.33。
        dec = BarDecision("place_stop", "buy", 100.0, 97.0, 300.0, 320.0)
        st = EpisodeState()
        bar = {
            "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5,
            "volume": 1000, "trade_date": 20240103, "pre_close": 100.0,
        }
        _apply_decision(dec, st, market_rules=AShareRules(), current_bar=bar)
        self.assertIsNone(st.pending)
        self.assertIn("止损", dec.reason)
        # validate_unscaled_decision 同样拒绝负止损（反算后复验）。
        from ashare.anonymizer import validate_unscaled_decision
        bad = BarDecision("place_stop", "buy", 100.0, -33.33, 300.0, 320.0)
        ok, why = validate_unscaled_decision(bad)
        self.assertFalse(ok)
        self.assertIn("止损", why)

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

    def test_finish_data_end_t1_locked_no_fake_realized_r(self):
        rows = _warmup_rows(6, 10.0, 20240102) + [
            # idx 6: touches lower zone (9.0 ± 0.75) -> place buy stop @ 10.0
            {"open": 9.9, "high": 9.95, "low": 9.6, "close": 9.9, "trade_date": 20240103},
            # idx 7: fills @ 10.0 on the SAME entry day; data ends while still T+1 locked.
            {"open": 10.0, "high": 10.2, "low": 9.9, "close": 10.1, "trade_date": 20240103},
        ]
        df = _make_df(rows)
        plan = ZonePlan("震荡区间", upper=11.5, lower=9.0)
        dec = BarDecision("place_stop", side="buy", entry=10.0, sl=9.2, tp1=11.2, tp2=12.0)
        ep = run_episode(df, _ScriptedDecider(plan, [dec]), "t_finish_locked", random.Random(1),
                         train_only=False, start_index=6, costs=AShareCosts(), market_rules=AShareRules())
        self.assertEqual(ep.outcome, "数据结束未平仓(不可卖)")
        self.assertIsNone(ep.gross_R)
        self.assertIsNone(ep.cost_R)
        self.assertIsNone(ep.net_R)
        self.assertIsNone(ep.result_R)
        self.assertIn("未平仓估值参考价=10.10", ep.review)

    def test_passive_r_t1_locked_tail_returns_none(self):
        runner = EpisodeRunner(_ScriptedDecider(ZonePlan("震荡区间", 12, 9), []), "t_pass_t1",
                               costs=AShareCosts(), market_rules=AShareRules())
        st = EpisodeState(position=Position(
            "buy", 10.0, 9.0, 11.2, 12.0, initial_risk=1.0, entry_trade_date=20240103,
        ))
        bars = [
            {"time": 1, "open": 10.0, "high": 10.2, "low": 9.9, "close": 10.1,
             "trade_date": 20240103, "volume": 1000},
        ]
        # Still T+1 locked at the tail -> no executable close, so no fabricated R.
        self.assertIsNone(runner._passive_R(st, bars))

    def test_half_tp1_signed_r_and_actual_fill_cost(self):
        pos = Position("buy", 10.0, 9.0, 11.0, 12.0, initial_risk=1.0)
        _do_half_tp1(pos, exit_px=9.5)
        self.assertAlmostEqual(pos.realized_R, 0.5 * ((9.5 - 10.0) / 1.0), places=8)
        self.assertTrue(pos.half_closed)
        self.assertEqual(pos.tp1_exit_px, 9.5)

        costs = AShareCosts()
        pos2 = Position("buy", 10.0, 9.0, 11.5, 13.0, initial_risk=1.0)
        pos2.half_closed = True
        pos2.tp1_exit_px = 11.0
        expected = (10.0 * costs.buy_rate + (0.5 * 11.0 + 0.5 * 13.0) * costs.sell_rate) / 1.0
        self.assertAlmostEqual(costs.cost_R(pos2, 13.0, 1.0), expected, places=10)

        # Legacy fallback keeps planned TP1 when no actual fill price was recorded.
        pos3 = Position("buy", 10.0, 9.0, 11.5, 13.0, initial_risk=1.0)
        pos3.half_closed = True
        expected_fallback = (10.0 * costs.buy_rate + (0.5 * 11.5 + 0.5 * 13.0) * costs.sell_rate) / 1.0
        self.assertAlmostEqual(costs.cost_R(pos3, 13.0, 1.0), expected_fallback, places=10)

    def test_reverse_exit_blocked_while_t1_locked(self):
        rows = _warmup_rows(6, 10.0, 20240102) + [
            {"open": 9.9, "high": 9.95, "low": 9.6, "close": 9.9, "trade_date": 20240103},
            {"open": 10.0, "high": 10.2, "low": 9.9, "close": 10.1, "trade_date": 20240103},
            {"open": 10.1, "high": 10.3, "low": 10.0, "close": 10.2, "trade_date": 20240103},
        ]
        df = _make_df(rows)
        plan = ZonePlan("震荡区间", upper=11.5, lower=9.0)
        buy_dec = BarDecision("place_stop", side="buy", entry=10.0, sl=9.2, tp1=11.2, tp2=12.0)
        rev_dec = BarDecision("place_limit", side="sell", entry=10.4, reason="try reverse exit")
        ep = run_episode(df, _ScriptedDecider(plan, [buy_dec, rev_dec]), "t_rev_t1",
                         random.Random(1), train_only=False, start_index=6,
                         costs=AShareCosts(), market_rules=AShareRules())
        blocked = [
            s for s in ep.steps
            if "T+1锁仓期不可挂卖出平仓单" in ((s.get("decision") or {}).get("reason") or "")
        ]
        self.assertEqual(len(blocked), 1)
        step = blocked[0]
        self.assertEqual(step["bar_index"], 8)
        self.assertIsNone(step["pending"])
        self.assertFalse(step["extra"]["applied"])
        self.assertTrue(step["extra"]["t1_locked"])

    def test_gap_open_beyond_tp1_or_sl_cancels_fill(self):
        rules = AShareRules()

        stop_order = Order("stop", "buy", entry=10.0, sl=9.0, tp1=11.5, tp2=13.0)
        self.assertIsNone(rules.fill_price(
            stop_order,
            {"open": 11.8, "high": 12.0, "low": 11.7, "close": 11.9, "volume": 1000,
             "trade_date": 20240103},
        ))
        self.assertAlmostEqual(rules.fill_price(
            stop_order,
            {"open": 10.2, "high": 10.4, "low": 10.1, "close": 10.3, "volume": 1000,
             "trade_date": 20240103},
        ), 10.2)

        limit_order = Order("limit", "buy", entry=10.0, sl=9.5, tp1=11.2, tp2=12.0)
        self.assertIsNone(rules.fill_price(
            limit_order,
            {"open": 9.3, "high": 9.4, "low": 9.2, "close": 9.3, "volume": 1000,
             "trade_date": 20240103},
        ))
        self.assertAlmostEqual(rules.fill_price(
            limit_order,
            {"open": 9.8, "high": 10.1, "low": 9.7, "close": 10.0, "volume": 1000,
             "trade_date": 20240103},
        ), 9.8)

    def test_labels_read_filled_position_and_skip_limit_down(self):
        rows = _warmup_rows(5, 10.0, 20240102) + [
            {"open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0, "trade_date": 20240103},  # fill idx 5
            {"open": 10.0, "high": 10.2, "low": 9.8, "close": 10.0, "trade_date": 20240103},  # same day -> skip
            # One-word limit-down: breaching SL here is NOT executable evidence.
            {"open": 9.0, "high": 9.0, "low": 9.0, "close": 9.0, "trade_date": 20240104,
             "limit_down": 9.0, "low_limited": 9.0, "volume": 100},
            {"open": 10.2, "high": 11.2, "low": 10.0, "close": 11.1, "trade_date": 20240105},
        ]
        df = _make_df(rows)
        ep = {
            "start_index": 5,
            "meta": {"ashare": True},
            "steps": [
                # Deliberately wrong plan values: the filled position snapshot must win.
                {"bar_index": 5, "decision": {"action": "place_stop", "side": "buy", "entry": 10.0,
                                              "sl": 8.0, "tp1": 12.0, "tp2": 13.0}},
                {"bar_index": 5, "decision": {"action": "filled"},
                 "extra": {"filled_at": 10.0},
                 "position": {"side": "buy", "entry": 10.0, "sl": 9.5, "tp1": 11.0, "tp2": 12.0,
                              "initial_risk": 0.5, "entry_trade_date": 20240103}},
            ],
        }
        lab = L.compute_labels(ep, df)
        self.assertEqual(lab["tb_label"], "tp")
        self.assertEqual(lab["tb_bar"], 2)   # limit-down bar skipped, TP on the next executable bar
        self.assertEqual(lab["entry"], 10.0)
        self.assertEqual(lab["risk"], 0.5)   # read from position.initial_risk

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
        # Truly legacy crypto frame: no trade_date column at all (fail-closed
        # trade-date validation must not apply when the column is absent).
        df = df.drop(columns=["trade_date"])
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

    def test_bar_record_preserves_missing_volume_and_missing_trade_date_fails_closed(self):
        rules = AShareRules()
        rec = _bar_record({
            "time": 1700000000, "open": 10, "high": 10, "low": 10, "close": 10,
            "volume": None, "trade_date": 20240105,
        })
        self.assertIn("volume", rec)
        self.assertIsNone(rec["volume"])
        blocked, _reason = rules.is_sell_blocked(rec)
        self.assertTrue(blocked)

        # 买入 K 线缺交易日 -> 无法记录 T+1 买入日 -> 不成交（fail-closed）。
        order = Order("stop", "buy", 10.0, 9.0, 11.0, 12.0)
        self.assertIsNone(rules.fill_price(
            order, {"open": 10.0, "high": 10.5, "low": 9.9, "close": 10.2, "volume": 1000}
        ))
        self.assertIsNone(rules.fill_price(
            order, {"open": 10.0, "high": 10.5, "low": 9.9, "close": 10.2,
                    "volume": 1000, "trade_date": float("nan")}
        ))

        # 未知买入交易日 -> 无法证明 T+1 已解锁 -> 继续锁仓。
        pos = Position("buy", 10.0, 9.0, 11.0, 12.0, entry_trade_date=None)
        self.assertTrue(rules.is_locked_t1(
            pos, {"open": 10, "high": 10, "low": 10, "close": 10, "trade_date": 20240110}
        ))

    def test_rule_exception_fails_closed_unsellable_and_no_fake_R(self):
        class _ExplodingRules:
            t_plus_1 = True

            def exit_check(self, pos, bar, bar_time, **kwargs):
                return False, None, ""

            def is_locked_t1(self, pos, bar):
                raise RuntimeError("rule boom")

            def is_sell_blocked(self, bar):
                raise RuntimeError("rule boom")

        runner = EpisodeRunner(_ScriptedDecider(ZonePlan("震荡区间", 12, 9), []), "t_fc",
                               costs=AShareCosts(), market_rules=_ExplodingRules())
        st = EpisodeState(position=Position(
            "buy", 10.0, 9.0, 11.0, 12.0, initial_risk=1.0, entry_trade_date=20240103,
        ))
        runner.state = st
        bars = [{"time": 1, "open": 10.0, "high": 10.5, "low": 9.8, "close": 10.2,
                 "trade_date": 20240104, "volume": 1000}]
        self.assertIsNone(runner._passive_R(st, bars))

        runner.ep = Episode("t_fc", 0, 0, "震荡区间", 12.0, 9.0, 1.0)
        runner._bars = list(bars)
        runner.finish_data_end()
        self.assertEqual(runner.ep.outcome, "数据结束未平仓(不可卖)")
        self.assertIsNone(runner.ep.net_R)
        self.assertIsNone(runner.ep.gross_R)

    def test_bar_record_keeps_pre_close_and_is_st_for_flat_bar_sale(self):
        # P1-2-engine: _bar_record 必须保留 pre_close / is_st，否则正常平价
        # 棒 o=h=l=c=pre_close=10 会在 _passive_R / finish_data_end 被误判不可卖。
        flat = {
            "time": 1700000000, "open": 10.0, "high": 10.0,
            "low": 10.0, "close": 10.0, "pre_close": 10.0,
            "is_st": 0, "is_suspended": 0, "volume": 1000,
            "trade_date": 20240104,
        }
        rec = _bar_record(flat)
        self.assertEqual(rec["pre_close"], 10.0)
        self.assertEqual(rec["is_st"], 0)
        self.assertEqual(rec["is_suspended"], 0)

        runner = EpisodeRunner(
            _ScriptedDecider(ZonePlan("震荡区间", 11.0, 9.0), []), "t_flat_meta",
            costs=AShareCosts(), market_rules=AShareRules())
        st = EpisodeState(position=Position(
            "buy", 10.0, 9.0, 11.0, 12.0, initial_risk=1.0,
            entry_trade_date=20240103))
        runner.state = st
        # pre_close 丢失时这里会因“缺跌停价/昨收”返回 None。
        self.assertAlmostEqual(runner._passive_R(st, [dict(rec)]), 0.0)

        runner.ep = Episode("t_flat_meta", 0, 0, "震荡区间", 11.0, 9.0, 1.0)
        runner._bars = [dict(rec)]
        runner.finish_data_end()
        self.assertEqual(runner.ep.outcome, "数据结束平仓")
        self.assertAlmostEqual(runner.ep.gross_R, 0.0)

    def test_do_rezone_with_skip_enters_skip_mode_and_never_zeroes_bands(self):
        plan = ZonePlan("震荡区间", upper=11.0, lower=9.0, reason="initial")
        skip_plan = ZonePlan("震荡区间", upper=0.0, lower=0.0, reason="no setup", skip=3)
        runner = EpisodeRunner(_ScriptedDecider(skip_plan, []), "t_skip",
                               costs=AShareCosts(), market_rules=AShareRules())
        runner.plan = plan
        runner.atr = 1.0
        runner.upper_band = (11.5, 12.5)
        runner.lower_band = (8.5, 9.5)
        runner.ep = Episode("t_skip", 0, 0, "震荡区间", 11.0, 9.0, 1.0)
        runner.active = True
        df = _make_df(_warmup_rows(6, 10.0) + [
            {"open": 10.0, "high": 10.5, "low": 9.8, "close": 10.0},
            {"open": 10.0, "high": 10.4, "low": 9.7, "close": 9.9},
        ])

        runner._do_rezone(df, 6, 1700000000)
        self.assertEqual(runner.skip_left, 3)
        self.assertEqual(runner.skip_count, 1)
        self.assertFalse(runner.engaged)
        # 绝不能把区间改写成 (0, 0)。
        self.assertEqual((runner.plan.upper, runner.plan.lower), (11.0, 9.0))
        self.assertNotEqual(runner.upper_band, (0.0, 0.0))
        self.assertNotEqual(runner.lower_band, (0.0, 0.0))
        self.assertEqual(runner.ep.steps[-1]["event"], "skip")
        self.assertEqual(runner.ep.steps[-1]["n"], 3)

        # 跳满 MAX_SKIP 次还在说跳 -> 直接结束，不建新局。
        runner.skip_count = C.MAX_SKIP
        runner._do_rezone(df, 7, 1700003600)
        self.assertTrue(runner.done)
        self.assertEqual(runner.ep.outcome, "多次跳过无机会")
        self.assertEqual(runner.ep.terminal_status, "unfilled")
        self.assertEqual(
            [(step["event"], step["bar_index"]) for step in runner.ep.steps],
            [("skip", 6), ("skip", 7)],
        )
        from ashare.backtest import _attach_rezone_trace_bar_indices

        traces = [{}, {}]
        payload = {"steps": runner.ep.steps, "meta": {"plan_trace": {}, "rezone_traces": traces}}
        payload["steps"] = [{"event": "init_zone", "bar_index": 5}, *payload["steps"]]
        _attach_rezone_trace_bar_indices(payload)
        self.assertEqual((traces[-1]["bar_index"], traces[-1]["step_index"]), (7, 2))

    def test_after_plan_mid_episode_skip_and_rezone(self):
        df = _make_df(_warmup_rows(12, 10.0))

        def _runner() -> EpisodeRunner:
            r = EpisodeRunner(_ScriptedDecider(ZonePlan("震荡区间", 11, 9), []), "t_after")
            r.plan = ZonePlan("震荡区间", upper=11.0, lower=9.0)
            r.atr = 1.0
            r.upper_band = (10.5, 12.0)
            r.lower_band = (8.5, 10.0)
            r.ep = Episode("t_after", 0, 0, "震荡区间", 11.0, 9.0, 1.0)
            r.active = True
            return r

        # 局内再次要求跳过 -> skip 事件同时进入本局 steps。
        skip_runner = _runner()
        skip_runner.plan = ZonePlan("震荡区间", 11, 9, reason="no setup", skip=2)
        skip_runner._after_plan(df, 10)
        self.assertEqual(skip_runner.skip_left, 2)
        self.assertEqual(skip_runner.skip_events[-1]["event"], "skip")
        self.assertEqual(skip_runner.ep.steps[-1]["event"], "skip")

        # 跳满 MAX_SKIP -> 直接结束，不新建一局。
        max_runner = _runner()
        max_runner.plan = ZonePlan("震荡区间", 11, 9, reason="no setup", skip=2)
        max_runner.skip_count = C.MAX_SKIP
        max_runner._after_plan(df, 10)
        self.assertTrue(max_runner.done)
        self.assertEqual(max_runner.ep.outcome, "多次跳过无机会")
        self.assertEqual(max_runner.ep.steps[-1]["event"], "skip")
        self.assertEqual(max_runner.ep.steps[-1]["bar_index"], 10)

        # 跳过期结束且新计划不跳过 -> 采用新区间并记 rezone。
        rezone_runner = _runner()
        rezone_runner.plan = ZonePlan("上涨通道", upper=12.0, lower=10.0)
        rezone_runner._after_plan(df, 10)
        self.assertFalse(rezone_runner.engaged)
        self.assertEqual(rezone_runner.rezone_count, 1)
        self.assertEqual(rezone_runner.ep.steps[-1]["event"], "rezone")
        self.assertEqual(rezone_runner.upper_band, (11.25, 12.75))

    def test_max_skip_init_zone_uses_last_observed_bar_without_lookahead(self):
        rows = _warmup_rows(10, 10.0)
        rows[7]["atr"] = 3.0
        rows[8]["atr"] = 9.0  # 下一根绝不能被提前读取
        df = _make_df(rows, atr=1.0)
        runner = EpisodeRunner(
            _ScriptedDecider(ZonePlan("震荡区间", 11.0, 9.0), []),
            "t_skip_no_lookahead")
        runner.plan = ZonePlan("震荡区间", upper=11.0, lower=9.0,
                               reason="no setup", skip=2)
        runner.skip_count = C.MAX_SKIP
        runner._after_plan(df, 7)

        self.assertTrue(runner.done)
        self.assertEqual(runner.ep.start_index, 7)
        self.assertEqual(
            runner.ep.real_time_start, int(df["time"].iloc[7]))
        self.assertAlmostEqual(runner.ep.atr, 3.0)
        init_ev = next(
            s for s in runner.ep.steps if s.get("event") == "init_zone")
        self.assertEqual(init_ev["bar_index"], 7)
        self.assertEqual(runner.ep.terminal_status, "unfilled")

    def test_opening_skip_exhaustion_emits_unfilled(self):
        df = _make_df(_warmup_rows(6 + C.MAX_SKIP + 2, 10.0))
        skip = ZonePlan("震荡区间", upper=0.0, lower=0.0, skip=1)
        updates = []
        ep = run_episode(
            df, _ScriptedDecider(skip, []), "opening_skip", random.Random(1),
            start_index=6, train_only=False, on_step=updates.append,
        )
        self.assertEqual(ep.outcome, "多次跳过无机会")
        self.assertEqual(ep.terminal_status, "unfilled")
        self.assertEqual(updates[-1]["event"], "done")
        self.assertEqual(updates[-1]["terminal_status"], "unfilled")

    def test_pending_order_gap_past_tp1_is_canceled_and_never_fills(self):
        rows = _warmup_rows(6, 10.0, 20240102) + [
            # idx 6: 触及下沿 -> 挂突破买单 @ 9.6，TP1=10.0
            {"open": 10.0, "high": 10.1, "low": 9.7, "close": 9.9, "trade_date": 20240103},
            # idx 7: 开盘 10.6 已跳过 TP1 -> 挂单失效撤单
            {"open": 10.6, "high": 10.8, "low": 10.5, "close": 10.7, "trade_date": 20240104},
            # idx 8: 若挂单还在本应成交 @ 9.7 -> 必须不再成交
            {"open": 9.7, "high": 9.8, "low": 9.6, "close": 9.7, "trade_date": 20240105},
        ]
        df = _make_df(rows)
        plan = ZonePlan("上涨通道", upper=12.0, lower=9.0)
        dec = BarDecision("place_stop", side="buy", entry=9.6, sl=9.0, tp1=10.0, tp2=11.0)
        ep = run_episode(df, _ScriptedDecider(plan, [dec]), "t_gap_inv", random.Random(1),
                         train_only=False, start_index=6, costs=AShareCosts(),
                         market_rules=AShareRules())
        self.assertFalse(any((s.get("decision") or {}).get("action") == "filled" for s in ep.steps))
        invalidated = [s for s in ep.steps if s.get("event") == "order_invalidated"]
        self.assertEqual(len(invalidated), 1)
        self.assertEqual(invalidated[0]["bar_index"], 7)
        self.assertIn("TP1", invalidated[0]["reason"])

    def test_passive_R_invalidated_gap_order_never_fills_later(self):
        runner = EpisodeRunner(_ScriptedDecider(ZonePlan("震荡区间", 12, 9), []), "t_gap_pass",
                               costs=AShareCosts(), market_rules=AShareRules())
        st = EpisodeState(pending=Order("stop", "buy", 10.0, 9.0, 10.5, 12.0))
        bars = [
            {"time": 1, "open": 10.7, "high": 10.9, "low": 10.6, "close": 10.8,
             "trade_date": 20240103, "volume": 1000},
            {"time": 2, "open": 10.2, "high": 10.8, "low": 10.1, "close": 10.6,
             "trade_date": 20240103, "volume": 1000},
        ]
        self.assertEqual(runner._passive_R(st, bars), 0.0)

        # limit 单开盘跳空跌破止损 -> 同样撤单失效。
        st2 = EpisodeState(pending=Order("limit", "buy", 10.0, 9.5, 11.2, 12.0))
        bars2 = [
            {"time": 1, "open": 9.3, "high": 9.4, "low": 9.2, "close": 9.3,
             "trade_date": 20240103, "volume": 1000},
            {"time": 2, "open": 9.8, "high": 10.1, "low": 9.7, "close": 10.0,
             "trade_date": 20240103, "volume": 1000},
        ]
        self.assertEqual(runner._passive_R(st2, bars2), 0.0)

    def test_labels_nan_trade_date_and_missing_volume_do_not_crash(self):
        rows = _warmup_rows(5, 10.0, 20240102) + [
            {"open": 10.0, "high": 10.2, "low": 9.9, "close": 10.0, "trade_date": 20240103},
            # NaN 交易日：必须被安全丢弃，不得 astype(int) 崩溃。
            {"open": 10.0, "high": 11.5, "low": 9.9, "close": 10.1, "trade_date": float("nan")},
            # volume=None：不可成交，不能当作 TP 证据。
            {"open": 10.1, "high": 11.5, "low": 10.0, "close": 10.2, "trade_date": 20240104},
            {"open": 10.2, "high": 11.5, "low": 10.1, "close": 10.3, "trade_date": 20240105},
        ]
        df = _make_df(rows)
        df.loc[7, "volume"] = None
        df.loc[7, "tick_volume"] = None
        ep = {
            "start_index": 5,
            "meta": {"ashare": True},
            "steps": [
                {"bar_index": 5, "decision": {"action": "place_stop", "side": "buy",
                                              "entry": 10.0, "sl": 9.0, "tp1": 11.2, "tp2": 12.0}},
                {"bar_index": 5, "decision": {"action": "filled"},
                 "extra": {"filled_at": 10.0},
                 "position": {"side": "buy", "entry": 10.0, "sl": 9.0, "tp1": 11.2, "tp2": 12.0,
                              "initial_risk": 1.0, "entry_trade_date": 20240103}},
            ],
        }
        lab = L.compute_labels(ep, df)
        self.assertEqual(lab["tb_label"], "tp")
        # NaN 行被丢弃；volume=None 那一根不可执行，TP 顺延到下一根可执行 K 线。
        self.assertEqual(lab["tb_bar"], 2)
        self.assertEqual(lab["end_trade_date"], 20240105)
        self.assertIn("end_bar", lab)
        self.assertTrue(L._bar_not_executable({
            "open": 10, "high": 10, "low": 10, "close": 10, "volume": None,
        }))

        # 成交日无法确定时 fail-closed：不伪造 T+1 已解锁的标签。
        ep2 = {
            "start_index": 5,
            "meta": {"ashare": True},
            "steps": [
                {"bar_index": 5, "decision": {"action": "place_stop", "side": "buy",
                                              "entry": 10.0, "sl": 9.0, "tp1": 11.2, "tp2": 12.0}},
                {"bar_index": 5, "decision": {"action": "filled"}, "extra": {"filled_at": 10.0}},
            ],
        }
        df2 = df.copy()
        df2.loc[5, "trade_date"] = float("nan")
        self.assertEqual(L.compute_labels(ep2, df2), {})

    def test_labels_bad_ohlc_none_and_object_bars_are_skipped(self):
        rows = _warmup_rows(5, 10.0, 20240102) + [
            {"open": 10.0, "high": 10.2, "low": 9.9, "close": 10.0},
            {"open": 10.0, "high": 10.3, "low": 9.8, "close": 10.1},
            {"open": 10.1, "high": 10.3, "low": 9.9, "close": 10.0},
            {"open": 10.1, "high": 10.4, "low": 9.9, "close": 10.1},
            {"open": 10.2, "high": 11.5, "low": 10.1, "close": 10.3},
        ]
        df = _make_df(rows)
        # 对象列才能保留 None/object 本身；若用 float 列会被 pandas 静默转成 NaN。
        for col in ("open", "high", "low", "close"):
            df[col] = df[col].astype(object)
        df.loc[7, "high"] = None
        df.loc[8, "open"] = object()
        df.loc[9, "close"] = None

        ep = {
            "start_index": 5,
            "steps": [
                {"bar_index": 5, "decision": {"action": "place_stop", "side": "buy",
                                              "entry": 10.0, "sl": 9.0,
                                              "tp1": 11.2, "tp2": 12.0}},
                {"bar_index": 5, "decision": {"action": "filled"},
                 "extra": {"filled_at": 10.0},
                 "position": {"side": "buy", "entry": 10.0, "sl": 9.0,
                              "tp1": 11.2, "tp2": 12.0,
                              "initial_risk": 1.0}},
            ],
        }
        # 坏 bar 必须被跳过而不是抛 TypeError；idx9 close=None 同样整根丢弃，
        # 障碍判断回看最后一个 OHLC 全部有效的 idx6（close=10.1）。
        lab = L.compute_labels(ep, df)
        self.assertIn("tb_label", lab)
        self.assertEqual(lab["tb_label"], "time")
        self.assertAlmostEqual(lab["hold_to_time_R"], 0.1, places=3)

    def test_labels_zero_price_bar_does_not_poison_mae(self):
        rows = _warmup_rows(5, 10.0, 20240102) + [
            # idx 5: 入场棒
            {"open": 10.0, "high": 10.2, "low": 9.9, "close": 10.0,
             "trade_date": 20240103},
            # idx 6: 入场后的坏 bar（OHLC=0），不得把 mae_R 算成 -10R。
            {"open": 0.0, "high": 0.0, "low": 0.0, "close": 0.0,
             "trade_date": 20240104},
            # idx 7: 正常可执行 bar
            {"open": 10.0, "high": 10.2, "low": 9.9, "close": 10.0,
             "trade_date": 20240105},
        ]
        df = _make_df(rows)
        ep = {
            "start_index": 5,
            "meta": {"ashare": True},
            "steps": [
                {"bar_index": 5, "decision": {"action": "place_stop", "side": "buy",
                                              "entry": 10.0, "sl": 9.0,
                                              "tp1": 11.2, "tp2": 12.0}},
                {"bar_index": 5, "decision": {"action": "filled"},
                 "extra": {"filled_at": 10.0},
                 "position": {"side": "buy", "entry": 10.0, "sl": 9.0,
                              "tp1": 11.2, "tp2": 12.0,
                              "initial_risk": 1.0,
                              "entry_trade_date": 20240103}},
            ],
        }
        lab = L.compute_labels(ep, df)
        self.assertTrue(lab)
        self.assertGreater(lab["mae_R"], -10.0)
        self.assertAlmostEqual(lab["mae_R"], -0.1, places=3)
        self.assertAlmostEqual(lab["mfe_R"], 0.2, places=3)
        self.assertAlmostEqual(lab["hold_to_time_R"], 0.0, places=3)


class TestRound3RulesAndEngineFailClosed(unittest.TestCase):
    """Round-3 Codex findings: strict trade dates + rule exceptions never escape."""

    def test_invalid_calendar_trade_date_fails_closed(self):
        rules = AShareRules()
        order = Order("stop", "buy", 10.0, 9.0, 11.0, 12.0)
        pos = Position("buy", 10.0, 9.0, 11.0, 12.0, entry_trade_date=20240103)
        for bad_td in (0, 20240230):
            bar = {
                "open": 10.0, "high": 10.5, "low": 9.9, "close": 10.2,
                "volume": 1000, "trade_date": bad_td,
            }
            blocked, reason = rules.is_buy_blocked(order, bar)
            self.assertTrue(blocked, msg=f"trade_date={bad_td!r}")
            self.assertIn("交易日", reason)
            self.assertIsNone(rules.fill_price(order, bar))
            self.assertTrue(rules.is_locked_t1(pos, bar))

        # An invalid entry date cannot prove T+1 unlocked even on a valid bar date.
        bad_pos = Position(
            "buy", 10.0, 9.0, 11.0, 12.0, entry_trade_date=20240230,
        )
        self.assertTrue(rules.is_locked_t1(
            bad_pos,
            {"open": 10, "high": 10, "low": 10, "close": 10,
             "trade_date": 20240110},
        ))

    def test_passive_r_rule_exceptions_return_none(self):
        bars = [{
            "time": 1, "open": 10.0, "high": 10.5, "low": 9.8,
            "close": 10.2, "trade_date": 20240104, "volume": 1000,
        }]

        class _BoomFill:
            t_plus_1 = True

            def fill_price(self, order, bar):
                raise RuntimeError("fill boom")

        class _BoomGap:
            t_plus_1 = True

            def fill_price(self, order, bar):
                return None

            def is_order_gap_invalidated(self, order, bar):
                raise RuntimeError("gap boom")

        class _BoomExit:
            t_plus_1 = True

            def exit_check(self, pos, bar, t, **kwargs):
                raise RuntimeError("exit boom")

        pending = EpisodeState(pending=Order("stop", "buy", 10.0, 9.0, 11.0, 12.0))
        holding = EpisodeState(position=Position(
            "buy", 10.0, 9.0, 11.0, 12.0, initial_risk=1.0,
            entry_trade_date=20240103,
        ))
        for rules_obj, state in (
            (_BoomFill(), pending),
            (_BoomGap(), pending),
            (_BoomExit(), holding),
        ):
            runner = EpisodeRunner(
                _ScriptedDecider(ZonePlan("震荡区间", 12, 9), []),
                "t_boom", costs=AShareCosts(), market_rules=rules_obj,
            )
            self.assertIsNone(runner._passive_R(state, bars), msg=type(rules_obj).__name__)

    def test_apply_decision_can_open_exception_blocks_order(self):
        class _BoomCanOpen:
            t_plus_1 = True

            def can_open(self, side):
                raise RuntimeError("can_open boom")

        state = EpisodeState()
        dec = BarDecision("place_stop", side="buy", entry=10.0, sl=9.0,
                          tp1=11.0, tp2=12.0)
        _apply_decision(dec, state, market_rules=_BoomCanOpen())
        self.assertIsNone(state.pending)

        runner = EpisodeRunner(
            _ScriptedDecider(ZonePlan("震荡区间", 11.0, 9.0), []),
            "t_can_open_boom", market_rules=_BoomCanOpen(),
        )
        runner.plan = ZonePlan("震荡区间", 11.0, 9.0)
        runner.atr = 1.0
        runner.upper_band = (10.5, 12.0)
        runner.lower_band = (8.5, 10.0)
        runner.active = True
        df = _make_df(_warmup_rows(8, 10.0, 20240102))
        runner.commit_decision(df, 7, dec)
        self.assertIsNone(runner.state.pending)
        self.assertIsNotNone(runner.ep)
        self.assertFalse(runner.ep.steps[-1]["extra"]["applied"])

    def test_finish_data_end_bad_close_and_rule_exception_never_raises(self):
        class _BoomFinish:
            def is_locked_t1(self, pos, bar):
                raise RuntimeError("lock boom")

            def is_sell_blocked(self, bar):
                raise RuntimeError("sell boom")

        runner = EpisodeRunner(
            _ScriptedDecider(ZonePlan("震荡区间", 12, 9), []),
            "t_finish_bad_close", market_rules=_BoomFinish(),
        )
        runner.ep = Episode("t_finish_bad_close", 0, 0, "震荡区间", 12.0, 9.0, 1.0)
        runner.state = EpisodeState(position=Position(
            "buy", 10.0, 9.0, 11.0, 12.0, initial_risk=1.0,
            entry_trade_date=20240103,
        ))
        runner._bars = [{
            "time": 1, "open": 10.0, "high": 10.5, "low": 9.8,
            "close": "bad", "trade_date": 20240104, "volume": 1000,
        }]
        runner.finish_data_end()
        self.assertTrue(runner.done)
        self.assertEqual(runner.ep.outcome, "数据结束未平仓(不可卖)")
        self.assertIsNone(runner.ep.net_R)
        self.assertNotIn("未平仓估值参考价", runner.ep.review or "")

    def _active_runner(self, *, market_rules):
        runner = EpisodeRunner(
            _ScriptedDecider(ZonePlan("震荡区间", 11.0, 9.0), []),
            "t_round4_fail_closed", costs=AShareCosts(), market_rules=market_rules,
        )
        runner.plan = ZonePlan("震荡区间", 11.0, 9.0)
        runner.atr = 1.0
        runner.upper_band = (10.5, 12.0)
        runner.lower_band = (8.5, 10.0)
        runner.active = True
        return runner

    def test_commit_decision_invalid_trade_date_does_not_place_order(self) -> None:
        dec = BarDecision("place_stop", side="buy", entry=10.0, sl=9.0,
                          tp1=11.0, tp2=12.0)
        for bad_td in (0, 20240230):
            runner = self._active_runner(market_rules=AShareRules())
            df = _make_df(_warmup_rows(8, 10.0, 20240102))
            df.loc[7, "trade_date"] = bad_td
            self.assertTrue(runner.commit_decision(df, 7, dec))
            self.assertIsNone(runner.state.pending, msg=f"trade_date={bad_td!r}")
            self.assertFalse(
                runner.ep.steps[-1]["extra"]["applied"], msg=f"trade_date={bad_td!r}",
            )

    def test_commit_decision_bad_close_returns_false_without_mutation(self) -> None:
        runner = self._active_runner(market_rules=AShareRules())
        df = _make_df(_warmup_rows(8, 10.0, 20240102))
        df["close"] = df["close"].astype(object)
        df.loc[7, "close"] = "bad"
        dec = BarDecision("place_stop", side="buy", entry=10.0, sl=9.0,
                          tp1=11.0, tp2=12.0)
        self.assertFalse(runner.commit_decision(df, 7, dec))
        self.assertIsNone(runner.state.pending)
        self.assertEqual(runner.state, EpisodeState())
        self.assertIsNone(runner.ep)

    def test_passive_r_bad_or_huge_close_returns_none(self) -> None:
        for bad_close in ("bad", 10 ** 400):
            runner = EpisodeRunner(
                _ScriptedDecider(ZonePlan("震荡区间", 12, 9), []),
                "t_pass_bad_close", costs=AShareCosts(),
            )
            st = EpisodeState(position=Position(
                "buy", 10.0, 9.0, 11.2, 12.0, initial_risk=1.0,
            ))
            bars = [{
                "time": 1, "open": 10.0, "high": 10.5, "low": 9.8,
                "close": bad_close, "trade_date": 20240104, "volume": 1000,
            }]
            self.assertIsNone(runner._passive_R(st, bars), msg=repr(bad_close))

    def test_finish_data_end_bad_or_huge_close_never_raises(self) -> None:
        for rules_obj in (AShareRules(), None):
            for bad_close in ("bad", 10 ** 400):
                runner = EpisodeRunner(
                    _ScriptedDecider(ZonePlan("震荡区间", 12, 9), []),
                    "t_finish_bad_close_r4", costs=AShareCosts(),
                    market_rules=rules_obj,
                )
                runner.ep = Episode(
                    "t_finish_bad_close_r4", 0, 0, "震荡区间", 12.0, 9.0, 1.0,
                )
                runner.state = EpisodeState(position=Position(
                    "buy", 10.0, 9.0, 11.0, 12.0, initial_risk=1.0,
                    entry_trade_date=20240103,
                ))
                runner._bars = [{
                    "time": 1, "open": 10.0, "high": 10.5, "low": 9.8,
                    "close": bad_close, "trade_date": 20240104, "volume": 1000,
                }]
                label = f"{rules_obj!r} close={bad_close!r}"
                runner.finish_data_end()
                self.assertTrue(runner.done, msg=label)
                self.assertEqual(runner.ep.outcome, "数据结束未平仓(不可卖)", msg=label)
                self.assertIsNone(runner.ep.net_R, msg=label)
                self.assertIsNone(runner.ep.gross_R, msg=label)
                self.assertIsNone(runner.ep.result_R, msg=label)

    def test_labels_ashare_missing_trade_date_column_returns_empty(self):
        df = _make_df([
            {"open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0},
            {"open": 10.0, "high": 11.5, "low": 9.9, "close": 10.2},
        ])
        ep = {
            "start_index": 0,
            "meta": {"ashare": True},
            "steps": [
                {"bar_index": 0, "decision": {
                    "action": "place_stop", "side": "buy", "entry": 10.0,
                    "sl": 9.0, "tp1": 11.0, "tp2": 12.0}},
                {"bar_index": 0, "decision": {"action": "filled"},
                 "extra": {"filled_at": 10.0}},
            ],
        }
        self.assertEqual(L.compute_labels(ep, df), {})

    def test_labels_ashare_snapshot_none_entry_date_not_backfilled(self):
        rows = _warmup_rows(5, 10.0, 20240102) + [
            {"open": 10.0, "high": 10.2, "low": 9.9, "close": 10.0,
             "trade_date": 20240103},
            {"open": 10.0, "high": 11.5, "low": 9.9, "close": 11.4,
             "trade_date": 20240104},
        ]
        df = _make_df(rows)
        ep = {
            "start_index": 5,
            "meta": {"ashare": True},
            "steps": [
                {"bar_index": 5, "decision": {
                    "action": "place_stop", "side": "buy", "entry": 10.0,
                    "sl": 9.0, "tp1": 11.0, "tp2": 12.0}},
                {"bar_index": 5, "decision": {"action": "filled"},
                 "extra": {"filled_at": 10.0},
                 "position": {"side": "buy", "entry": 10.0, "sl": 9.0,
                              "tp1": 11.0, "tp2": 12.0,
                              "initial_risk": 1.0, "entry_trade_date": None}},
            ],
        }
        # Snapshot explicitly has entry_trade_date=None -> never backfill from df.
        self.assertEqual(L.compute_labels(ep, df), {})


class TestRound5NoMarketRulesFailClosed(unittest.TestCase):
    """Round-5: fail-closed even when market_rules=None."""

    def _active_runner(self) -> EpisodeRunner:
        runner = EpisodeRunner(
            _ScriptedDecider(ZonePlan("震荡区间", 11.0, 9.0), []),
            "t_round5_no_rules", costs=AShareCosts(), market_rules=None,
        )
        runner.plan = ZonePlan("震荡区间", 11.0, 9.0)
        runner.atr = 1.0
        runner.upper_band = (10.5, 12.0)
        runner.lower_band = (8.5, 10.0)
        runner.active = True
        return runner

    def test_commit_decision_invalid_trade_date_does_not_place_order_without_rules(self) -> None:
        dec = BarDecision("place_stop", side="buy", entry=10.0, sl=9.0,
                          tp1=11.0, tp2=12.0)
        for bad_td in (0, 20240230):
            runner = self._active_runner()
            df = _make_df(_warmup_rows(8, 10.0, 20240102))
            df.loc[7, "trade_date"] = bad_td
            self.assertTrue(runner.commit_decision(df, 7, dec), msg=f"trade_date={bad_td!r}")
            self.assertIsNone(runner.state.pending, msg=f"trade_date={bad_td!r}")
            self.assertFalse(
                runner.ep.steps[-1]["extra"]["applied"], msg=f"trade_date={bad_td!r}",
            )

    def test_commit_decision_bad_close_returns_false_without_rules(self) -> None:
        dec = BarDecision("place_stop", side="buy", entry=10.0, sl=9.0,
                          tp1=11.0, tp2=12.0)
        for bad_close in ("bad", 10 ** 400):
            runner = self._active_runner()
            df = _make_df(_warmup_rows(8, 10.0, 20240102))
            df["close"] = df["close"].astype(object)
            df.loc[7, "close"] = bad_close
            try:
                applied = runner.commit_decision(df, 7, dec)
            except (ValueError, OverflowError) as exc:  # pragma: no cover - regression guard
                self.fail(f"close={bad_close!r} raised {type(exc).__name__}: {exc}")
            self.assertFalse(applied, msg=repr(bad_close))
            self.assertIsNone(runner.state.pending, msg=repr(bad_close))
            self.assertEqual(runner.state, EpisodeState(), msg=repr(bad_close))
            self.assertIsNone(runner.ep, msg=repr(bad_close))

    def test_passive_r_bad_close_hitting_sl_returns_none_without_rules(self) -> None:
        for bad_close in ("bad", 10 ** 400):
            runner = EpisodeRunner(
                _ScriptedDecider(ZonePlan("震荡区间", 12, 9), []),
                "t_round5_pass_bad_close", costs=AShareCosts(),
            )
            st = EpisodeState(position=Position(
                "buy", 10.0, 9.0, 11.2, 12.0, initial_risk=1.0,
            ))
            # low <= sl would normally fabricate -1.0R; bad close must fail closed first.
            bars = [{
                "time": 1, "open": 10.0, "high": 10.2, "low": 8.5,
                "close": bad_close, "trade_date": 20240104, "volume": 1000,
            }]
            self.assertIsNone(runner._passive_R(st, bars), msg=repr(bad_close))


def _contains_nan(value) -> bool:
    if isinstance(value, dict):
        return any(_contains_nan(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_nan(v) for v in value)
    return isinstance(value, float) and math.isnan(value)


class TestRound6ReverseExitAndReactionFailClosed(unittest.TestCase):
    """Round-6: invalid trade date blocks reverse exits without rules; NaN reaction skipped."""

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

    def _active_runner(self, *, market_rules=None) -> EpisodeRunner:
        runner = EpisodeRunner(
            _ScriptedDecider(ZonePlan("震荡区间", 11.0, 9.0), []),
            "t_round6", costs=AShareCosts(), market_rules=market_rules,
        )
        runner.plan = ZonePlan("震荡区间", 11.0, 9.0)
        runner.atr = 1.0
        runner.upper_band = (10.5, 12.0)
        runner.lower_band = (8.5, 10.0)
        runner.active = True
        return runner

    def test_reverse_exit_rejected_for_invalid_trade_date_without_rules(self) -> None:
        for bad_td in (0, 20240230):
            runner = self._active_runner(market_rules=None)
            runner.state = EpisodeState(position=Position(
                "buy", 10.0, 9.0, 11.0, 12.0, initial_risk=1.0,
                entry_trade_date=20240103,
            ))
            df = _make_df(_warmup_rows(8, 10.0, 20240102))
            df.loc[7, "trade_date"] = bad_td
            dec = BarDecision("place_limit", side="sell", entry=10.4, reason="reverse")
            self.assertTrue(runner.commit_decision(df, 7, dec), msg=f"trade_date={bad_td!r}")
            self.assertIsNone(runner.state.pending, msg=f"trade_date={bad_td!r}")
            self.assertFalse(
                runner.ep.steps[-1]["extra"]["applied"], msg=f"trade_date={bad_td!r}",
            )

    def test_nan_final_bar_skips_reaction(self) -> None:
        for rules_obj in (None, AShareRules()):
            rows = _warmup_rows(6, 10.0, 20240102) + [
                # idx 6: 触及下沿 -> 挂突破买单 @ 10.2
                {"open": 9.9, "high": 9.95, "low": 9.6, "close": 9.9, "trade_date": 20240103},
                # idx 7: 末根 close=NaN，挂单未成交；reaction 绝不能写入 NaN。
                {"open": 10.0, "high": 10.1, "low": 9.9, "close": float("nan"),
                 "trade_date": 20240104},
            ]
            df = _make_df(rows)
            dec = BarDecision("place_stop", side="buy", entry=10.2, sl=9.2,
                              tp1=11.4, tp2=12.0)
            runner = EpisodeRunner(
                _ScriptedDecider(ZonePlan("震荡区间", 11.0, 9.0), [dec]),
                "t_round6_nan", costs=AShareCosts(), market_rules=rules_obj,
            )
            label = f"{rules_obj!r}"
            runner.begin(df, 5)
            runner.feed(df, 6)
            runner.feed(df, 7)
            runner.finish_data_end()
            self.assertTrue(runner.done, msg=label)
            self.assertEqual(runner.ep.outcome, "未成交超时", msg=label)
            self.assertIsNotNone(runner.state.pending, msg=label)
            for step in runner.ep.steps:
                self.assertFalse(
                    _contains_nan((step.get("extra") or {}).get("reaction")),
                    msg=f"{label} reaction={step.get('extra', {}).get('reaction')!r}",
                )


class TestTrackADesignRestoration(unittest.TestCase):
    """Track A: unified gap invalidation, gap-through-target exits, review dates, hard TP1."""

    def setUp(self):
        self._saved = {k: getattr(C, k) for k in (
            "WARMUP_BARS", "CONTEXT_BARS", "MAX_BARS", "MIN_TP1_ATR",
            "USE_TICK_FOR_SAME_BAR")}
        C.WARMUP_BARS = 5
        C.CONTEXT_BARS = 5
        C.MAX_BARS = 10
        C.MIN_TP1_ATR = 1.0
        C.USE_TICK_FOR_SAME_BAR = False

    def tearDown(self):
        for k, v in self._saved.items():
            setattr(C, k, v)

    def test_gap_up_buy_low_rr_invalidated_in_execution_and_passive(self):
        rules = AShareRules()
        self.assertEqual(rules.min_gap_fill_rr, 0.5)
        order = Order("stop", "buy", entry=10.0, sl=9.0, tp1=11.5, tp2=13.0)
        gap_bar = {
            "open": 11.4, "high": 11.6, "low": 11.2, "close": 11.5,
            "trade_date": 20240104, "volume": 1000,
        }
        # Actual gap RR = (11.5 - 11.4) / (11.4 - 9) = 0.042 < 0.5 -> stale order.
        self.assertIsNone(rules.fill_price(order, gap_bar))
        invalid, reason = rules.is_order_gap_invalidated(order, gap_bar)
        self.assertTrue(invalid)
        self.assertIn("盈亏比", reason)

        # A modest gap (RR = 1.3 / 1.2 = 1.08) must still fill normally.
        modest_bar = {
            "open": 10.2, "high": 10.6, "low": 10.1, "close": 10.5,
            "trade_date": 20240104, "volume": 1000,
        }
        self.assertFalse(rules.is_order_gap_invalidated(order, modest_bar)[0])
        self.assertAlmostEqual(rules.fill_price(order, modest_bar), 10.2, places=6)

        rows = _warmup_rows(6, 10.0, 20240102) + [
            # idx 6: touches lower band -> place buy stop @ 10.0
            {"open": 10.0, "high": 10.1, "low": 9.7, "close": 9.9, "trade_date": 20240103},
            # idx 7: gaps to 11.4 -> degraded RR, order must be canceled immediately.
            {"open": 11.4, "high": 11.6, "low": 11.2, "close": 11.5, "trade_date": 20240104},
            # idx 8: would have filled the stale stop; it must NOT fill.
            {"open": 10.0, "high": 10.3, "low": 9.9, "close": 10.2, "trade_date": 20240105},
        ]
        df = _make_df(rows)
        dec = BarDecision("place_stop", side="buy", entry=10.0, sl=9.0,
                          tp1=11.5, tp2=13.0)
        ep = run_episode(
            df, _ScriptedDecider(ZonePlan("上涨通道", 12.0, 9.0), [dec]),
            "t_gap_low_rr", random.Random(1), train_only=False, start_index=6,
            costs=AShareCosts(), market_rules=AShareRules(),
        )
        self.assertFalse(any(
            (s.get("decision") or {}).get("action") == "filled" for s in ep.steps))
        invalidated = [s for s in ep.steps if s.get("event") == "order_invalidated"]
        self.assertEqual(len(invalidated), 1)
        self.assertEqual(invalidated[0]["bar_index"], 7)
        self.assertIn("盈亏比", invalidated[0]["reason"])

        # Counterfactual path shares the exact same invalidation rule.
        runner = EpisodeRunner(
            _ScriptedDecider(ZonePlan("震荡区间", 12.0, 9.0), []),
            "t_gap_low_rr_pass", costs=AShareCosts(), market_rules=AShareRules(),
        )
        st = EpisodeState(pending=order)
        bars = [
            {"time": 1, "open": 11.4, "high": 11.6, "low": 11.2, "close": 11.5,
             "trade_date": 20240104, "volume": 1000},
            {"time": 2, "open": 10.0, "high": 10.3, "low": 9.9, "close": 10.2,
             "trade_date": 20240105, "volume": 1000},
        ]
        self.assertEqual(runner._passive_R(st, bars), 0.0)

    def test_gap_crossing_tp1_and_reverse_limit_exits_remaining_half_at_open(self):
        rules = AShareRules()
        pos = Position("buy", 10.0, 9.0, 12.0, 15.0, initial_risk=1.0,
                       entry_trade_date=20240103)
        exit_order = Order("limit", "sell", entry=13.0, sl=0.0, tp1=0.0, tp2=0.0)
        # Gap opens above BOTH TP1=12 and the reverse limit sell @13, then trades
        # down to 8.9 intrabar. The intrabar low happens AFTER the open fill, so
        # the remaining half must exit at 14 with "反向平仓", never stop out at 9.
        bar = {
            "open": 14.0, "high": 14.2, "low": 8.9, "close": 10.0,
            "trade_date": 20240104, "volume": 1000,
        }
        done, px, outcome = rules.exit_check(
            pos, bar, 1700010000, exit_order=exit_order)
        self.assertTrue(done)
        self.assertAlmostEqual(px, 14.0, places=6)
        self.assertEqual(outcome, "反向平仓")
        self.assertTrue(pos.half_closed)
        self.assertAlmostEqual(pos.tp1_exit_px, 14.0, places=6)
        self.assertAlmostEqual(pos.realized_R, 0.5 * ((14.0 - 10.0) / 1.0), places=6)

    def test_review_records_last_bar_trade_dates_and_pre_action_state(self):
        rows = _warmup_rows(6, 10.0, 20240102) + [
            # idx 6: place a stop order after touching the lower band.
            {"open": 10.0, "high": 10.1, "low": 9.7, "close": 9.9, "trade_date": 20240103},
            # idx 7: cancel; this is the reviewed action.
            {"open": 9.8, "high": 9.9, "low": 9.6, "close": 9.7, "trade_date": 20240104},
            # idx 8: re-zone / new order; reviews must extend through THIS last bar.
            {"open": 9.8, "high": 9.9, "low": 9.7, "close": 9.8, "trade_date": 20240105},
        ]
        df = _make_df(rows)
        decisions = [
            BarDecision("place_stop", side="buy", entry=10.0, sl=9.0,
                        tp1=11.5, tp2=12.5),
            BarDecision("cancel", reason="signal gone"),
            BarDecision("place_stop", side="buy", entry=10.0, sl=9.0,
                        tp1=11.5, tp2=12.5, reason="rezone"),
        ]
        ep = run_episode(
            df, _ScriptedDecider(ZonePlan("上涨通道", 12.0, 9.0), decisions),
            "t_review_dates", random.Random(1), train_only=False, start_index=6,
            costs=AShareCosts(), market_rules=AShareRules(),
        )
        cancel_step = next(
            s for s in ep.steps if (s.get("decision") or {}).get("action") == "cancel")
        extra = cancel_step["extra"]
        pre = extra["pre_state"]
        self.assertIsNone(pre["position"])
        self.assertEqual(pre["pending"]["entry"], 10.0)
        self.assertFalse(pre["t1_locked"])
        self.assertFalse(pre["limit_down_locked"])

        last_td = int(df.iloc[8]["trade_date"])
        last_close_ts = int(df.iloc[8]["close_time"])
        self.assertEqual(extra["counterfactual"]["end_trade_date"], last_td)
        self.assertEqual(extra["counterfactual"]["end_time"], last_close_ts)
        self.assertEqual(extra["reaction"]["through_trade_date"], last_td)
        self.assertEqual(extra["reaction"]["through"], last_close_ts)
        # Must be the LAST bar, not the earlier cancel bar.
        self.assertNotEqual(last_td, int(df.iloc[7]["trade_date"]))

        # pre_state must capture a T+1-locked pre-action position as well.
        runner = EpisodeRunner(
            _ScriptedDecider(ZonePlan("震荡区间", 11.0, 9.0), []),
            "t_pre_state_locked", costs=AShareCosts(), market_rules=AShareRules(),
        )
        runner.plan = ZonePlan("震荡区间", 11.0, 9.0)
        runner.atr = 1.0
        runner.upper_band = (10.5, 12.0)
        runner.lower_band = (8.5, 10.0)
        runner.active = True
        runner.state = EpisodeState(position=Position(
            "buy", 10.0, 9.0, 11.2, 12.0, initial_risk=1.0,
            entry_trade_date=20240103,
        ))
        locked_df = _make_df(_warmup_rows(8, 10.0, 20240103))
        self.assertTrue(runner.commit_decision(
            locked_df, 7, BarDecision("modify", tp2=13.0)))
        locked_pre = runner.ep.steps[-1]["extra"]["pre_state"]
        self.assertTrue(locked_pre["t1_locked"])
        self.assertIsNotNone(locked_pre["position"])
        self.assertEqual(locked_pre["position"]["tp2"], 12.0)
        self.assertIsNone(locked_pre["pending"])

    def test_enforce_min_tp1_hard_reject_and_default_legacy_behavior(self):
        df = _make_df(_warmup_rows(6, 100.0, 20240102), atr=1.0)
        state = EpisodeState()
        near_tp1_json = (
            '{"action":"place_stop","side":"buy","entry":100.0,"sl":97.0,'
            '"tp1":100.5,"tp2":105.0,"upper":105,"lower":95,'
            '"cycle":"上涨通道","reason":"near"}'
        )

        def fake_chat(system, user, **kwargs):
            return near_tp1_json, {"prompt_tokens": 1, "completion_tokens": 1}

        with patch("sim.llm.chat", side_effect=fake_chat):
            strict = AIDecider(prompt_builder=AP, enforce_min_tp1=True)
            rejected = strict.decide(df, state)
        self.assertEqual(rejected.action, "hold")
        self.assertEqual((rejected.entry, rejected.sl, rejected.tp1, rejected.tp2),
                         (0.0, 0.0, 0.0, 0.0))
        self.assertIn("硬性拒绝开仓", rejected.reason)

        with patch("sim.llm.chat", side_effect=fake_chat):
            legacy = AIDecider(prompt_builder=AP)
            kept = legacy.decide(df, state)
        self.assertEqual(kept.action, "place_stop")
        self.assertAlmostEqual(kept.tp1, 100.5, places=6)

    def test_card_provider_receives_ctx_and_state_when_signature_accepts(self):
        df = _make_df(_warmup_rows(6, 100.0, 20240102), atr=1.0)
        state = EpisodeState()
        seen = {}

        def new_provider(cycle, around_time, ctx=None, state=None):
            seen["cycle"] = cycle
            seen["ctx"] = ctx
            seen["state"] = state
            return "CARD-CTX-STATE"

        reply = ('{"action":"hold","reason":"wait"}',
                 {"prompt_tokens": 1, "completion_tokens": 1})
        with patch("sim.llm.chat", return_value=reply):
            dec = AIDecider(card_provider=new_provider, prompt_builder=AP).decide(df, state)
        self.assertEqual(dec.action, "hold")
        self.assertIs(seen["ctx"], df)
        self.assertIs(seen["state"], state)

        # Legacy 2-arg providers must keep working unchanged.
        legacy_seen = []

        def legacy_provider(cycle, around_time):
            legacy_seen.append((cycle, around_time))
            return "CARD-LEGACY"

        with patch("sim.llm.chat", return_value=reply):
            legacy_dec = AIDecider(
                card_provider=legacy_provider, prompt_builder=AP).decide(df, state)
        self.assertEqual(legacy_dec.action, "hold")
        self.assertEqual(len(legacy_seen), 1)


class TestRound7EngineContracts(unittest.TestCase):
    """Round-7: run_cfg plumbing, feed OHLC guard, rezone slicing, close-sell hook,
    labels open-first scope / strict suspension flags / T+1 barrier extension."""

    def setUp(self):
        self._saved = {k: getattr(C, k) for k in (
            "WARMUP_BARS", "CONTEXT_BARS", "MAX_BARS", "MIN_TP1_ATR",
            "USE_TICK_FOR_SAME_BAR")}
        C.WARMUP_BARS = 5
        C.CONTEXT_BARS = 5
        C.MAX_BARS = 10
        C.MIN_TP1_ATR = 1.0
        C.USE_TICK_FOR_SAME_BAR = False

    def tearDown(self):
        for k, v in self._saved.items():
            setattr(C, k, v)

    def _active_runner(self, rules=None):
        runner = EpisodeRunner(
            _ScriptedDecider(ZonePlan("震荡区间", 11.0, 9.0), []),
            "t_round7", costs=AShareCosts(), market_rules=rules,
        )
        runner.plan = ZonePlan("震荡区间", 11.0, 9.0)
        runner.atr = 1.0
        runner.upper_band = (10.5, 12.0)
        runner.lower_band = (8.5, 10.0)
        runner.active = True
        return runner

    def test_run_cfg_overrides_defaults_and_is_forwarded(self):
        runner = EpisodeRunner(
            _ScriptedDecider(ZonePlan("震荡区间", 11.0, 9.0), []), "t_run_cfg",
            run_cfg={"warmup_bars": 3, "context_bars": 4, "max_bars": 2},
        )
        self.assertEqual(
            (runner.warmup_bars, runner.context_bars, runner.max_bars), (3, 4, 2))

        default_runner = EpisodeRunner(
            _ScriptedDecider(ZonePlan("震荡区间", 11.0, 9.0), []), "t_run_cfg_default")
        self.assertEqual(default_runner.max_bars, C.MAX_BARS)
        self.assertEqual(default_runner.warmup_bars, C.WARMUP_BARS)
        # 非 dict（None）不崩溃，全部回退到全局配置。
        none_runner = EpisodeRunner(
            _ScriptedDecider(ZonePlan("震荡区间", 11.0, 9.0), []), "t_run_cfg_none",
            run_cfg=None)
        self.assertEqual(none_runner.max_bars, C.MAX_BARS)

        # run_episode 必须把 run_cfg 传进 runner：max_bars=1 时首根即超时结束。
        df = _make_df(_warmup_rows(8, 10.0, 20240102))
        ep = run_episode(
            df, _ScriptedDecider(ZonePlan("震荡区间", 11.0, 9.0), []),
            "t_run_cfg_ep", random.Random(1), train_only=False, start_index=6,
            costs=AShareCosts(), run_cfg={"max_bars": 1, "warmup_bars": 2},
        )
        self.assertEqual(ep.outcome, "未成交超时")

    def test_feed_bad_ohlc_is_fail_closed_and_recorded(self):
        runner = self._active_runner()
        df = _make_df(_warmup_rows(8, 10.0, 20240102))
        df["close"] = df["close"].astype(object)

        for j, bad in enumerate(("bad", float("nan"), 0.0, None)):
            with self.subTest(bad=bad):
                df.loc[7, "close"] = bad
                self.assertFalse(runner.feed(df, 7))
                self.assertEqual(runner._bars, [])
        self.assertEqual(len(runner._invalid_bar_events), 4)
        self.assertEqual(
            [e["bar_index"] for e in runner._invalid_bar_events], [7, 7, 7, 7])
        self.assertTrue(all("close" in e["reason"] for e in runner._invalid_bar_events))

    def test_rezone_slice_is_gated_by_market_rules(self):
        class _CaptureDecider:
            def __init__(self):
                self.windows: list[tuple[int, int]] = []

            def plan(self, warmup):
                self.windows.append((
                    len(warmup), int(warmup["time"].iloc[-1]),
                ))
                return ZonePlan("上涨通道", 12.0, 10.0)

        df = _make_df(_warmup_rows(10, 10.0, 20240102))
        # 原版 crypto/live（market_rules=None）：恢复迁移前切片 [j-window, j)，
        # 不含触发棒 j。
        legacy = self._active_runner(rules=None)
        legacy.decider = _CaptureDecider()
        legacy.ep = Episode("t_rezone_legacy", 0, 0, "震荡区间", 11.0, 9.0, 1.0)
        legacy._do_rezone(df, 3, int(df["time"].iloc[3]))
        self.assertEqual(
            legacy.decider.windows[-1],
            (3, int(df["time"].iloc[2])),
        )

        # A 股（market_rules 非 None）：包含触发棒 j。
        ashare = self._active_runner(rules=AShareRules())
        ashare.decider = _CaptureDecider()
        ashare.ep = Episode("t_rezone_ashare", 0, 0, "震荡区间", 11.0, 9.0, 1.0)
        ashare._do_rezone(df, 3, int(df["time"].iloc[3]))
        self.assertEqual(
            ashare.decider.windows[-1],
            (4, int(df["time"].iloc[3])),
        )

        # 模块级 _rezone 默认保持原版切片，显式 include_trigger 才含 j。
        legacy_dec = _CaptureDecider()
        _rezone(df, legacy_dec, 3, 1.0, warmup_bars=5)
        self.assertEqual(legacy_dec.windows[-1], (3, int(df["time"].iloc[2])))
        ashare_dec = _CaptureDecider()
        _rezone(df, ashare_dec, 3, 1.0, warmup_bars=5, include_trigger=True)
        self.assertEqual(ashare_dec.windows[-1], (4, int(df["time"].iloc[3])))

    def test_do_rezone_passes_market_rules_trigger_flag(self):
        captured: dict = {}

        def fake_rezone(df, decider, j, prev_atr, *, warmup_bars=None,
                        include_trigger=False):
            captured["rows"] = len(df)
            captured["last_time"] = int(df["time"].iloc[-1])
            captured["j"] = j
            captured["include_trigger"] = include_trigger
            return (ZonePlan("上涨通道", 12.0, 10.0), (11.0, 13.0),
                    (9.0, 11.0), 1.0)

        runner = self._active_runner(rules=AShareRules())
        runner.ep = Episode("t_rezone_slice", 0, 0, "震荡区间", 11.0, 9.0, 1.0)
        df = _make_df(_warmup_rows(10, 10.0, 20240102))
        with patch("sim.engine._rezone", side_effect=fake_rezone):
            runner._do_rezone(df, 6, int(df["time"].iloc[6]))
        self.assertTrue(captured["include_trigger"])
        self.assertEqual(captured["j"], 6)
        self.assertEqual(runner.rezone_count, 1)

        legacy = self._active_runner(rules=None)
        legacy.ep = Episode("t_rezone_slice_legacy", 0, 0, "震荡区间", 11.0, 9.0, 1.0)
        with patch("sim.engine._rezone", side_effect=fake_rezone):
            legacy._do_rezone(df, 6, int(df["time"].iloc[6]))
        self.assertFalse(captured["include_trigger"])

    def test_apply_decision_without_trade_date_avoids_ashare_rules_import(self):
        import builtins

        seen: list[str] = []
        real_import = builtins.__import__

        def guarded(name, *args, **kwargs):
            if (name == "sim.ashare_rules"
                    or str(name).endswith(".ashare_rules")
                    or name == "ashare_rules"):
                seen.append(str(name))
            return real_import(name, *args, **kwargs)

        bar = {"time": 1700000000, "open": 10.0, "high": 10.5, "low": 9.8,
               "close": 10.2, "volume": 1000}
        dec = BarDecision("place_stop", side="buy", entry=10.0, sl=9.0,
                          tp1=11.0, tp2=12.0)
        state = EpisodeState()
        with patch.object(builtins, "__import__", side_effect=guarded):
            _apply_decision(dec, state, market_rules=None, current_bar=bar)
        self.assertEqual(seen, [])
        self.assertIsNotNone(state.pending)

        # With a trade_date column the strict validator is required -> import happens.
        seen.clear()
        bar_td = dict(bar, trade_date=20240103)
        dec2 = BarDecision("place_stop", side="buy", entry=10.0, sl=9.0,
                           tp1=11.0, tp2=12.0)
        state2 = EpisodeState()
        with patch.object(builtins, "__import__", side_effect=guarded):
            _apply_decision(dec2, state2, market_rules=None, current_bar=bar_td)
        self.assertTrue(any(n.endswith("ashare_rules") for n in seen), seen)
        self.assertIsNotNone(state2.pending)

    def test_min_gap_fill_rr_is_validated(self):
        for good in (0, 0.5, 1.25, "0.7"):
            with self.subTest(good=good):
                rules = AShareRules(min_gap_fill_rr=good)
                self.assertAlmostEqual(rules.min_gap_fill_rr, float(good))
        for bad in (-0.01, float("nan"), float("inf"), "abc", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    AShareRules(min_gap_fill_rr=bad)
        from ashare.config import MIN_GAP_FILL_RR
        self.assertEqual(AShareRules().min_gap_fill_rr, MIN_GAP_FILL_RR)

    def test_is_close_sell_blocked_is_stricter_than_intraday_sell_check(self):
        rules = AShareRules()
        normal = {
            "open": 10.0, "high": 10.5, "low": 9.5, "close": 9.6,
            "low_limited": 9.5, "volume": 1000, "trade_date": 20240104,
        }
        self.assertFalse(rules.is_close_sell_blocked(normal)[0])

        # Intraday band opened, but the close is pinned at limit-down -> cannot sell.
        pinned = dict(normal, close=9.5)
        self.assertFalse(rules.is_sell_blocked(pinned)[0])
        self.assertTrue(rules.is_close_sell_blocked(pinned)[0])

        self.assertTrue(rules.is_close_sell_blocked(dict(normal, close=float("nan")))[0])
        self.assertTrue(rules.is_close_sell_blocked(dict(normal, is_suspended=1))[0])

    def test_finish_data_end_uses_close_sell_blocked_hook(self):
        rules = AShareRules()
        bar = {
            "time": 1, "open": 10.0, "high": 10.2, "low": 9.0, "close": 9.0,
            "trade_date": 20240104, "volume": 1000,
            "low_limited": 9.0, "limit_down": 9.0,
        }
        # 盘中曾打开（is_sell_blocked=False），但收盘价贴住跌停 -> 收盘仍不可卖。
        self.assertFalse(rules.is_sell_blocked(bar)[0])
        self.assertTrue(rules.is_close_sell_blocked(bar)[0])

        runner = EpisodeRunner(
            _ScriptedDecider(ZonePlan("震荡区间", 12, 9), []),
            "t_close_blocked", costs=AShareCosts(), market_rules=rules,
        )
        runner.ep = Episode("t_close_blocked", 0, 0, "震荡区间", 12.0, 9.0, 1.0)
        runner.state = EpisodeState(position=Position(
            "buy", 10.0, 8.9, 11.2, 12.0, initial_risk=1.0,
            entry_trade_date=20240103,
        ))
        runner._bars = [bar]
        runner.finish_data_end()
        self.assertTrue(runner.done)
        self.assertEqual(runner.ep.outcome, "数据结束未平仓(不可卖)")
        self.assertIsNone(runner.ep.net_R)
        self.assertIsNone(runner.ep.gross_R)
        self.assertIsNone(runner.ep.result_R)

    def test_timeout_deferred_when_close_is_limit_down(self):
        C.MAX_BARS = 3
        rows = _warmup_rows(6, 10.0, 20240102) + [
            # idx 6: touches lower band -> place buy stop @ 10.0
            {"open": 9.9, "high": 9.95, "low": 9.6, "close": 9.9, "trade_date": 20240103},
            # idx 7: fills @ 10.0
            {"open": 10.0, "high": 10.2, "low": 9.9, "close": 10.1, "trade_date": 20240103},
            # idx 8: next day hits MAX_BARS, but closes pinned at limit-down while
            # the intraday high opened the band -> is_sell_blocked False,
            # is_close_sell_blocked True -> timeout must be deferred.
            {"open": 10.0, "high": 10.2, "low": 9.0, "close": 9.0,
             "trade_date": 20240104, "low_limited": 9.0, "limit_down": 9.0},
            # idx 9: tradable again -> timeout exits at the real close.
            {"open": 9.4, "high": 9.6, "low": 9.3, "close": 9.5,
             "trade_date": 20240105, "limit_down": 8.1},
        ]
        df = _make_df(rows)
        dec = BarDecision("place_stop", side="buy", entry=10.0, sl=8.9,
                          tp1=11.2, tp2=12.0)
        ep = run_episode(
            df, _ScriptedDecider(ZonePlan("震荡区间", 11.5, 9.0), [dec]),
            "t_timeout_close_blocked", random.Random(1), train_only=False,
            start_index=6, costs=AShareCosts(), market_rules=AShareRules(),
        )
        self.assertEqual(ep.outcome, "超时平仓")
        # 超时平仓不写 auto_exit step；用净值证明它一直顺延到 idx 9 的可成交收盘价 9.5，
        # 而不是在 idx 8（收盘贴跌停）按 9.0 结算。
        self.assertAlmostEqual(ep.gross_R, (9.5 - 10.0) / 1.1, places=6)
        self.assertNotAlmostEqual(ep.gross_R, (9.0 - 10.0) / 1.1, places=3)

    def _labels_ep(self, entry_trade_date: int = 20240103) -> dict:
        return {
            "start_index": 5,
            "steps": [
                {"bar_index": 5, "decision": {"action": "place_stop", "side": "buy",
                                              "entry": 10.0, "sl": 9.0,
                                              "tp1": 11.0, "tp2": 12.0}},
                {"bar_index": 5, "decision": {"action": "filled"},
                 "extra": {"filled_at": 10.0},
                 "position": {"side": "buy", "entry": 10.0, "sl": 9.0,
                              "tp1": 11.0, "tp2": 12.0, "initial_risk": 1.0,
                              "entry_trade_date": entry_trade_date}},
            ],
        }

    def test_labels_open_first_scope_is_ashare_only(self):
        rows = _warmup_rows(5, 10.0, 20240102) + [
            {"open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0,
             "trade_date": 20240103},  # fill idx 5
            # Open already above TP1 (11.0) while the low breaches SL (9.0).
            {"open": 11.5, "high": 11.6, "low": 8.8, "close": 10.0,
             "trade_date": 20240104},
        ]
        df = _make_df(rows)

        ashare_ep = self._labels_ep()
        ashare_ep["meta"] = {"ashare": True}
        ashare_lab = L.compute_labels(ashare_ep, df)
        # A 股 T+1：跳空开盘先判 -> TP1 已按开盘价兑现。
        self.assertEqual(ashare_lab["tb_label"], "tp")
        self.assertEqual(ashare_lab["tb_bar"], 1)

        legacy_ep = self._labels_ep()
        legacy_ep["meta"] = {}
        legacy_lab = L.compute_labels(legacy_ep, df)
        # 非 A 股路径保持迁移前行为：同根 TP/SL 并存按保守止损算。
        self.assertEqual(legacy_lab["tb_label"], "sl")
        self.assertEqual(legacy_lab["tb_bar"], 1)

    def test_labels_suspension_string_flags_are_parsed_strictly(self):
        base = {"open": 10.0, "high": 10.5, "low": 9.8, "close": 10.2,
                "volume": 1000}
        for not_suspended in ("0", "0.0", "false", "False", "no", "", 0, False):
            with self.subTest(flag=not_suspended):
                self.assertFalse(L._bar_not_executable(dict(base, is_suspended=not_suspended)))
        for suspended in ("1", "1.0", "true", "True", "yes", 1, True, "garbage"):
            with self.subTest(flag=suspended):
                self.assertTrue(L._bar_not_executable(dict(base, is_suspended=suspended)))
        # NaN/缺失 -> 不可执行（fail-closed）。
        self.assertFalse(L._bar_not_executable(dict(base, is_suspended=float("nan"))))
        self.assertTrue(L._bar_not_executable(dict(base, is_suspended="nan")))

    def test_labels_t1_allows_barrier_beyond_start_plus_max_bars(self):
        C.MAX_BARS = 2
        rows = _warmup_rows(5, 10.0, 20240102) + [
            {"open": 10.0, "high": 10.2, "low": 9.9, "close": 10.1,
             "trade_date": 20240103},  # fill idx 5
        ]
        for i in range(6, 12):
            rows.append({"open": 10.1, "high": 10.4, "low": 10.0, "close": 10.2,
                         "trade_date": 20240104})
        # idx 12: TP1 hit well beyond start_index(5) + MAX_BARS(2) == 7.
        rows.append({"open": 10.2, "high": 11.3, "low": 10.1, "close": 11.0,
                     "trade_date": 20240105})
        for _ in range(3):
            rows.append({"open": 11.0, "high": 11.1, "low": 10.9, "close": 11.0,
                         "trade_date": 20240108})
        df = _make_df(rows)
        self.assertGreater(len(df), 12)

        ashare_ep = self._labels_ep()
        ashare_ep["meta"] = {"ashare": True}
        lab = L.compute_labels(ashare_ep, df, max_bar_index=len(df) - 1)
        # A 股 T+1 / 跌停顺延：时间障碍延伸到真实退场棒，而不是 start+MAX_BARS。
        self.assertEqual(lab["end_bar"], len(df) - 1)
        self.assertEqual(lab["tb_label"], "tp")
        self.assertEqual(lab["tb_bar"], 12 - 5)

        legacy_ep = self._labels_ep()
        legacy_ep["meta"] = {}
        legacy_lab = L.compute_labels(legacy_ep, df, max_bar_index=len(df) - 1)
        # 原版路径必须继续被 start_index + MAX_BARS 截断。
        self.assertEqual(legacy_lab["end_bar"], 5 + 2)
        self.assertEqual(legacy_lab["tb_label"], "time")

    def test_tp1_partial_event_emitted_without_blocking_same_bar_decision(self):
        rows = _warmup_rows(6, 10.0, 20240102) + [
            # idx 6: touches lower zone -> place buy stop @ 10.0, sl=9.0, tp1=11.2, tp2=12.5
            {"open": 9.9, "high": 9.95, "low": 9.6, "close": 9.9, "trade_date": 20240103},
            # idx 7: fills @ 10.0 (T+1 locked on 20240103)
            {"open": 10.0, "high": 10.2, "low": 9.9, "close": 10.1, "trade_date": 20240103},
            # idx 8: next day unlocked, hits TP1=11.2 (high 11.6 < TP2 12.5); AI modifies TP2 -> 13.0
            {"open": 10.4, "high": 11.6, "low": 10.3, "close": 11.4, "trade_date": 20240104},
            # idx 9: hits new TP2=13.0
            {"open": 11.5, "high": 13.2, "low": 11.4, "close": 13.1, "trade_date": 20240105},
        ]
        df = _make_df(rows)
        plan = ZonePlan("上涨通道", upper=11.5, lower=9.0)
        buy_dec = BarDecision("place_stop", side="buy", entry=10.0, sl=9.0, tp1=11.2, tp2=12.5)
        mod_dec = BarDecision("modify", tp2=13.0, reason="动能强延伸TP2")
        ep = run_episode(
            df, _ScriptedDecider(plan, [buy_dec, mod_dec]), "t_tp1_ev",
            random.Random(1), train_only=False, start_index=6,
            costs=AShareCosts(), market_rules=AShareRules(),
        )
        self.assertEqual(ep.outcome, "止盈")
        tp1_events = [s for s in ep.steps if s.get("event") == "tp1_partial"]
        self.assertEqual(len(tp1_events), 1)
        ev = tp1_events[0]
        self.assertEqual(ev["bar_index"], 8)
        self.assertAlmostEqual(ev["exit"], 11.2, places=6)
        self.assertEqual(ev["closed_pct"], 50)
        self.assertEqual(ev["remaining_pct"], 50)
        self.assertFalse(ev["gap_fill"])
        self.assertAlmostEqual(ev["realized_R"], 0.6, places=6)
        # Same-bar AI modify decision must NOT be blocked by the tp1_partial event!
        mods = [
            s for s in ep.steps
            if (s.get("decision") or {}).get("action") == "modify" and s.get("bar_index") == 8
        ]
        self.assertEqual(len(mods), 1)
        self.assertTrue(mods[0]["extra"]["applied"])
        self.assertAlmostEqual(mods[0]["position"]["tp2"], 13.0, places=6)
        # Final gross_R = 0.5*(11.2-10)/1 + 0.5*(13.0-10)/1 = 0.6 + 1.5 = 2.1R
        self.assertAlmostEqual(ep.gross_R, 2.1, places=6)

    def test_tp1_partial_event_gap_fill_and_not_emitted_when_tp1_equals_tp2(self):
        # 1) Gap-open above TP1 (< TP2) records gap_fill=True at open price
        rows_gap = _warmup_rows(6, 10.0, 20240102) + [
            {"open": 9.9, "high": 9.95, "low": 9.6, "close": 9.9, "trade_date": 20240103},
            {"open": 10.0, "high": 10.2, "low": 9.9, "close": 10.1, "trade_date": 20240103},
            {"open": 11.8, "high": 12.1, "low": 11.5, "close": 11.9, "trade_date": 20240104},
            {"open": 12.0, "high": 12.8, "low": 11.9, "close": 12.6, "trade_date": 20240105},
        ]
        ep_gap = run_episode(
            _make_df(rows_gap),
            _ScriptedDecider(ZonePlan("上涨通道", upper=11.5, lower=9.0),
                             [BarDecision("place_stop", side="buy", entry=10.0, sl=9.0, tp1=11.2, tp2=12.5)]),
            "t_tp1_gap", random.Random(1), train_only=False, start_index=6,
            costs=AShareCosts(), market_rules=AShareRules(),
        )
        tp1_evs = [s for s in ep_gap.steps if s.get("event") == "tp1_partial"]
        self.assertEqual(len(tp1_evs), 1)
        self.assertTrue(tp1_evs[0]["gap_fill"])
        self.assertAlmostEqual(tp1_evs[0]["exit"], 11.8, places=6)
        self.assertAlmostEqual(tp1_evs[0]["realized_R"], 0.9, places=6)

        # 2) TP1 == TP2 -> single-shot full exit, no tp1_partial event
        ep_eq = run_episode(
            _make_df(rows_gap),
            _ScriptedDecider(ZonePlan("上涨通道", upper=11.5, lower=9.0),
                             [BarDecision("place_stop", side="buy", entry=10.0, sl=9.0, tp1=11.2, tp2=11.2)]),
            "t_tp1_eq", random.Random(1), train_only=False, start_index=6,
            costs=AShareCosts(), market_rules=AShareRules(),
        )
        self.assertEqual([s for s in ep_eq.steps if s.get("event") == "tp1_partial"], [])

    def test_anonymizer_scales_tp1_exit_px_and_prompt_shows_remaining_position_and_pnl(self):
        from ashare.anonymizer import EpisodeAnonymizer, audit_no_leak
        from ashare.prompts import format_ashare_state
        from ashare.backtest import _norm_steps_for_card
        from sim import cards as SCards

        anon = EpisodeAnonymizer(
            alias="S01", sector_name="通信", real_code="600001.SH", real_name="测试股",
            anchor_close=25.0, anchor_trade_date=20240103,
        )
        pos = Position(
            "buy", entry=25.0, sl=24.0, tp1=26.5, tp2=28.0,
            half_closed=True, realized_R=0.75, initial_risk=1.0,
            entry_trade_date=20240103, tp1_exit_px=26.75,
        )
        st = EpisodeState(position=pos, risk=1.0)
        scaled = anon.scale_state(st)
        self.assertAlmostEqual(scaled.position.entry, 100.0, places=6)
        self.assertAlmostEqual(scaled.position.tp1_exit_px, 107.0, places=6)

        bar_norm = {"open": 106.0, "high": 109.0, "low": 105.5, "close": 108.0, "trade_date": 20240104, "volume": 10000}
        txt = format_ashare_state(scaled, current_trade_date=20240104, latest_bar=bar_norm, price_scale=anon.scale)
        self.assertIn("剩余仓位: 50%", txt)
        self.assertIn("107.00", txt)
        self.assertIn("+0.75R", txt)
        self.assertIn("合计约 +1.75R", txt)
        self.assertIn("若打原止损总毛收益约 +0.25R", txt)
        self.assertEqual(audit_no_leak(txt, forbidden_codes=["600001.SH"], forbidden_names=["测试股"]), [])

        # Card _after_text normalizes tp1_partial exit price cleanly
        raw_steps = [
            {"bar_index": 6, "decision": {"action": "place_stop", "side": "buy", "entry": 25.0, "sl": 24.0, "tp1": 26.5, "tp2": 28.0}, "extra": {"applied": True}},
            {"bar_index": 7, "decision": {"action": "filled"}, "extra": {"filled_at": 25.0}},
            {"event": "tp1_partial", "bar_index": 8, "exit": 26.75, "tp1": 26.5, "tp2": 28.0, "sl": 24.0, "realized_R": 0.875, "reason": "raw 26.75"},
        ]
        norm_steps = _norm_steps_for_card(raw_steps, anon)
        self.assertAlmostEqual(norm_steps[2]["exit"], 107.0, places=4)
        after = SCards._after_text(norm_steps, 0, 6, {"labels": {}})
        self.assertIn("第2根TP1平半仓@107.0", after)


class TestRound8ReviewClosure(unittest.TestCase):
    """R2-P0-1/2, B-P1-1/3, A-P1-3/4/5/6/8, C-P1-5/9/11 regression tests."""

    def setUp(self):
        self._saved = {k: getattr(C, k) for k in (
            "WARMUP_BARS", "CONTEXT_BARS", "MAX_BARS", "MIN_TP1_ATR",
            "USE_TICK_FOR_SAME_BAR")}
        C.WARMUP_BARS = 5
        C.CONTEXT_BARS = 5
        C.MAX_BARS = 10
        C.MIN_TP1_ATR = 1.0
        C.USE_TICK_FOR_SAME_BAR = False

    def tearDown(self):
        for k, v in self._saved.items():
            setattr(C, k, v)

    # ---------- R2-P0-1 / B-P1-1: no scale/tick leak, bare-code regex ----------
    def test_prompts_and_state_do_not_expose_scale_or_precise_tick(self):
        from ashare.anonymizer import EpisodeAnonymizer, audit_free_text
        from ashare import prompts as AP

        anon = EpisodeAnonymizer(
            alias="S01", sector_name="通信", real_code="600001.SH", real_name="测试股",
            anchor_close=3.32, anchor_trade_date=20240102,
        )
        df = _make_df(_warmup_rows(20, 3.32, 20240102), atr=0.05, ema20=3.3)
        df["pre_close"] = 3.32
        df["limit_up"] = 3.65
        df["limit_down"] = 2.99
        scaled = anon.scale_df(df, trading_dates=[20240102, 20240103, 20240104])
        precise_tick = f"{0.01 * anon.scale:.6g}"

        ref = AP._price_reference_text(scaled, anon.scale)
        self.assertIn("归一化", ref)
        self.assertNotIn(precise_tick, ref)
        self.assertNotIn("scale", ref.lower())
        self.assertNotIn("tick", ref.lower())
        self.assertEqual(audit_free_text(ref, forbidden_codes=["600001.SH"],
                                        forbidden_names=["测试股"]), [])

        state_txt = AP.state_to_text(
            EpisodeState(), latest_bar=scaled.iloc[-1], price_scale=anon.scale)
        _, plan_user = AP.build_plan_prompt(
            scaled, min_gap=1.0, atr=0.05, price_scale=anon.scale)
        _, decide_user = AP.build_decide_prompt(
            scaled, state_txt, "震荡区间", "", min_tp1_pts=1.0, atr=0.05,
            price_scale=anon.scale)
        for text in (state_txt, plan_user, decide_user):
            self.assertNotIn(precise_tick, text)
            self.assertNotIn(f"scale={anon.scale:.6g}", text)
            self.assertNotIn(f"scale={anon.scale!r}", text)

        # 小数位里的 301205 不是裸创业板代码；真正的裸代码仍必须被审计拦截。
        self.assertEqual(audit_free_text(
            "归一化最小变动单位: 1 tick = 0.01 * scale = 0.301205"), [])
        self.assertTrue(audit_free_text("参考 301205 的形态"))

    # ---------- R2-P0-2: usage null + context-local model config ----------
    def test_llm_usage_none_is_normalized_on_all_return_paths(self):
        class _Resp:
            status_code = 200

            def json(self):
                return {
                    "choices": [{"message": {"content": '{"ok": true}'},
                                 "finish_reason": "stop"}],
                    "usage": None,
                }

        with patch.object(LLM, "_key", return_value="k"), \
                patch.object(LLM.httpx, "post", return_value=_Resp()):
            content, usage, finish, _rc = LLM._post_primary(
                {}, "https://unit.test/v1", retries=1)
        self.assertEqual(content, '{"ok": true}')
        self.assertEqual(usage, {})
        self.assertEqual(finish, "stop")

        with patch.object(LLM, "_base", return_value="https://unit.test/v1"), \
                patch.object(LLM, "_key", return_value="k"), \
                patch.object(LLM.request_policy, "matches", return_value=False), \
                patch.object(LLM.httpx, "post", return_value=_Resp()):
            content, usage = LLM.chat("s", "u", max_tokens=16)
        self.assertEqual(content, '{"ok": true}')
        self.assertEqual(usage, {})

        class _Stream:
            status_code = 200

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_lines(self):
                yield ('data: {"choices":[{"delta":{"content":"{\\"ok\\": true}"},'
                       '"finish_reason":"stop"}],"usage":"bad"}')
                yield "data: [DONE]"

            def read(self):
                return b""

        with patch.object(LLM, "_key", return_value="k"), \
                patch.object(LLM.httpx, "stream", return_value=_Stream()):
            content, usage = LLM._stream_chat(
                {}, "https://unit.test/v1", None, diagnostics={})
        self.assertEqual(content, '{"ok": true}')
        self.assertEqual(usage, {})

    def test_ai_decider_usage_null_and_non_numeric_fields_never_raise(self):
        df = _make_df(_warmup_rows(6, 100.0, 20240102), atr=1.0)
        reply = ('{"action":"hold","reason":"wait"}', None)
        with patch("sim.llm.chat", return_value=reply):
            ai = AIDecider(prompt_builder=AP)
            dec = ai.decide(df, EpisodeState())
        self.assertEqual(dec.action, "hold")
        self.assertEqual(ai.usage, {"prompt": 0, "completion": 0, "calls": 1})

        bad_usage = {"prompt_tokens": None, "completion_tokens": object()}
        with patch("sim.llm.chat", return_value=(reply[0], bad_usage)):
            ai2 = AIDecider(prompt_builder=AP)
            ai2.decide(df, EpisodeState())
        self.assertEqual(ai2.usage, {"prompt": 0, "completion": 0, "calls": 1})
        # 直接喂 None / 非 dict 也不允许抛 AttributeError。
        ai2._acc(None)
        ai2._acc("not-a-dict")
        self.assertEqual(ai2.usage["calls"], 3)

    def test_use_model_config_overrides_globals_and_isolates_threads(self):
        old_base = LLM._base()
        old_model = LLM._model()
        global_base = "https://global.example/v1"
        global_model = "global-model"
        with patch.object(LLM, "OVERRIDE_BASE", global_base), \
                patch.object(LLM, "OVERRIDE_MODEL", global_model), \
                patch.object(LLM, "OVERRIDE_KEY", "global-key"):
            self.assertEqual(LLM._base(), global_base)
            self.assertEqual(LLM._model(), global_model)
            seen: dict = {}

            def _worker():
                seen["base"] = LLM._base()
                seen["model"] = LLM._model()
                seen["key"] = LLM._key(LLM._base())

            with LLM.use_model_config(
                    base="https://ctx.example/v1", model="ctx-model",
                    key="ctx-key"):
                self.assertEqual(LLM._base(), "https://ctx.example/v1")
                self.assertEqual(LLM._model(), "ctx-model")
                self.assertEqual(LLM._key(LLM._base()), "ctx-key")
                cfg = LLM.model_config()
                self.assertEqual(cfg["base"], "https://ctx.example/v1")
                self.assertEqual(cfg["model"], "ctx-model")
                self.assertTrue(cfg["has_key"])
                t = threading.Thread(target=_worker)
                t.start()
                t.join()
                # 子线程未继承 ContextVar -> 仍读全局配置，A 股回测与原版实盘隔离。
                self.assertEqual(seen, {"base": global_base,
                                        "model": global_model,
                                        "key": "global-key"})

                with LLM.use_model_config(model="nested-model"):
                    self.assertEqual(LLM._model(), "nested-model")
                    self.assertEqual(LLM._base(), "https://ctx.example/v1")
                self.assertEqual(LLM._model(), "ctx-model")

            with LLM.use_model_config(key="key-only"):
                self.assertEqual(LLM._key(LLM._base()), "key-only")
            self.assertEqual(LLM._key(LLM._base()), "global-key")
            self.assertEqual(LLM._base(), global_base)
            self.assertEqual(LLM._model(), global_model)
        self.assertEqual(LLM._base(), old_base)
        self.assertEqual(LLM._model(), old_model)

    def test_use_model_config_never_falls_back_to_global_overrides(self):
        # P1-4: A 股只配 model/key 或只配 base 时，绝不能串到原版全局 OVERRIDE_*。
        with patch.object(LLM, "OVERRIDE_BASE", "https://global.example/v1"), \
                patch.object(LLM, "OVERRIDE_MODEL", "global-model"), \
                patch.object(LLM, "OVERRIDE_KEY", "global-key"):
            # 只给 key + model：base 必须回退默认常量，而不是 OVERRIDE_BASE。
            with LLM.use_model_config(
                    key="ashare-key", model="ashare-model"):
                self.assertEqual(LLM._base(), LLM.BASE)
                self.assertEqual(LLM._model(), "ashare-model")
                self.assertEqual(LLM._key(LLM._base()), "ashare-key")

            # 只给 base：model 必须回退默认常量，而不是 OVERRIDE_MODEL；
            # key 只允许环境变量/默认来源，绝不能回落到 OVERRIDE_KEY。
            expected_model = (
                LLM._LEGACY_MODEL
                if LLM.BASE.rstrip("/") == LLM._LEGACY_BASE.rstrip("/")
                else LLM.MODEL
            )
            with LLM.use_model_config(base=LLM.BASE):
                self.assertEqual(LLM._model(), expected_model)
                try:
                    key = LLM._key(LLM._base())
                except RuntimeError:
                    key = ""
                self.assertNotEqual(key, "global-key")

    # ---------- A-P1-8: TP2 backfill only in A-share mode ----------
    def test_tp2_backfill_only_when_prompt_builder_is_ashare(self):
        df = _make_df(_warmup_rows(6, 100.0, 20240102), atr=1.0)
        reply = ('{"action":"place_stop","side":"buy","entry":100.0,"sl":97.0,'
                 '"tp1":104.0,"tp2":0,"upper":105,"lower":95,'
                 '"cycle":"上涨通道","reason":"missing tp2"}',
                 {"prompt_tokens": 1, "completion_tokens": 1})
        with patch("sim.llm.chat", return_value=reply):
            ashare_dec = AIDecider(prompt_builder=AP).decide(df, EpisodeState())
        self.assertEqual(ashare_dec.action, "place_stop")
        self.assertAlmostEqual(ashare_dec.tp2, 104.0, places=6)

        legacy_df = _make_df(_warmup_rows(6, 10.0, 20240102), atr=1.0)
        legacy_reply = ('{"action":"place_stop","side":"buy","entry":10.0,"sl":9.0,'
                        '"tp1":11.0,"tp2":0,"upper":11,"lower":9,'
                        '"cycle":"上涨通道","reason":"missing tp2"}',
                        {"prompt_tokens": 1, "completion_tokens": 1})
        from sim import prompt as legacy_prompt
        with patch.object(legacy_prompt, "build_decide_prompt",
                          return_value=("legacy-system", "legacy-user")), \
                patch("sim.llm.chat", return_value=legacy_reply):
            legacy_dec = AIDecider().decide(legacy_df, EpisodeState())
        self.assertEqual(legacy_dec.action, "place_stop")
        self.assertEqual(legacy_dec.tp2, 0.0)

    # ---------- C-P1-5 / C-P1-9 / C-P1-11: zone snapshots + terminal status ----------
    def test_skip_and_zone_events_have_bar_index_and_full_snapshot(self):
        df = _make_df(_warmup_rows(10, 10.0, 20240102))
        runner = EpisodeRunner(
            _ScriptedDecider(ZonePlan("震荡区间", 0.0, 0.0, reason="no setup", skip=2), []),
            "t_skip_meta")
        runner.begin(df, 5)
        ev = runner.skip_events[0]
        self.assertEqual(ev["bar_index"], 5)
        for key in ("upper", "lower", "upper_band", "lower_band", "atr", "cycle", "reason"):
            self.assertIn(key, ev["zone"])

        runner = EpisodeRunner(_ScriptedDecider(ZonePlan("震荡区间", 11.0, 9.0), []),
                               "t_skip_mid")
        runner.plan = ZonePlan("震荡区间", 11.0, 9.0, reason="initial")
        runner.atr = 1.0
        runner.upper_band = (11.5, 12.5)
        runner.lower_band = (8.5, 9.5)
        runner.ep = Episode("t_skip_mid", 0, 0, "震荡区间", 11.0, 9.0, 1.0,
                            zone_plan_reason="initial")
        runner.active = True
        with patch("sim.engine._rezone", return_value=(
                ZonePlan("震荡区间", 0.0, 0.0, reason="skip", skip=3),
                (10.5, 11.5), (8.5, 9.5), 1.0)):
            runner._do_rezone(df, 6, int(df["time"].iloc[6]))
        ev = runner.ep.steps[-1]
        self.assertEqual(ev["event"], "skip")
        self.assertEqual(ev["bar_index"], 6)
        self.assertEqual(ev["zone"]["upper"], 11.0)
        self.assertEqual(ev["zone"]["lower"], 9.0)
        self.assertEqual(ev["zone"]["upper_band"], [11.5, 12.5])
        self.assertEqual(ev["zone"]["atr"], 1.0)
        self.assertEqual(ev["zone"]["cycle"], "震荡区间")
        self.assertEqual(ev["zone"]["reason"], "initial")

        runner = EpisodeRunner(_ScriptedDecider(ZonePlan("震荡区间", 11.0, 9.0), []),
                               "t_rezone_meta")
        runner.plan = ZonePlan("震荡区间", 11.0, 9.0, reason="old")
        runner.atr = 1.0
        runner.upper_band = (11.5, 12.5)
        runner.lower_band = (8.5, 9.5)
        runner.ep = Episode("t_rezone_meta", 0, 0, "震荡区间", 11.0, 9.0, 1.0)
        runner.active = True
        with patch("sim.engine._rezone", return_value=(
                ZonePlan("上涨通道", 12.0, 10.0, reason="new"),
                (11.0, 13.0), (9.0, 11.0), 1.2)):
            runner._do_rezone(df, 6, int(df["time"].iloc[6]))
        ev = runner.ep.steps[-1]
        self.assertEqual(ev["event"], "rezone")
        self.assertEqual(ev["bar_index"], 6)
        self.assertEqual(ev["zone"]["upper"], 12.0)
        self.assertEqual(ev["zone"]["lower"], 10.0)
        self.assertEqual(ev["zone"]["upper_band"], [11.0, 13.0])
        self.assertEqual(ev["zone"]["lower_band"], [9.0, 11.0])
        self.assertEqual(ev["zone"]["atr"], 1.2)
        self.assertEqual(ev["zone"]["cycle"], "上涨通道")
        self.assertEqual(ev["zone"]["reason"], "new")

        # init_zone 由 feed 建立首局时写入精确 bar_index 与完整区间。
        runner = EpisodeRunner(_ScriptedDecider(ZonePlan("震荡区间", 11.0, 9.0), []),
                               "t_init_meta")
        runner.plan = ZonePlan("震荡区间", 11.0, 9.0, reason="init")
        runner.atr = 1.0
        runner.upper_band = (10.5, 12.0)
        runner.lower_band = (8.5, 10.0)
        runner.active = True
        runner.feed(df, 6)
        init_ev = next(s for s in runner.ep.steps if s.get("event") == "init_zone")
        self.assertEqual(init_ev["bar_index"], 6)
        self.assertEqual(init_ev["zone"]["upper"], 11.0)
        self.assertEqual(init_ev["zone"]["lower"], 9.0)
        half = C.ATR_MULT * 1.0
        self.assertAlmostEqual(init_ev["zone"]["upper_band"][0], 11.0 - half, places=9)
        self.assertAlmostEqual(init_ev["zone"]["upper_band"][1], 11.0 + half, places=9)
        self.assertEqual(init_ev["zone"]["atr"], 1.0)

    def test_pre_zone_is_captured_before_decision_and_zone_after_update(self):
        df = _make_df(_warmup_rows(8, 10.0, 20240102))
        runner = EpisodeRunner(_ScriptedDecider(ZonePlan("震荡区间", 11.0, 9.0), []),
                               "t_pre_zone")
        runner.plan = ZonePlan("震荡区间", 11.0, 9.0, reason="before")
        runner.atr = 1.0
        runner.upper_band = (11.5, 12.5)
        runner.lower_band = (8.5, 9.5)
        runner.active = True
        runner.ep = Episode("t_pre_zone", 0, 0, "震荡区间", 11.0, 9.0, 1.0)
        runner.commit_decision(df, 7, BarDecision("hold", upper=20.0, lower=15.0))
        extra = runner.ep.steps[-1]["extra"]
        self.assertEqual(extra["pre_zone"]["upper"], 11.0)
        self.assertEqual(extra["pre_zone"]["lower"], 9.0)
        self.assertEqual(extra["zone"]["upper"], 20.0)
        self.assertEqual(extra["zone"]["lower"], 15.0)

    def test_terminal_status_exited_unfilled_open_unsellable_and_on_step(self):
        exited = EpisodeRunner(_ScriptedDecider(ZonePlan("震荡区间", 11.0, 9.0), []),
                               "t_term_exited")
        exited.ep = Episode("t_term_exited", 0, 0, "震荡区间", 11.0, 9.0, 1.0)
        exited.state = EpisodeState(position=Position(
            "buy", 10.0, 9.0, 11.0, 12.0, initial_risk=1.0))
        exited._finish("止盈", exit_px=12.0)
        self.assertEqual(exited.ep.terminal_status, "exited")

        unfilled = EpisodeRunner(_ScriptedDecider(ZonePlan("震荡区间", 11.0, 9.0), []),
                                 "t_term_unfilled")
        unfilled.ep = Episode("t_term_unfilled", 0, 0, "震荡区间", 11.0, 9.0, 1.0)
        unfilled._finish("未成交超时")
        self.assertEqual(unfilled.ep.terminal_status, "unfilled")

        unsellable = EpisodeRunner(_ScriptedDecider(ZonePlan("震荡区间", 11.0, 9.0), []),
                                   "t_term_unsellable")
        unsellable.ep = Episode("t_term_unsellable", 0, 0, "震荡区间", 11.0, 9.0, 1.0)
        unsellable.state = EpisodeState(position=Position(
            "buy", 10.0, 9.0, 11.0, 12.0, initial_risk=1.0))
        unsellable._finish("数据结束未平仓(不可卖)", exit_px=None)
        self.assertEqual(unsellable.ep.terminal_status, "open_unsellable")
        self.assertIsNone(unsellable.ep.net_R)

        rows = _warmup_rows(6, 10.0, 20240102) + [
            {"open": 9.9, "high": 9.95, "low": 9.6, "close": 9.9, "trade_date": 20240103},
            {"open": 10.1, "high": 10.3, "low": 10.0, "close": 10.25, "trade_date": 20240103},
            {"open": 10.3, "high": 12.5, "low": 10.2, "close": 12.1, "trade_date": 20240104},
        ]
        df = _make_df(rows)
        infos = []
        ep = run_episode(
            df,
            _ScriptedDecider(ZonePlan("上涨通道", 12.0, 9.0), [
                BarDecision("place_stop", side="buy", entry=10.2, sl=9.2,
                            tp1=11.4, tp2=12.0)]),
            "t_on_step", random.Random(1), train_only=False, start_index=6,
            costs=AShareCosts(), market_rules=AShareRules(),
            on_step=infos.append,
        )
        self.assertEqual(ep.outcome, "止盈")
        self.assertEqual(ep.terminal_status, "exited")
        self.assertTrue(all("observed_bar_index" in info for info in infos))
        self.assertEqual(infos[-1]["terminal_status"], "exited")
        self.assertTrue(any(info["observed_bar_index"] == 8 for info in infos))

    def test_passive_r_last_bar_close_blocked_returns_none(self):
        class _Rules:
            t_plus_1 = True

            def is_locked_t1(self, pos, bar):
                return False

            def is_sell_blocked(self, bar):
                return False, ""

            def is_close_sell_blocked(self, bar):
                return True, "收盘跌停无法卖出"

            def exit_check(self, pos, bar, t, **kwargs):
                return False, None, ""

        runner = EpisodeRunner(
            _ScriptedDecider(ZonePlan("震荡区间", 12.0, 9.0), []),
            "t_pass_close_blocked", costs=AShareCosts(), market_rules=_Rules())
        st = EpisodeState(position=Position(
            "buy", 10.0, 9.0, 11.0, 12.0, initial_risk=1.0,
            entry_trade_date=20240103))
        bar = {"time": 1, "open": 10.0, "high": 10.2, "low": 9.0, "close": 9.0,
               "trade_date": 20240104, "volume": 1000}
        self.assertIsNone(runner._passive_R(st, [bar]))

    def test_trailing_invalid_bar_marks_open_unsellable_not_old_close(self):
        runner = EpisodeRunner(
            _ScriptedDecider(ZonePlan("震荡区间", 11.0, 9.0), []),
            "t_tail_invalid", costs=AShareCosts(), market_rules=AShareRules())
        runner.plan = ZonePlan("震荡区间", 11.0, 9.0)
        runner.atr = 1.0
        runner.upper_band = (10.5, 12.0)
        runner.lower_band = (8.5, 10.0)
        runner.active = True
        runner.ep = Episode("t_tail_invalid", 0, 0, "震荡区间", 11.0, 9.0, 1.0)
        runner.state = EpisodeState(position=Position(
            "buy", 10.0, 9.0, 11.2, 12.0, initial_risk=1.0,
            entry_trade_date=20240103))
        runner._bars = [{"time": 1, "open": 10.0, "high": 10.2, "low": 9.8,
                         "close": 10.0, "trade_date": 20240104, "volume": 1000}]
        df = _make_df(_warmup_rows(8, 10.0, 20240102))
        df["close"] = df["close"].astype(object)
        df.loc[7, "close"] = "bad"
        self.assertFalse(runner.feed(df, 7))
        self.assertTrue(runner._last_bar_invalid)
        runner.finish_data_end()
        self.assertEqual(runner.ep.outcome, "数据结束未平仓(不可卖)")
        self.assertIsNone(runner.ep.net_R)
        self.assertIsNone(runner.ep.result_R)
        self.assertEqual(runner.ep.terminal_status, "open_unsellable")

    # ---------- A-P1-6: A-share enforce -> 0.01 rounding -> revalidate ----------
    def test_ashare_order_is_rounded_to_cent_then_revalidated(self):
        from ashare.calendar import round_price
        bar = {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5,
               "volume": 1000, "trade_date": 20240103, "pre_close": 100.0}
        dec = BarDecision("place_stop", side="buy", entry=100.004, sl=97.0,
                          tp1=104.0, tp2=105.0)
        state = EpisodeState()
        _apply_decision(dec, state, market_rules=AShareRules(), current_bar=bar)
        self.assertIsNotNone(state.pending)
        o = state.pending
        self.assertEqual(o.entry, round_price(100.004))
        for value in (o.entry, o.sl, o.tp1, o.tp2):
            self.assertAlmostEqual(value, round_price(value), places=9)
        self.assertTrue(o.sl > 0.0 and o.sl < o.entry < o.tp1 <= o.tp2)
        rr = (o.tp1 - o.entry) / (o.entry - o.sl)
        self.assertGreaterEqual(rr + 1e-9, 1.0)

        # 取整后结构坍缩（tp1 与 entry 同价）-> 拒单，绝不挂不可执行单。
        bad = BarDecision("place_stop", side="buy", entry=10.0, sl=9.0,
                          tp1=10.004, tp2=10.004)
        bad_state = EpisodeState()
        _apply_decision(bad, bad_state, market_rules=AShareRules(),
                        current_bar=dict(bar))
        self.assertIsNone(bad_state.pending)
        self.assertIn("止损", bad.reason)

        # 原版 market_rules=None 不取整，保持原契约。
        legacy = BarDecision("place_stop", side="buy", entry=10.004, sl=9.004,
                             tp1=11.004, tp2=12.004)
        legacy_state = EpisodeState()
        _apply_decision(legacy, legacy_state, current_bar=dict(bar))
        self.assertIsNotNone(legacy_state.pending)
        self.assertAlmostEqual(legacy_state.pending.entry, 10.004, places=9)

    # ---------- A-P1-3: flat limit-down sell/label fail-closed ----------
    def test_flat_limit_down_without_limits_is_sell_blocked_and_label_not_executable(self):
        rules = AShareRules()
        base = {"open": 9.0, "high": 9.0, "low": 9.0, "close": 9.0,
                "pre_close": 10.0, "volume": 1000, "trade_date": 20240104}
        blocked, reason = rules.is_sell_blocked(base)
        self.assertTrue(blocked)
        self.assertIn("跌停", reason)
        self.assertTrue(L._bar_not_executable(base))

        st_flat = dict(base, open=9.5, high=9.5, low=9.5, close=9.5, is_st=1)
        self.assertTrue(rules.is_sell_blocked(st_flat)[0])
        self.assertTrue(L._bar_not_executable(st_flat))

        for price, expected in ((9.55, True), (9.550001, False)):
            with self.subTest(price=price):
                boundary = dict(base, open=price, high=price, low=price, close=price, is_st=None)
                self.assertEqual(rules.is_sell_blocked(boundary)[0], expected)
                self.assertEqual(L._bar_not_executable(boundary), expected)
        up = dict(base, open=10.45, high=10.45, low=10.45, close=10.45, is_st=None)
        self.assertTrue(rules.is_buy_blocked(Order("limit", "buy", 10.45, 10, 11, 12), up)[0])

        # 平价但只跌 1%：可证明不是跌停，不能误伤普通平价合成行情。
        normal = dict(base, open=9.9, high=9.9, low=9.9, close=9.9)
        self.assertFalse(rules.is_sell_blocked(normal)[0])
        self.assertFalse(L._bar_not_executable(normal))

        # 平价且缺跌停价/昨收：无法证明非跌停 -> fail-closed。
        unknown = {"open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0,
                   "volume": 1000, "trade_date": 20240104}
        self.assertTrue(rules.is_sell_blocked(unknown)[0])
        self.assertTrue(L._bar_not_executable(unknown))

        # 有跌停价且明显未封死时正常放行（缺失才 fail-closed）。
        with_limit = dict(unknown, limit_down=9.0)
        self.assertFalse(rules.is_sell_blocked(with_limit)[0])
        self.assertFalse(L._bar_not_executable(with_limit))


if __name__ == "__main__":
    unittest.main()
