"""A 股选股、匿名化零泄露审计、选股经验卡与端到端回测测试（stdlib unittest）。"""
from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from ashare import prompts as AP
from ashare.anonymizer import audit_card_payload, audit_free_text, audit_no_leak
from ashare.backtest import (
    AShareDummyDecider,
    _ashare_selection_score,
    _default_decider_factory,
    _episode_observed_end_trade_date,
    _extract_ashare_trading_cards,
    _install_plan_trace_capture,
    _pick_ashare_trading_cards_text,
    _render_single_trading_card,
    _save_ashare_trading_cards,
    _trading_card_available_at,
    _trim_trace,
    ashare_context_similarity,
    ashare_environment_stats,
    extract_ashare_card_context,
    maybe_compress_ashare_cards,
    run_ashare_episode,
    update_summary_json,
)
from ashare.cache import AShareCache
from ashare.calendar import calc_limits, daily_closed_before, date_hm_to_ts
from ashare.anonymizer import EpisodeAnonymizer
from ashare.selection_cards import SelectionCardStore, _render_card_block, _safe_regime
from ashare.config import SELECTION_REGIMES
from ashare.selector import (
    AISelector,
    DummySelector,
    _amount_to_yuan,
    _compute_row_metrics,
    _passes_hard_filters,
    build_candidate_pool,
)
from sim import labels as SLabels


def _build_synthetic_cache(db_path: Path, *, n_days: int = 90) -> tuple[AShareCache, list[int]]:
    """构建无任何 AmazingData 调用的合成 SQLite A 股缓存。"""
    cache = AShareCache(db_path)
    import datetime as dt

    cur = dt.date(2024, 1, 2)
    trade_dates: list[int] = []
    while len(trade_dates) < n_days:
        if cur.weekday() < 5:
            trade_dates.append(cur.year * 10000 + cur.month * 100 + cur.day)
        cur += dt.timedelta(days=1)
    cache.upsert_calendar(trade_dates)

    # 8 只主板股票 + 1 只 ST + 1 只停牌 + 1 只一字涨停 + 1 只创业板(排除) + 1 只科创板(排除)
    metas = [
        {"code": "600001.SH", "name": "浦发示例", "industry_code": "IND01", "industry_name": "银行", "list_date": 20150101},
        {"code": "600002.SH", "name": "白云示例", "industry_code": "IND02", "industry_name": "医药", "list_date": 20160101},
        {"code": "600003.SH", "name": "武钢示例", "industry_code": "IND02", "industry_name": "医药", "list_date": 20160601},
        {"code": "601001.SH", "name": "煤业示例", "industry_code": "IND03", "industry_name": "煤炭", "list_date": 20170101},
        {"code": "000001.SZ", "name": "平安示例", "industry_code": "IND01", "industry_name": "银行", "list_date": 20100101},
        {"code": "000002.SZ", "name": "万科示例", "industry_code": "IND03", "industry_name": "煤炭", "list_date": 20100101},
        {"code": "002001.SZ", "name": "新和示例", "industry_code": "IND02", "industry_name": "医药", "list_date": 20120101},
        {"code": "603001.SH", "name": "奥康示例", "industry_code": "IND02", "industry_name": "医药", "list_date": 20180101},
        {"code": "600099.SH", "name": "*ST退市", "industry_code": "IND03", "industry_name": "煤炭", "list_date": 20150101},
        {"code": "600088.SH", "name": "停牌样本", "industry_code": "IND01", "industry_name": "银行", "list_date": 20150101},
        {"code": "600077.SH", "name": "涨停样本", "industry_code": "IND02", "industry_name": "医药", "list_date": 20150101},
        {"code": "300001.SZ", "name": "创业板股", "industry_code": "IND02", "industry_name": "医药", "list_date": 20150101},
        {"code": "688001.SH", "name": "科创板股", "industry_code": "IND02", "industry_name": "医药", "list_date": 20200101},
    ]
    cache.upsert_stock_meta(metas)

    rng = random.Random(7)
    daily_rows = []
    bars_60m_rows = []
    idx_rows = []
    idx_px = {"000001.SH": 3000.0, "IND01": 1000.0, "IND02": 1200.0, "IND03": 900.0}
    for i, td in enumerate(trade_dates):
        for ic, p0 in list(idx_px.items()):
            chg = 0.002 if ic == "IND02" else 0.0008
            nxt = round(p0 * (1.0 + chg + rng.uniform(-0.005, 0.005)), 2)
            idx_rows.append({
                "code": ic, "trade_date": td, "open": p0, "high": max(p0, nxt) * 1.005,
                "low": min(p0, nxt) * 0.995, "close": nxt, "volume": 1e7, "amount": 1e10,
            })
            idx_px[ic] = nxt

        for m_i, m in enumerate(metas):
            code = m["code"]
            pre = 10.0 + m_i * 1.5 + i * (0.04 if m_i < 4 else 0.015)
            hi_l, lo_l = calc_limits(pre, 0.10)
            is_st = 1 if "ST" in m["name"] else 0
            is_susp = 1 if code == "600088.SH" else 0
            if code == "600077.SH" and i >= 45:
                o = h = l = c = hi_l
                vol = 5000.0
                amt = 5e5
            elif is_susp:
                o = h = l = c = round(pre, 2)
                vol = 0.0
                amt = 0.0
            else:
                drift = 0.004 if i > 50 else 0.001
                o = round(pre * (1.0 + rng.uniform(-0.008, 0.008)), 2)
                c = round(max(lo_l, min(hi_l, pre * (1.0 + drift + rng.uniform(-0.012, 0.015)))), 2)
                h = round(min(hi_l, max(o, c) * (1.0 + rng.uniform(0.005, 0.02))), 2)
                l = round(max(lo_l, min(o, c) * (1.0 - rng.uniform(0.005, 0.015))), 2)
                vol = 200000.0 + (80000.0 if i >= 48 else 0.0)
                amt = 2.2e8

            daily_rows.append({
                "code": code, "trade_date": td,
                "open": o, "high": h, "low": l, "close": c,
                "volume": vol, "amount": amt, "adj_factor": 1.0,
                "pre_close": round(pre, 2), "high_limited": hi_l, "low_limited": lo_l,
                "is_st": is_st, "is_suspended": is_susp,
            })

            if not is_susp and code in ("600001.SH", "600002.SH", "600003.SH", "601001.SH", "000001.SZ", "000002.SZ", "002001.SZ", "603001.SH"):
                slots = [("09:30", "10:30"), ("10:30", "11:30"), ("13:00", "14:00"), ("14:00", "15:00")]
                step_px = o
                for s_i, (s_open, s_close) in enumerate(slots):
                    bo = step_px
                    bc = c if s_i == 3 else round(bo + (c - o) / 4.0 + rng.uniform(-0.05, 0.05), 2)
                    bc = round(max(lo_l, min(hi_l, bc)), 2)
                    bh = round(min(hi_l, max(bo, bc) + rng.uniform(0.03, 0.12)), 2)
                    bl = round(max(lo_l, min(bo, bc) - rng.uniform(0.03, 0.12)), 2)
                    bars_60m_rows.append({
                        "code": code,
                        "ts": date_hm_to_ts(td, s_open),
                        "close_ts": date_hm_to_ts(td, s_close),
                        "trade_date": td,
                        "slot": s_open,
                        "open": bo, "high": bh, "low": bl, "close": bc,
                        "volume": vol / 4.0, "amount": amt / 4.0,
                    })
                    step_px = bc

    cache.upsert_index_daily(idx_rows)
    cache.upsert_daily_bars(daily_rows)
    cache.upsert_bars_60m(bars_60m_rows)
    return cache, trade_dates


class TestAShareSelectionAndEndToEnd(unittest.TestCase):
    def setUp(self):
        # Windows: SQLite WAL sidecar files can briefly outlive ``cache.close()``,
        # making an immediate rmtree race with WinError 145. Temp dirs live under
        # $TEMP and are purged by the test runner, so tolerate the cleanup race.
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp_dir = Path(self._tmp.name)
        self.db_path = self.tmp_dir / "ashare_test.sqlite"
        self.cache, self.trade_dates = _build_synthetic_cache(self.db_path, n_days=90)
        self.as_of = self.trade_dates[50]

    def tearDown(self):
        self.cache.close()
        self._tmp.cleanup()

    def test_candidate_pool_hard_filters_and_slices(self):
        rng = random.Random(123)
        pool = build_candidate_pool(self.cache, self.as_of, rng, n_candidates=8)
        self.assertEqual(pool["as_of_date"], self.as_of)
        cands = pool["candidates"]
        self.assertEqual(len(cands), 8)
        codes = {c["code"] for c in cands}
        # Excluded: ST, suspended, one-word limit-up, ChiNext, STAR
        for bad in ("600099.SH", "600088.SH", "600077.SH", "300001.SZ", "688001.SH"):
            self.assertNotIn(bad, codes)
        # Aliases are strictly S01..S08
        self.assertEqual({c["alias"] for c in cands}, {f"S{i:02d}" for i in range(1, 9)})
        # Required schema keys
        for c in cands:
            for k in ("alias", "code", "name", "sector", "ret_5d", "ret_20d",
                      "vol_ratio", "dist_ema20_atr", "avg_amount_yi", "close_pos_20d", "slice_tag", "selected"):
                self.assertIn(k, c)
            self.assertFalse(c["selected"])

        # Real DataFrame industry ranks must be populated and attached to candidates.
        self.assertTrue(pool["industry_ranks"])
        self.assertIsInstance(pool["industry_ranks"], list)
        top_item = pool["industry_ranks"][0]
        top_sector = str(top_item.get("name") or top_item.get("sector"))
        self.assertTrue(top_sector)
        for c in cands:
            self.assertIn("sector_rank", c)
            self.assertIsNotNone(c.get("sector_rank"))
            if c["sector"] == top_sector:
                self.assertEqual(c["sector_rank"], 1)
        # sector-leaders slice really prefers the top-ranked industry.
        leaders = [c for c in cands if c["slice_tag"] == "sector-leaders"]
        self.assertTrue(leaders)
        self.assertTrue(any(c["sector"] == top_sector for c in leaders))

    def test_prompts_zero_leak_across_select_plan_decide(self):
        pool = build_candidate_pool(self.cache, self.as_of, random.Random(11), n_candidates=8)
        f_codes = [c["code"] for c in pool["candidates"]]
        f_names = [c["name"] for c in pool["candidates"]]

        # Select prompt
        safe_cands = [
            {k: c[k] for k in ("alias", "sector", "slice_tag", "ret_5d", "ret_20d", "vol_ratio", "dist_ema20_atr", "avg_amount_yi", "close_pos_20d")}
            for c in pool["candidates"]
        ]
        sel_sys, sel_usr = AP.build_select_prompt(
            {"market_regime": pool["market_regime"], "market_summary": pool["market_summary"]}, safe_cands
        )
        self.assertEqual(audit_no_leak(sel_sys + "\n" + sel_usr, f_codes, f_names), [])
        self.assertIn("行业", sel_usr)
        self.assertIn("代号 | 行业 | 板块排名 | 切片来源", sel_sys + "\n" + sel_usr)
        for c in safe_cands:
            self.assertIn(str(c["sector"]), sel_usr)

        # Plan & Decide prompts
        chosen = pool["candidates"][0]
        df_60m = self.cache.load_60m_adjusted(chosen["code"], self.as_of)
        df_1d = self.cache.load_daily_adjusted(chosen["code"], self.as_of)
        from ashare.anonymizer import EpisodeAnonymizer
        anon = EpisodeAnonymizer(chosen["alias"], chosen["sector"], chosen["code"], chosen["name"],
                                 float(df_60m["close"].iloc[-1]), self.as_of)
        s60 = anon.scale_df(df_60m, trading_dates=self.trade_dates)
        s1d = anon.scale_df(df_1d, trading_dates=self.trade_dates)
        p_sys, p_usr = AP.build_plan_prompt(s60, min_gap=3.0, atr=1.0, daily_df=s1d,
                                            sector_ctx={"market_regime": pool["market_regime"], "sector_rank": 1, "sector_total": 3})
        self.assertEqual(audit_no_leak(p_sys + "\n" + p_usr, f_codes, f_names), [])
        # Latest 60m bars at very bottom
        self.assertTrue(p_usr.rfind("【当前周期 60m") > p_usr.rfind("【大周期 1d"))

        from sim.engine import EpisodeState, Position
        st = EpisodeState(position=Position("buy", 100.0, 97.0, 104.0, 108.0, entry_trade_date=self.as_of))
        d_sys, d_usr = AP.build_decide_prompt(s60, AP.state_to_text(st, current_trade_date=self.as_of),
                                              "上涨通道", "", min_tp1_pts=3.0, atr=1.0, daily_df=s1d)
        self.assertEqual(audit_no_leak(d_sys + "\n" + d_usr, f_codes, f_names), [])
        self.assertIn("T+1锁仓中", d_usr)

    def test_select_prompt_missing_metrics_render_dash(self):
        cands = [{
            "alias": "S01", "sector": "银行", "slice_tag": "random-exploration",
            "ret_5d": None, "ret_20d": None, "vol_ratio": None,
            "dist_ema20_atr": None, "avg_amount_yi": None, "close_pos_20d": None,
        }]
        _, usr = AP.build_select_prompt({"market_regime": "震荡偏强", "market_summary": {}}, cands)
        row = next(ln for ln in usr.splitlines() if ln.startswith("S01 |"))
        self.assertEqual(row, "S01 | 银行 | - | random-exploration | - | - | - | - | - | -")

    def test_dual_timeframe_d0_alignment(self):
        """60m 走到 D+2 15:00 时，日线最新已收盘也必须是 D+2，而不是被重新标成 D0。"""
        dates = self.trade_dates[40:60]
        anchor = dates[17]   # D0，其后还有 D+1、D+2
        sessions = [("09:30", "10:30"), ("10:30", "11:30"), ("13:00", "14:00"), ("14:00", "15:00")]

        rows60 = []
        price = 10.0
        for td in dates:
            for so, sc in sessions:
                price = round(price + 0.02, 2)
                rows60.append({
                    "time": date_hm_to_ts(td, so), "close_time": date_hm_to_ts(td, sc),
                    "trade_date": td, "slot": so,
                    "open": round(price - 0.01, 2), "high": round(price + 0.05, 2),
                    "low": round(price - 0.05, 2), "close": price,
                    "volume": 1000.0, "atr": 0.2, "ema20": round(price - 0.03, 2),
                })
        df60 = pd.DataFrame(rows60)

        rows1d = []
        for i, td in enumerate(dates):
            close = 10.0 + i * 0.08
            rows1d.append({
                "trade_date": td, "time": date_hm_to_ts(td, "15:00"),
                "close_time": date_hm_to_ts(td, "15:00"),
                "open": close - 0.03, "high": close + 0.05, "low": close - 0.06,
                "close": close, "volume": 4000.0, "atr": 0.2, "ema20": close - 0.02,
            })
        df1d = pd.DataFrame(rows1d)

        anon = EpisodeAnonymizer("S01", "银行", "600001.SH", "测试样本",
                                 float(df60["close"].iloc[-1]), anchor)
        s60 = anon.scale_df(df60, trading_dates=self.trade_dates)
        s1d = anon.scale_df(df1d, trading_dates=self.trade_dates)
        trunc = daily_closed_before(s1d, int(s60["close_time"].iloc[-1]), 60)
        self.assertEqual(len(trunc), len(dates))

        def _day_labels(text: str) -> list[str]:
            block = text.split("【大周期 1d", 1)[1].split("【", 1)[0]
            return [ln.split()[0] for ln in block.splitlines()
                    if ln.strip().startswith("D")]

        _, d_usr = AP.build_decide_prompt(
            s60, "空仓，无挂单。", "上涨通道", "", daily_df=trunc,
            anchor_trade_date=anchor, trading_dates=self.trade_dates,
        )
        d_labels = _day_labels(d_usr)
        self.assertEqual(d_labels[-1], "D+2")
        self.assertNotIn("15:00", d_usr.split("【大周期 1d", 1)[1].split("【", 1)[0])

        _, p_usr = AP.build_plan_prompt(
            s60, min_gap=1.0, atr=0.2, daily_df=trunc,
            anchor_trade_date=anchor, trading_dates=self.trade_dates,
        )
        p_labels = _day_labels(p_usr)
        self.assertEqual(p_labels[-1], "D+2")
        self.assertIn("D0", p_labels)   # 基准日行仍在，但最新是 D+2
        self.assertNotEqual(p_labels[-1], "D0")

        # 没有 rel_label 时，trade_date + anchor_trade_date 也要算出同一套 D 标签。
        raw = trunc.drop(columns=["rel_label"])
        raw_lines = AP.bars_to_text_1d(
            raw, anchor_trade_date=anchor, trading_dates=self.trade_dates
        ).splitlines()
        raw_labels = [ln.split()[0] for ln in raw_lines[1:] if ln.strip()]
        self.assertEqual(raw_labels[-1], "D+2")

    def test_pick_trading_cards_full_dual_tf_and_credit_labels(self):
        cards_dir = self.tmp_dir / "cards_render"
        cards_dir.mkdir()
        known = {
            "card_id": "card_known", "cycle": "上涨通道", "split": "train",
            "available_at": 20240110,
            "meta": {"split": "train", "available_at": 20240110,
                     "end_trade_date": 20240110,
                     "counterfactual_end_trade_date": 20240110,
                     "reaction_end_trade_date": 20240110,
                     "price_normalized": True},
            "counterfactual": {"delta_R": 0.5, "action_R": 1.2, "hold_R": 0.7,
                               "bars": 8, "delayed_R": 0.4, "timing_delta_R": 0.1,
                               "changes": {"tp2": [100.0, 104.0]}},
            "reaction": {"next_high_change": 0.8, "next_low_change": -0.4,
                         "next_close_change": 0.6},
            "zone_text": "阻力 104.00(收盘上方2.0ATR) 支撑 96.00(收盘下方2.0ATR)",
            "zone_reason": "前高阻力与区间下沿",
            "h1_struct": "前30根: 高101.00(-10) 低95.00(-20) 净涨2.0ATR",
            "h1_bars": "100.00,101.00,99.00,100.50,100.10,1000",
            "bars_struct": "前40根: 高101.00(-40) 低95.00(-50) 净涨2.0ATR",
            "bars": "100.00,101.00,99.00,100.50,100.10,1000",
            "reason": "参考H2回调买点",
            "decision": {"action": "place_stop", "side": "buy", "entry": 100.0,
                         "sl": 97.0, "tp1": 104.0, "tp2": 108.0},
            "after": "第3根成交@100.00",
            "result": {"outcome": "止盈", "R": 1.2},
        }
        unknown = {
            "card_id": "card_unknown", "cycle": "上涨通道", "split": "train",
            "available_at": 20240115,
            "meta": {"split": "train", "available_at": 20240115,
                     "end_trade_date": 20240115, "price_normalized": True},
            "bars": "100.00,101.00,99.00,100.50,100.10,1000",
            "reason": "旧案例，动作贡献未知",
            "decision": {"action": "cancel", "side": "", "entry": 0.0,
                         "sl": 0.0, "tp1": 0.0, "tp2": 0.0},
            "result": {"outcome": "止损", "R": -0.8},
        }
        with (cards_dir / "上涨通道.jsonl").open("w", encoding="utf-8") as fh:
            for c in (known, unknown):
                fh.write(json.dumps(c, ensure_ascii=False) + "\n")

        text = _pick_ashare_trading_cards_text("上涨通道", 20240201, cards_dir)
        self.assertIn("60m 较早走势", text)
        self.assertIn("1d大周期 较早走势", text)
        self.assertIn("60m 最近1根", text)
        self.assertIn("1d大周期 最近1根", text)
        self.assertIn("当时支撑阻力: 阻力 104.00", text)
        self.assertIn("动作相对不动的模拟净差", text)
        self.assertIn("同价挂单推迟一根", text)
        self.assertIn("tp2 100.0→104.0", text)
        self.assertIn("之后发生: 第3根成交@100.00", text)
        self.assertIn("整局结果", text)
        self.assertIn("动作改善 ΔR=+0.5", text)
        # 旧例只用整局结果，绝不能冒充模拟ΔR。
        self.assertIn("动作贡献未知", text)
        self.assertIn("整局净R=-0.8R", text)
        self.assertNotIn("模拟ΔR", text)

    def test_extract_trading_cards_normalizes_nested_prices_and_reason(self):
        dates = self.trade_dates[30:38]
        sessions = [("09:30", "10:30"), ("10:30", "11:30"),
                    ("13:00", "14:00"), ("14:00", "15:00")]
        rows = []
        for td in dates:
            for so, sc in sessions:
                px = 50.0 + 0.1 * len(rows)
                rows.append({
                    "time": date_hm_to_ts(td, so), "close_time": date_hm_to_ts(td, sc),
                    "trade_date": td, "slot": so,
                    "open": px, "high": px + 0.2, "low": px - 0.2, "close": px + 0.1,
                    "volume": 1000.0, "tick_volume": 1000.0,
                    "atr": 0.5, "ema20": px,
                })
        df60 = pd.DataFrame(rows)
        anon = EpisodeAnonymizer("S01", "银行", "600001.SH", "测试样本", 50.0, 20240110)
        j = 25
        ep = {
            "episode_id": "ep_norm", "outcome": "止盈", "net_R": 1.2,
            "gross_R": 1.3, "cost_R": 0.1, "zone_plan_reason": "计划理由",
            "steps": [
                {
                    "bar_index": j, "bar": [50.0, 51.0, 49.0, 50.5],
                    "decision": {
                        "action": "place_stop", "side": "buy",
                        "entry": 55.0, "sl": 52.0, "tp1": 65.0, "tp2": 70.0,
                        "cycle": "上涨通道",
                        "reason": "反向突破单转为平仓触发 @ 55（仅平仓，不反手开仓）。"
                                  "TP2 70 → 75。参考H2",
                    },
                    "extra": {
                        "applied": True,
                        "zone": {"upper": 60.0, "lower": 50.0},
                        "reaction": {
                            "next_close_change": 1.0, "next_high_change": 2.0,
                            "next_low_change": -1.0, "through": 1700000000,
                        },
                        "counterfactual": {
                            "delta_R": 0.5, "action_R": 0.6, "hold_R": 0.1, "bars": 5,
                            "changes": {"tp2": [70.0, 75.0]},
                        },
                    },
                },
                {
                    "bar_index": j + 1, "bar": [50.5, 51.5, 50.0, 51.0],
                    "decision": {"action": "filled"},
                    "extra": {"filled_at": 55.0, "applied": True},
                },
            ],
        }
        cards = _extract_ashare_trading_cards(
            ep, df60, pd.DataFrame(), anon,
            as_of_date=20240110, end_trade_date=20240120,
            trading_dates=self.trade_dates, split="train",
        )
        self.assertEqual(len(cards), 1)
        c = cards[0]
        # scale = 100/50 = 2
        self.assertEqual(c["decision"]["entry"], 110.0)
        self.assertEqual(c["decision"]["sl"], 104.0)
        self.assertEqual(c["decision"]["tp1"], 130.0)
        self.assertEqual(c["decision"]["tp2"], 140.0)
        self.assertEqual(c["zone"], {"upper": 120.0, "lower": 100.0})
        self.assertIn("120.00", c["zone_text"])
        self.assertNotIn("through", c["reaction"])
        self.assertAlmostEqual(c["reaction"]["next_close_change"], 2.0)
        self.assertEqual(c["counterfactual"]["changes"]["tp2"], [140.0, 150.0])
        self.assertNotIn("@ 55", c["reason"])
        self.assertIn("110.00", c["reason"])
        self.assertIn("140.00", c["reason"])
        self.assertIn("150.00", c["reason"])
        self.assertIn("成交@110.0", c["after"])
        self.assertEqual(c["meta"]["available_at"], 20240120)
        self.assertEqual(c["meta"]["split"], "train")
        self.assertEqual(c["split"], "train")
        self.assertTrue(c["meta"]["price_normalized"])

    def test_trading_card_never_leaks_post_exit_mfe_mae(self):
        dates = self.trade_dates[20:30]
        rows = []
        for i in range(40):
            high = 10.05
            if i >= 9:
                high = 10.2
            if i >= 20:
                high = 20.0     # 退场后暴涨到 10R —— 绝不能被写进卡片
            rows.append({
                "time": 1700000000 + i * 3600,
                "close_time": 1700000000 + (i + 1) * 3600,
                "trade_date": dates[i // 4],
                "slot": ["09:30", "10:30", "13:00", "14:00"][i % 4],
                "open": 10.0, "high": high, "low": 9.95, "close": 10.0,
                "volume": 1000.0, "atr": 0.5, "ema20": 10.0,
            })
        df60 = pd.DataFrame(rows)
        fill_td = dates[1]
        ep = {
            "episode_id": "ep_post_exit", "outcome": "止盈", "net_R": 1.0,
            "gross_R": 1.0, "cost_R": 0.0, "zone_plan_reason": "计划",
            "start_index": 0,
            "meta": {"ashare": True},
            "steps": [
                {
                    "bar_index": 5, "bar": [10.0, 10.05, 9.95, 10.0],
                    "decision": {
                        "action": "place_stop", "side": "buy",
                        "entry": 10.0, "sl": 9.0, "tp1": 15.0, "tp2": 20.0,
                        "cycle": "上涨通道", "reason": "突破买入",
                    },
                    "extra": {"applied": True},
                },
                {
                    "bar_index": 5, "bar": [10.0, 10.05, 9.95, 10.0],
                    "decision": {"action": "filled"},
                    "extra": {"filled_at": 10.0, "applied": True},
                    "position": {"side": "buy", "entry": 10.0, "sl": 9.0,
                                 "tp1": 15.0, "tp2": 20.0,
                                 "initial_risk": 1.0, "entry_trade_date": fill_td},
                },
                {
                    "bar_index": 8, "bar": [10.0, 10.05, 9.95, 10.0],
                    "decision": {"action": "auto_exit"},
                    "extra": {"exit": 10.05, "outcome": "止盈", "applied": True},
                },
            ],
        }
        # 不设上限时，退场后的 10R 会污染标签（审计要消灭的正是这个未来函数）。
        full = SLabels.compute_labels(ep, df60)
        self.assertGreaterEqual(full["mfe_R"], 9.0)
        bounded = SLabels.compute_labels(ep, df60, max_bar_index=8)
        self.assertEqual(bounded["end_bar"], 8)
        self.assertLess(bounded["mfe_R"], 0.5)
        self.assertGreaterEqual(bounded["mae_R"], -0.5)

        anon = EpisodeAnonymizer("S01", "银行", "600001.SH", "测试样本", 10.0, fill_td)
        cards = _extract_ashare_trading_cards(
            ep, df60, pd.DataFrame(), anon,
            as_of_date=fill_td, end_trade_date=dates[-1],
            trading_dates=self.trade_dates, split="train",
        )
        self.assertEqual(len(cards), 1)
        card = cards[0]
        self.assertEqual(card["meta"]["end_bar_index"], 8)
        self.assertEqual(card["meta"]["label_end_trade_date"], dates[2])
        self.assertEqual(card["meta"]["available_at"], dates[-1])
        self.assertIn("最大浮盈", card["after"])
        self.assertNotIn("10.0R", card["after"])
        self.assertNotIn("最大浮盈9", card["after"])

    def test_trading_card_content_leak_audit_blocks_codes_but_not_raw_volumes(self):
        base = {
            "cycle": "上涨通道", "split": "train",
            "meta": {"split": "train", "available_at": 20240110, "end_trade_date": 20240110},
            "decision": {"action": "place_stop", "side": "buy", "entry": 100.0,
                         "sl": 97.0, "tp1": 104.0, "tp2": 108.0},
            "result": {"outcome": "止盈", "R": 1.2},
            # 6 位成交量整数是合法行情数据，绝不因长得像代码而被误杀。
            "bars": "100.00,101.00,99.00,100.50,100.10,600519",
            "reason": "突破回踩买入",
        }
        good = dict(base, card_id="good")
        bad_exchange = dict(base, card_id="bad_exchange", reason="参考 000858.SZ")
        bad_bare = dict(base, card_id="bad_bare", zone_reason="类似 600519 的形态")
        bad_date = dict(base, card_id="bad_date", reason="2024-05-01 那一次")

        cards_dir = self.tmp_dir / "trade_leak_cards"
        saved = _save_ashare_trading_cards(
            [good, bad_exchange, bad_bare, bad_date], cards_dir,
        )
        self.assertEqual(saved, 1)
        rows = []
        for p in cards_dir.glob("*.jsonl"):
            rows.extend(json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip())
        self.assertEqual([r["card_id"] for r in rows], ["good"])

        pick_dir = self.tmp_dir / "trade_leak_pick"
        pick_dir.mkdir()
        with (pick_dir / "上涨通道.jsonl").open("w", encoding="utf-8") as fh:
            for c in (good, bad_exchange, bad_bare, bad_date):
                fh.write(json.dumps(c, ensure_ascii=False) + "\n")
        text = _pick_ashare_trading_cards_text("上涨通道", 20240201, pick_dir)
        self.assertEqual(text.count("[交易例"), 1)
        self.assertNotIn("000858.SZ", text)
        self.assertNotIn("类似 600519", text)
        self.assertNotIn("2024-05-01", text)

    def test_dummy_selector_handles_none_metrics_without_type_error(self):
        cands = [{
            "alias": "S01", "code": "600001.SH", "name": "示例", "sector": "银行",
            "ret_5d": None, "ret_20d": None, "vol_ratio": None,
            "dist_ema20_atr": None, "avg_amount_yi": None, "close_pos_20d": None,
            "slice_tag": "random-exploration",
        }]
        res = DummySelector().select({"candidates": cands, "market_regime": "震荡偏强"})
        self.assertEqual(res["select"], "S01")
        self.assertIn("20日动量-", res["thesis"])
        self.assertIn("距EMA20 -", res["thesis"])

    def test_strict_adv20_needs_20_valid_days(self):
        def _win(n: int) -> pd.DataFrame:
            return pd.DataFrame([
                {"open": 10.0, "high": 10.5, "low": 9.5, "close": 10.0,
                 "volume": 1000.0, "amount": 2.0e8}
                for _ in range(n)
            ])

        row = {"code": "600001.SH", "name": "示例", "industry_name": "银行"}
        short = _compute_row_metrics(row, daily_window=_win(5))
        self.assertIsNone(short["avg_amount_yi"])
        self.assertIsNone(short["adv20_yi"])
        self.assertEqual(short["valid_days"], 5)

        full = _compute_row_metrics(row, daily_window=_win(20))
        self.assertAlmostEqual(full["avg_amount_yi"], 2.0, places=2)
        self.assertAlmostEqual(full["adv20_yi"], 2.0, places=2)

        # 只有单日 amount 的截面行绝不能通过成交额硬过滤。
        single_day = {
            "code": "600001.SH", "name": "示例", "amount": 2.2e8,
            "open": 10.0, "high": 10.5, "low": 9.5, "close": 10.2,
        }
        self.assertFalse(_passes_hard_filters(single_day, check_amount=True, check_list_days=False))
        with_adv = dict(single_day, avg_amount_20d=2.2e8)
        self.assertTrue(_passes_hard_filters(with_adv, check_amount=True, check_list_days=False))

    def test_select_prompt_and_ai_selector_keep_sector_names_and_rank_column(self):
        pool = build_candidate_pool(self.cache, self.as_of, random.Random(21), n_candidates=6)
        sec_names = [
            str(item.get("name") or item.get("sector") or item.get("industry") or "")
            for item in (pool.get("industry_ranks") or [])[:8]
            if isinstance(item, dict)
        ]
        sec_names = [s for s in sec_names if s]
        self.assertTrue(sec_names)

        _, usr = AP.build_select_prompt(
            {"market_regime": pool["market_regime"],
             "industry_ranks": [{"sector": "通信", "ret_20d": 0.052},
                                {"sector": "电子", "ret_20d": 0.038}]},
            [],
        )
        self.assertIn("#1 通信(+5.2%)", usr)
        self.assertIn("#2 电子(+3.8%)", usr)
        self.assertIn("代号 | 行业 | 板块排名", usr)

        seen = []

        def fake_chat(system, user, **kwargs):
            seen.append(system + "\n" + user)
            return ('{"select":"S01","regime":"震荡偏强","thesis":"板块顺风"}',
                    {"prompt_tokens": 10, "completion_tokens": 5})

        with patch("sim.llm.chat", side_effect=fake_chat):
            res = AISelector().select(pool)
        self.assertEqual(res["select"], "S01")
        prompt = seen[0]
        self.assertIn("板块排名", prompt)
        self.assertTrue(any(name in prompt for name in sec_names))
        ranked = [c for c in pool["candidates"] if c.get("sector_rank")]
        self.assertTrue(ranked)
        self.assertIn(f"#{int(ranked[0]['sector_rank'])}", prompt)

    def test_sector_ret_is_already_percent_and_rendered_once(self):
        # 生产端 sector_ret_20d 已是百分数：2.0 表示 +2.0%，不得再乘 100。
        self.assertEqual(AP._fmt_sector_ret(2.0), "+2.0%")
        self.assertEqual(AP._fmt_sector_ret(-1.25), "-1.2%")
        for bad in (None, float("nan"), float("inf"), True, object()):
            self.assertEqual(AP._fmt_sector_ret(bad), "-", msg=repr(bad))
        ctx = AP.sector_context_text({"sector_ret_20d": 2.0})
        self.assertIn("所属行业20日涨跌: +2.0%", ctx)
        # 候选表里的板块排名收益同样只格式化一次。
        _, usr = AP.build_select_prompt({}, [{
            "alias": "S01", "sector": "银行", "sector_rank": 1,
            "sector_ret_20d": 2.0,
        }])
        self.assertIn("#1(+2.0%)", usr)

    def test_ai_selector_strips_identifiers_and_parses_json(self):
        pool = build_candidate_pool(self.cache, self.as_of, random.Random(9), n_candidates=6)
        seen_prompts = []

        def fake_chat(system, user, **kwargs):
            seen_prompts.append(system + "\n" + user)
            return ('{"select":"S02","regime":"强势上涨","thesis":"趋势健康且靠近均线"}',
                    {"prompt_tokens": 50, "completion_tokens": 20})

        with patch("sim.llm.chat", side_effect=fake_chat):
            res = AISelector().select(pool)
        self.assertEqual(res["select"], "S02")
        self.assertTrue(res["prompt_audit"]["ok"])
        f_codes = [c["code"] for c in pool["candidates"]]
        f_names = [c["name"] for c in pool["candidates"]]
        self.assertEqual(audit_no_leak(seen_prompts[0], f_codes, f_names), [])

    def test_selection_card_store_no_lookahead(self):
        store = SelectionCardStore(self.tmp_dir / "sel_cards")
        store.save_card({"card_id": "c_past", "regime": "震荡偏强", "as_of_date": 20240110, "end_trade_date": 20240201, "thesis": "past win", "excess_return_20d": 5.2,
                         "forward_eval": {"excess_20d": 5.2, "date_20d": 20240205}})
        store.save_card({"card_id": "c_same", "regime": "震荡偏强", "as_of_date": 20240201, "end_trade_date": 20240301, "thesis": "same cutoff", "excess_return_20d": 9.9,
                         "forward_eval": {"excess_20d": 9.9, "date_20d": 20240301}})
        store.save_card({"card_id": "c_future", "regime": "震荡偏强", "as_of_date": 20240305, "end_trade_date": 20240401, "thesis": "future", "excess_return_20d": 12.0,
                         "forward_eval": {"excess_20d": 12.0, "date_20d": 20240401}})
        store.save_card({"card_id": "c_test_period", "regime": "震荡偏强", "as_of_date": 20250105, "end_trade_date": 20250201, "split": "test", "thesis": "test period", "excess_return_20d": 20.0})
        # Idempotent save
        store.save_card({"card_id": "c_past", "regime": "震荡偏强", "as_of_date": 20240110, "end_trade_date": 20240201, "thesis": "dup"})
        self.assertEqual(len(store.load_cards("震荡偏强")), 3)

        picked = store.pick_cards("震荡偏强", as_of_date=20240301, max_cards=10)
        self.assertEqual([c["card_id"] for c in picked], ["c_past"])
        picked_2025 = store.pick_cards("震荡偏强", as_of_date=20250301, max_cards=10)
        ids_2025 = {c["card_id"] for c in picked_2025}
        self.assertNotIn("c_test_period", ids_2025)
        self.assertIn("c_future", ids_2025)
        txt = store.format_cards_text(picked)
        self.assertEqual(audit_no_leak(txt, [], []), [])

    def test_end_to_end_run_ashare_episode(self):
        ep_dir = self.tmp_dir / "episodes"
        c_dir = self.tmp_dir / "cards"
        sc_dir = self.tmp_dir / "sel_cards"
        ep_csv = ep_dir / "episodes.csv"
        sum_json = ep_dir / "summary.json"

        ep = run_ashare_episode(
            self.cache,
            self.as_of,
            split="train",
            episode_id="ashare_train_0001",
            selector=DummySelector(),
            decider_factory=lambda anonymizer, daily_provider, sector_ctx, as_of_date, card_provider: AShareDummyDecider(
                daily_provider=daily_provider, sector_context=sector_ctx
            ),
            rng=random.Random(42),
            sync_fn=None,
            episodes_dir=ep_dir,
            cards_dir=c_dir,
            selection_cards_dir=sc_dir,
            episodes_csv=ep_csv,
            summary_json=sum_json,
            save_cards_flag=True,
        )
        self.assertIsNotNone(ep)
        self.assertTrue((ep_dir / "ashare_train_0001.json").exists())
        self.assertTrue(ep_csv.exists())
        self.assertTrue(sum_json.exists())

        meta = ep["meta"]
        self.assertTrue(meta["ashare"])
        self.assertEqual(meta["split"], "train")
        self.assertEqual(meta["timeframe"], "60m")
        self.assertEqual(meta["high_timeframe"], "1d")
        self.assertTrue(meta["audit"]["passed"], msg=f"Audit failed: {meta['audit']}")
        self.assertGreater(len(meta["chart"]["bars_60m"]), 0)
        self.assertGreater(len(meta["chart"]["bars_1d"]), 0)
        self.assertIn("excess_5d", meta["forward_eval"])
        self.assertIsNotNone(meta.get("plan_trace"))
        self.assertIn("user", meta["plan_trace"])
        # Human-only candidate table keeps real code/name for the UI, never for prompts.
        cand0 = meta["selection"]["candidates"][0]
        self.assertTrue(cand0.get("code"))
        self.assertTrue(cand0.get("name"))
        # Forward evaluation uses exact target dates, and selection card carries available_at.
        self.assertIn("date_5d", meta["forward_eval"])
        self.assertIn("max_maturity_date", meta["forward_eval"])
        if meta["forward_eval"].get("bench_5d") is not None and meta["forward_eval"].get("stock_5d") is not None:
            self.assertAlmostEqual(
                meta["forward_eval"]["excess_5d"],
                meta["forward_eval"]["stock_5d"] - meta["forward_eval"]["bench_5d"],
                places=2,
            )
        selection_cards = SelectionCardStore(sc_dir).load_cards()
        self.assertGreaterEqual(len(selection_cards), 1)
        for card in selection_cards:
            self.assertIn("available_at", card)
            self.assertIsNotNone(card["available_at"])
            self.assertGreaterEqual(int(card["available_at"]), int(card["end_trade_date"]))

        # Summary JSON valid
        summary = json.loads(sum_json.read_text(encoding="utf-8"))
        self.assertEqual(summary["total_episodes"], 1)
        self.assertEqual(summary["train"]["episodes"], 1)
        self.assertGreaterEqual(summary["cards"]["selection_cards"], 1)

        # Trading card saved with normalized prices
        trading_cards = []
        for p in c_dir.glob("*.jsonl"):
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    trading_cards.append(json.loads(line))
        self.assertGreaterEqual(len(trading_cards), 1)
        self.assertTrue(trading_cards[0]["meta"]["price_normalized"])
        # Ensure real stock code/name does not appear in trading card text
        card_dump = json.dumps(trading_cards[0], ensure_ascii=False)
        self.assertNotIn(meta["code"], card_dump)
        self.assertNotIn(meta["name"], card_dump)

    def test_test_split_never_saves_cards(self):
        ep_dir = self.tmp_dir / "episodes_test_split"
        c_dir = self.tmp_dir / "cards_test_split"
        sc_dir = self.tmp_dir / "sel_cards_test_split"
        ep = run_ashare_episode(
            self.cache,
            self.as_of,
            split="test",
            episode_id="ashare_test_0001",
            selector=DummySelector(),
            decider_factory=lambda anonymizer, daily_provider, sector_ctx, as_of_date, card_provider: AShareDummyDecider(
                daily_provider=daily_provider, sector_context=sector_ctx
            ),
            rng=random.Random(43),
            sync_fn=None,
            episodes_dir=ep_dir,
            cards_dir=c_dir,
            selection_cards_dir=sc_dir,
            episodes_csv=ep_dir / "episodes.csv",
            summary_json=ep_dir / "summary.json",
            save_cards_flag=True,
        )
        self.assertIsNotNone(ep)
        self.assertTrue(ep["meta"]["audit"]["passed"])
        self.assertEqual(ep["meta"]["split"], "test")
        self.assertFalse(list(c_dir.glob("*.jsonl")) if c_dir.exists() else [])
        self.assertEqual(SelectionCardStore(sc_dir).load_cards(), [])

    def test_selection_cards_bucket_by_pool_regime_not_model_regime(self):
        pool = build_candidate_pool(self.cache, self.as_of, random.Random(3), n_candidates=8)
        pool_regime = pool["market_regime"]
        model_regime = next(r for r in SELECTION_REGIMES if r != pool_regime)

        class _RegimeSelector(DummySelector):
            def select(self, candidate_pool, selection_cards_text=""):
                res = DummySelector.select(self, candidate_pool, selection_cards_text)
                res["regime"] = model_regime
                return res

        ep_dir = self.tmp_dir / "episodes_regime"
        c_dir = self.tmp_dir / "cards_regime"
        sc_dir = self.tmp_dir / "sel_cards_regime"
        ep = run_ashare_episode(
            self.cache,
            self.as_of,
            split="train",
            episode_id="ashare_train_regime",
            selector=_RegimeSelector(),
            decider_factory=lambda anonymizer, daily_provider, sector_ctx, as_of_date, card_provider: AShareDummyDecider(
                daily_provider=daily_provider, sector_context=sector_ctx
            ),
            rng=random.Random(44),
            sync_fn=None,
            episodes_dir=ep_dir,
            cards_dir=c_dir,
            selection_cards_dir=sc_dir,
            episodes_csv=ep_dir / "episodes.csv",
            summary_json=ep_dir / "summary.json",
            save_cards_flag=True,
        )
        self.assertIsNotNone(ep)
        files = {p.name for p in sc_dir.glob("*.jsonl")}
        self.assertIn(f"{pool_regime}.jsonl", files)
        self.assertNotIn(f"{model_regime}.jsonl", files)
        cards = SelectionCardStore(sc_dir).load_cards(pool_regime)
        self.assertEqual(len(cards), 1)
        self.assertEqual(cards[0]["regime"], pool_regime)
        self.assertEqual(cards[0]["model_regime"], model_regime)
        self.assertEqual(cards[0]["source"], "dummy")
        self.assertEqual(ep["meta"]["market_regime"], pool_regime)
        self.assertEqual(ep["meta"]["model_regime"], model_regime)

    def test_skip_writes_selection_skips_jsonl(self):
        pool = build_candidate_pool(self.cache, self.as_of, random.Random(5), n_candidates=8)
        pool_regime = pool["market_regime"]

        class _SkipSelector:
            def select(self, candidate_pool, selection_cards_text=""):
                return {
                    "select": "skip",
                    "regime": candidate_pool["market_regime"],
                    "thesis": "环境不明，主动跳过",
                    "candidates_seen": len(candidate_pool.get("candidates") or []),
                    "prompt_audit": {"ok": True, "leaks": []},
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0},
                }

        ep_dir = self.tmp_dir / "episodes_skip"
        ep = run_ashare_episode(
            self.cache,
            self.as_of,
            split="train",
            episode_id="ashare_train_skip",
            selector=_SkipSelector(),
            decider_factory=lambda anonymizer, daily_provider, sector_ctx, as_of_date, card_provider: AShareDummyDecider(
                daily_provider=daily_provider, sector_context=sector_ctx
            ),
            rng=random.Random(45),
            sync_fn=None,
            episodes_dir=ep_dir,
            cards_dir=self.tmp_dir / "cards_skip",
            selection_cards_dir=self.tmp_dir / "sel_skip",
            episodes_csv=ep_dir / "episodes.csv",
            summary_json=ep_dir / "summary.json",
            save_cards_flag=True,
        )
        self.assertIsNone(ep)
        path = ep_dir / "selection_skips.jsonl"
        self.assertTrue(path.exists())
        records = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(records), 1)
        rec = records[0]
        self.assertEqual(rec["as_of_date"], self.as_of)
        self.assertEqual(rec["split"], "train")
        self.assertEqual(rec["regime"], pool_regime)
        self.assertEqual(rec["decider"], "dummy")
        self.assertGreater(rec["candidates_seen"], 0)
        self.assertIn("主动跳过", rec["reason"])


def _round3_trading_card(
    card_id: str,
    *,
    after: str = "第3根成交@100.00",
    reason: str = "突破回踩买入",
) -> dict:
    return {
        "card_id": card_id, "cycle": "上涨通道", "split": "train",
        "meta": {"split": "train", "available_at": 20240110,
                 "end_trade_date": 20240110},
        "decision": {"action": "place_stop", "side": "buy", "entry": 100.0,
                     "sl": 97.0, "tp1": 104.0, "tp2": 108.0},
        "result": {"outcome": "止盈", "R": 1.2},
        "bars": "100.00,101.00,99.00,100.50,100.10,1000",
        "h1_bars": "50.00,51.00,49.00,50.50,50.10,1000",
        "after": after,
        "reason": reason,
    }


def _round3_sel_card(**overrides) -> dict:
    card = {
        "regime": "震荡偏强",
        "as_of_date": 20240110,
        "end_trade_date": 20240201,
        "split": "train",
        "thesis": "趋势健康",
        "features": {"sector": "银行", "avg_amount_yi": 2.0},
        "forward_eval": {"excess_20d": 4.0, "date_20d": 20240205},
    }
    card.update(overrides)
    return card


class TestRound3SelectionCardEdgeCases(unittest.TestCase):
    """Round-3 Codex findings: strict dates, nested excess returns, leaks."""

    def test_legacy_mfe_card_without_label_end_date_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            legacy_bad = _round3_trading_card(
                "legacy_bad",
                after="第3根成交@100.00，最大浮盈7.276R",
                reason="旧例缺标签日",
            )
            legacy_invalid = _round3_trading_card(
                "legacy_invalid",
                after="第3根成交@100.00，最大浮亏1.2R",
                reason="旧例非法标签日",
            )
            legacy_invalid["meta"]["label_end_trade_date"] = 20240230
            legacy_good = _round3_trading_card(
                "legacy_good",
                after="第3根成交@100.00，最大浮盈2.0R",
                reason="旧例有标签日",
            )
            legacy_good["meta"]["label_end_trade_date"] = 20240108
            control = _round3_trading_card("control", reason="普通旧例")

            cards_dir = tmp_dir / "trade_cards"
            saved = _save_ashare_trading_cards(
                [legacy_bad, legacy_invalid, legacy_good, control], cards_dir,
            )
            self.assertEqual(saved, 2)
            saved_text = _pick_ashare_trading_cards_text(
                "上涨通道", 20240201, cards_dir,
            )
            self.assertIn("旧例有标签日", saved_text)
            self.assertIn("普通旧例", saved_text)
            self.assertNotIn("旧例缺标签日", saved_text)
            self.assertNotIn("旧例非法标签日", saved_text)

            # Cards written straight to disk (bypassing save) are also rejected on read.
            pick_dir = tmp_dir / "trade_pick"
            pick_dir.mkdir()
            with (pick_dir / "上涨通道.jsonl").open("w", encoding="utf-8") as fh:
                for c in (legacy_bad, legacy_invalid, control):
                    fh.write(json.dumps(c, ensure_ascii=False) + "\n")
            picked_text = _pick_ashare_trading_cards_text(
                "上涨通道", 20240201, pick_dir,
            )
            self.assertIn("普通旧例", picked_text)
            self.assertNotIn("旧例缺标签日", picked_text)
            self.assertNotIn("旧例非法标签日", picked_text)

    def test_selection_card_invalid_calendar_dates_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            store = SelectionCardStore(tmp_dir)
            regime = "震荡偏强"
            legacy_cards = []
            for bad in (0, 20240230):
                card = _round3_sel_card(
                    card_id=f"bad_{bad}",
                    forward_eval={"excess_20d": 4.0, "date_20d": bad},
                )
                self.assertFalse(store.save_card(card), msg=f"date_20d={bad!r}")
                legacy_cards.append(dict(
                    card, available_at=20240205,
                    card_id=f"legacy_{bad}",
                ))
            path = tmp_dir / f"{regime}.jsonl"
            with path.open("w", encoding="utf-8") as fh:
                for c in legacy_cards:
                    fh.write(json.dumps(c, ensure_ascii=False) + "\n")
            self.assertEqual(store.pick_cards(regime, 20240301), [])

    def test_selection_card_nested_excess_return_without_date_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            store = SelectionCardStore(tmp_dir)
            regime = "震荡偏强"
            nested = _round3_sel_card(
                card_id="nested_no_date",
                forward_eval={"excess_return_20d": 4.0},
            )
            self.assertFalse(store.save_card(nested))
            self.assertFalse(store.save_card(_round3_sel_card(
                card_id="fwd_not_dict", forward_eval="not-a-dict",
            )))
            legacy = dict(nested, available_at=20240205, card_id="legacy_nested")
            path = tmp_dir / f"{regime}.jsonl"
            path.write_text(
                json.dumps(legacy, ensure_ascii=False) + "\n", encoding="utf-8",
            )
            self.assertEqual(store.pick_cards(regime, 20240301), [])

    def test_bse_codes_blocked_on_save_pick_and_render(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            store = SelectionCardStore(tmp_dir)
            regime = "震荡偏强"
            for text in ("920002", "830799", "920002.BJ突破"):
                self.assertTrue(audit_free_text(text), msg=text)
                self.assertFalse(store.save_card(_round3_sel_card(
                    card_id=f"leak_{text}", thesis=text,
                )), msg=text)
            leaky = _round3_sel_card(
                card_id="legacy_bse", thesis="920002.BJ突破",
                available_at=20240205,
            )
            path = tmp_dir / f"{regime}.jsonl"
            path.write_text(
                json.dumps(leaky, ensure_ascii=False) + "\n", encoding="utf-8",
            )
            self.assertEqual(store.pick_cards(regime, 20240301), [])
            self.assertEqual(store.format_cards_text([leaky]), "")

    def test_forbidden_names_reject_injected_legacy_cards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            regime = "震荡偏强"
            leaky = _round3_sel_card(
                card_id="legacy_name", thesis="跟随禁名示例的形态",
                available_at=20240205,
            )
            store = SelectionCardStore(tmp_dir, forbidden_names=["禁名示例"])
            self.assertFalse(store.save_card(_round3_sel_card(
                card_id="save_name", thesis="跟随禁名示例的形态",
            )))
            path = tmp_dir / f"{regime}.jsonl"
            path.write_text(
                json.dumps(leaky, ensure_ascii=False) + "\n", encoding="utf-8",
            )
            # Store-level default names reject the legacy card.
            self.assertEqual(store.pick_cards(regime, 20240301), [])
            self.assertEqual(store.format_cards_text([leaky]), "")
            # Call-level names work on a store with no defaults.
            plain = SelectionCardStore(tmp_dir)
            self.assertEqual(
                plain.pick_cards(regime, 20240301, forbidden_names=["禁名示例"]),
                [],
            )
            self.assertEqual(
                plain.format_cards_text([leaky], forbidden_names=["禁名示例"]),
                "",
            )

    def test_trading_card_bar_volume_600519_not_false_positive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            good = _round3_trading_card("bars_ok")
            good["bars"] = "100.00,101.00,99.00,100.50,100.10,600519"
            good["h1_bars"] = "50.00,51.00,49.00,50.50,50.10,600519"
            rendered = (
                "60m 最近1根: " + good["bars"] + "\n"
                "1d大周期 最近1根: " + good["h1_bars"]
            )
            self.assertEqual(
                audit_card_payload(good, rendered, forbidden_codes=["600519.SH"]),
                [],
            )
            bad = dict(good, card_id="reason_bad", reason="看好 600519 突破")
            self.assertTrue(audit_card_payload(
                bad,
                rendered.replace("突破回踩买入", "看好 600519 突破"),
                forbidden_codes=["600519.SH"],
            ))

            cards_dir = tmp_dir / "trade_bars"
            saved = _save_ashare_trading_cards(
                [good, bad], cards_dir, forbidden_codes=["600519.SH"],
            )
            self.assertEqual(saved, 1)
            text = _pick_ashare_trading_cards_text(
                "上涨通道", 20240201, cards_dir, forbidden_codes=["600519.SH"],
            )
            self.assertIn("突破回踩买入", text)
            self.assertNotIn("看好 600519", text)

    def test_selection_card_invalid_as_of_date_and_direct_format_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            store = SelectionCardStore(tmp_dir)
            regime = "震荡偏强"
            for bad in (0, 20240230):
                bad_card = _round3_sel_card(card_id=f"asof_{bad}", as_of_date=bad)
                self.assertFalse(store.save_card(bad_card), msg=f"as_of_date={bad!r}")
                # Legacy card written straight to disk (bypassing save).
                legacy = dict(bad_card, available_at=20240205)
                path = tmp_dir / f"{regime}.jsonl"
                path.write_text(
                    json.dumps(legacy, ensure_ascii=False) + "\n", encoding="utf-8",
                )
                self.assertEqual(store.pick_cards(regime, 20240301), [], msg=f"as_of_date={bad!r}")
                self.assertEqual(store.format_cards_text([legacy]), "", msg=f"as_of_date={bad!r}")

            # Invalid date_20d must be refused even when format_cards_text is called directly.
            bad_20d = _round3_sel_card(
                card_id="fmt_bad_20d",
                forward_eval={"excess_20d": 4.0, "date_20d": 0},
            )
            self.assertEqual(store.format_cards_text([bad_20d]), "")
            good = _round3_sel_card(card_id="fmt_good")
            self.assertIn("趋势健康", store.format_cards_text([good]))

    def test_trading_card_struct_bare_bse_codes_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            good = _round3_trading_card("struct_ok")
            good["bars"] = "100.00,101.00,99.00,100.50,100.10,600519"
            good["h1_bars"] = "50.00,51.00,49.00,50.50,50.10,600519"
            rendered = (
                "60m 最近1根: " + good["bars"] + "\n"
                "1d大周期 最近1根: " + good["h1_bars"]
            )
            # CSV volume 600519 in raw bars is legitimate and must not false-positive.
            self.assertEqual(audit_card_payload(good, rendered), [])

            for code in ("920002", "830799"):
                bad = dict(
                    good, card_id=f"struct_bad_{code}",
                    bars_struct=f"前20根: 高120.00 低90.00 {code}",
                )
                # Field-level audit catches a bare BSE code even without rendered text.
                self.assertTrue(audit_card_payload(bad), msg=code)
                # Rendered text path: structure text (outside raw CSV bars) is free text.
                self.assertTrue(audit_card_payload(
                    dict(good, card_id=f"struct_flip_{code}", bars_struct=""),
                    rendered + f"\n较早走势: {code}",
                ), msg=code)

                cards_dir = tmp_dir / f"trade_{code}"
                saved = _save_ashare_trading_cards([good, bad], cards_dir)
                self.assertEqual(saved, 1, msg=code)
                text = _pick_ashare_trading_cards_text("上涨通道", 20240201, cards_dir)
                self.assertIn("突破回踩买入", text, msg=code)
                self.assertNotIn(code, text, msg=code)

                # Card written straight to disk is still rejected on read.
                pick_dir = tmp_dir / f"pick_{code}"
                pick_dir.mkdir()
                (pick_dir / "上涨通道.jsonl").write_text(
                    json.dumps(bad, ensure_ascii=False) + "\n", encoding="utf-8",
                )
                self.assertEqual(
                    _pick_ashare_trading_cards_text("上涨通道", 20240201, pick_dir), "",
                    msg=code,
                )

    def test_adv20_rejects_zero_negative_and_inf_amounts(self) -> None:
        def _window(amounts: list[float]) -> pd.DataFrame:
            return pd.DataFrame([
                {"open": 10.0, "high": 10.5, "low": 9.5, "close": 10.0,
                 "volume": 1000.0, "amount": amt}
                for amt in amounts
            ])

        row = {"code": "600001.SH", "name": "示例", "industry_name": "银行"}
        for bad in (0.0, -5.0, float("inf")):
            metrics = _compute_row_metrics(
                row, daily_window=_window([2.0e8] * 19 + [bad]),
            )
            self.assertIsNone(metrics["adv20_yi"], msg=f"amount={bad!r}")
            self.assertIsNone(metrics["avg_amount_yi"])
            self.assertEqual(metrics["valid_days"], 19)
        full = _compute_row_metrics(row, daily_window=_window([2.0e8] * 20))
        self.assertAlmostEqual(full["adv20_yi"], 2.0, places=2)


def _bcard(
    card_id: str,
    *,
    credit: float | None = None,
    result_R: float | None = None,
    fmt: int = 4,
    action: str = "place_stop",
    as_of: int = 20240102,
    end: int = 20240110,
    avail: int = 20240110,
    source: str | None = None,
    ctx: dict | None = None,
    reason: str | None = None,
    after: str = "第3根成交@100.00",
    pre_state: dict | None = None,
    counterfactual: dict | None = None,
    reaction: dict | None = None,
    meta_extra: dict | None = None,
) -> dict:
    meta = {
        "split": "train",
        "as_of_date": as_of,
        "end_trade_date": end,
        "available_at": avail,
    }
    if counterfactual is not None:
        meta["counterfactual_end_trade_date"] = end
    if reaction is not None:
        meta["reaction_end_trade_date"] = end
    if meta_extra:
        meta.update(meta_extra)
    card = {
        "card_id": card_id,
        "cycle": "上涨通道",
        "fmt": fmt,
        "split": "train",
        "available_at": avail,
        "meta": meta,
        "decision": {
            "action": action, "side": "buy", "entry": 100.0,
            "sl": 97.0, "tp1": 104.0, "tp2": 108.0,
        },
        "result": {"outcome": "止盈" if (result_R or 0) >= 0 else "止损", "R": result_R},
        "bars": "100.00,101.00,99.00,100.50,100.10,1000",
        "reason": reason or f"案例{card_id}",
        "after": after,
    }
    if credit is not None:
        card["credit_R"] = credit
    if source is not None:
        card["source"] = source
        card["meta"]["source"] = source
    if ctx is not None:
        card["ashare_context"] = ctx
    if pre_state is not None:
        card["pre_state"] = pre_state
    if counterfactual is not None:
        card["counterfactual"] = counterfactual
    if reaction is not None:
        card["reaction"] = reaction
    return card


class TestTrackBDesignRestoration(unittest.TestCase):
    """Track B mandatory fixes: maturity, card loop, compression, alignment, trace."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _df60(self, dates: list[int]) -> pd.DataFrame:
        sessions = [("09:30", "10:30"), ("10:30", "11:30"),
                    ("13:00", "14:00"), ("14:00", "15:00")]
        rows = []
        for td in dates:
            for so, sc in sessions:
                px = 50.0 + 0.1 * len(rows)
                rows.append({
                    "time": date_hm_to_ts(td, so), "close_time": date_hm_to_ts(td, sc),
                    "trade_date": td, "slot": so,
                    "open": px, "high": px + 0.2, "low": px - 0.2, "close": px + 0.1,
                    "volume": 1000.0, "atr": 0.5, "ema20": px,
                })
        return pd.DataFrame(rows)

    def test_counterfactual_maturity_maps_timestamp_and_blocks_early_retrieval(self) -> None:
        dates = [20240102, 20240103, 20240104, 20240105, 20240108]
        df60 = self._df60(dates)
        d2, d4 = dates[2], dates[4]
        through_ts = date_hm_to_ts(d4, "15:00")
        ep = {
            "episode_id": "ep_b2", "outcome": "止盈", "net_R": 1.0,
            "gross_R": 1.0, "cost_R": 0.0, "zone_plan_reason": "计划",
            "start_index": 0,
            "steps": [
                {
                    "bar_index": 8, "bar": [50.0, 51.0, 49.0, 50.5],
                    "decision": {"action": "cancel", "cycle": "上涨通道", "reason": "撤回挂单"},
                    "extra": {
                        "applied": True,
                        "reaction": {"through": through_ts, "next_close_change": 0.1},
                        "counterfactual": {"delta_R": 0.5, "end_time": through_ts},
                    },
                },
                {"event": "rezone", "bar_index": 9, "reason": "换区间"},
            ],
        }
        anon = EpisodeAnonymizer("S01", "银行", "600001.SH", "测试样本", 50.0, dates[0])
        self.assertEqual(_episode_observed_end_trade_date(ep, df60, d2), d4)
        cards = _extract_ashare_trading_cards(
            ep, df60, pd.DataFrame(), anon,
            as_of_date=dates[0], end_trade_date=d2,
            trading_dates=dates, split="train",
        )
        self.assertEqual(len(cards), 1)
        card = cards[0]
        self.assertEqual(card["meta"]["counterfactual_end_trade_date"], d4)
        self.assertEqual(card["meta"]["reaction_end_trade_date"], d4)
        self.assertGreaterEqual(int(card["available_at"]), d4)
        self.assertGreaterEqual(int(_trading_card_available_at(card)), d4)

        cards_dir = self.tmp_dir / "maturity_cards"
        self.assertEqual(_save_ashare_trading_cards([card], cards_dir), 1)
        # 20240105 is too early: the review observed bars through 20240108.
        self.assertEqual(
            _pick_ashare_trading_cards_text("上涨通道", dates[3], cards_dir), "",
        )
        self.assertIn("撤回挂单", _pick_ashare_trading_cards_text("上涨通道", 20240110, cards_dir))

        # A legacy card with a counterfactual block but no maturity date is rejected.
        legacy = json.loads(json.dumps(card))
        legacy["card_id"] = "legacy_cf"
        legacy["meta"].pop("counterfactual_end_trade_date", None)
        self.assertIsNone(_trading_card_available_at(legacy))
        legacy_dir = self.tmp_dir / "legacy_cf_dir"
        legacy_dir.mkdir()
        (legacy_dir / "上涨通道.jsonl").write_text(
            json.dumps(legacy, ensure_ascii=False) + "\n", encoding="utf-8",
        )
        self.assertEqual(
            _pick_ashare_trading_cards_text("上涨通道", 20240110, legacy_dir), "",
        )

    def test_action_credit_priority_neutral_and_source_isolation(self) -> None:
        cards_dir = self.tmp_dir / "loop_cards"
        cards_dir.mkdir()
        good = _bcard("good", credit=0.5, reason="归因改善案例")
        unattributed = _bcard(
            "unattributed", result_R=8.0, fmt=4, reason="未归因整局暴涨案例",
        )
        neutral = _bcard("neutral", credit=0.0, reason="中性零贡献案例")
        dummy = _bcard("dummy_src", credit=0.4, source="dummy", reason="Dummy来源案例")
        with (cards_dir / "上涨通道.jsonl").open("w", encoding="utf-8") as fh:
            for c in (good, unattributed, neutral, dummy):
                fh.write(json.dumps(c, ensure_ascii=False) + "\n")

        self.assertIsNone(_ashare_selection_score(unattributed))
        self.assertEqual(_ashare_selection_score(neutral), 0.0)
        self.assertEqual(_ashare_selection_score(good), 0.5)

        text = _pick_ashare_trading_cards_text("上涨通道", 20240120, cards_dir)
        self.assertIn("归因改善案例", text)
        self.assertNotIn("未归因整局暴涨案例", text)
        self.assertNotIn("中性零贡献案例", text)

        ai_text = _pick_ashare_trading_cards_text(
            "上涨通道", 20240120, cards_dir, source_filter="ai",
        )
        self.assertIn("归因改善案例", ai_text)
        self.assertNotIn("Dummy来源案例", ai_text)

        dummy_text = _pick_ashare_trading_cards_text(
            "上涨通道", 20240120, cards_dir, source_filter="dummy",
        )
        self.assertIn("Dummy来源案例", dummy_text)
        self.assertNotIn("未归因整局暴涨案例", dummy_text)
        self.assertNotIn("中性零贡献案例", dummy_text)

    def test_compression_archives_and_blocks_resave(self) -> None:
        cards_dir = self.tmp_dir / "compress_cards"
        cards_dir.mkdir()
        wins = [_bcard(f"w{i}", credit=0.1 * (i + 1)) for i in range(4)]
        with (cards_dir / "上涨通道.jsonl").open("w", encoding="utf-8") as fh:
            for c in wins:
                fh.write(json.dumps(c, ensure_ascii=False) + "\n")

        res = maybe_compress_ashare_cards("上涨通道", cards_dir, trigger=3, keep=2)
        self.assertTrue(res["compressed"])
        self.assertEqual(res["dropped"], 2)
        active = [
            json.loads(ln) for ln in
            (cards_dir / "上涨通道.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        archived = [
            json.loads(ln) for ln in
            (cards_dir / "compressed_out" / "上涨通道.jsonl").read_text(
                encoding="utf-8").splitlines() if ln.strip()
        ]
        self.assertEqual(len(active), 2)
        self.assertEqual(len(archived), 2)
        self.assertTrue((cards_dir / "_compress_log.jsonl").exists())
        self.assertEqual(
            len((cards_dir / "_compress_log.jsonl").read_text(encoding="utf-8").splitlines()), 1,
        )
        self.assertFalse({c["card_id"] for c in active} & {c["card_id"] for c in archived})

        # Re-saving an archived card must not resurrect it in the active file.
        self.assertEqual(_save_ashare_trading_cards([archived[0]], cards_dir), 0)
        active_after = [
            json.loads(ln) for ln in
            (cards_dir / "上涨通道.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        self.assertEqual(len(active_after), 2)

    def test_context_similarity_ranks_matching_cards_first(self) -> None:
        query = {
            "market_regime": "震荡偏强", "sector_rank_bucket": "top",
            "daily_trend": "up", "dist_ema20_atr": 0.2, "zone_pos": 0.5,
            "vol_ratio": 1.1, "has_position": False, "half_closed": False,
            "t1_locked": False, "has_pending": False, "session_slot": "10:30",
        }
        matching = dict(query)
        nonmatching = {
            "market_regime": "弱势下跌", "sector_rank_bucket": "bottom",
            "daily_trend": "down", "dist_ema20_atr": 4.0, "zone_pos": -1.5,
            "vol_ratio": 4.0, "has_position": True, "half_closed": True,
            "t1_locked": True, "has_pending": True, "session_slot": "15:00",
        }
        sim_match = ashare_context_similarity(query, matching)
        sim_other = ashare_context_similarity(query, nonmatching)
        self.assertGreater(sim_match, sim_other)
        self.assertGreaterEqual(sim_other, 0.0)
        self.assertEqual(ashare_context_similarity({}, matching), 0.0)
        self.assertEqual(ashare_context_similarity(query, {}), 0.0)
        self.assertEqual(ashare_context_similarity(None, matching), 0.0)

        cards_dir = self.tmp_dir / "ctx_cards"
        cards_dir.mkdir()
        match_card = _bcard("ctx_match", credit=0.5, ctx=matching, reason="环境匹配案例")
        other_card = _bcard("ctx_other", credit=0.5, ctx=nonmatching, reason="环境不匹配案例")
        with (cards_dir / "上涨通道.jsonl").open("w", encoding="utf-8") as fh:
            for c in (other_card, match_card):
                fh.write(json.dumps(c, ensure_ascii=False) + "\n")
        text = _pick_ashare_trading_cards_text(
            "上涨通道", 20240120, cards_dir, market_context=query,
        )
        self.assertLess(text.index("环境匹配案例"), text.index("环境不匹配案例"))

    def test_overlap_exclusion(self) -> None:
        cards_dir = self.tmp_dir / "overlap_cards"
        cards_dir.mkdir()
        near = _bcard(
            "near", credit=0.5, as_of=20240105, end=20240106, avail=20240106,
            reason="邻近重叠案例",
        )
        far = _bcard(
            "far", credit=0.5, as_of=20231201, end=20240106, avail=20240106,
            reason="远离重叠案例",
        )
        with (cards_dir / "上涨通道.jsonl").open("w", encoding="utf-8") as fh:
            for c in (near, far):
                fh.write(json.dumps(c, ensure_ascii=False) + "\n")
        text = _pick_ashare_trading_cards_text(
            "上涨通道", 20240108, cards_dir, overlap_exclude_days=5,
        )
        self.assertNotIn("邻近重叠案例", text)
        self.assertIn("远离重叠案例", text)
        both = _pick_ashare_trading_cards_text("上涨通道", 20240108, cards_dir)
        self.assertIn("邻近重叠案例", both)

    def test_pre_state_normalized_and_rendered_with_after(self) -> None:
        dates = [20240102, 20240103, 20240104, 20240105, 20240108]
        df60 = self._df60(dates)
        ep = {
            "episode_id": "ep_pre", "outcome": "止盈", "net_R": 0.5,
            "gross_R": 0.6, "cost_R": 0.1, "zone_plan_reason": "计划",
            "start_index": 0,
            "steps": [
                {
                    "bar_index": 8, "bar": [50.0, 51.0, 49.0, 50.5],
                    "decision": {"action": "cancel", "cycle": "上涨通道", "reason": "撤销挂单"},
                    "extra": {
                        "applied": True,
                        "pre_state": {
                            "position": {
                                "side": "buy", "entry": 55.0, "sl": 52.0,
                                "tp1": 65.0, "tp2": 70.0, "half_closed": True,
                                "entry_trade_date": 20240105,
                            },
                            "t1_locked": False,
                            "limit_down_locked": True,
                        },
                    },
                },
            ],
        }
        anon = EpisodeAnonymizer("S01", "银行", "600001.SH", "测试样本", 50.0, dates[0])
        cards = _extract_ashare_trading_cards(
            ep, df60, pd.DataFrame(), anon,
            as_of_date=dates[0], end_trade_date=dates[2],
            trading_dates=dates, split="train",
        )
        self.assertEqual(len(cards), 1)
        card = cards[0]
        self.assertEqual(card["pre_state"]["position"]["entry"], 110.0)
        self.assertEqual(card["pre_state"]["position"]["sl"], 104.0)
        self.assertFalse(card["pre_state"]["t1_locked"])
        self.assertTrue(card["pre_state"]["half_closed"])
        self.assertNotIn("entry_trade_date", json.dumps(card, ensure_ascii=False))

        rendered = _render_single_trading_card(card, 1)
        self.assertIn("动作前状态: 持多单", rendered)
        self.assertIn("T+1已解锁", rendered)
        self.assertIn("TP1已平半仓", rendered)

        with_suffix = dict(card)
        with_suffix["after"] = "第3根撤单（成交后最大浮盈2.0R 最大浮亏-0.5R）"
        rendered2 = _render_single_trading_card(with_suffix, 1)
        self.assertIn("之后发生: 第3根撤单", rendered2)
        self.assertNotIn("最大浮盈", rendered2)

        empty_state_card = _bcard(
            "empty_state", credit=0.5,
            pre_state={"position": None, "pending": None, "t1_locked": None},
        )
        self.assertIn("动作前状态: 空仓无挂单", _render_single_trading_card(empty_state_card, 1))

    def test_selection_card_source_filter_and_scale_safe_sorting(self) -> None:
        store = SelectionCardStore(self.tmp_dir / "sel_sort")
        regime = "震荡偏强"
        excess = _round3_sel_card(
            card_id="excess_small", source="ai",
            forward_eval={"excess_20d": 0.5, "date_20d": 20240205},
        )
        netr = _round3_sel_card(
            card_id="netr_huge", net_R=100.0, source="ai",
            forward_eval={"date_20d": 20240205},
        )
        netr.pop("excess_return_20d", None)
        netr.pop("excess_20d", None)
        self.assertIsInstance(store.save_card(excess), dict)
        self.assertIsInstance(store.save_card(netr), dict)
        picked = store.pick_cards(regime, 20240301, max_cards=1)
        self.assertEqual([c["card_id"] for c in picked], ["excess_small"])

        dummy = _round3_sel_card(
            card_id="dummy_excess", source="dummy",
            forward_eval={"excess_20d": 9.0, "date_20d": 20240205},
        )
        self.assertIsInstance(store.save_card(dummy), dict)
        ai_picked = store.pick_cards(regime, 20240301, max_cards=1, source_filter="ai")
        self.assertEqual([c["card_id"] for c in ai_picked], ["excess_small"])
        dummy_picked = store.pick_cards(regime, 20240301, max_cards=5, source_filter="dummy")
        self.assertEqual(dummy_picked[0]["card_id"], "dummy_excess")
        self.assertNotIn("netr_huge", {c["card_id"] for c in dummy_picked})

    def test_selection_card_maybe_compress(self) -> None:
        store = SelectionCardStore(self.tmp_dir / "sel_compress")
        regime = "震荡偏强"
        path = self.tmp_dir / "sel_compress" / f"{regime}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        cards = [
            _round3_sel_card(card_id=f"sel_w{i}", forward_eval={"excess_20d": 4.0 + i, "date_20d": 20240205})
            for i in range(4)
        ]
        path.write_text(
            "\n".join(json.dumps(c, ensure_ascii=False) for c in cards) + "\n",
            encoding="utf-8",
        )
        res = store.maybe_compress(regime, trigger=3, keep=2)
        self.assertTrue(res["compressed"])
        self.assertEqual(len(store.load_cards(regime)), 2)
        archive = [
            json.loads(ln) for ln in
            (path.parent / "compressed_out" / f"{regime}.jsonl").read_text(
                encoding="utf-8").splitlines() if ln.strip()
        ]
        self.assertEqual(len(archive), 2)
        self.assertTrue((path.parent / "_compress_log.jsonl").exists())
        # Re-saving an archived card must not resurrect it.
        store.save_card(archive[0])
        self.assertEqual(len(store.load_cards(regime)), 2)

    def test_trim_trace_preserves_tail(self) -> None:
        head = "HEAD_" + ("a" * 20000)
        tail = "最新60mK线|D+2 15:00|收101.23"
        out = _trim_trace({"user": head + tail, "system": "s" * 5000})
        self.assertIsNotNone(out)
        self.assertLessEqual(len(out["user"]), 12000)
        self.assertTrue(out["user"].startswith("HEAD_"))
        self.assertTrue(out["user"].endswith(tail))
        self.assertIn("[中间截断]", out["user"])
        self.assertLessEqual(len(out["system"]), 4000)

        cards_out = _trim_trace({"cards_text": "HEAD" + ("b" * 9000) + tail})
        self.assertTrue(cards_out["cards_text"].endswith(tail))

    def test_plan_trace_initial_and_rezones(self) -> None:
        class _FakePlanDecider:
            def __init__(self) -> None:
                self.last_trace = None

            def plan(self, warmup):
                self.last_trace = {"phase": "plan", "user": f"plan-{warmup}"}
                return warmup

        decider = _FakePlanDecider()
        holder: dict = {}
        _install_plan_trace_capture(decider, holder)
        decider.plan(1)
        decider.plan(2)
        decider.plan(3)
        self.assertEqual(holder["initial"]["user"], "plan-1")
        self.assertEqual([t["user"] for t in holder["rezones"]], ["plan-2", "plan-3"])

    def test_environment_stats_and_summary_by_decider(self) -> None:
        def _ep(ep_id: str, net: float, decider: str, split: str = "train") -> dict:
            return {
                "episode_id": ep_id,
                "cycle": "上涨通道",
                "net_R": net,
                "gross_R": net + 0.2,
                "outcome": "止盈" if net > 0 else "止损",
                "steps": [
                    {"decision": {"action": "place_stop", "side": "buy",
                                  "cycle": "上涨通道", "entry": 100.0}},
                    {"decision": {"action": "filled"}},
                ],
                "meta": {
                    "decider": decider,
                    "split": split,
                    "market_regime": "震荡偏强",
                    "sector_rank": 1,
                    "sector_total": 9,
                },
            }

        eps = [_ep("e1", 1.0, "dummy"), _ep("e2", -1.0, "dummy")]
        rows = ashare_environment_stats(eps)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["count"], 2)
        self.assertEqual(row["win_rate"], 0.5)
        self.assertAlmostEqual(row["mean_net_R"], 0.0, places=6)
        self.assertAlmostEqual(row["mean_gross_R"], 0.2, places=6)
        self.assertEqual(row["sector_rank_bucket"], "top")
        self.assertEqual(row["market_regime"], "震荡偏强")

        ep_dir = self.tmp_dir / "summary_eps"
        cards_dir = self.tmp_dir / "summary_cards"
        sel_dir = self.tmp_dir / "summary_sel"
        ep_dir.mkdir()
        cards_dir.mkdir()
        ep1 = _ep("sum1", 1.0, "dummy")
        ep2 = _ep("sum2", 0.0, "ai", split="test")
        ep2["net_R"] = None
        ep2["outcome"] = "跌停无法卖出"
        (ep_dir / "sum1.json").write_text(json.dumps(ep1, ensure_ascii=False), encoding="utf-8")
        (ep_dir / "sum2.json").write_text(json.dumps(ep2, ensure_ascii=False), encoding="utf-8")
        (cards_dir / "上涨通道.jsonl").write_text(
            json.dumps(_bcard("attributed", credit=0.5), ensure_ascii=False) + "\n"
            + json.dumps(_bcard("plain", result_R=8.0), ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        summary = update_summary_json(
            ep_dir, ep_dir / "summary.json", cards_dir, sel_dir,
        )
        self.assertEqual(summary["total_episodes"], 2)
        self.assertEqual(summary["by_decider"]["dummy"]["episodes"], 1)
        self.assertEqual(summary["by_decider"]["ai"]["episodes"], 1)
        self.assertAlmostEqual(summary["entry_rate"], 0.5, places=4)
        self.assertEqual(summary["unsellable_deferred"], 1)
        self.assertAlmostEqual(summary["attributed_card_ratio"], 0.5, places=4)

    def test_enforce_min_tp1_signature_probe(self) -> None:
        captured: dict = {}

        class _StubAI:
            def __init__(self, *, enforce_min_tp1: bool = False, **kwargs) -> None:
                captured["enforce_min_tp1"] = enforce_min_tp1

        with patch("ashare.backtest.AIDecider", _StubAI):
            factory = _default_decider_factory("ai")
            factory(
                anonymizer=None, daily_provider=None, sector_ctx=None,
                as_of_date=20240102, card_provider=None,
            )
        self.assertTrue(captured.get("enforce_min_tp1"))

        captured.clear()

        class _LegacyAI:
            def __init__(self, **kwargs) -> None:
                captured["kwargs"] = kwargs

        with patch("ashare.backtest.AIDecider", _LegacyAI):
            factory = _default_decider_factory("ai")
            factory(
                anonymizer=None, daily_provider=None, sector_ctx=None,
                as_of_date=20240102, card_provider=None,
            )
        self.assertNotIn("enforce_min_tp1", captured["kwargs"])


class TestFinalMicroFixes(unittest.TestCase):
    """Codex sign-off micro-fixes: compression pools, live T+1 ctx, log exclusion."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    @staticmethod
    def _write_cards(path: Path, cards: list[dict]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "\n".join(json.dumps(c, ensure_ascii=False) for c in cards) + "\n",
            encoding="utf-8",
        )

    @staticmethod
    def _read_cards(path: Path) -> list[dict]:
        if not path.exists():
            return []
        return [
            json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

    def test_ai_compression_only_sees_matured_audited_ai_cards(self) -> None:
        cards_dir = self.tmp_dir / "ai_compress"
        path = cards_dir / "上涨通道.jsonl"
        good_a = _bcard("good_a", credit=0.6, avail=20240110, reason="成熟AI案例A")
        good_b = _bcard("good_b", credit=0.3, avail=20240110, reason="成熟AI案例B")
        bad_cf = _bcard(
            "bad_cf", credit=0.9, counterfactual={"delta_R": 0.9}, reason="缺揭晓日案例",
        )
        # counterfactual 块存在但 meta 缺揭晓日 -> 无法证明成熟，绝不进池。
        bad_cf["meta"].pop("counterfactual_end_trade_date", None)
        future = _bcard("future_avail", credit=0.9, avail=20240201, reason="未成熟案例")
        dummy = _bcard("dummy_src", credit=0.95, source="dummy", reason="Dummy来源案例")
        self._write_cards(path, [good_a, good_b, bad_cf, future, dummy])

        calls: list[tuple[str, str]] = []

        def _fake_chat(system, user, **kwargs):
            calls.append((system, user))
            return '{"keep": [1], "reason": "保留最有代表性的一例"}', {}

        # as_of_date 早于所有卡可得日 -> 零外呼、零压缩、零驱逐。
        with patch("sim.llm.chat", side_effect=_fake_chat):
            early = maybe_compress_ashare_cards(
                "上涨通道", cards_dir, trigger=2, keep=1,
                allow_ai=True, as_of_date=20240105,
            )
        self.assertFalse(early["compressed"])
        self.assertEqual(calls, [])
        self.assertEqual(len(self._read_cards(path)), 5)

        with patch("sim.llm.chat", side_effect=_fake_chat):
            res = maybe_compress_ashare_cards(
                "上涨通道", cards_dir, trigger=2, keep=1,
                allow_ai=True, as_of_date=20240201,
            )
        self.assertTrue(res["compressed"])
        self.assertEqual(res["untouched"], 3)
        self.assertEqual(res["dropped"], 1)
        self.assertEqual(len(calls), 1)
        prompt = calls[0][1]
        # 只有已成熟、可审计、非 Dummy 的 AI 卡能进入外呼。
        self.assertIn("成熟AI案例A", prompt)
        self.assertIn("成熟AI案例B", prompt)
        for leaked in ("缺揭晓日案例", "未成熟案例", "Dummy来源案例"):
            self.assertNotIn(leaked, prompt)

        active = {c["card_id"] for c in self._read_cards(path)}
        # AI 保留的成熟卡没有被任何不合格卡挤掉。
        self.assertIn("good_a", active)
        # 不合格卡完全没被触碰（既没归档，也没被当成可压缩池成员）。
        self.assertEqual(active, {"good_a", "bad_cf", "future_avail", "dummy_src"})
        archived = {
            c["card_id"]
            for c in self._read_cards(cards_dir / "compressed_out" / "上涨通道.jsonl")
        }
        self.assertEqual(archived, {"good_b"})

    def test_live_card_provider_derives_t1_locked_from_position(self) -> None:
        from sim.engine import EpisodeState, Position

        captured: list[dict] = []

        def _capture_pick(cycle, as_of_date, cards_dir, *args, **kwargs):
            captured.append(kwargs.get("market_context") or {})
            return ""

        class _ProbeDummy(AShareDummyDecider):
            """Dummy decider that probes the live card_provider once per episode."""

            def __init__(self, card_provider, **kwargs):
                super().__init__(**kwargs)
                self.card_provider = card_provider
                self._probed = False

            def decide(self, ctx, state):
                if not self._probed:
                    self._probed = True
                    last_td = int(ctx["trade_date"].iloc[-1])
                    # same-day entry must be T+1 locked; an older entry is unlocked.
                    for entry_td in (last_td, last_td - 10000):
                        probe_state = EpisodeState(position=Position(
                            "buy", 100.0, 97.0, 104.0, 108.0,
                            entry_trade_date=entry_td,
                        ))
                        self.card_provider(
                            "上涨通道", None, ctx=ctx, state=probe_state,
                        )
                return super().decide(ctx, state)

        cache, trade_dates = _build_synthetic_cache(
            self.tmp_dir / "probe_cache.sqlite", n_days=90,
        )
        try:
            as_of = trade_dates[50]
            ep_dir = self.tmp_dir / "probe_episodes"
            with patch(
                "ashare.backtest._pick_ashare_trading_cards_text",
                side_effect=_capture_pick,
            ):
                ep = run_ashare_episode(
                    cache,
                    as_of,
                    split="train",
                    episode_id="ashare_t1_probe",
                    selector=DummySelector(),
                    decider_factory=(
                        lambda anonymizer, daily_provider, sector_ctx,
                        as_of_date, card_provider: _ProbeDummy(
                            card_provider,
                            daily_provider=daily_provider,
                            sector_context=sector_ctx,
                        )
                    ),
                    rng=random.Random(11),
                    sync_fn=None,
                    episodes_dir=ep_dir,
                    cards_dir=self.tmp_dir / "probe_cards",
                    selection_cards_dir=self.tmp_dir / "probe_sel_cards",
                    episodes_csv=ep_dir / "episodes.csv",
                    summary_json=ep_dir / "summary.json",
                    save_cards_flag=False,
                )
        finally:
            cache.close()
        self.assertIsNotNone(ep)
        self.assertEqual(len(captured), 2)
        self.assertIs(captured[0]["t1_locked"], True)
        self.assertTrue(captured[0]["has_position"])
        self.assertIs(captured[1]["t1_locked"], False)
        self.assertTrue(captured[1]["has_position"])

    def test_selection_compress_scale_safe_and_skips_compress_log(self) -> None:
        store = SelectionCardStore(self.tmp_dir / "sel_final")
        regime = "震荡偏强"
        path = self.tmp_dir / "sel_final" / f"{regime}.jsonl"
        excess = _round3_sel_card(
            card_id="excess_small",
            features={"sector": "银行", "avg_amount_yi": 2.0},
            forward_eval={"excess_20d": 1.0, "date_20d": 20240205},
        )
        netr = _round3_sel_card(
            card_id="netr_huge",
            net_R=8.0,
            features={"sector": "券商", "avg_amount_yi": 2.0},
            forward_eval={"date_20d": 20240205},
        )
        self._write_cards(path, [excess, netr])

        res = store.maybe_compress(regime, trigger=2, keep=1)
        self.assertTrue(res["compressed"])
        # 1.0% 超额卡绝不能被 net_R=8.0 卡挤掉（量纲不同，绝不放进同一数值 key）。
        self.assertEqual(
            [c["card_id"] for c in store.load_cards(regime)], ["excess_small"],
        )
        archive = self._read_cards(
            self.tmp_dir / "sel_final" / "compressed_out" / f"{regime}.jsonl",
        )
        self.assertEqual([c["card_id"] for c in archive], ["netr_huge"])

        log_path = self.tmp_dir / "sel_final" / "_compress_log.jsonl"
        self.assertTrue(log_path.exists())
        # 压缩日志不是选股卡：load_cards / stats 都不得把它算进去。
        loaded_ids = [c.get("card_id") for c in store.load_cards()]
        self.assertEqual(loaded_ids, ["excess_small"])
        stats = store.stats()
        self.assertEqual(stats["total"], 1)
        self.assertEqual(stats["by_regime"], {regime: 1})

        # Dummy 与 AI 分桶独立压缩：Dummy 卡不能把 AI 卡挤掉。
        dummy_dir = self.tmp_dir / "sel_buckets"
        dummy_store = SelectionCardStore(dummy_dir)
        dummy_path = dummy_dir / f"{regime}.jsonl"
        dummy_cards = [
            _round3_sel_card(
                card_id=f"dummy_{i}", source="dummy",
                features={"sector": f"板块{i}", "avg_amount_yi": 2.0},
                forward_eval={"excess_20d": 9.0 + i, "date_20d": 20240205},
            )
            for i in range(3)
        ]
        ai_card = _round3_sel_card(
            card_id="ai_keep", source="ai",
            features={"sector": "银行", "avg_amount_yi": 2.0},
            forward_eval={"excess_20d": 0.5, "date_20d": 20240205},
        )
        self._write_cards(dummy_path, dummy_cards + [ai_card])
        bucket_res = dummy_store.maybe_compress(regime, trigger=2, keep=1)
        self.assertTrue(bucket_res["compressed"])
        kept_ids = {c["card_id"] for c in dummy_store.load_cards(regime)}
        self.assertIn("ai_keep", kept_ids)
        self.assertEqual(len([i for i in kept_ids if i.startswith("dummy_")]), 1)

    def test_summary_env_stats_and_skips_compress_log(self) -> None:
        ep_dir = self.tmp_dir / "final_eps"
        cards_dir = self.tmp_dir / "final_cards"
        sel_dir = self.tmp_dir / "final_sel"
        ep_dir.mkdir()
        cards_dir.mkdir()
        ep = {
            "episode_id": "final_ep_1",
            "cycle": "上涨通道",
            "net_R": 1.0,
            "gross_R": 1.2,
            "outcome": "止盈",
            "steps": [
                {"decision": {"action": "place_stop", "side": "buy",
                              "cycle": "上涨通道", "entry": 100.0}},
                {"decision": {"action": "filled"}},
            ],
            "meta": {
                "decider": "dummy",
                "split": "train",
                "market_regime": "震荡偏强",
                "sector_rank": 1,
                "sector_total": 9,
            },
        }
        (ep_dir / "final_ep_1.json").write_text(
            json.dumps(ep, ensure_ascii=False), encoding="utf-8",
        )
        self._write_cards(
            cards_dir / "上涨通道.jsonl", [_bcard("attributed", credit=0.5)],
        )
        # 压缩日志放在经验卡目录里，绝不能被算成卡。
        self._write_cards(
            cards_dir / "_compress_log.jsonl",
            [{"cycle": "上涨通道", "source": "", "side": "正向", "kept": [], "dropped": []}],
        )
        store = SelectionCardStore(sel_dir)
        self.assertIsInstance(store.save_card(_round3_sel_card(card_id="sel_one")), dict)
        self._write_cards(
            sel_dir / "_compress_log.jsonl",
            [{"regime": "震荡偏强", "source": "ai", "side": "正向", "dropped": []}],
        )

        summary = update_summary_json(
            ep_dir, ep_dir / "summary.json", cards_dir, sel_dir,
        )
        self.assertIn("ashare_environment_stats", summary)
        env_stats = summary["ashare_environment_stats"]
        self.assertIsInstance(env_stats, list)
        self.assertEqual(len(env_stats), 1)
        self.assertTrue(all(isinstance(row, dict) for row in env_stats))
        self.assertEqual(env_stats[0]["count"], 1)
        self.assertEqual(summary["cards"]["trading_cards"], 1)
        self.assertEqual(summary["cards"]["selection_cards"], 1)
        self.assertNotIn(None, [c.get("card_id") for c in store.load_cards()])
        on_disk = json.loads((ep_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(on_disk["cards"]["trading_cards"], 1)
        self.assertEqual(on_disk["cards"]["selection_cards"], 1)
        self.assertIn("ashare_environment_stats", on_disk)


class TestLast2FailClosedMicroEdges(unittest.TestCase):
    """Final-2 micro-edges: end_trade_date required + excess tier before net_R."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    @staticmethod
    def _write_cards(path: Path, cards: list[dict]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "\n".join(json.dumps(c, ensure_ascii=False) for c in cards) + "\n",
            encoding="utf-8",
        )

    @staticmethod
    def _read_cards(path: Path) -> list[dict]:
        if not path.exists():
            return []
        return [
            json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

    def test_trading_card_without_meta_end_trade_date_is_fail_closed(self) -> None:
        # Top-level available_at alone must never prove when the episode ended.
        bad = _bcard("missing_end", credit=0.9, avail=20240110, reason="缺结束日案例")
        bad["meta"].pop("end_trade_date", None)
        self.assertEqual(bad["available_at"], 20240110)
        self.assertIsNone(_trading_card_available_at(bad))

        # An invalid calendar end date is just as unprovable.
        invalid = _bcard("invalid_end", credit=0.9, avail=20240110, reason="非法结束日案例")
        invalid["meta"]["end_trade_date"] = 20240230
        self.assertIsNone(_trading_card_available_at(invalid))

        # Retrieval rejects it even when it sits directly on disk.
        pick_dir = self.tmp_dir / "missing_end_pick"
        self._write_cards(pick_dir / "上涨通道.jsonl", [bad])
        self.assertEqual(
            _pick_ashare_trading_cards_text("上涨通道", 20240201, pick_dir), "",
        )

        # AI compression must never see it, and it must never evict matured AI cards.
        cards_dir = self.tmp_dir / "missing_end_compress"
        path = cards_dir / "上涨通道.jsonl"
        good_a = _bcard("matured_a", credit=0.6, avail=20240110, reason="成熟AI案例A")
        good_b = _bcard("matured_b", credit=0.3, avail=20240110, reason="成熟AI案例B")
        self._write_cards(path, [bad, good_a, good_b])

        calls: list[tuple[str, str]] = []

        def _fake_chat(system, user, **kwargs):
            calls.append((system, user))
            return '{"keep": [1], "reason": "保留最有代表性的一例"}', {}

        with patch("sim.llm.chat", side_effect=_fake_chat):
            res = maybe_compress_ashare_cards(
                "上涨通道", cards_dir, trigger=2, keep=1,
                allow_ai=True, as_of_date=20240201,
            )
        self.assertTrue(res["compressed"])
        # Only the unprovable card stays untouched; the two matured AI cards compress.
        self.assertEqual(res["untouched"], 1)
        self.assertEqual(len(calls), 1)
        prompt = calls[0][1]
        self.assertIn("成熟AI案例A", prompt)
        self.assertIn("成熟AI案例B", prompt)
        self.assertNotIn("缺结束日案例", prompt)

        active = {c["card_id"] for c in self._read_cards(path)}
        self.assertIn("missing_end", active)
        archived = {
            c["card_id"]
            for c in self._read_cards(cards_dir / "compressed_out" / "上涨通道.jsonl")
        }
        self.assertNotIn("missing_end", archived)
        self.assertNotIn("invalid_end", active | archived)

    def test_compress_keeps_excess_tier_and_archives_net_r(self) -> None:
        store = SelectionCardStore(self.tmp_dir / "two_tier")
        regime = "震荡偏强"
        path = self.tmp_dir / "two_tier" / f"{regime}.jsonl"
        excess_two = _round3_sel_card(
            card_id="excess_two",
            features={"sector": "电子", "avg_amount_yi": 2.0},
            forward_eval={"excess_20d": 2.0, "date_20d": 20240205},
        )
        excess_one = _round3_sel_card(
            card_id="excess_one",
            features={"sector": "电子", "avg_amount_yi": 2.0},
            forward_eval={"excess_20d": 1.0, "date_20d": 20240205},
        )
        # Cross-sector net_R=8R is a different unit: it must never outrank excess %.
        netr = _round3_sel_card(
            card_id="netr_eight",
            net_R=8.0,
            features={"sector": "银行", "avg_amount_yi": 2.0},
            forward_eval={"date_20d": 20240205},
        )
        self._write_cards(path, [excess_two, excess_one, netr])

        res = store.maybe_compress(regime, trigger=3, keep=2)
        self.assertTrue(res["compressed"])
        self.assertEqual(res["dropped"], 1)
        active = [c["card_id"] for c in self._read_cards(path)]
        self.assertEqual(sorted(active), ["excess_one", "excess_two"])
        archived = [
            c["card_id"]
            for c in self._read_cards(
                self.tmp_dir / "two_tier" / "compressed_out" / f"{regime}.jsonl",
            )
        ]
        self.assertEqual(archived, ["netr_eight"])


class TestSelectionContractClosure(unittest.TestCase):
    """Coverage for the hardened selection-card and selector contract."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    @staticmethod
    def _card(
        card_id: str,
        *,
        score: float = 1.0,
        source: str | None = "ai",
        split: str = "train",
        date_20d: int = 20240205,
        thesis: str = "趋势健康",
        sector: str | None = None,
        **extra,
    ) -> dict:
        card = {
            "card_id": card_id,
            "regime": "震荡偏强",
            "as_of_date": 20240110,
            "end_trade_date": 20240201,
            "split": split,
            "source": source,
            "thesis": thesis,
            "features": {
                "sector": sector or f"板块{card_id}",
                "avg_amount_yi": 2.0,
            },
            "forward_eval": {"excess_20d": score, "date_20d": date_20d},
        }
        card.update(extra)
        return card

    @staticmethod
    def _write_cards(path: Path, cards: list[dict]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "\n".join(json.dumps(c, ensure_ascii=False) for c in cards) + "\n",
            encoding="utf-8",
        )

    @staticmethod
    def _read_cards(path: Path) -> list[dict]:
        if not path.exists():
            return []
        return [
            json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

    def test_render_card_block_outputs_slice_sector_rank_and_market(self) -> None:
        card = self._card("render", score=0.0, sector="银行")
        card["features"].update({
            "slice_tag": "sector-leaders",
            "sector_rank": 2,
            "sector_total": 9,
            "sector_ret_20d": 3.5,
            "ret_5d": 1.25,
        })
        card["market_summary"] = {
            "指数5日涨跌%": 1.5,
            "指数20日涨跌%": 4.2,
            "站上20日均线": "是",
        }
        text = _render_card_block(card, 1)
        self.assertIn("中性", text)
        self.assertNotIn("负向", text)
        self.assertIn("切片=sector-leaders", text)
        self.assertIn("板块排名: #2/9(+3.50%)", text)
        self.assertIn(
            "大盘: 5日=+1.50% 20日=+4.20% 站上EMA20=是", text,
        )

        # Top-level sector context is also rendered when features lacks it.
        root_card = self._card("root", score=1.0)
        root_card["sector_rank"] = 4
        root_card["sector_total"] = 11
        root_card["sector_ret_20d"] = 2.25
        root_text = _render_card_block(root_card, 1)
        self.assertIn("正向", root_text)
        self.assertIn("板块排名: #4/11(+2.25%)", root_text)

        # No result at all is neutral, never a fabricated loss.
        no_result = self._card("no_result", score=0.0)
        no_result["forward_eval"] = {}
        no_result_text = _render_card_block(no_result, 1)
        self.assertIn("中性", no_result_text)
        self.assertNotIn("负向", no_result_text)

    def test_render_card_block_is_defensive_for_non_dict_forward_eval(self) -> None:
        card = self._card("bad_forward", score=1.0)
        card["forward_eval"] = "not-a-dict"
        card["excess_20d"] = 2.0
        text = _render_card_block(card, 1)
        self.assertIn("正向", text)
        self.assertIn("20日超额+2.00%", text)

        # A malformed forward_eval cannot prove maturity, so retrieval stays
        # fail-closed instead of raising on the non-dict payload.
        store = SelectionCardStore(self.tmp_dir / "bad_forward_store")
        self.assertEqual(store.format_cards_text([card]), "")

        bad_features = self._card("bad_features", score=1.0)
        bad_features["features"] = "not-a-dict"
        self.assertIn("正向", _render_card_block(bad_features, 1))

    def test_safe_regime_logs_warning_and_falls_back(self) -> None:
        with self.assertLogs("ashare.selection_cards", level="WARNING") as logs:
            safe = _safe_regime("../../不存在")
        self.assertEqual(safe, SELECTION_REGIMES[0])
        self.assertTrue(
            any("Unknown selection regime" in line for line in logs.output)
        )

    def test_save_card_explicit_params_and_sector_context_persistence(self) -> None:
        store = SelectionCardStore(self.tmp_dir / "save_contract")
        regime = "震荡偏强"
        card = self._card("persist", score=0.0, sector="银行")
        card["features"] = {"sector": "银行", "slice_tag": "ema20-pullback"}
        card["sector_rank"] = 3
        card["sector_total"] = 10
        card["sector_ret_20d"] = 4.56
        card["meta"] = {
            "selection": {
                "market_summary": {
                    "ret_5d": 1.2,
                    "ret_20d": 4.2,
                    "above_ema20": "是",
                },
            },
        }
        saved = store.save_card(
            card,
            compress_as_of_date=20240301,
            forbidden_codes=["600001.SH"],
            forbidden_names=["示例"],
        )
        self.assertIsInstance(saved, dict)
        loaded = store.load_cards(regime)
        self.assertEqual(len(loaded), 1)
        rec = loaded[0]
        self.assertEqual(rec["available_at"], 20240205)
        self.assertEqual(rec["features"]["sector_rank"], 3)
        self.assertEqual(rec["features"]["sector_total"], 10)
        self.assertEqual(rec["features"]["sector_ret_20d"], 4.56)
        self.assertEqual(rec["market_summary"]["ret_5d"], 1.2)

        text = store.format_cards_text(loaded)
        self.assertIn("切片=ema20-pullback", text)
        self.assertIn("板块排名: #3/10(+4.56%)", text)
        self.assertIn(
            "大盘: 5日=+1.20% 20日=+4.20% 站上EMA20=是", text,
        )

        # Explicit forbidden names / codes are enforced by save_card itself.
        bad_name = self._card("bad_name", thesis="参考 示例 股份 的走势")
        self.assertFalse(store.save_card(bad_name, forbidden_names=["示例"]))
        bad_code = self._card("bad_code", thesis="参考 600001.SH 的走势")
        self.assertFalse(store.save_card(bad_code, forbidden_codes=["600001.SH"]))

        # save_card explicitly plumbs the compression cutoff and blacklists.
        plumb_store = SelectionCardStore(self.tmp_dir / "save_plumb")
        with patch.object(
            SelectionCardStore, "maybe_compress", return_value={"compressed": False},
        ) as compress:
            plumbed = plumb_store.save_card(
                self._card("plumb"),
                compress_as_of_date=20240301,
                forbidden_codes=["111111"],
                forbidden_names=["名字"],
            )
        self.assertIsInstance(plumbed, dict)
        kwargs = compress.call_args.kwargs
        self.assertEqual(kwargs["as_of_date"], 20240301)
        self.assertEqual(kwargs["forbidden_codes"], ["111111"])
        self.assertEqual(kwargs["forbidden_names"], ["名字"])

    def test_maybe_compress_partitions_untouched_and_archives_by_source(self) -> None:
        store = SelectionCardStore(self.tmp_dir / "compress_contract")
        regime = "震荡偏强"
        path = self.tmp_dir / "compress_contract" / f"{regime}.jsonl"
        ai_cards = [
            self._card(f"ai{i}", score=4.0 + i, sector=f"板块{i}")
            for i in range(3)
        ]
        untouched = [
            self._card("immature", score=5.0, date_20d=20240601),
            self._card("nontrain", score=6.0, split="test"),
            self._card("other_source", score=7.0, source="dummy"),
            self._card("leak_code", score=8.0, thesis="参考 600001.SH 的走势"),
            self._card("leak_name", score=9.0, thesis="参考 示例 股份 的走势"),
        ]
        self._write_cards(path, ai_cards + untouched)
        with patch("ashare.selection_cards.os.fsync") as fsync:
            res = store.maybe_compress(
                regime,
                as_of_date=20240301,
                source_filter="ai",
                forbidden_codes=["600001.SH"],
                forbidden_names=["示例"],
                trigger=3,
                keep=1,
            )
        self.assertTrue(fsync.called)
        self.assertTrue(res["compressed"])
        self.assertEqual(res["as_of_date"], 20240301)
        self.assertEqual(res["untouched"], len(untouched))
        self.assertEqual(res["dropped"], 2)

        active = {c["card_id"]: c for c in self._read_cards(path)}
        for card in untouched:
            self.assertEqual(active[card["card_id"]], card)
        self.assertEqual(len(active), 1 + len(untouched))

        archive_path = path.parent / "compressed_out" / f"{regime}.jsonl"
        archived = self._read_cards(archive_path)
        self.assertEqual(len(archived), 2)
        archived_ids = {c["card_id"] for c in archived}
        self.assertTrue(archived_ids <= {"ai0", "ai1", "ai2"})
        for card in untouched:
            self.assertNotIn(card["card_id"], archived_ids)

        logs = self._read_cards(path.parent / "_compress_log.jsonl")
        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0]["as_of_date"], 20240301)
        self.assertEqual(logs[0]["untouched"], len(untouched))
        self.assertEqual(logs[0]["source"], "ai")
        self.assertEqual(logs[0]["regime"], regime)

        # Rewriting the same cards and compressing again must not duplicate
        # archive rows.
        self._write_cards(path, ai_cards + untouched)
        store.maybe_compress(
            regime,
            as_of_date=20240301,
            source_filter="ai",
            forbidden_codes=["600001.SH"],
            forbidden_names=["示例"],
            trigger=3,
            keep=1,
        )
        self.assertEqual(len(self._read_cards(archive_path)), 2)

        # An invalid explicit cutoff cannot prove maturity: fail closed.
        before_invalid = self._read_cards(path)
        invalid = store.maybe_compress(
            regime, as_of_date=20240230, source_filter="ai", trigger=1, keep=0,
        )
        self.assertFalse(invalid["compressed"])
        self.assertEqual(invalid["untouched"], len(before_invalid))
        self.assertEqual(self._read_cards(path), before_invalid)

        # Re-saving an archived card must not resurrect it in the active file.
        archived_card = self._read_cards(archive_path)[0]
        self.assertIsInstance(
            store.save_card(archived_card, compress_as_of_date=20240301), dict,
        )
        self.assertNotIn(
            archived_card["card_id"],
            {c["card_id"] for c in self._read_cards(path)},
        )
        self.assertEqual(len(self._read_cards(archive_path)), 2)

        loaded_ids = {c["card_id"] for c in store.load_cards(regime)}
        all_loaded_ids = {c["card_id"] for c in store.load_cards()}
        self.assertNotIn(archived_card["card_id"], loaded_ids)
        self.assertNotIn(archived_card["card_id"], all_loaded_ids)

        stats = store.stats()
        self.assertIn("matured_train", stats)
        self.assertEqual(stats["total"], len(store.load_cards()))
        self.assertEqual(stats["matured_train"], 5)

        # ``keep`` already covering the whole side is a true no-op.
        noop_store = SelectionCardStore(self.tmp_dir / "compress_noop")
        noop_path = self.tmp_dir / "compress_noop" / f"{regime}.jsonl"
        self._write_cards(noop_path, [
            self._card("noop0"), self._card("noop1"),
        ])
        noop = noop_store.maybe_compress(regime, trigger=2, keep=5)
        self.assertFalse(noop["compressed"])
        self.assertEqual(noop["dropped"], 0)
        self.assertEqual(noop["kept"], 2)
        self.assertFalse(
            (noop_path.parent / "compressed_out" / f"{regime}.jsonl").exists()
        )
        self.assertFalse(
            (noop_path.parent / "_compress_log.jsonl").exists()
        )

    def test_pick_cards_three_state_source_isolation(self) -> None:
        store = SelectionCardStore(self.tmp_dir / "pick_contract")
        regime = "震荡偏强"
        cards = [
            self._card("ai", source="ai"),
            self._card("dummy", source="dummy"),
            self._card("legacy", source=None),
            self._card("meta_ai", source=None),
        ]
        cards[-1]["meta"] = {"source": "ai"}
        self._write_cards(
            self.tmp_dir / "pick_contract" / f"{regime}.jsonl", cards,
        )

        def picked(**kwargs) -> set[str]:
            return {
                c["card_id"]
                for c in store.pick_cards(
                    regime, 20240301, max_cards=10, **kwargs,
                )
            }

        self.assertEqual(picked(source_filter="ai"), {"ai", "meta_ai"})
        self.assertEqual(
            picked(source_filter=" AI "), {"ai", "meta_ai"},
        )
        self.assertEqual(
            picked(source_filter="ai", allow_legacy=True),
            {"ai", "meta_ai", "legacy"},
        )
        self.assertEqual(picked(source_filter="dummy"), {"dummy"})
        self.assertEqual(
            picked(source_filter="dummy", allow_legacy=True),
            {"dummy", "legacy"},
        )
        self.assertEqual(
            picked(), {"ai", "dummy", "legacy", "meta_ai"},
        )

    def test_check_list_days_fail_closed_on_missing_zero_none_and_future(self) -> None:
        base = {
            "code": "600001.SH", "name": "示例", "volume": 1_000_000.0,
            "open": 10.0, "high": 10.2, "low": 9.9, "close": 10.1,
            "pre_close": 10.0, "list_date": 20150101,
        }
        self.assertTrue(
            _passes_hard_filters(base, as_of_date=20240101, check_amount=False)
        )
        for value in (None, 0, 20250101):
            row = dict(base, list_date=value)
            self.assertFalse(
                _passes_hard_filters(
                    row, as_of_date=20240101, check_amount=False,
                ),
                msg=f"list_date={value!r} must fail closed",
            )

        missing = dict(base)
        missing.pop("list_date")
        self.assertFalse(
            _passes_hard_filters(
                missing, as_of_date=20240101, check_amount=False,
            )
        )
        self.assertFalse(
            _passes_hard_filters(
                dict(base, list_days=0), as_of_date=20240101,
                check_amount=False,
            )
        )
        # A contradictory future list_date wins over a stored day count.
        self.assertFalse(
            _passes_hard_filters(
                dict(base, list_date=20250101, list_days=500),
                as_of_date=20240101, check_amount=False,
            )
        )
        self.assertTrue(
            _passes_hard_filters(
                missing, as_of_date=20240101, check_amount=False,
                check_list_days=False,
            )
        )
        # 第三档兜底只放宽上市天数，绝不能跳过未来 list_date 的拒绝检查。
        self.assertFalse(
            _passes_hard_filters(
                dict(base, list_date=20250101, list_days=500),
                as_of_date=20240101, check_amount=False,
                check_list_days=False,
            )
        )
        self.assertFalse(
            _passes_hard_filters(
                dict(base, list_date=20250101),
                as_of_date=20240101, check_amount=False,
                check_list_days=False,
            )
        )

    def test_limit_up_zero_falls_back_to_one_word_ohlc_and_pre_close(self) -> None:
        base = {
            "code": "600001.SH", "name": "示例", "volume": 1_000_000.0,
            "open": 10.0, "high": 10.2, "low": 9.9, "close": 10.1,
            "pre_close": 10.0,
        }

        def passes(**overrides) -> bool:
            row = dict(base)
            row.update(overrides)
            return _passes_hard_filters(
                row, check_amount=False, check_list_days=False,
            )

        self.assertTrue(passes())
        self.assertFalse(passes(
            open=11.0, high=11.0, low=11.0, close=11.0,
            pre_close=10.0, limit_up=0, high_limited=0,
        ))
        self.assertFalse(passes(
            open=11.0, high=11.0, low=11.0, close=11.0,
            pre_close=10.0, limit_up=0, high_limited=11.0,
        ))
        self.assertTrue(passes(
            open=10.5, high=10.5, low=10.5, close=10.5,
            pre_close=10.0, limit_up=0, high_limited=0,
        ))
        # Limit-down one-word boards remain tradable.
        self.assertTrue(passes(
            open=9.0, high=9.0, low=9.0, close=9.0,
            pre_close=10.0, limit_up=0, high_limited=0,
        ))

        pct_row = dict(base, open=11.0, high=11.0, low=11.0, close=11.0,
                       limit_up=0, high_limited=0, pct_chg=10.0)
        pct_row.pop("pre_close")
        self.assertFalse(_passes_hard_filters(
            pct_row, check_amount=False, check_list_days=False,
        ))
        fraction_row = dict(pct_row, pct_chg=0.10)
        self.assertFalse(_passes_hard_filters(
            fraction_row, check_amount=False, check_list_days=False,
        ))

        # 平价一字板且 limit_up/high_limited/pre_close/pct_chg 全缺失：
        # 无法证明不是一字涨停 -> fail-closed。
        no_proof = dict(
            base, open=10.5, high=10.5, low=10.5, close=10.5,
            limit_up=0, high_limited=0,
        )
        no_proof.pop("pre_close")
        self.assertFalse(_passes_hard_filters(
            no_proof, check_amount=False, check_list_days=False,
        ))
        # 只要有一个可证明字段（涨跌停价/昨收/涨幅）即可放行。
        self.assertTrue(_passes_hard_filters(
            dict(no_proof, high_limited=11.0),
            check_amount=False, check_list_days=False,
        ))
        self.assertTrue(_passes_hard_filters(
            dict(no_proof, pct_chg=0.01),
            check_amount=False, check_list_days=False,
        ))

    def test_avg_amount_normalized_to_yuan_and_missing_momentum_stays_none(self) -> None:
        self.assertEqual(_amount_to_yuan(22000), 2.2e8)
        self.assertEqual(_amount_to_yuan(2.2e8), 2.2e8)
        self.assertAlmostEqual(_amount_to_yuan(2.2), 2.2e8, places=2)
        self.assertIsNone(_amount_to_yuan(0))
        self.assertIsNone(_amount_to_yuan(float("inf")))

        metrics = _compute_row_metrics({
            "code": "600001.SH", "name": "示例", "avg_amount_20d": 22000,
        })
        self.assertAlmostEqual(metrics["avg_amount_yi"], 2.2, places=6)
        self.assertAlmostEqual(metrics["raw_avg_amount"], 2.2e8, places=2)
        legacy_yi = _compute_row_metrics({
            "code": "600001.SH", "name": "示例", "avg_amount_20d": 2.2,
        })
        self.assertAlmostEqual(legacy_yi["avg_amount_yi"], 2.2, places=6)
        for key in ("ret_5d", "ret_20d", "vol_ratio", "dist_ema20_atr",
                    "close_pos_20d"):
            self.assertIsNone(metrics[key])

        cand = dict(metrics, alias="S01", slice_tag="random-exploration")
        picked = DummySelector().select({
            "candidates": [cand], "market_regime": "震荡偏强",
        })
        self.assertEqual(picked["select"], "S01")
        self.assertIn("20日动量-", picked["thesis"])

        base = {
            "code": "600001.SH", "name": "示例", "volume": 1_000_000.0,
            "open": 10.0, "high": 10.2, "low": 9.9, "close": 10.1,
            "pre_close": 10.0, "list_date": 20150101,
        }
        self.assertTrue(_passes_hard_filters(
            dict(base, avg_amount_20d=22000), as_of_date=20240101,
        ))
        self.assertFalse(_passes_hard_filters(
            dict(base, avg_amount_20d=14999), as_of_date=20240101,
        ))
        self.assertTrue(_passes_hard_filters(
            dict(base, avg_amount_20d=2.2e8), as_of_date=20240101,
        ))

    def test_top_sectors_reads_industry_name_key(self) -> None:
        class _FakeCache:
            def get_index_window(self, code, as_of, window):
                return pd.DataFrame({
                    "close": [10.0 + i * 0.1 for i in range(30)],
                    "ema20": [9.5] * 30,
                })

            def get_industry_ranks(self, as_of, lookback=20):
                # Only ``industry_name`` is present; prepatch top_sectors
                # ignored this key and lost the sector-leaders filter.
                return [
                    {"industry_name": "银行", "ret_20d": 0.02},
                    {"industry_name": "医药", "ret_20d": 0.05},
                    {"industry_name": "煤炭", "ret_20d": 0.03},
                    {"industry_name": "电子", "ret_20d": 0.20},
                ]

            def get_stock_daily_window(self, code, as_of, window):
                return None

            def get_cross_section(self, as_of):
                data = [
                    ("600001.SH", "银行股", "银行", 1.0),
                    ("600002.SH", "医药股", "医药", 5.0),
                    ("600003.SH", "煤炭股", "煤炭", 3.0),
                    ("600004.SH", "电子股", "电子", 20.0),
                ]
                return pd.DataFrame([
                    {
                        "code": code, "name": name, "industry_name": sector,
                        "ret_5d": 1.0, "ret_20d": ret_20d,
                        "vol_ratio": 1.0, "dist_ema20_atr": 0.0,
                        "close_pos_20d": 0.5, "avg_amount_20d": 2.2e8,
                        "list_date": 20150101, "volume": 1_000_000.0,
                        "open": 10.0, "high": 10.2, "low": 9.9,
                        "close": 10.1, "pre_close": 10.0,
                    }
                    for code, name, sector, ret_20d in data
                ])

        pool = build_candidate_pool(
            _FakeCache(), 20240101, random.Random(1), n_candidates=1,
        )
        self.assertEqual(len(pool["candidates"]), 1)
        chosen = pool["candidates"][0]
        # Electron has the highest 20d return but sits outside the top three
        # industries; sector-leaders must still respect the top-sector set.
        self.assertEqual(chosen["sector"], "医药")
        self.assertEqual(chosen["slice_tag"], "sector-leaders")
        self.assertEqual(chosen["sector_rank"], 2)

    def test_historical_is_st_zero_not_overridden_by_current_st_name(self) -> None:
        # The cross-section carries a definite historical is_st=0; a stale current
        # stock_meta name containing "ST" must NOT override it.
        base = {
            "code": "600001.SH", "name": "ST示例", "is_st": 0,
            "volume": 1_000_000.0,
            "open": 10.0, "high": 10.2, "low": 9.9, "close": 10.1,
            "pre_close": 10.0, "list_date": 20150101,
        }
        self.assertTrue(_passes_hard_filters(
            base, as_of_date=20240101, check_amount=False))

        # A definite historical is_st=1 always blocks, regardless of the name.
        self.assertFalse(_passes_hard_filters(
            dict(base, name="示例", is_st=1),
            as_of_date=20240101, check_amount=False,
        ))

        # Only genuinely unknown history falls back to the current name.
        unknown = dict(base, name="ST示例")
        unknown.pop("is_st")
        self.assertFalse(_passes_hard_filters(
            unknown, as_of_date=20240101, check_amount=False))

        # One-word board uses the historical flag for the ST limit rate: a +6%
        # board passes with is_st=0 (main-board 10%) but not as an ST 5% board.
        one_word = {
            "code": "600001.SH", "name": "ST示例", "is_st": 0,
            "volume": 1_000_000.0,
            "open": 10.6, "high": 10.6, "low": 10.6, "close": 10.6,
            "pre_close": 10.0, "list_date": 20150101,
        }
        self.assertTrue(_passes_hard_filters(
            one_word, as_of_date=20240101, check_amount=False))
        unknown_one_word = dict(one_word)
        unknown_one_word.pop("is_st")
        self.assertFalse(_passes_hard_filters(
            unknown_one_word, as_of_date=20240101, check_amount=False))

    def test_ai_selector_status_distinguishes_skip_and_failures(self) -> None:
        pool = {
            "candidates": [{
                "alias": "S01", "code": "600001.SH", "name": "示例",
                "sector": "银行", "slice_tag": "random-exploration",
                "ret_5d": None, "ret_20d": None, "vol_ratio": None,
                "dist_ema20_atr": None, "avg_amount_yi": 2.0,
                "close_pos_20d": None,
            }],
            "market_regime": "震荡偏强",
            "market_summary": {},
            "industry_ranks": [],
        }

        with patch("sim.llm.chat") as chat:
            res = AISelector().select(dict(pool, candidates=[]))
        chat.assert_not_called()
        self.assertEqual(res["status"], "no_candidates")
        self.assertEqual(res["select"], "skip")

        with patch("sim.llm.chat", side_effect=RuntimeError("boom")):
            res = AISelector().select(pool)
        self.assertEqual(res["status"], "llm_error")
        self.assertIn("boom", res["error_detail"])

        with patch("sim.llm.chat", return_value=("not json", {})):
            res = AISelector().select(pool)
        self.assertEqual(res["status"], "parse_error")
        self.assertTrue(res["error_detail"])

        with patch("sim.llm.chat",
                   return_value=('{"select":"skip","thesis":"暂无可选"}', {})):
            res = AISelector().select(pool)
        self.assertEqual(res["status"], "model_skip")
        self.assertEqual(res["select"], "skip")

        with patch("sim.llm.chat",
                   return_value=('{"select":"S01","thesis":"趋势健康"}', {})):
            res = AISelector().select(pool)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["select"], "S01")

        # P1-6: 只有字符串 "skip" 才是模型主动跳过；其余 select 非法一律
        # parse_error，绝不能静默吞成 model_skip。
        for bad_payload in ('{}', '{"select":null}', '{"select":123}',
                            '{"select":"S99"}'):
            with patch("sim.llm.chat", return_value=(bad_payload, {})):
                res = AISelector().select(pool)
            self.assertEqual(res["status"], "parse_error", bad_payload)
            self.assertEqual(res["select"], "skip")
            self.assertTrue(res["error_detail"], bad_payload)
            self.assertIn("select", res["error_detail"], bad_payload)

        with patch("sim.llm.chat",
                   return_value=('{"select":" SKIP ","thesis":"暂无可选"}', {})):
            res = AISelector().select(pool)
        self.assertEqual(res["status"], "model_skip")
        self.assertEqual(res["select"], "skip")

        # An outbound audit failure is reported as audit_blocked, never as a
        # model-initiated skip, and the diagnostic violations are preserved.
        leaky = {
            **pool,
            "candidates": [dict(pool["candidates"][0], name="示例股份")],
            "market_summary": {"备注": "示例股份"},
        }
        with patch("sim.llm.chat") as chat:
            res = AISelector().select(leaky)
        chat.assert_not_called()
        self.assertEqual(res["status"], "audit_blocked")
        self.assertTrue(res["audit_violations"])
        self.assertTrue(res["prompt_audit"].get("blocked"))

    def test_compressed_cards_remain_visible_to_earlier_cross_sections(self) -> None:
        store = SelectionCardStore(self.tmp_dir / "causal_compress")
        regime = "震荡偏强"
        path = self.tmp_dir / "causal_compress" / f"{regime}.jsonl"
        jan_drop = self._card(
            "jan_drop", score=0.5, sector="银行",
            as_of_date=20240105, end_trade_date=20240125,
            date_20d=20240125,
        )
        jan_keep = self._card(
            "jan_keep", score=4.0, sector="银行",
            as_of_date=20240108, end_trade_date=20240125,
            date_20d=20240125,
        )
        feb_card = self._card(
            "feb_card", score=5.0, sector="银行",
            as_of_date=20240201, end_trade_date=20240220,
            date_20d=20240220,
        )
        self._write_cards(path, [jan_drop, jan_keep, feb_card])

        # A March compression drops the lowest January card and archives it.
        res = store.maybe_compress(
            regime, as_of_date=20240331, trigger=3, keep=2)
        self.assertTrue(res["compressed"])
        self.assertEqual(res["dropped"], 1)
        archive = self._read_cards(
            path.parent / "compressed_out" / f"{regime}.jsonl")
        self.assertEqual([c["card_id"] for c in archive], ["jan_drop"])
        self.assertEqual(archive[0]["archived_at_as_of"], 20240331)

        # Querying January must still see the card that March compressed away.
        jan_ids = sorted(
            c["card_id"] for c in store.pick_cards(
                regime, 20240131, max_cards=10))
        self.assertEqual(jan_ids, ["jan_drop", "jan_keep"])

        # The February cross-section sees the archived January card too.
        feb_ids = sorted(
            c["card_id"] for c in store.pick_cards(
                regime, 20240228, max_cards=10))
        self.assertEqual(feb_ids, ["feb_card", "jan_drop", "jan_keep"])

        # At/after the compression cutoff the archived card is correctly gone.
        mar_ids = sorted(
            c["card_id"] for c in store.pick_cards(
                regime, 20240331, max_cards=10))
        self.assertEqual(mar_ids, ["feb_card", "jan_keep"])

    def test_ai_selector_degrades_safely_on_llm_and_json_failures(self) -> None:
        pool = {
            "candidates": [{
                "alias": "S01", "code": "600001.SH", "name": "示例",
                "sector": "银行", "slice_tag": "random-exploration",
                "ret_5d": None, "ret_20d": None, "vol_ratio": None,
                "dist_ema20_atr": None, "avg_amount_yi": 2.0,
                "close_pos_20d": None,
            }],
            "market_regime": "震荡偏强",
            "market_summary": {},
            "industry_ranks": [],
        }
        with patch("sim.llm.chat", side_effect=RuntimeError("boom")):
            res = AISelector().select(pool)
        self.assertEqual(res["select"], "skip")
        self.assertIn("安全跳过", res["thesis"])
        self.assertTrue(res["prompt_audit"]["ok"])
        self.assertEqual(res["usage"]["calls"], 0)
        self.assertEqual(res["trace"]["error"], "boom")

        with patch("sim.llm.chat", return_value=("not json", {})):
            res = AISelector().select(pool)
        self.assertEqual(res["select"], "skip")
        self.assertIn("安全跳过", res["thesis"])
        self.assertEqual(res["trace"]["raw_output"], "not json")

        with patch("sim.llm.chat", return_value=("{}", {})), \
                patch("sim.llm.extract_json", return_value=[]):
            res = AISelector().select(pool)
        self.assertEqual(res["select"], "skip")
        self.assertIn("object", res["trace"]["error"])


if __name__ == "__main__":
    unittest.main()
