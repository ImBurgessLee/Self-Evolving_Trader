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
from ashare.anonymizer import audit_no_leak
from ashare.backtest import AShareDummyDecider, run_ashare_episode
from ashare.cache import AShareCache
from ashare.calendar import calc_limits, date_hm_to_ts
from ashare.selection_cards import SelectionCardStore
from ashare.selector import AISelector, DummySelector, build_candidate_pool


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
        self._tmp = tempfile.TemporaryDirectory()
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

    def test_prompts_zero_leak_across_select_plan_decide(self):
        pool = build_candidate_pool(self.cache, self.as_of, random.Random(11), n_candidates=8)
        f_codes = [c["code"] for c in pool["candidates"]]
        f_names = [c["name"] for c in pool["candidates"]]

        # Select prompt
        safe_cands = [
            {k: c[k] for k in ("alias", "slice_tag", "ret_5d", "ret_20d", "vol_ratio", "dist_ema20_atr", "avg_amount_yi", "close_pos_20d")}
            for c in pool["candidates"]
        ]
        sel_sys, sel_usr = AP.build_select_prompt({"market_regime": pool["market_regime"], "market_summary": pool["market_summary"]}, safe_cands)
        self.assertEqual(audit_no_leak(sel_sys + "\n" + sel_usr, f_codes, f_names), [])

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
        store.save_card({"card_id": "c_past", "regime": "震荡偏强", "as_of_date": 20240110, "end_trade_date": 20240201, "thesis": "past win", "excess_return_20d": 5.2})
        store.save_card({"card_id": "c_same", "regime": "震荡偏强", "as_of_date": 20240201, "end_trade_date": 20240301, "thesis": "same cutoff", "excess_return_20d": 9.9})
        store.save_card({"card_id": "c_future", "regime": "震荡偏强", "as_of_date": 20240305, "end_trade_date": 20240401, "thesis": "future", "excess_return_20d": 12.0})
        store.save_card({"card_id": "c_test_period", "regime": "震荡偏强", "as_of_date": 20250105, "end_trade_date": 20250201, "thesis": "test period", "excess_return_20d": 20.0})
        # Idempotent save
        store.save_card({"card_id": "c_past", "regime": "震荡偏强", "as_of_date": 20240110, "end_trade_date": 20240201, "thesis": "dup"})
        self.assertEqual(len(store.load_cards("震荡偏强")), 4)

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


if __name__ == "__main__":
    unittest.main()
