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
    _extract_ashare_trading_cards,
    _pick_ashare_trading_cards_text,
    _save_ashare_trading_cards,
    run_ashare_episode,
)
from ashare.cache import AShareCache
from ashare.calendar import calc_limits, daily_closed_before, date_hm_to_ts
from ashare.anonymizer import EpisodeAnonymizer
from ashare.selection_cards import SelectionCardStore
from ashare.selector import (
    AISelector,
    DummySelector,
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
                     "end_trade_date": 20240110, "price_normalized": True},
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


if __name__ == "__main__":
    unittest.main()
