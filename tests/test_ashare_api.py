"""Unit tests for A-Share FastAPI backend routes and standalone server.

覆盖两类夹具：
1. 轻量夹具（旧用例）：只验证路由基本行为。
2. 引擎真实形状夹具：``meta.chart`` / ``meta.selection.trace`` / ``meta.plan_trace``
   / ``steps[].extra.trace`` / ``steps[].extra.counterfactual`` / ``steps[].extra.t1_locked``
   / ``cost_bps`` 字典，确保 UI 契约字段在 API 层零丢失。
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import starlette  # noqa: F401
except ImportError:
    extra = ROOT.parent / "galaxy_ui_lib"
    if extra.is_dir() and str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from starlette.testclient import TestClient

from ashare.server import app
from web import ashare_routes as routes

# 临时目录必须放在工作区内：部分受限环境禁止在系统 %TEMP% 建目录。
WORKSPACE_TMP = ROOT / ".tmp"
STATIC_DIR = ROOT / "web" / "static"

# 与 ashare.backtest._trim_trace(max_sys=4000) 截断后的真实长度一致。
TRUNCATED_SYSTEM = "SYS:" + "甲" * 3996
assert len(TRUNCATED_SYSTEM) == 4000


def _sample_episode(episode_id: str, split: str, as_of_date: int, net_r: float, excess_10d: float) -> dict:
    return {
        "episode_id": episode_id,
        "start_index": 2,
        "real_time_start": "2024-03-15",
        "cycle": "上涨通道",
        "upper": 108.0,
        "lower": 96.0,
        "atr": 2.4,
        "zone_plan_reason": "测试区间说明",
        "steps": [
            {"i": 2, "t": 1710469800, "trade_date": "20240315", "rel_label": "D+1 10:30", "action": "place_limit", "reason": "回踩支撑"},
            {"i": 3, "t": 1710473400, "trade_date": "20240315", "rel_label": "D+1 11:30", "action": "filled", "reason": "成交"},
        ],
        "result_R": net_r,
        "gross_R": net_r + 0.08,
        "cost_R": 0.08,
        "net_R": net_r,
        "cost_bps": 14.5,
        "outcome": "tp1_exit" if net_r > 0 else "sl_exit",
        "meta": {
            "ashare": True,
            "split": split,
            "as_of_date": as_of_date,
            "code": "600519.SH",
            "name": "贵州茅台",
            "alias": "S07",
            "sector": "白酒",
            "price_scale": 100.0 / 1600.0,
            "anchor_close": 1600.0,
            "timeframe": "60m",
            "high_timeframe": "1d",
            "decider": "dummy",
            "model": "dummy-v1",
            "calls": 2,
            "selection": {
                "as_of_date": as_of_date,
                "market_regime": "震荡偏强",
                "selected_alias": "S07",
                "selected_code": "600519.SH",
                "selected_name": "贵州茅台",
                "selected_sector": "白酒",
                "thesis": "量价齐升回调企稳",
                "market_summary": {"index_ret_5d": 0.012},
                "candidates": [],
            },
            "forward_eval": {
                "ret_5d": 0.02,
                "ret_10d": 0.04,
                "ret_20d": 0.06,
                "excess_10d": excess_10d,
                "excess_20d": excess_10d + 0.01,
            },
            "audit": {
                "passed": True,
                "violations": [],
                "checks_run": 6,
            },
            "labels": {
                "tb_label": 1,
                "tb_bar": 8,
                "mfe_R": 2.1,
                "mae_R": -0.4,
                "mfe_bar": 7,
                "hold_to_time_R": 1.2,
                "entry": 100.0,
                "risk": 3.0,
            },
            "chart": {
                "bars_60m": [],
                "bars_1d": [],
                "start_index": 2,
                "warmup_len": 2,
            },
        },
    }


def _engine_bar_60m(idx: int, t: int, close: float, *, trade_date: int = 20240315, ema20: float = 100.0) -> dict:
    return {
        "i": idx,
        "t": t,
        "close_t": t + 3600,
        "trade_date": trade_date,
        "slot": f"1{idx}",
        "rel_label": f"D+1 1{idx}:00",
        "o": round(close - 0.2, 2),
        "h": round(close + 0.5, 2),
        "l": round(close - 0.6, 2),
        "c": round(close, 2),
        "vol": float(1_000_000 + idx * 1000),
        "ema20": ema20,
        "limit_up": round(close * 1.1, 2),
        "limit_down": round(close * 0.9, 2),
    }


def _engine_shaped_episode(episode_id: str, split: str, as_of_date: int) -> dict:
    """与 ashare/backtest.py::_build_chart_payload + sim/engine.py::_snap 同形状的夹具。"""
    t0 = 1710469800
    bars_60m = [
        _engine_bar_60m(0, t0, 100.0, trade_date=20240314, ema20=99.4),
        _engine_bar_60m(1, t0 + 3600, 100.4, ema20=99.6),
        _engine_bar_60m(2, t0 + 7200, 100.2, ema20=99.8),
        _engine_bar_60m(3, t0 + 10800, 101.1, ema20=100.1),
        _engine_bar_60m(4, t0 + 14400, 101.8, ema20=100.5),
        _engine_bar_60m(5, t0 + 18000, 101.2, ema20=100.8),
    ]
    bars_1d = [
        {"t": 1710432000, "close_t": 1710432000, "trade_date": 20240314, "o": 99.0, "h": 100.8,
         "l": 98.6, "c": 100.0, "vol": 8_000_000.0, "ema20": 98.9},
        {"t": 1710518400, "close_t": 1710518400, "trade_date": 20240315, "o": 100.1, "h": 102.0,
         "l": 99.8, "c": 101.6, "vol": 9_500_000.0, "ema20": 99.3},
    ]
    selection_trace = {
        "phase": "select",
        "system": "SELECT-SYS " + "板" * 3980,
        "user": "SELECT-USER 20只候选股池截面",
        "raw_output": json.dumps({"select": "S07", "regime": "震荡偏强"}, ensure_ascii=False),
        "attempts": [{"n": 1, "ok": True}],
    }
    plan_trace = {
        "phase": "plan",
        "system": "PLAN-SYS 双周期区间规划",
        "user": "PLAN-USER 60m warmup 120 bars + 1d bars",
        "raw_output": json.dumps({"cycle": "上涨通道", "upper": 108.0, "lower": 96.0, "skip": 0}, ensure_ascii=False),
    }
    steps = [
        {
            "bar_index": 2,
            "t": t0 + 7200,
            "bar": [100.0, 100.5, 99.4, 100.2],
            "pending": None,
            "position": None,
            "decision": {
                "action": "place_limit", "side": "buy", "entry": 100.0, "sl": 98.0,
                "tp1": 104.0, "tp2": 108.0, "upper": 108.0, "lower": 96.0,
                "cycle": "上涨通道", "reason": "回踩支撑挂限价多",
            },
            "extra": {
                "cards_used": ["tc_0001"],
                "trace": {
                    "phase": "decide",
                    "system": TRUNCATED_SYSTEM,
                    "user": "DECIDE-USER 当前步状态与最近20根K线",
                    "raw_output": json.dumps({"action": "place_limit", "entry": 100.0}, ensure_ascii=False),
                    "attempts": [{"n": 1, "ok": False}, {"n": 2, "ok": True}],
                },
                "counterfactual": {
                    "action_R": 0.42,
                    "hold_R": -0.18,
                    "delta_R": 0.60,
                    "bars": 5,
                    "delayed_R": 0.31,
                    "timing_delta_R": 0.11,
                },
                "reaction": {
                    "next_close_change": 0.35,
                    "next_high_change": 0.8,
                    "next_low_change": -0.2,
                    "through": t0 + 10800,
                },
                "t1_locked": True,
                "applied": True,
                "zone": {"upper": 108.0, "lower": 96.0},
            },
        },
        {
            "bar_index": 3,
            "t": t0 + 10800,
            "bar": [100.2, 101.4, 100.0, 101.1],
            "pending": None,
            "position": {
                "side": "buy",
                "entry": 100.0,
                "sl": 98.0,
                "tp1": 104.0,
                "tp2": 108.0,
                "initial_risk": 2.0,
                "entry_trade_date": 20240315,
                "realized_R": 0.0,
            },
            "decision": {
                "action": "filled", "side": "buy", "entry": 100.0, "sl": 98.0,
                "tp1": 104.0, "tp2": 108.0, "upper": 108.0, "lower": 96.0,
                "cycle": "上涨通道", "reason": "限价单成交",
            },
            "extra": {
                "cards_used": [],
                "trace": {
                    "phase": "decide",
                    "system": "DECIDE-SYS 第二步",
                    "user": "DECIDE-USER 第二步",
                    "raw_output": json.dumps({"action": "filled"}, ensure_ascii=False),
                },
                "counterfactual": {
                    "action_R": -0.25,
                    "hold_R": 0.05,
                    "delta_R": -0.30,
                    "bars": 4,
                    "timing_delta_R": None,
                },
                "reaction": {
                    "next_close_change": -0.1,
                    "next_high_change": 0.2,
                    "next_low_change": -0.4,
                    "through": t0 + 14400,
                },
                "t1_locked": False,
                "filled_at": 100.0,
                "intrabar": True,
            },
        },
    ]
    return {
        "episode_id": episode_id,
        "start_index": 2,
        "real_time_start": "2024-03-15",
        "cycle": "上涨通道",
        "upper": 108.0,
        "lower": 96.0,
        "atr": 2.4,
        "zone_plan_reason": "引擎真实形状区间规划",
        "steps": steps,
        "result_R": 1.235,
        "gross_R": 1.42,
        "cost_R": 0.185,
        "net_R": 1.235,
        "cost_bps": {
            "buy_commission": 2.5,
            "sell_commission": 2.5,
            "sell_stamp_duty": 5.0,
            "transfer_fee": 0.1,
            "slippage": 5.0,
        },
        "outcome": "tp1_exit",
        "labels": {
            "tb_label": "tp1",
            "tb_bar": 4,
            "mfe_R": 1.65,
            "mae_R": -0.35,
            "mfe_bar": 3,
            "hold_to_time_R": 1.1,
            "entry": 100.0,
            "risk": 2.0,
        },
        "meta": {
            "ashare": True,
            "split": split,
            "as_of_date": as_of_date,
            "end_trade_date": 20240320,
            "code": "600519.SH",
            "name": "贵州茅台",
            "alias": "S07",
            "sector": "白酒",
            "price_scale": 0.0625,
            "anchor_close": 1600.0,
            "timeframe": "60m",
            "high_timeframe": "1d",
            "decider": "dummy",
            "model": "dummy-v1",
            "calls": 3,
            "prompt_tokens": 1234,
            "completion_tokens": 567,
            "selection": {
                "select": "S07",
                "regime": "震荡偏强",
                "thesis": "量价齐升回调企稳",
                "candidates_seen": 20,
                "candidates": [
                    {
                        "alias": "S07",
                        "code": "600519.SH",
                        "name": "贵州茅台",
                        "sector": "白酒",
                        "ret_5d": 0.021,
                        "ret_20d": 0.063,
                        "vol_ratio": 1.35,
                        "dist_ema20_atr": 0.4,
                        "avg_amount_yi": 32.5,
                        "close_pos_20d": 0.72,
                        "slice_tag": "sector-leaders",
                        "selected": True,
                    }
                ],
                "market_summary": {"index_ret_5d": 0.012, "up_ratio": 0.58},
                "trace": selection_trace,
            },
            "plan_trace": plan_trace,
            "forward_eval": {
                "benchmark": "000001.SH",
                "stock_5d": 2.2,
                "bench_5d": 1.0,
                "excess_5d": 1.2,
                "stock_10d": 3.1,
                "bench_10d": 1.4,
                "excess_10d": 1.7,
                "stock_20d": 4.8,
                "bench_20d": 1.9,
                "excess_20d": 2.9,
            },
            "audit": {
                "passed": True,
                "violations": [],
                "checks_run": 9,
            },
            "labels": {
                "tb_label": "tp1",
                "tb_bar": 4,
                "mfe_R": 1.65,
                "mae_R": -0.35,
                "mfe_bar": 3,
                "hold_to_time_R": 1.1,
                "entry": 100.0,
                "risk": 2.0,
            },
            "chart": {
                "bars_60m": bars_60m,
                "bars_1d": bars_1d,
                "start_index": 2,
                "warmup_len": 2,
            },
        },
    }


class TestAShareAPI(unittest.TestCase):
    def setUp(self):
        WORKSPACE_TMP.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=str(WORKSPACE_TMP))
        root = Path(self.tmp.name)
        self.ep_dir = root / "episodes_ashare"
        self.tc_dir = root / "cards_ashare"
        self.sc_dir = root / "selection_cards"
        self.cache_dir = root / "cache"
        self.ep_dir.mkdir(parents=True)
        self.tc_dir.mkdir(parents=True)
        self.sc_dir.mkdir(parents=True)
        self.cache_dir.mkdir(parents=True)

        # Seed episodes
        ep_train = _sample_episode("ep_train_01", "train", 20240315, 1.2, 0.03)
        ep_test = _sample_episode("ep_test_01", "test", 20250410, -0.5, -0.01)
        (self.ep_dir / "ep_train_01.json").write_text(json.dumps(ep_train, ensure_ascii=False), encoding="utf-8")
        (self.ep_dir / "ep_test_01.json").write_text(json.dumps(ep_test, ensure_ascii=False), encoding="utf-8")

        # Seed trading cards (10 cards -> 2 pages at PAGE_SIZE=8)
        tc_lines = [
            json.dumps({"card_id": f"tc_{i}", "cycle": "上涨通道", "net_R": 1.0 if i % 2 == 0 else -0.5, "reason": f"测试卡{i}"}, ensure_ascii=False)
            for i in range(10)
        ]
        (self.tc_dir / "上涨通道.jsonl").write_text("\n".join(tc_lines) + "\n", encoding="utf-8")

        # Seed selection cards
        sc_lines = [
            json.dumps({"card_id": f"sc_{i}", "market_regime": "震荡偏强", "as_of_date": 20240315, "alias": f"S0{i}", "excess_10d": 0.02, "thesis": f"选股理由{i}"}, ensure_ascii=False)
            for i in range(3)
        ]
        (self.sc_dir / "cards.jsonl").write_text("\n".join(sc_lines) + "\n", encoding="utf-8")

        self.patches = [
            mock.patch.object(routes, "EPISODES_DIR", self.ep_dir),
            mock.patch.object(routes, "TRADING_CARDS_DIR", self.tc_dir),
            mock.patch.object(routes, "SELECTION_CARDS_DIR", self.sc_dir),
            mock.patch.object(routes, "CACHE_DIR", self.cache_dir),
        ]
        for p in self.patches:
            p.start()

        self.client = TestClient(app)

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def _install_engine_episode(self, episode_id: str = "ep_engine_01", split: str = "train") -> dict:
        fixture = _engine_shaped_episode(episode_id, split, 20240315)
        (self.ep_dir / f"{episode_id}.json").write_text(
            json.dumps(fixture, ensure_ascii=False), encoding="utf-8"
        )
        return fixture

    def test_root_redirects_to_ashare(self):
        res = self.client.get("/", follow_redirects=False)
        self.assertIn(res.status_code, (302, 307))
        self.assertEqual(res.headers.get("location"), "/ashare")

    def test_ashare_page_serves_html(self):
        res = self.client.get("/ashare")
        self.assertEqual(res.status_code, 200)
        self.assertIn("text/html", res.headers.get("content-type", ""))
        self.assertIn("ashare.js", res.text)
        self.assertIn("lightweight-charts.js", res.text)

    def test_ashare_page_uses_v5_and_exposes_view_mode_toggle(self):
        res = self.client.get("/ashare")
        self.assertEqual(res.status_code, 200)
        self.assertIn("/static/ashare.js?v=5", res.text)
        self.assertNotIn("/static/ashare.js?v=4", res.text)
        self.assertNotIn("/static/ashare.js?v=3", res.text)
        self.assertNotIn("/static/ashare.js?v=2", res.text)
        self.assertIn('id="viewModeGroup"', res.text)
        self.assertIn('data-view="causal"', res.text)
        self.assertIn('data-view="full"', res.text)

    def test_overview_structure(self):
        res = self.client.get("/api/ashare/overview")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        for key in ("cache", "train", "test", "total", "trading_cards", "selection_cards", "model", "running_job"):
            self.assertIn(key, data)
        self.assertEqual(data["train"]["episodes"], 1)
        self.assertEqual(data["test"]["episodes"], 1)
        self.assertEqual(data["total"]["episodes"], 2)
        self.assertEqual(data["trading_cards"]["上涨通道"]["total"], 10)
        self.assertEqual(data["trading_cards"]["上涨通道"]["wins"], 5)
        self.assertEqual(data["trading_cards"]["上涨通道"]["losses"], 5)
        self.assertEqual(data["selection_cards"]["震荡偏强"], 3)

    def test_episodes_filter_and_sort(self):
        all_res = self.client.get("/api/ashare/episodes?split=all")
        self.assertEqual(all_res.status_code, 200)
        eps = all_res.json()["episodes"]
        self.assertEqual(len(eps), 2)
        self.assertEqual(eps[0]["episode_id"], "ep_test_01")  # newest as_of_date first

        train_res = self.client.get("/api/ashare/episodes?split=train")
        self.assertEqual(train_res.status_code, 200)
        self.assertEqual([e["episode_id"] for e in train_res.json()["episodes"]], ["ep_train_01"])

        test_res = self.client.get("/api/ashare/episodes?split=test")
        self.assertEqual(test_res.status_code, 200)
        self.assertEqual([e["episode_id"] for e in test_res.json()["episodes"]], ["ep_test_01"])

        bad_res = self.client.get("/api/ashare/episodes?split=invalid")
        self.assertEqual(bad_res.status_code, 400)

    def test_episode_detail_and_path_traversal_blocked(self):
        ok = self.client.get("/api/ashare/episodes/ep_train_01")
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(ok.json()["episode_id"], "ep_train_01")

        missing = self.client.get("/api/ashare/episodes/no_such_ep")
        self.assertEqual(missing.status_code, 404)

        for bad_id in ("../evil", "..%2Fevil", "ep;rm", "foo.bar"):
            res = self.client.get(f"/api/ashare/episodes/{bad_id}")
            self.assertIn(res.status_code, (400, 404), f"Expected 400/404 for {bad_id}, got {res.status_code}")

    def test_episode_detail_preserves_real_engine_schema(self):
        fixture = self._install_engine_episode()
        res = self.client.get("/api/ashare/episodes/ep_engine_01")
        self.assertEqual(res.status_code, 200)
        data = res.json()

        # 整份回放原样透传（meta / steps / cost_bps 一个字段都不能丢）。
        self.assertEqual(data, fixture)

        # 三阶段 Prompt 轨迹
        self.assertEqual(data["meta"]["selection"]["trace"]["system"],
                         fixture["meta"]["selection"]["trace"]["system"])
        self.assertEqual(data["meta"]["plan_trace"], fixture["meta"]["plan_trace"])
        decide_trace = data["steps"][0]["extra"]["trace"]
        self.assertEqual(decide_trace["system"], TRUNCATED_SYSTEM)
        self.assertGreaterEqual(len(decide_trace["system"]), 3990)  # UI 应标记"已截断预览"
        self.assertEqual(decide_trace["attempts"], [{"n": 1, "ok": False}, {"n": 2, "ok": True}])

        # 执行后状态 / 反事实 / reaction / T+1
        first_extra = data["steps"][0]["extra"]
        self.assertIs(first_extra["t1_locked"], True)
        self.assertEqual(first_extra["counterfactual"]["delta_R"], 0.60)
        self.assertEqual(first_extra["counterfactual"]["action_R"], 0.42)
        self.assertEqual(first_extra["counterfactual"]["hold_R"], -0.18)
        self.assertEqual(first_extra["counterfactual"]["timing_delta_R"], 0.11)
        self.assertEqual(first_extra["reaction"]["next_close_change"], 0.35)
        self.assertIs(data["steps"][1]["extra"]["t1_locked"], False)

        # 图表契约
        chart = data["meta"]["chart"]
        self.assertEqual(len(chart["bars_60m"]), 6)
        self.assertEqual(len(chart["bars_1d"]), 2)
        self.assertEqual(chart["bars_60m"][2]["trade_date"], 20240315)
        self.assertEqual(chart["bars_60m"][0]["i"], 0)
        self.assertIn("close_t", chart["bars_60m"][0])
        self.assertEqual(chart["start_index"], 2)

        # 成本 bps 字典不能被压平成 null
        self.assertEqual(data["cost_bps"]["sell_stamp_duty"], 5.0)
        self.assertEqual(data["cost_bps"]["transfer_fee"], 0.1)

    def test_overview_preserves_engine_metrics_and_cost_bps(self):
        fixture = self._install_engine_episode()
        res = self.client.get("/api/ashare/overview")
        self.assertEqual(res.status_code, 200)
        overview = res.json()
        rows = [r for r in self.client.get("/api/ashare/episodes?split=all").json()["episodes"]
                if r["episode_id"] == "ep_engine_01"]
        self.assertEqual(len(rows), 1)
        row = rows[0]

        self.assertEqual(row["net_R"], fixture["net_R"])
        self.assertEqual(row["gross_R"], fixture["gross_R"])
        self.assertEqual(row["cost_R"], fixture["cost_R"])
        self.assertEqual(row["result_R"], fixture["result_R"])
        self.assertEqual(row["cost_bps"], fixture["cost_bps"])  # 仍是完整 dict
        self.assertEqual(row["excess_10d"], fixture["meta"]["forward_eval"]["excess_10d"])
        self.assertEqual(row["excess_20d"], fixture["meta"]["forward_eval"]["excess_20d"])
        self.assertEqual(row["steps_count"], 2)
        self.assertEqual(row["code"], "600519.SH")
        self.assertEqual(row["alias"], "S07")
        self.assertEqual(row["sector"], "白酒")
        self.assertIs(row["audit_passed"], True)
        self.assertEqual(row["audit_violations_count"], 0)
        self.assertEqual(row["as_of_date"], 20240315)
        self.assertEqual(row["split"], "train")

        # 汇总指标也来自真实 net_R
        self.assertEqual(overview["total"]["episodes"], 3)  # 2 个旧夹具 + 1 个引擎夹具
        self.assertIn("avg_net_R", overview["total"])
        self.assertIsInstance(overview["total"]["avg_net_R"], float)

    def test_selection_cards_score_by_excess_20d_first(self):
        cards = [
            {
                "card_id": "sc20_win_10d_loss",
                "market_regime": "强势上涨",
                "as_of_date": 20240315,
                "alias": "S01",
                "sector": "半导体",
                "excess_20d": 0.051,
                "excess_10d": -0.032,
                "net_R": -1.05,
                "thesis": "20日超额为正，10日为负",
                "forward_eval": {"excess_20d": 0.051, "excess_10d": -0.032},
            },
            {
                "card_id": "sc20_loss_10d_win",
                "market_regime": "强势上涨",
                "as_of_date": 20240315,
                "alias": "S02",
                "excess_20d": -0.044,
                "excess_10d": 0.061,
                "net_R": 0.42,
                "thesis": "20日超额为负，10日为正",
                "forward_eval": {"excess_20d": -0.044, "excess_10d": 0.061},
            },
            {
                "card_id": "sc20_missing_fallback_10d",
                "market_regime": "强势上涨",
                "as_of_date": 20240315,
                "alias": "S03",
                "excess_10d": -0.021,
                "thesis": "仅记录10日超额且为负",
                "forward_eval": {"excess_10d": -0.021},
            },
            {
                "card_id": "sc_no_excess",
                "market_regime": "强势上涨",
                "as_of_date": 20240315,
                "alias": "S04",
                "thesis": "尚无后验收益",
                "forward_eval": {},
            },
        ]
        (self.sc_dir / "强势上涨.jsonl").write_text(
            "\n".join(json.dumps(c, ensure_ascii=False) for c in cards) + "\n", encoding="utf-8"
        )

        res = self.client.get("/api/ashare/cards?kind=selection&group=强势上涨&page=1")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["group"], "强势上涨")
        self.assertEqual(data["total"], 4)
        group_row = next(g for g in data["groups"] if g["name"] == "强势上涨")
        # 20日超额优先：不能因为 10 日超额符号相反就改判胜负。
        self.assertEqual(group_row["wins"], 1)
        self.assertEqual(group_row["losses"], 2)
        self.assertEqual(group_row["other"], 1)

        by_id = {c["card_id"]: c for c in data["cards"]}
        self.assertEqual(by_id["sc20_win_10d_loss"], cards[0])
        self.assertEqual(by_id["sc20_loss_10d_win"], cards[1])
        self.assertEqual(by_id["sc20_missing_fallback_10d"], cards[2])

    def test_cards_pagination_trading_and_selection(self):
        t1 = self.client.get("/api/ashare/cards?kind=trading&group=上涨通道&page=1")
        self.assertEqual(t1.status_code, 200)
        d1 = t1.json()
        self.assertEqual(d1["kind"], "trading")
        self.assertEqual(d1["page"], 1)
        self.assertEqual(d1["pages"], 2)
        self.assertEqual(len(d1["cards"]), 8)

        t2 = self.client.get("/api/ashare/cards?kind=trading&group=上涨通道&page=2")
        self.assertEqual(t2.status_code, 200)
        self.assertEqual(len(t2.json()["cards"]), 2)

        s1 = self.client.get("/api/ashare/cards?kind=selection&group=震荡偏强&page=1")
        self.assertEqual(s1.status_code, 200)
        ds = s1.json()
        self.assertEqual(ds["kind"], "selection")
        self.assertEqual(ds["total"], 3)
        self.assertEqual(len(ds["cards"]), 3)

        bad = self.client.get("/api/ashare/cards?kind=unknown")
        self.assertEqual(bad.status_code, 400)

    def test_trading_cards_preserve_action_and_net_r_fields(self):
        card = {
            "card_id": "tc_engine_01",
            "cycle": "上涨通道",
            "credit_R": 0.44,
            "counterfactual": {
                "action_R": 0.44, "hold_R": -0.12, "delta_R": 0.56,
                "bars": 6, "timing_delta_R": 0.09,
            },
            "reaction": {"next_close_change": 0.3, "next_high_change": 0.7, "next_low_change": -0.2},
            "decision": {"action": "place_limit", "side": "buy", "entry": 100.0, "sl": 98.0},
            "result": {"outcome": "tp1_exit", "R": -1.0, "net_R": -1.05, "cost_R": 0.05},
            "meta": {"episode": "ep_engine_01", "bar_index": 2},
        }
        with (self.tc_dir / "上涨通道.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(card, ensure_ascii=False) + "\n")

        res = self.client.get("/api/ashare/cards?kind=trading&group=上涨通道&page=1")
        self.assertEqual(res.status_code, 200)
        found = [c for c in res.json()["cards"] if c.get("card_id") == "tc_engine_01"]
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0], card)

    def test_config_get_and_post(self):
        fake_state = {"base": "https://api.example.com/v1", "model": "demo-model", "key_mask": "sk-****1234", "has_key": True, "is_custom": True}

        def fake_set(base=None, model=None, key=None):
            if base is not None:
                fake_state["base"] = base
            if model is not None:
                fake_state["model"] = model
            if key:
                fake_state["has_key"] = True
                fake_state["key_mask"] = "sk-****9999"

        fake_llm = mock.MagicMock()
        fake_llm.model_config.side_effect = lambda: dict(fake_state)
        fake_llm.set_overrides.side_effect = fake_set

        with mock.patch.dict(sys.modules, {"sim.llm": fake_llm}):
            # Also patch attribute on sim package if already imported
            import sim
            with mock.patch.object(sim, "llm", fake_llm, create=True):
                g = self.client.get("/api/ashare/config")
                self.assertEqual(g.status_code, 200)
                self.assertTrue(g.json()["ok"])
                self.assertEqual(g.json()["config"]["model"], "demo-model")

                bad = self.client.post("/api/ashare/config", json={"base": "ftp://bad-host"})
                self.assertEqual(bad.status_code, 400)

                p = self.client.post("/api/ashare/config", json={"base": "https://api.new.com/v1", "model": "new-model", "key": "sk-test-9999"})
                self.assertEqual(p.status_code, 200)
                self.assertTrue(p.json()["ok"])
                self.assertEqual(p.json()["config"]["base"], "https://api.new.com/v1")
                self.assertEqual(p.json()["config"]["model"], "new-model")
                self.assertEqual(p.json()["config"]["key_mask"], "sk-****9999")
                self.assertNotIn("sk-test-9999", p.text)

    def test_run_status_endpoint(self):
        res = self.client.get("/api/ashare/run/status")
        self.assertEqual(res.status_code, 200)
        d = res.json()
        for key in (
            "running", "job_id", "split", "episodes", "done", "total", "decider",
            "latest_episode", "error", "logs",
            # P2-2 批次口径
            "completed", "attempted", "skipped", "data_missing",
        ):
            self.assertIn(key, d)

    def test_backtest_worker_reports_completed_not_requested(self):
        saved = {k: (list(v) if isinstance(v, list) else v) for k, v in routes._JOB_STATE.items()}
        self.addCleanup(lambda: routes._JOB_STATE.update(saved))
        routes._JOB_STATE["running"] = True
        routes._JOB_STATE["logs"] = []

        batch_result = {
            "split": "train",
            "decider": "dummy",
            "attempted": 7,
            "completed": 2,
            "skipped": 3,
            "data_missing": 2,
            "episodes": [{"episode_id": "ashare_train_0001"}, {"episode_id": "ashare_train_0002"}],
            "latest_episode": "ashare_train_0002",
            "summary": {},
        }
        from ashare import backtest as ashare_bt

        with mock.patch.object(ashare_bt, "run_backtest_batch", return_value=batch_result):
            routes._run_backtest_worker("bt_unit_test", "train", 5, "dummy", 42)

        snap = routes._job_snapshot()
        self.assertFalse(snap["running"])
        # 请求 5 局但只完成 2 局：done 必须是 2，不能虚报 100%。
        self.assertEqual(snap["done"], 2)
        self.assertEqual(snap["completed"], 2)
        self.assertEqual(snap["attempted"], 7)
        self.assertEqual(snap["skipped"], 3)
        self.assertEqual(snap["data_missing"], 2)
        self.assertEqual(snap["latest_episode"], "ashare_train_0002")
        self.assertIsNone(snap["error"])
        self.assertTrue(any("completed=2" in line for line in snap["logs"]))

    def test_frontend_reads_real_episode_extra_schema(self):
        js = (STATIC_DIR / "ashare.js").read_text(encoding="utf-8")
        for token in (
            "function stepExtra(",
            "function stepT1Locked(",
            "function stepCounterfactual(",
            "function stepReaction(",
            "function stepTrace(",
            "extra.t1_locked",
            "loadEpSeq",
            "loadListSeq",
            "ashare_chart_mode",
            "已截断预览",
            "动作ΔR",
            "整局净R",
        ):
            self.assertIn(token, js, f"ashare.js 缺少 UI 契约片段: {token}")
        # 三阶段轨迹都要能读到
        self.assertIn("meta?.selection?.trace", js)
        self.assertIn("meta?.plan_trace", js)
        self.assertIn("stepTrace(steps[", js)

    def test_is_at_final_step_empty_steps_is_not_final(self):
        """steps=[] 不是末步：逐步因果模式下必须继续封锁事后信息。"""
        js = (STATIC_DIR / "ashare.js").read_text(encoding="utf-8")
        self.assertIn(
            "return steps.length > 0 && state.stepIdx >= steps.length - 1;", js,
        )
        self.assertNotIn("steps.length === 0 ||", js)
        self.assertIn("return isFullPathMode() || isAtFinalStep();", js)

    def test_frontend_p1_14_causal_closure_gates_post_hoc(self):
        """P1-14：逐步因果模式必须在末步前彻底封闭事后信息（结局/R 拆分/路径标签/反事实/reaction/未来 trace）。"""
        html = (STATIC_DIR / "ashare.html").read_text(encoding="utf-8")
        self.assertIn("/static/ashare.js?v=5", html)
        self.assertNotIn("/static/ashare.js?v=4", html)
        self.assertNotIn("/static/ashare.js?v=3", html)

        js = (STATIC_DIR / "ashare.js").read_text(encoding="utf-8")

        # 1) 因果揭示辅助函数：全路径或末步才展示事后信息。
        self.assertIn("function isAtFinalStep()", js)
        self.assertIn("function revealPostHoc()", js)
        self.assertIn("return isFullPathMode() || isAtFinalStep();", js)

        # 2) 图表 marker 同时按步骤序号与 K 线序号截断，杜绝同一根 K 线上的未来事件泄露。
        self.assertRegex(
            js,
            r"if \(!fullPath && \(k > state\.stepIdx \|\| bi > curBarIdx\)\) continue;",
        )
        self.assertNotIn("if (!fullPath && bi > curBarIdx) continue;", js)

        # 3) 选股/决策/持仓三个 Tab 都用 revealPostHoc() 作为事后信息闸门。
        self.assertEqual(js.count("const showPostHoc = revealPostHoc();"), 3)

        # 3a) 整局结局与 Net R 在推演中不可见。
        self.assertIn("整局净收益 (逐步因果推演中)", js)
        self.assertIn("结局：推演中（切换全路径或走到末步查看结局）", js)
        self.assertIn("showPostHoc && netR !== null ?", js)

        # 3b) 入场日不得回退到 real_time_start（整局起点会伪装成入场日）。
        self.assertIn("const entryDate = showPostHoc", js)
        self.assertIn(
            'posState.pos?.entry_trade_date || posState.pos?.entry_date || ""',
            js,
        )

        # 3c) R 拆分（Gross/Cost/Net）在推演中显示 "—"，但 A 股费率表 costRows 仍然可见。
        self.assertIn("showPostHoc && grossR !== null ?", js)
        self.assertIn("showPostHoc && costR !== null ?", js)
        self.assertIn("${costRows}", js)

        # 3d) Triple-Barrier / MFE / MAE 事后标签被 notice 替代。
        self.assertIn(
            '<div class="hint-empty" style="padding:10px;">逐步因果模式下已隐藏事后路径标签（切换全路径或走到末步查看）</div>',
            js,
        )
        self.assertRegex(
            js,
            r'showPostHoc \? `\s*<div class="kv-grid kv-grid-3">\s*'
            r'<div class="kv"><span class="kv-k">TB 标签',
        )

        # 4) 反事实与下一棒反馈仅在 showPostHoc 时渲染。
        self.assertIn("逐步因果模式下已隐藏事后反事实与下一棒反馈（切换全路径或走到末步查看）", js)
        self.assertRegex(
            js,
            r'showPostHoc \? `\s*<div class="kv-grid kv-grid-3">\s*'
            r'<div class="kv"><span class="kv-k">反事实 ΔR',
        )
        self.assertRegex(
            js,
            r'showPostHoc \? `\s*<div class="kv-grid kv-grid-3">\s*'
            r'<div class="kv"><span class="kv-k">下一棒收盘变化',
        )

        # 5) Prompt trace 回退只能回溯；未来步骤仅在 fullPath 下允许。
        self.assertRegex(
            js,
            r"else if \(fullPath && next < steps\.length && stepTrace\(steps\[next\]\)\)",
        )
        self.assertNotIn(
            "else if (next < steps.length && stepTrace(steps[next]))", js
        )
        self.assertIn(
            "当前及之前步骤尚未触发模型决策轨迹（逐步因果模式下不读取未来步骤）。", js
        )

    def test_frontend_r3_t2_closes_remaining_three_causal_spots(self):
        """R3-T2：Canvas 事件竖线 / 时间线 / 选股 Forward Eval 三处未来信息必须封闭。"""
        js = (STATIC_DIR / "ashare.js").read_text(encoding="utf-8")

        def _fn_body(name: str) -> str:
            start = js.index(f"function {name}(")
            ends = [
                pos
                for pos in (
                    js.find("\n  function ", start + 1),
                    js.find("\n  async function ", start + 1),
                )
                if pos >= 0
            ]
            return js[start:] if not ends else js[start:min(ends)]

        # 1) drawOverlays：同棒/未来事件竖线在逐步因果模式下不得渲染。
        overlays = _fn_body("drawOverlays")
        self.assertIn("const fullPath = isFullPathMode();", overlays)
        guard = "if (!fullPath && (k > state.stepIdx || bi > curBarIdx)) continue;"
        self.assertRegex(
            overlays,
            r"if \(!fullPath && \(k > state\.stepIdx \|\| bi > curBarIdx\)\) continue;",
        )
        # 闸门必须排在真正画线之前，否则未来竖线仍会被绘制。
        self.assertLess(
            overlays.index(guard),
            overlays.index("ctx.moveTo(x, 0);"),
        )

        # 2) renderTimelineTab：逐步因果模式只渲染已走过的步骤，并提示隐藏数量。
        timeline = _fn_body("renderTimelineTab")
        self.assertIn("const fullPath = isFullPathMode();", timeline)
        self.assertIn(
            "const visibleSteps = fullPath ? steps : steps.slice(0, Math.min(steps.length, state.stepIdx + 1));",
            timeline,
        )
        self.assertIn("visibleSteps.map((s, idx)", timeline)
        self.assertNotIn("steps.map((s, idx)", timeline)
        # 保留原始步骤序号，点击仍能定位到真实 step。
        self.assertIn('data-step="${idx}"', timeline)
        self.assertIn(
            "逐步因果模式：已隐藏后续 ${steps.length - visibleSteps.length} 步（切换全路径查看完整时间线）",
            timeline,
        )

        # 3) 选股 Tab Forward Eval：事后 5/10/20 日收益仅在 revealPostHoc() 后可见。
        selection = _fn_body("renderSelectionTab")
        self.assertIn("const showPostHoc = revealPostHoc();", selection)
        self.assertIn("事后验证收益 (Forward Eval)", selection)
        self.assertIn(
            '逐步因果模式下已隐藏事后 5/10/20 日收益验证（切换全路径或走到末步查看）',
            selection,
        )
        self.assertRegex(
            selection,
            r'showPostHoc \? `\s*<div class="kv-grid kv-grid-3">\s*'
            r'<div class="kv"><span class="kv-k">5日收益',
        )
        # 5/10/20 日收益只允许出现在 showPostHoc 分支内（不得重复渲染）。
        self.assertEqual(selection.count("5日收益"), 1)

    def test_start_script_honors_ashare_port(self):
        bat = (ROOT / "start_ashare.bat").read_text(encoding="utf-8")
        self.assertIn('if "%ASHARE_PORT%"=="" set "ASHARE_PORT=8877"', bat)
        self.assertIn("http://127.0.0.1:%ASHARE_PORT%/ashare", bat)
        self.assertNotIn("http://127.0.0.1:8877/ashare", bat)


if __name__ == "__main__":
    unittest.main()
