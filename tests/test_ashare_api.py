"""Unit tests for A-Share FastAPI backend routes and standalone server."""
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


class TestAShareAPI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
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
        for key in ("running", "job_id", "split", "episodes", "done", "total", "decider", "latest_episode", "error", "logs"):
            self.assertIn(key, d)


if __name__ == "__main__":
    unittest.main()
