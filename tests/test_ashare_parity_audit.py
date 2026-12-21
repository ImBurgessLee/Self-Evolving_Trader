"""A 股回测平价/自进化审计测试。

覆盖：
1. run_cfg 显式下传，绝不再改写 sim.config 全局；
2. NaN/Inf 递归清洗 + episode/summary 原子写；
3. 批量幂等、损坏 JSON 防御、AShareCache 释放、单局异常隔离；
4. 交易/选股经验卡闭环（当时环境、三态来源、归档去重、真实区间、选股卡字段）；
5. 标签截断、split 边界与 AI 反算复验；
6. 环境统计 measure 口径与不可卖局汇总。
"""
from __future__ import annotations

import json
import math
import os
import random
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from ashare import backtest as BT
from ashare import selection_cards as SCL
from ashare.anonymizer import EpisodeAnonymizer, PromptLeakError, audit_card_payload
from ashare.calendar import date_hm_to_ts
from ashare.selection_cards import SelectionCardStore
from sim import config as SC
from sim.engine import BarDecision, Episode, ZonePlan


# ---------------------------------------------------------------------------
# 通用构造器
# ---------------------------------------------------------------------------

_CFG_KEYS = (
    "WARMUP_BARS", "CONTEXT_BARS", "MAX_BARS", "CARDS_DIR",
    "BASE_TF_SEC", "HIGH_TF_SEC", "BASE_TF_LABEL", "HIGH_TF_LABEL",
    "USE_TICK_FOR_SAME_BAR",
)


def _snapshot_sim_config() -> dict:
    return {k: getattr(SC, k) for k in _CFG_KEYS}


def _weekdays(start_year: int, start_month: int, start_day: int, n: int) -> list[int]:
    import datetime as dt

    cur = dt.date(start_year, start_month, start_day)
    out: list[int] = []
    while len(out) < n:
        if cur.weekday() < 5:
            out.append(cur.year * 10000 + cur.month * 100 + cur.day)
        cur += dt.timedelta(days=1)
    return out


def _make_df60(dates: list[int]) -> pd.DataFrame:
    sessions = [("09:30", "10:30"), ("10:30", "11:30"),
                ("13:00", "14:00"), ("14:00", "15:00")]
    rows = []
    for i, td in enumerate(dates):
        for k, (so, sc) in enumerate(sessions):
            px = 50.0 + 0.1 * (i * 4 + k)
            rows.append({
                "time": date_hm_to_ts(td, so),
                "close_time": date_hm_to_ts(td, sc),
                "trade_date": td,
                "slot": so,
                "rel_label": f"D+{i} {sc}",
                "open": px,
                "high": px + 0.2,
                "low": px - 0.2,
                "close": px + 0.1,
                "volume": 100000.0,
                "atr": 0.5,
                "ema20": px,
            })
    return pd.DataFrame(rows)


def _pool(as_of: int) -> dict:
    return {
        "as_of_date": as_of,
        "market_regime": "震荡偏强",
        "market_summary": {"index_ret_5d": 0.8, "index_ret_20d": 1.2},
        "industry_ranks": [{"name": "银行", "ret_20d": 0.02}],
        "candidates": [{
            "alias": "S01", "code": "600001.SH", "name": "示例股份",
            "sector": "银行", "sector_rank": 1, "sector_ret_20d": 2.0,
            "ret_5d": 1.0, "ret_20d": 2.5, "vol_ratio": 1.2,
            "dist_ema20_atr": 0.3, "avg_amount_yi": 3.2,
            "close_pos_20d": 0.66, "slice_tag": "mid", "selected": False,
        }],
    }


class _StubSelector:
    def select(self, pool, cards_text=""):
        return {
            "select": "S01",
            "regime": "震荡偏强",
            "thesis": "行业顺风且结构紧凑",
            "prompt_audit": {"ok": True, "leaks": []},
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "calls": 1},
            "trace": None,
        }


class _StubDecider:
    last_trace = None
    usage = {"prompt": 0, "completion": 0, "calls": 0}


class _HarnessCache:
    """run_ashare_episode 所需的最小 cache 替身。"""

    def __init__(self, trading_dates: list[int], df60: pd.DataFrame):
        self.tds = list(trading_dates)
        self.df60 = df60
        self.load_calls: list[tuple[int | None, int | None]] = []
        self.closed = False

    def get_trading_dates(self, lo: int, hi: int) -> list[int]:
        return [d for d in self.tds if int(lo) <= int(d) <= int(hi)]

    def load_60m_adjusted(self, code, as_of, start_date=None, end_date=None):
        self.load_calls.append((start_date, end_date))
        return self.df60.copy()

    def load_daily_adjusted(self, code, as_of, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_stock_meta(self):
        return []

    def get_forward_daily_returns(self, code, as_of, horizons):
        return {}

    def get_index_forward_returns_by_dates(self, *args, **kwargs):
        return {}

    def close(self):
        self.closed = True


class _HarnessCase(unittest.TestCase):
    """共享的 run_ashare_episode 集成夹具。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run(
        self,
        *,
        split: str = "train",
        trading_dates: list[int] | None = None,
        df60: pd.DataFrame | None = None,
        episode: Episode | None = None,
        episode_id: str = "ashare_train_0001",
        capture_labels: list[dict] | None = None,
        decider_factory=None,
        selector=None,
        stop_event=None,
        live_cb=None,
    ):
        dates = trading_dates or _weekdays(2023, 11, 1, 40)
        as_of = int(dates[5])
        frame = df60 if df60 is not None else _make_df60(dates)
        cache = _HarnessCache(dates, frame)
        ep_dir = self.tmp_dir / f"episodes_{episode_id}"
        cards_dir = self.tmp_dir / f"cards_{episode_id}"
        sel_dir = self.tmp_dir / f"sel_{episode_id}"

        captured: dict = {}

        def _fake_run_episode(df, decider, ep_id, rng, **kwargs):
            captured["run_cfg"] = kwargs.get("run_cfg")
            captured["decider"] = decider
            captured["df"] = df
            return episode or Episode(
                episode_id=ep_id, start_index=24, real_time_start=0,
                cycle="震荡区间", upper=60.0, lower=40.0, atr=1.0,
                result_R=0.0, outcome="未触发作废",
                gross_R=0.0, cost_R=0.0, net_R=0.0, steps=[],
            )

        real_labels = BT.SLabels.compute_labels

        def _labels(ep, df, **kwargs):
            if capture_labels is not None:
                capture_labels.append(dict(kwargs))
            return real_labels(ep, df, **kwargs)

        status: dict = {}
        factory = decider_factory or (lambda **kwargs: _StubDecider())
        with patch.object(BT, "build_candidate_pool", return_value=_pool(as_of)), \
                patch.object(BT, "run_episode", side_effect=_fake_run_episode), \
                patch.object(BT.SLabels, "compute_labels", side_effect=_labels):
            ep = BT.run_ashare_episode(
                cache,
                as_of,
                split=split,
                episode_id=episode_id,
                selector=selector or _StubSelector(),
                decider_factory=factory,
                rng=random.Random(7),
                sync_fn=None,
                episodes_dir=ep_dir,
                cards_dir=cards_dir,
                selection_cards_dir=sel_dir,
                episodes_csv=ep_dir / "episodes.csv",
                summary_json=ep_dir / "summary.json",
                save_cards_flag=True,
                status_out=status,
                stop_event=stop_event,
                live_cb=live_cb,
            )
        return {
            "ep": ep, "status": status, "cache": cache, "captured": captured,
            "ep_dir": ep_dir, "cards_dir": cards_dir, "sel_dir": sel_dir,
            "as_of": as_of,
        }


class TestNoGlobalConfigPollution(_HarnessCase):
    def test_run_cfg_is_passed_and_sim_config_is_never_mutated(self) -> None:
        before = _snapshot_sim_config()
        out = self._run()
        after = _snapshot_sim_config()

        self.assertIsNotNone(out["ep"])
        self.assertEqual(before, after)
        # 显式 run_cfg：预热/上下文被 start_index 截断，周期与 tick 规则固定。
        run_cfg = out["captured"]["run_cfg"]
        self.assertIsInstance(run_cfg, dict)
        self.assertEqual(
            set(run_cfg),
            {
                "warmup_bars", "context_bars", "max_bars",
                "use_tick_for_same_bar", "base_tf_sec", "high_tf_sec",
                "base_tf_label", "high_tf_label",
            },
        )
        # as_of=dates[5] -> 第一根待决策 K 线下标为 24（每日 4 根）。
        self.assertEqual(run_cfg["warmup_bars"], min(BT.WARMUP_BARS, 24))
        self.assertEqual(run_cfg["context_bars"], min(BT.CONTEXT_BARS, 24))
        self.assertEqual(run_cfg["max_bars"], BT.MAX_BARS)
        self.assertFalse(run_cfg["use_tick_for_same_bar"])
        self.assertEqual(run_cfg["base_tf_sec"], 3600)
        self.assertEqual(run_cfg["high_tf_sec"], 86400)
        self.assertEqual(run_cfg["base_tf_label"], "60m")
        self.assertEqual(run_cfg["high_tf_label"], "1d")

    def test_custom_cards_dir_never_leaks_into_sim_config(self) -> None:
        original = SC.CARDS_DIR
        out = self._run(episode_id="ashare_train_cfg2")
        self.assertIsNotNone(out["ep"])
        self.assertEqual(SC.CARDS_DIR, original)
        self.assertNotEqual(Path(SC.CARDS_DIR), out["cards_dir"])


class TestEpisodeLabelBoundary(_HarnessCase):
    def test_run_ashare_episode_passes_end_bar_index_into_labels(self) -> None:
        ep = Episode(
            episode_id="ashare_train_labelcap", start_index=20,
            real_time_start=0, cycle="震荡区间", upper=60.0, lower=40.0,
            atr=1.0, result_R=0.0, outcome="未触发作废",
            gross_R=0.0, cost_R=0.0, net_R=0.0,
            steps=[
                {"bar_index": 21, "decision": {"action": "hold"}},
                {"bar_index": 24, "decision": {"action": "hold"}},
            ],
        )
        captured: list[dict] = []
        out = self._run(
            episode=ep, episode_id="ashare_train_labelcap",
            capture_labels=captured,
        )
        self.assertIsNotNone(out["ep"])
        self.assertTrue(captured)
        self.assertEqual(captured[-1].get("max_bar_index"), 24)

        raw = (out["ep_dir"] / "ashare_train_labelcap.json").read_text(encoding="utf-8")
        self.assertNotIn("NaN", raw)
        loaded = json.loads(raw)
        self.assertEqual(loaded["episode_id"], "ashare_train_labelcap")
        self.assertEqual(
            [p.name for p in out["ep_dir"].iterdir() if p.name.endswith(".tmp")],
            [],
        )


class TestJsonSafetyAndAtomicWrites(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_json_safe_recursively_nullifies_non_finite_floats(self) -> None:
        payload = {
            "nan": float("nan"),
            "inf": float("inf"),
            "-inf": float("-inf"),
            "finite": 1.25,
            "int": 3,
            "bool": True,
            "none": None,
            "nested": [
                float("nan"),
                {"x": float("inf"), "ok": 0.5},
                np.float64("nan"),
            ],
            "np_int": np.int64(9),
        }
        out = BT._json_safe(payload)
        self.assertIsNone(out["nan"])
        self.assertIsNone(out["inf"])
        self.assertIsNone(out["-inf"])
        self.assertEqual(out["finite"], 1.25)
        self.assertEqual(out["int"], 3)
        self.assertIs(out["bool"], True)
        self.assertIsNone(out["none"])
        self.assertIsNone(out["nested"][0])
        self.assertIsNone(out["nested"][1]["x"])
        self.assertEqual(out["nested"][1]["ok"], 0.5)
        self.assertIsNone(out["nested"][2])
        self.assertEqual(out["np_int"], 9)
        # 清洗后的对象必须能被严格 JSON 序列化。
        json.dumps(out, allow_nan=False)

    def test_atomic_json_write_uses_unique_tmp_and_fsync(self) -> None:
        path = self.tmp_dir / "eps" / "ep1.json"
        BT._atomic_write_json(path, {"a": float("nan"), "b": [float("inf"), 1.0]})
        text = path.read_text(encoding="utf-8")
        self.assertNotIn("NaN", text)
        self.assertNotIn("Infinity", text)
        data = json.loads(text)
        self.assertIsNone(data["a"])
        self.assertIsNone(data["b"][0])
        self.assertEqual(data["b"][1], 1.0)
        leftovers = [
            p.name for p in path.parent.iterdir()
            if p.name != path.name
        ]
        self.assertEqual(leftovers, [], msg=f"临时文件未清理: {leftovers}")

        # 序列化失败时原文件必须原样保留（绝不写半截）。
        with self.assertRaises(TypeError):
            BT._atomic_write_json(path, {"bad": object()})
        self.assertEqual(path.read_text(encoding="utf-8"), text)

    def test_episode_json_on_disk_is_strict_json(self) -> None:
        path = self.tmp_dir / "ep2.json"
        BT._atomic_write_json(path, {"net_R": float("nan"), "meta": {"x": float("inf")}})
        raw = path.read_text(encoding="utf-8")
        self.assertNotIn("NaN", raw)
        loaded = json.loads(raw)
        self.assertIsNone(loaded["net_R"])
        self.assertIsNone(loaded["meta"]["x"])


class TestReasonSanitizationNoPriceLeak(unittest.TestCase):
    """P0-1：理由里的改价必须只保留缩放后价位，绝不泄露原始绝对价格。"""

    def setUp(self) -> None:
        # anchor=25 -> scale=4：29.00/29.25 缩放后是 116.00/117.00，
        # 与原始价格没有数字重合，能直接抓出“原价被拼回字符串”的回归。
        self.anon = EpisodeAnonymizer(
            alias="S01",
            sector_name="银行",
            real_code="600001.SH",
            real_name="示例股份",
            anchor_close=25.0,
            anchor_trade_date=20240102,
        )

    def test_single_price_reason_never_keeps_raw_new_price(self) -> None:
        out = BT._sanitize_ashare_reason("TP2 29.00 → 29.25 上移", self.anon)
        self.assertEqual(out, "TP2 116.00 → 117.00 上移")
        self.assertNotIn("29.25", out)
        self.assertNotIn("29.00", out)

    def test_dual_price_reason_scales_both_legs_without_raw_leak(self) -> None:
        out = BT._sanitize_ashare_reason(
            "TP1 29.00 -> 29.25；TP2 30.00 -> 30.25", self.anon,
        )
        self.assertIn("TP1 116.00 → 117.00", out)
        self.assertIn("TP2 120.00 → 121.00", out)
        for raw in ("29.00", "29.25", "30.00", "30.25"):
            self.assertNotIn(raw, out, f"原始绝对价格 {raw} 泄露: {out}")

    def test_rendered_card_contains_zero_raw_prices(self) -> None:
        reason = BT._sanitize_ashare_reason("TP2 29.00 → 29.25 上移", self.anon)
        card = {
            "cycle": "上涨通道",
            "decision": {
                "action": "modify", "side": "buy",
                "entry": 116.0, "sl": 112.0, "tp1": 117.0, "tp2": 121.0,
            },
            "reason": reason,
            "result": {"outcome": "调整", "R": 0.0},
        }
        rendered = BT._render_single_trading_card(card, 1)
        self.assertIn("当时的想法: TP2 116.00 → 117.00 上移", rendered)
        for raw in ("29.00", "29.25"):
            self.assertNotIn(raw, rendered)
        self.assertEqual(audit_card_payload(card, rendered), [])


class TestSelectionCardStrictJson(unittest.TestCase):
    """P2-selection-cards-json：唯一临时文件 + NaN/Inf 清洗 + 严格 JSON。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_write_file_uses_unique_tmp_and_nulls_non_finite(self) -> None:
        store = SelectionCardStore(self.tmp_dir)
        path = self.tmp_dir / "上涨通道.jsonl"
        cards = [{
            "card_id": "c1",
            "credit_R": float("nan"),
            "features": {"sector_ret_20d": float("inf")},
        }]
        captured: dict = {}
        real_replace = os.replace

        def _replace(src, dst):
            captured["src"] = Path(src)
            return real_replace(src, dst)

        with patch.object(SCL.os, "replace", side_effect=_replace):
            store._write_file(path, cards)

        tmp_name = captured["src"].name
        # 唯一后缀：.{name}.{pid}.{uuid32}.tmp，并发写不会互相覆盖。
        self.assertIn(f".{path.name}.{os.getpid()}.", tmp_name)
        self.assertTrue(tmp_name.endswith(".tmp"))
        self.assertEqual(len(tmp_name.split(".")[-2]), 32)
        self.assertFalse(captured["src"].exists())
        self.assertEqual(
            [p.name for p in self.tmp_dir.iterdir() if p.name.endswith(".tmp")], [],
        )

        raw = path.read_text(encoding="utf-8")
        self.assertNotIn("NaN", raw)
        self.assertNotIn("Infinity", raw)
        loaded = json.loads(raw.splitlines()[0], parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        self.assertIsNone(loaded["credit_R"])
        self.assertIsNone(loaded["features"]["sector_ret_20d"])

    def test_append_jsonl_cleans_nan_for_archive_and_logs(self) -> None:
        path = self.tmp_dir / "compressed_out" / "上涨通道.jsonl"
        SCL._append_jsonl(path, [{
            "card_id": "c2",
            "credit_R": float("-inf"),
            "log": {"r": float("nan"), "ok": 1.5},
        }])
        raw = path.read_text(encoding="utf-8")
        self.assertNotIn("NaN", raw)
        self.assertNotIn("Infinity", raw)
        loaded = json.loads(
            raw.splitlines()[0],
            parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)),
        )
        self.assertIsNone(loaded["credit_R"])
        self.assertIsNone(loaded["log"]["r"])
        self.assertEqual(loaded["log"]["ok"], 1.5)


class TestBatchIdempotencyAndResourceRelease(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp_dir = Path(self._tmp.name)
        self.dates = _weekdays(2023, 1, 2, 100)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _completed_episode(self, as_of: int, decider: str = "dummy") -> dict:
        return {
            "episode_id": "ashare_train_0099",
            "outcome": "止盈",
            "net_R": 0.5,
            "steps": [],
            "meta": {
                "ashare": True, "split": "train", "decider": decider,
                "as_of_date": as_of,
            },
        }

    def test_skips_valid_completed_as_of_and_ignores_corrupt_json(self) -> None:
        ep_dir = self.tmp_dir / "episodes"
        ep_dir.mkdir()
        (ep_dir / "ashare_train_0099.json").write_text(
            json.dumps(self._completed_episode(self.dates[20])),
            encoding="utf-8",
        )
        # 半截损坏 JSON：绝不能算已完成。
        (ep_dir / "ashare_train_0098.json").write_text(
            '{"meta": {"split": "train", "decider": "dummy", "as_of_date": ',
            encoding="utf-8",
        )

        class _SeqRandom:
            def __init__(self, seed=None):
                self.i = 0

            def choice(self, seq):
                val = seq[min(self.i, len(seq) - 1)]
                self.i += 1
                return val

        run_calls: list[int] = []

        def _fake_ep(cache, as_of, **kwargs):
            run_calls.append(int(as_of))
            status = kwargs.get("status_out")
            if status is not None:
                status["status"] = "completed"
            return {
                "episode_id": kwargs["episode_id"], "outcome": "止盈",
                "net_R": 0.5, "cycle": "震荡区间", "steps": [],
                "meta": {
                    "ashare": True, "split": kwargs["split"],
                    "decider": kwargs["decider_name"], "as_of_date": int(as_of),
                },
            }

        cache = _HarnessCache(self.dates, _make_df60(self.dates))

        with patch.object(BT, "AShareCache", return_value=cache), \
                patch.object(BT, "EPISODES_DIR", ep_dir), \
                patch.object(BT, "update_summary_json", return_value={}), \
                patch.object(BT.random, "Random", _SeqRandom), \
                patch.object(BT, "run_ashare_episode", side_effect=_fake_ep):
            res = BT.run_backtest_batch("train", 1, "dummy", seed=42, no_sync=True)

        # dates[20] 已完成 -> 跳过；dates[21] 的损坏文件不算完成 -> 正常跑。
        self.assertEqual(run_calls, [self.dates[21]])
        self.assertEqual(res["completed"], 1)
        self.assertEqual(res["already_completed"], 1)
        self.assertEqual(res["attempted"], 2)
        self.assertEqual(res["errors"], 0)
        self.assertTrue(cache.closed)

    def test_cache_is_closed_even_when_batch_raises(self) -> None:
        class _EmptyCache:
            def __init__(self, db):
                self.closed = False

            def get_trading_dates(self, lo, hi):
                return []

            def close(self):
                self.closed = True

        cache = _EmptyCache("x")
        with patch.object(BT, "AShareCache", return_value=cache):
            with self.assertRaises(RuntimeError):
                BT.run_backtest_batch("train", 1, "dummy", no_sync=True)
        self.assertTrue(cache.closed)

    def test_episode_errors_are_counted_and_do_not_stop_batch(self) -> None:
        ep_dir = self.tmp_dir / "episodes_errors"
        ep_dir.mkdir()

        class _SeqRandom:
            def __init__(self, seed=None):
                self.i = 0

            def choice(self, seq):
                val = seq[min(self.i, len(seq) - 1)]
                self.i += 1
                return val

        calls: list[int] = []

        def _fake_ep(cache, as_of, **kwargs):
            calls.append(int(as_of))
            status = kwargs.get("status_out")
            if len(calls) == 1:
                status["status"] = "error"
                status["errors"] = 1
                return None
            status["status"] = "completed"
            return {
                "episode_id": kwargs["episode_id"], "outcome": "止盈",
                "net_R": 1.0, "cycle": "震荡区间", "steps": [],
                "meta": {
                    "ashare": True, "split": "train", "decider": "dummy",
                    "as_of_date": int(as_of),
                },
            }

        cache = _HarnessCache(self.dates, _make_df60(self.dates))
        with patch.object(BT, "AShareCache", return_value=cache), \
                patch.object(BT, "EPISODES_DIR", ep_dir), \
                patch.object(BT, "update_summary_json", return_value={}), \
                patch.object(BT.random, "Random", _SeqRandom), \
                patch.object(BT, "run_ashare_episode", side_effect=_fake_ep):
            res = BT.run_backtest_batch("train", 2, "dummy", no_sync=True)
        # 第一局报错被计入 errors，批量继续直到凑满 2 局。
        self.assertEqual(res["completed"], 2)
        self.assertEqual(res["errors"], 1)
        self.assertEqual(res["skipped"], 0)
        self.assertEqual(len(calls), 3)

    def test_fixed_rng_never_replays_same_as_of_cross_section(self) -> None:
        """P1-2：固定 rng 恒返回同一日期时，同一批内绝不生成重复截面。"""
        ep_dir = self.tmp_dir / "episodes_fixed_rng"
        ep_dir.mkdir()

        class _FixedRandom:
            def __init__(self, seed=None):
                pass

            def choice(self, seq):
                return seq[0]

        run_calls: list[int] = []

        def _fake_ep(cache, as_of, **kwargs):
            run_calls.append(int(as_of))
            status = kwargs.get("status_out")
            if status is not None:
                status["status"] = "completed"
            return {
                "episode_id": kwargs["episode_id"], "outcome": "止盈",
                "net_R": 0.5, "cycle": "震荡区间", "steps": [],
                "meta": {
                    "ashare": True, "split": kwargs["split"],
                    "decider": kwargs["decider_name"], "as_of_date": int(as_of),
                },
            }

        cache = _HarnessCache(self.dates, _make_df60(self.dates))
        with patch.object(BT, "AShareCache", return_value=cache), \
                patch.object(BT, "EPISODES_DIR", ep_dir), \
                patch.object(BT, "update_summary_json", return_value={}), \
                patch.object(BT.random, "Random", _FixedRandom), \
                patch.object(BT, "run_ashare_episode", side_effect=_fake_ep):
            res = BT.run_backtest_batch("train", 2, "dummy", seed=7, no_sync=True)

        # 只消费一次该截面；后续重复抽中会被 completed_keys 直接跳过。
        self.assertEqual(run_calls, [self.dates[20]])
        self.assertEqual(res["completed"], 1)
        self.assertGreaterEqual(res["already_completed"], 1)
        as_ofs = [ep["meta"]["as_of_date"] for ep in res["episodes"]]
        self.assertEqual(as_ofs, [self.dates[20]])
        self.assertEqual(len(as_ofs), len(set(as_ofs)))


class TestEpisodeExceptionIsolation(_HarnessCase):
    def _call(self, exc):
        cache = _HarnessCache(_weekdays(2023, 11, 1, 40), _make_df60(_weekdays(2023, 11, 1, 40)))
        status: dict = {}
        ep_dir = self.tmp_dir / "iso_eps"
        with patch.object(BT, "build_candidate_pool", side_effect=exc), \
                patch.object(BT, "update_summary_json") as summary_mock:
            result = BT.run_ashare_episode(
                cache, 20240108, split="train", episode_id="iso_ep",
                selector=_StubSelector(),
                decider_factory=lambda **kwargs: _StubDecider(),
                rng=random.Random(1), sync_fn=None,
                episodes_dir=ep_dir,
                cards_dir=self.tmp_dir / "iso_cards",
                selection_cards_dir=self.tmp_dir / "iso_sel",
                episodes_csv=ep_dir / "episodes.csv",
                summary_json=ep_dir / "summary.json",
                status_out=status,
            )
        return result, status, summary_mock

    def test_generic_exception_is_logged_counted_and_swallowed(self) -> None:
        with self.assertLogs("ashare.backtest", level="ERROR") as logs:
            result, status, summary_mock = self._call(RuntimeError("boom"))
        self.assertIsNone(result)
        self.assertEqual(status.get("status"), "error")
        self.assertEqual(status.get("errors"), 1)
        self.assertIn("boom", status.get("error", ""))
        summary_mock.assert_not_called()
        self.assertTrue(any("boom" in line for line in logs.output))

    def test_interrupted_error_is_re_raised_untouched(self) -> None:
        with self.assertRaises(InterruptedError):
            self._call(InterruptedError("stop"))


class TestDeciderAuditScope(_HarnessCase):
    """P1-8：出站审计黑名单必须覆盖全市场股票名，而不只是候选池。"""

    def test_wrapper_rejects_off_pool_real_name_from_selection_thesis(self) -> None:
        class _AuditDecider(_StubDecider):
            def pre_call_audit(self, phase, system, user):
                return None

        with patch.object(
            BT, "_load_known_stock_identities",
            return_value=([], ["贵州茅台"]),
        ):
            out = self._run(
                episode_id="ashare_train_audit_scope",
                decider_factory=lambda **kwargs: _AuditDecider(),
            )

        self.assertIsNotNone(out["ep"])
        # guarded_decider.inner 就是 AnonymizedDeciderWrapper。
        wrapper = out["captured"]["decider"].inner
        self.assertIn("贵州茅台", wrapper.forbidden_names)
        # 池外真实股票名经 thesis/sector_context_text 进入提示词时，必须在
        # 出站调用前被 _pre_call_audit 拦截（而不是等到事后 trace 审计）。
        with self.assertRaises(PromptLeakError):
            wrapper._pre_call_audit("plan", "", "选股逻辑摘要：贵州茅台")


class TestRuntimeDirectoryDefaults(_HarnessCase):
    """默认目录必须在调用时解析，运行时 patch 模块目录绝不影响生产路径。"""

    def test_run_ashare_episode_defaults_resolve_patched_module_dirs(self) -> None:
        dates = _weekdays(2023, 11, 1, 40)
        as_of = int(dates[5])
        cache = _HarnessCache(dates, _make_df60(dates))
        ep_dir = self.tmp_dir / "rt_episodes"
        cards_dir = self.tmp_dir / "rt_cards"
        sel_dir = self.tmp_dir / "rt_selection"
        production_ep_dir = BT.EPISODES_DIR
        self.assertNotEqual(production_ep_dir, ep_dir)

        def _fake_run_episode(df, decider, ep_id, rng, **kwargs):
            return Episode(
                episode_id=ep_id, start_index=24, real_time_start=0,
                cycle="震荡区间", upper=60.0, lower=40.0, atr=1.0,
                result_R=0.0, outcome="未触发作废",
                gross_R=0.0, cost_R=0.0, net_R=0.0, steps=[],
            )

        with patch.object(BT, "build_candidate_pool", return_value=_pool(as_of)), \
                patch.object(BT, "run_episode", side_effect=_fake_run_episode), \
                patch.object(BT, "EPISODES_DIR", ep_dir), \
                patch.object(BT, "CARDS_DIR", cards_dir), \
                patch.object(BT, "SELECTION_CARDS_DIR", sel_dir), \
                patch.object(BT, "EPISODES_CSV", ep_dir / "episodes.csv"), \
                patch.object(BT, "SUMMARY_JSON", ep_dir / "summary.json"):
            ep = BT.run_ashare_episode(
                cache, as_of, split="train", episode_id="ashare_train_rtdirs",
                selector=_StubSelector(),
                decider_factory=lambda **kwargs: _StubDecider(),
                rng=random.Random(7), sync_fn=None,
                save_cards_flag=True,
            )

        self.assertIsNotNone(ep)
        self.assertTrue((ep_dir / "ashare_train_rtdirs.json").exists())
        self.assertTrue((ep_dir / "summary.json").exists())
        # 生产默认目录绝不能被本局写入。
        self.assertFalse((production_ep_dir / "ashare_train_rtdirs.json").exists())


class TestTradingCardEnvironmentAndSourceIsolation(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    @staticmethod
    def _card(card_id: str, *, source: str | None = None, credit: float = 0.5,
              ctx: dict | None = None, reason: str | None = None) -> dict:
        card = {
            "card_id": card_id,
            "cycle": "上涨通道",
            "fmt": 4,
            "split": "train",
            "credit_R": credit,
            "available_at": 20240110,
            "meta": {
                "split": "train", "as_of_date": 20240102,
                "end_trade_date": 20240110, "available_at": 20240110,
            },
            "decision": {
                "action": "place_stop", "side": "buy", "entry": 100.0,
                "sl": 97.0, "tp1": 104.0, "tp2": 108.0,
            },
            "result": {"outcome": "止盈", "R": 0.5},
            "reason": reason or f"案例{card_id}",
            "after": "第3根成交@100.00",
        }
        if source is not None:
            card["source"] = source
            card["meta"]["source"] = source
        if ctx is not None:
            card["ashare_context"] = ctx
        return card

    @staticmethod
    def _write(path: Path, cards: list[dict]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "\n".join(json.dumps(c, ensure_ascii=False) for c in cards) + "\n",
            encoding="utf-8",
        )

    @staticmethod
    def _read(path: Path) -> list[dict]:
        if not path.exists():
            return []
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def test_environment_line_sits_after_title_and_is_audited(self) -> None:
        ctx = {
            "market_regime": "震荡偏强",
            "daily_trend": "up",
            "zone_pos": 0.42,
            "vol_ratio": 1.2345,
            "session_slot": "14:00",
            "t1_locked": False,
            "has_position": True,
            "sector_rank_bucket": "top",
            "unknown_secret": "不应出现",
        }
        card = self._card("env1", ctx=ctx)
        rendered = BT._render_single_trading_card(card, 1)
        lines = rendered.splitlines()
        self.assertTrue(lines[0].startswith("[交易例1"))
        self.assertTrue(lines[1].startswith("当时环境: "))
        self.assertIn("market_regime=震荡偏强", lines[1])
        self.assertIn("daily_trend=up", lines[1])
        self.assertIn("zone_pos=0.42", lines[1])
        self.assertIn("vol_ratio=1.2345", lines[1])
        self.assertIn("session_slot=14:00", lines[1])
        self.assertIn("t1_locked=false", lines[1])
        self.assertIn("has_position=true", lines[1])
        self.assertIn("sector_rank_bucket=top", lines[1])
        self.assertNotIn("unknown_secret", rendered)
        # 环境行随渲染文本一起进入泄露审计（且本例无泄露）。
        self.assertEqual(audit_card_payload(card, rendered), [])

        no_ctx = self._card("env2")
        self.assertNotIn("当时环境", BT._render_single_trading_card(no_ctx, 1))

    def test_environment_text_participates_in_leak_audit(self) -> None:
        card = self._card(
            "env_leak", ctx={"market_regime": "示例股份走强", "daily_trend": "up"},
        )
        rendered = BT._render_single_trading_card(card, 1)
        violations = audit_card_payload(
            card, rendered, forbidden_names=["示例股份"],
        )
        self.assertTrue(violations)
        # 写卡路径必须同样拦截：环境文本泄露股票名 -> 一张都不落盘。
        cards_dir = self.tmp_dir / "env_leak_cards"
        saved = BT._save_ashare_trading_cards(
            [card], cards_dir, forbidden_names=["示例股份"],
        )
        self.assertEqual(saved, 0)
        self.assertFalse((cards_dir / "上涨通道.jsonl").exists())

    def test_three_state_source_isolation_for_retrieval(self) -> None:
        cards_dir = self.tmp_dir / "src_cards"
        self._write(cards_dir / "上涨通道.jsonl", [
            self._card("ai_card", source="ai", reason="AI来源案例"),
            self._card("dummy_card", source="dummy", reason="Dummy来源案例"),
            self._card("legacy_card", reason="旧来源案例"),
        ])

        ai_text = BT._pick_ashare_trading_cards_text(
            "上涨通道", 20240120, cards_dir, source_filter="ai",
        )
        self.assertIn("AI来源案例", ai_text)
        self.assertNotIn("Dummy来源案例", ai_text)

        ai_strict = BT._pick_ashare_trading_cards_text(
            "上涨通道", 20240120, cards_dir, source_filter="ai", allow_legacy=False,
        )
        self.assertIn("AI来源案例", ai_strict)
        self.assertNotIn("旧来源案例", ai_strict)

        dummy_text = BT._pick_ashare_trading_cards_text(
            "上涨通道", 20240120, cards_dir, source_filter="dummy",
        )
        self.assertIn("Dummy来源案例", dummy_text)
        self.assertNotIn("AI来源案例", dummy_text)
        # 空来源/legacy 在 dummy 模式默认拒绝。
        self.assertNotIn("旧来源案例", dummy_text)

        dummy_legacy = BT._pick_ashare_trading_cards_text(
            "上涨通道", 20240120, cards_dir, source_filter="dummy", allow_legacy=True,
        )
        self.assertIn("Dummy来源案例", dummy_legacy)
        self.assertIn("旧来源案例", dummy_legacy)
        self.assertNotIn("AI来源案例", dummy_legacy)

    def test_compression_eligibility_source_isolation(self) -> None:
        legacy = self._card("legacy")
        ai = self._card("ai", source="ai")
        dummy = self._card("dummy", source="dummy")

        self.assertTrue(BT._ashare_card_compress_eligible(
            legacy, source_filter="ai",
        ))
        self.assertFalse(BT._ashare_card_compress_eligible(
            legacy, source_filter="ai", allow_legacy=False,
        ))
        self.assertFalse(BT._ashare_card_compress_eligible(
            legacy, source_filter="dummy",
        ))
        self.assertTrue(BT._ashare_card_compress_eligible(
            legacy, source_filter="dummy", allow_legacy=True,
        ))
        self.assertFalse(BT._ashare_card_compress_eligible(
            dummy, source_filter="ai",
        ))
        self.assertTrue(BT._ashare_card_compress_eligible(
            ai, source_filter="ai",
        ))

    def test_archived_ids_are_filtered_from_active_cards(self) -> None:
        cards_dir = self.tmp_dir / "arch_filter"
        archived = self._card("archived_card", reason="已归档案例")
        self._write(cards_dir / "compressed_out" / "上涨通道.jsonl", [archived])
        # 崩溃残影：归档卡又出现在活跃文件里。
        self._write(cards_dir / "上涨通道.jsonl", [
            archived, self._card("active_card", reason="活跃案例"),
        ])

        text = BT._pick_ashare_trading_cards_text("上涨通道", 20240120, cards_dir)
        self.assertNotIn("已归档案例", text)
        self.assertIn("活跃案例", text)

        res = BT.maybe_compress_ashare_cards(
            "上涨通道", cards_dir, trigger=2, keep=1,
        )
        # 活跃池里其实只剩 1 张 -> 不触发压缩，但归档残影不得复活。
        self.assertFalse(res["compressed"])
        active_ids = {c["card_id"] for c in self._read(cards_dir / "上涨通道.jsonl")}
        self.assertEqual(active_ids, {"active_card"})

    def test_archive_append_dedupes_by_card_id_and_fsyncs(self) -> None:
        cards_dir = self.tmp_dir / "arch_dedup"
        keep = self._card("keep", credit=0.9)
        drop = self._card("drop", credit=0.1)
        self._write(cards_dir / "compressed_out" / "上涨通道.jsonl", [drop])

        # 模拟“活跃文件读取漏掉归档过滤”的崩溃场景：池子里同时有 keep/drop。
        with patch.object(BT, "_load_active_trading_cards", return_value=[keep, drop]):
            res = BT.maybe_compress_ashare_cards(
                "上涨通道", cards_dir, trigger=2, keep=1,
            )
        self.assertTrue(res["compressed"])
        self.assertEqual(res["dropped"], 0)   # drop 已归档，不重复追加
        archived = self._read(cards_dir / "compressed_out" / "上涨通道.jsonl")
        self.assertEqual([c["card_id"] for c in archived], ["drop"])
        active = self._read(cards_dir / "上涨通道.jsonl")
        self.assertEqual([c["card_id"] for c in active], ["keep"])

    def test_card_zone_prefers_real_plan_over_rolling_high_low(self) -> None:
        win = pd.DataFrame({
            "high": [101.0, 102.0, 103.0],
            "low": [90.0, 91.0, 92.0],
        })
        plan = ZonePlan(cycle="上涨通道", upper=120.0, lower=80.0)
        self.assertEqual(BT._card_zone(plan, win), {"upper": 120.0, "lower": 80.0})
        # 非法区间（upper<=lower / 非有限）才回退到 20 根滚动高低点。
        self.assertEqual(
            BT._card_zone(ZonePlan(cycle="x", upper=80.0, lower=120.0), win),
            {"upper": 103.0, "lower": 90.0},
        )
        self.assertEqual(
            BT._card_zone(
                ZonePlan(cycle="x", upper=float("nan"), lower=80.0), win,
            ),
            {"upper": 103.0, "lower": 90.0},
        )
        self.assertEqual(
            BT._card_zone(None, win), {"upper": 103.0, "lower": 90.0},
        )
        self.assertIsNone(BT._card_zone(None, None))

    def test_plan_trace_capture_keeps_latest_real_plan(self) -> None:
        class _PlanningDecider:
            def __init__(self):
                self.last_trace = None
                self.plans = [
                    ZonePlan(cycle="上涨通道", upper=110.0, lower=90.0),
                    ZonePlan(cycle="上涨通道", upper=120.0, lower=95.0),
                ]

            def plan(self, warmup):
                self.last_trace = {"phase": "plan", "user": f"w{warmup}"}
                return self.plans.pop(0)

        decider = _PlanningDecider()
        holder: dict = {}
        BT._install_plan_trace_capture(decider, holder)
        first = decider.plan(1)
        self.assertIs(holder["plan"], first)
        second = decider.plan(2)
        self.assertIs(holder["plan"], second)
        self.assertEqual(holder["initial"]["user"], "w1")
        self.assertEqual([t["user"] for t in holder["rezones"]], ["w2"])

    def test_saved_rezone_traces_get_causal_bar_index(self) -> None:
        ep = {
            "steps": [
                {"event": "init_zone", "bar_index": 5},
                {"bar_index": 6, "decision": {"action": "hold"}},
                {"event": "rezone", "bar_index": 9},
                {"event": "rezone", "bar_index": 12},
            ],
            "meta": {"rezone_traces": [{"user": "reached"}, {"user": "future"}]},
        }
        BT._attach_rezone_trace_bar_indices(ep)
        traces = ep["meta"]["rezone_traces"]
        self.assertEqual([t["bar_index"] for t in traces], [9, 12])
        # 当前棒 10：已到达的历史 trace 可见，未来 trace 必须隐藏。
        current_bar = 10
        visible = [t["user"] for t in traces if t["bar_index"] <= current_bar]
        hidden = [t["user"] for t in traces if t["bar_index"] > current_bar]
        self.assertEqual(visible, ["reached"])
        self.assertEqual(hidden, ["future"])

        # 没有对应 rezone 步的旧 trace 保持缺省 bar_index，前端 fail-closed 隐藏。
        legacy = {"steps": [{"bar_index": 3}], "meta": {"rezone_traces": [{"user": "old"}]}}
        BT._attach_rezone_trace_bar_indices(legacy)
        self.assertNotIn("bar_index", legacy["meta"]["rezone_traces"][0])


class TestCardLoopAlignment(_HarnessCase):
    def test_selection_card_persists_sector_and_market_fields(self) -> None:
        out = self._run(episode_id="ashare_train_selalign")
        self.assertIsNotNone(out["ep"])
        cards = SelectionCardStore(out["sel_dir"]).load_cards()
        self.assertEqual(len(cards), 1)
        card = cards[0]
        feats = card.get("features") or {}
        self.assertEqual(feats.get("sector"), "银行")
        self.assertEqual(feats.get("sector_rank"), 1)
        self.assertEqual(feats.get("sector_total"), 1)
        self.assertEqual(feats.get("sector_ret_20d"), 2.0)
        self.assertEqual(card.get("sector_rank"), 1)
        self.assertEqual(card.get("sector_total"), 1)
        self.assertEqual(card.get("sector_ret_20d"), 2.0)
        self.assertEqual(card.get("market_summary"), {"index_ret_5d": 0.8, "index_ret_20d": 1.2})

    def test_saved_episode_rezone_traces_are_causally_indexed(self) -> None:
        ep = Episode(
            episode_id="ashare_train_rezone", start_index=20,
            real_time_start=0, cycle="震荡区间", upper=60.0, lower=40.0,
            atr=1.0, result_R=0.0, outcome="未触发作废",
            gross_R=0.0, cost_R=0.0, net_R=0.0,
            steps=[
                {"event": "init_zone", "bar_index": 20},
                {"event": "rezone", "bar_index": 23},
                {"event": "rezone", "bar_index": 27},
            ],
        )

        def _seed_traces(inner, holder):
            holder["initial"] = {"user": "initial"}
            holder["rezones"] = [{"user": "reached"}, {"user": "future"}]

        with patch.object(BT, "_install_plan_trace_capture", side_effect=_seed_traces):
            out = self._run(episode=ep, episode_id="ashare_train_rezone")
        loaded = json.loads(
            (out["ep_dir"] / "ashare_train_rezone.json").read_text(encoding="utf-8")
        )
        traces = loaded["meta"]["rezone_traces"]
        self.assertEqual([t["bar_index"] for t in traces], [23, 27])


class TestLabelTruncationAndSplitBounds(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_episode_labels_are_truncated_to_end_bar_index(self) -> None:
        from sim import labels as SLabels

        dates = _weekdays(2023, 11, 1, 15)
        df = _make_df60(dates)
        fill_bar = 10
        ep = {
            "episode_id": "lab_cap",
            "start_index": 4,
            "outcome": "止盈",
            "net_R": 1.0,
            "steps": [
                {"bar_index": 5, "decision": {
                    "action": "place_stop", "side": "buy",
                    "entry": float(df["close"].iloc[5]),
                    "sl": float(df["close"].iloc[5]) - 1.0,
                    "tp1": float(df["close"].iloc[5]) + 2.0,
                    "tp2": float(df["close"].iloc[5]) + 3.0,
                }},
                {"bar_index": fill_bar, "decision": {"action": "filled"},
                 "position": {
                     "side": "buy", "entry": float(df["close"].iloc[fill_bar]),
                     "sl": float(df["close"].iloc[fill_bar]) - 1.0,
                     "tp1": float(df["close"].iloc[fill_bar]) + 2.0,
                     "tp2": float(df["close"].iloc[fill_bar]) + 3.0,
                     "initial_risk": 1.0,
                     "entry_trade_date": int(df["trade_date"].iloc[fill_bar]),
                 }},
                {"event": "rezone", "bar_index": fill_bar + 1},
            ],
            "meta": {"ashare": True, "split": "train"},
        }
        # 全量数据能走到 len(df)-1，但卡片口径必须只到 fill_bar。
        labels = SLabels.compute_labels(ep, df, max_bar_index=fill_bar + 2)
        self.assertTrue(labels)
        self.assertEqual(labels["end_bar"], fill_bar + 2)
        self.assertLess(labels["end_bar"], len(df) - 1)

    def test_compute_forward_eval_truncates_horizons_past_split_end(self) -> None:
        class _FwdCache:
            def get_forward_daily_returns(self, code, as_of, horizons):
                return {
                    "ret_5d": 0.01, "date_5d": 20240110,
                    "ret_10d": 0.02, "date_10d": 20240120,
                    "ret_20d": 0.03, "date_20d": 20240210,
                    "max_maturity_date": 20240210,
                }

            def get_index_forward_returns_by_dates(self, code, as_of, targets):
                return {int(h): 0.005 for h in targets}

        ev = BT._compute_forward_eval(
            _FwdCache(), "600001.SH", 20240102, split_end=20240115,
        )
        self.assertEqual(ev["date_5d"], 20240110)
        self.assertIsNotNone(ev["stock_5d"])
        self.assertIsNotNone(ev["excess_5d"])
        for h in (10, 20):
            self.assertIsNone(ev[f"date_{h}d"])
            self.assertIsNone(ev[f"stock_{h}d"])
            self.assertIsNone(ev[f"bench_{h}d"])
            self.assertIsNone(ev[f"excess_{h}d"])
        self.assertEqual(ev["max_maturity_date"], 20240110)

    def test_test_split_price_path_is_truncated_at_test_end(self) -> None:
        dates = _weekdays(2025, 1, 2, 10)
        df = _make_df60(dates)
        # 交易日历故意包含越过 TEST_END 的未来日期。
        cache = _HarnessCache(dates + [20270104, 20270105], df)
        ep = Episode(
            episode_id="ashare_test_trunc", start_index=20, real_time_start=0,
            cycle="震荡区间", upper=60.0, lower=40.0, atr=1.0,
            result_R=0.0, outcome="未触发作废", gross_R=0.0, cost_R=0.0,
            net_R=0.0, steps=[],
        )
        ep_dir = self.tmp_dir / "test_trunc"
        with patch.object(BT, "build_candidate_pool",
                          return_value=_pool(dates[5])), \
                patch.object(BT, "run_episode", return_value=ep):
            result = BT.run_ashare_episode(
                cache, dates[5], split="test", episode_id="ashare_test_trunc",
                selector=_StubSelector(),
                decider_factory=lambda **kwargs: _StubDecider(),
                rng=random.Random(2), sync_fn=None,
                episodes_dir=ep_dir,
                cards_dir=self.tmp_dir / "test_trunc_cards",
                selection_cards_dir=self.tmp_dir / "test_trunc_sel",
                episodes_csv=ep_dir / "episodes.csv",
                summary_json=ep_dir / "summary.json",
            )
        self.assertIsNotNone(result)
        self.assertTrue(cache.load_calls)
        _start, end_date = cache.load_calls[-1]
        self.assertIsNotNone(end_date)
        self.assertLessEqual(int(end_date), int(BT.TEST_END))
        self.assertLessEqual(
            int(result["meta"]["available_at"]), int(BT.TEST_END),
        )


class TestDecisionRevalidation(unittest.TestCase):
    def test_invalid_unscaled_order_is_downgraded_to_hold(self) -> None:
        bad = BarDecision("place_stop", "buy", 100.0, 99.0, 100.0, 101.0,
                          reason="原理由")
        out = BT._revalidate_unscaled_decision(bad)
        self.assertEqual(out.action, "hold")
        self.assertEqual(out.side, "")
        self.assertEqual(out.entry, 0.0)
        self.assertIn("反算复验失败", out.reason)
        self.assertIn("原理由", out.reason)

        good = BarDecision("place_stop", "buy", 100.0, 99.0, 104.0, 108.0)
        self.assertIs(BT._revalidate_unscaled_decision(good), good)

    def test_min_tp1_atr_guard_uses_real_atr(self) -> None:
        tight = BarDecision("place_stop", "buy", 100.0, 99.0, 100.2, 101.0)
        self.assertEqual(BT._revalidate_unscaled_decision(tight).action, "place_stop")
        with_atr = BT._revalidate_unscaled_decision(
            tight, atr=1.0, min_tp1_atr=2.0,
        )
        self.assertEqual(with_atr.action, "hold")
        self.assertIn("不足最小要求", with_atr.reason)

        wide = BarDecision("place_stop", "buy", 100.0, 99.0, 103.0, 108.0)
        self.assertEqual(
            BT._revalidate_unscaled_decision(
                wide, atr=1.0, min_tp1_atr=2.0,
            ).action,
            "place_stop",
        )

    def test_validation_decider_only_passes_atr_when_enabled(self) -> None:
        tight = BarDecision("place_stop", "buy", 100.0, 99.0, 100.2, 101.0)

        class _Inner:
            def __init__(self):
                self.calls = 0

            def plan(self, warmup):
                return ZonePlan(cycle="x", upper=1.0, lower=0.0)

            def decide(self, ctx, state):
                self.calls += 1
                return tight

        df = pd.DataFrame({
            "atr": [float("nan"), 0.0, 1.0],
            "close": [100.0, 100.0, 100.0],
        })
        self.assertEqual(BT._last_finite_atr(df), 1.0)
        self.assertIsNone(BT._last_finite_atr(pd.DataFrame({"close": [1.0]})))

        inner = _Inner()
        no_guard = BT._UnscaleValidationDecider(inner, check_atr=False)
        self.assertEqual(no_guard.decide(df, None).action, "place_stop")
        guarded = BT._UnscaleValidationDecider(
            inner, check_atr=True, min_tp1_atr=2.0,
        )
        self.assertEqual(guarded.decide(df, None).action, "hold")


class TestEnvironmentStatsAndSummary(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    @staticmethod
    def _ep(ep_id: str, *, net: float | None = None, result: float | None = None,
            decider: str = "dummy", split: str = "train",
            outcome: str = "止盈", code: str = "600001.SH") -> dict:
        return {
            "episode_id": ep_id,
            "cycle": "上涨通道",
            "net_R": net,
            "result_R": result,
            "gross_R": (net if net is not None else result),
            "outcome": outcome,
            "steps": [
                {"decision": {"action": "place_stop", "side": "buy",
                              "cycle": "上涨通道", "entry": 100.0}},
                {"decision": {"action": "filled"}},
            ],
            "meta": {
                "decider": decider, "split": split, "code": code,
                "market_regime": "震荡偏强",
                "sector_rank": 1, "sector_total": 9,
            },
        }

    def test_measure_is_part_of_group_key_and_output(self) -> None:
        eps = [
            self._ep("net_ep", net=1.0),
            self._ep("res_ep", result=2.0),
            # 同一局重复出现只统计一次。
            self._ep("net_ep", net=99.0),
        ]
        rows = BT.ashare_environment_stats(eps)
        self.assertEqual(len(rows), 2)
        by_measure = {r["measure"]: r for r in rows}
        self.assertEqual(set(by_measure), {"net_R", "result_R"})
        self.assertEqual(by_measure["net_R"]["count"], 1)
        self.assertEqual(by_measure["net_R"]["mean_net_R"], 1.0)
        self.assertEqual(by_measure["result_R"]["count"], 1)
        self.assertEqual(by_measure["result_R"]["mean_measure_R"], 2.0)

    def _write_episodes(self, ep_dir: Path, eps: list[dict]) -> None:
        ep_dir.mkdir(parents=True, exist_ok=True)
        for idx, ep in enumerate(eps):
            (ep_dir / f"ep_{idx}.json").write_text(
                json.dumps(ep, ensure_ascii=False), encoding="utf-8",
            )

    def test_summary_dedupes_episode_id_and_counts_censored(self) -> None:
        ep_dir = self.tmp_dir / "summary_eps"
        cards_dir = self.tmp_dir / "summary_cards"
        sel_dir = self.tmp_dir / "summary_sel"
        cards_dir.mkdir()
        eps = [
            self._ep("e1", net=0.5),
            self._ep("e1", net=99.0),                    # 重复 id
            self._ep("e2", net=None, outcome="跌停无法卖出"),
            self._ep("e3", net=None),
        ]
        self._write_episodes(ep_dir, eps)
        summary = BT.update_summary_json(
            ep_dir, ep_dir / "summary.json", cards_dir, sel_dir,
        )
        self.assertEqual(summary["total_episodes"], 3)
        self.assertEqual(summary["censored_count"], 1)
        self.assertEqual(summary["unsellable_deferred"], 1)
        # e1 是真进场且有可评估 R；e2 不可卖顺延单列 censored。
        self.assertAlmostEqual(summary["entry_rate"], 1 / 3, places=4)
        on_disk = json.loads((ep_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(on_disk["total_episodes"], 3)
        self.assertEqual(on_disk["censored_count"], 1)
        leftovers = [p.name for p in ep_dir.iterdir() if p.name.endswith(".tmp")]
        self.assertEqual(leftovers, [])

    def test_summary_defaults_resolve_patched_module_dirs(self) -> None:
        """默认参数必须运行时解析：patch 模块目录后绝不读写生产 summary。"""
        ep_dir = self.tmp_dir / "runtime_summary_eps"
        cards_dir = self.tmp_dir / "runtime_summary_cards"
        sel_dir = self.tmp_dir / "runtime_summary_sel"
        self._write_episodes(ep_dir, [self._ep("rt1", net=1.0)])
        summary_path = ep_dir / "summary.json"
        with patch.object(BT, "EPISODES_DIR", ep_dir), \
                patch.object(BT, "SUMMARY_JSON", summary_path), \
                patch.object(BT, "CARDS_DIR", cards_dir), \
                patch.object(BT, "SELECTION_CARDS_DIR", sel_dir):
            summary = BT.update_summary_json()
        self.assertEqual(summary["total_episodes"], 1)
        self.assertTrue(summary_path.exists())
        on_disk = json.loads(summary_path.read_text(encoding="utf-8"))
        self.assertEqual(on_disk["total_episodes"], 1)

    def test_summary_is_strict_json_even_with_nan_episode(self) -> None:
        ep_dir = self.tmp_dir / "nan_eps"
        cards_dir = self.tmp_dir / "nan_cards"
        sel_dir = self.tmp_dir / "nan_sel"
        cards_dir.mkdir()
        ep = self._ep("nan_ep", net=None)
        # 直接写入非法 NaN（模拟旧版本落盘）。
        (ep_dir).mkdir(parents=True, exist_ok=True)
        (ep_dir / "nan_ep.json").write_text(
            json.dumps(ep, ensure_ascii=False).replace('"net_R": null', '"net_R": NaN'),
            encoding="utf-8",
        )
        BT.update_summary_json(ep_dir, ep_dir / "summary.json", cards_dir, sel_dir)
        raw = (ep_dir / "summary.json").read_text(encoding="utf-8")
        self.assertNotIn("NaN", raw)
        self.assertNotIn("Infinity", raw)
        loaded = json.loads(raw)
        self.assertIsNone(loaded["overall"]["avg_net_R"])


class TestR2HardeningRegressions(unittest.TestCase):
    """R2-P0-3/5/7/8/9 + A/B/C P1 的回归测试。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    @staticmethod
    def _card(
        card_id: str,
        *,
        credit: float = 0.5,
        available_at: int = 20240110,
        source: str = "ai",
    ) -> dict:
        return {
            "card_id": card_id,
            "cycle": "上涨通道",
            "fmt": 4,
            "split": "train",
            "source": source,
            "credit_R": credit,
            "available_at": int(available_at),
            "meta": {
                "split": "train",
                "as_of_date": 20240102,
                "end_trade_date": int(available_at),
                "available_at": int(available_at),
                "source": source,
            },
            "decision": {
                "action": "place_stop", "side": "buy", "entry": 100.0,
                "sl": 97.0, "tp1": 104.0, "tp2": 108.0,
            },
            "result": {"outcome": "止盈", "R": 0.5},
            "reason": f"案例{card_id}",
        }

    @staticmethod
    def _write(path: Path, cards: list[dict]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "\n".join(json.dumps(c, ensure_ascii=False) for c in cards) + "\n",
            encoding="utf-8",
        )

    @staticmethod
    def _read(path: Path) -> list[dict]:
        if not path.exists():
            return []
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def test_ai_keep_rejects_null_and_invalid_keep_lists(self) -> None:
        cards = [self._card("k1"), self._card("k2", credit=-0.4)]
        invalid_outputs = [
            '{"keep": null}',
            '{"keep": []}',
            '{"keep": [1, "2"]}',
            '{"keep": [99]}',
            '{"keep": [true]}',
            '{"keep": {"x": 1}}',
            "not json",
        ]
        for payload in invalid_outputs:
            with patch("sim.llm.chat", return_value=(payload, {})):
                self.assertIsNone(
                    BT._ask_ai_keep_ashare(cards, 1, "正向", as_of_date=20240120)
                )
        # keep=[1] 合法：只保留第一张，不补第二张。
        with patch("sim.llm.chat", return_value=('{"keep": [1]}', {})):
            self.assertEqual(
                BT._ask_ai_keep_ashare(cards, 1, "正向", as_of_date=20240120),
                ["k1"],
            )
        # 非法输出整体降级为确定性保留，绝不抛异常。
        with patch("sim.llm.chat", return_value=('{"keep": null}', {})):
            kept, dropped, how = BT._keep_ashare_side(
                cards, 1, "正向", allow_ai=True, as_of_date=20240120,
            )
        self.assertEqual(len(kept), 1)
        self.assertEqual(len(dropped), 1)
        self.assertTrue(how.startswith("fallback"))

    def test_maybe_compress_invalid_keep_never_raises(self) -> None:
        cards_dir = self.tmp_dir / "compress_keep"
        self._write(cards_dir / "上涨通道.jsonl", [
            self._card("a", credit=0.9),
            self._card("b", credit=0.2),
            self._card("c", credit=-0.3),
        ])
        for bad_keep in (None, "oops", True):
            res = BT.maybe_compress_ashare_cards(
                "上涨通道", cards_dir, trigger=2, keep=bad_keep,
            )
            self.assertIsInstance(res, dict)
            self.assertEqual(res["keep"], BT.COMPRESS_KEEP)

    def test_archived_cards_remain_visible_to_earlier_cross_sections(self) -> None:
        cards_dir = self.tmp_dir / "trading_archive"
        keep = self._card("keep", credit=0.9)
        drop = self._card("drop", credit=0.1)
        self._write(cards_dir / "上涨通道.jsonl", [keep, drop])

        res = BT.maybe_compress_ashare_cards(
            "上涨通道", cards_dir, trigger=2, keep=1, as_of_date=20240301,
            source_filter="ai",
        )
        self.assertTrue(res["compressed"])
        archived = self._read(cards_dir / "compressed_out" / "上涨通道.jsonl")
        self.assertEqual([c["card_id"] for c in archived], ["drop"])
        self.assertEqual(archived[0]["archived_at_as_of"], 20240301)

        early = BT._pick_ashare_trading_cards_text(
            "上涨通道", 20240120, cards_dir, source_filter="ai",
        )
        self.assertIn("案例drop", early)
        self.assertIn("案例keep", early)

        late = BT._pick_ashare_trading_cards_text(
            "上涨通道", 20240301, cards_dir, source_filter="ai",
        )
        self.assertNotIn("案例drop", late)
        self.assertIn("案例keep", late)

    def test_episode_csv_append_is_idempotent_by_episode_id(self) -> None:
        csv_path = self.tmp_dir / "episodes.csv"

        def _ep(ep_id: str, net: float) -> dict:
            return {
                "episode_id": ep_id,
                "cycle": "震荡区间",
                "upper": 10.0, "lower": 8.0, "atr": 0.5,
                "outcome": "止盈", "gross_R": net, "cost_R": 0.1,
                "net_R": net, "result_R": net,
                "steps": [],
                "meta": {"split": "train", "as_of_date": 20240102},
            }

        BT._append_episode_csv(_ep("ep_same", 0.5), csv_path)
        BT._append_episode_csv(_ep("ep_same", 0.9), csv_path)
        BT._append_episode_csv(_ep("ep_other", -0.2), csv_path)
        import csv as _csv
        with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
            rows = list(_csv.DictReader(fh))
        self.assertEqual([r["episode_id"] for r in rows], ["ep_same", "ep_other"])
        self.assertEqual(float(rows[0]["net_R"]), 0.9)
        self.assertEqual(
            [p.name for p in csv_path.parent.iterdir() if p.name.endswith(".tmp")],
            [],
        )

    def test_cross_process_lock_and_episode_reservation(self) -> None:
        ep_dir = self.tmp_dir / "locked_episodes"
        first = BT.acquire_run_lock(ep_dir, timeout=0)
        self.assertIsNotNone(first)
        try:
            self.assertTrue(BT.ashare_run_lock_held(ep_dir))
            self.assertIsNone(BT.acquire_run_lock(ep_dir, timeout=0))
        finally:
            first.release()
        self.assertFalse(BT.ashare_run_lock_held(ep_dir))

        slot = BT._reserve_episode_slot(ep_dir, "ashare_train_0001")
        self.assertIsNotNone(slot)
        self.assertIsNone(BT._reserve_episode_slot(ep_dir, "ashare_train_0001"))
        BT._release_episode_slot(slot)
        slot2 = BT._reserve_episode_slot(ep_dir, "ashare_train_0001")
        self.assertIsNotNone(slot2)
        BT._release_episode_slot(slot2)

    def test_live_payload_sanitizes_nested_non_finite(self) -> None:
        payload = {
            "stage": "trading",
            "live_episode": {
                "episode_id": "live_1",
                "net_R": float("nan"),
                "steps": [{"bar_index": 1, "extra": {"atr": float("inf")}}],
            },
        }
        cleaned = BT._clean_live_payload(payload)
        self.assertIsNone(cleaned["live_episode"]["net_R"])
        self.assertIsNone(cleaned["live_episode"]["steps"][0]["extra"]["atr"])
        self.assertEqual(cleaned["stage"], "trading")

    def test_ashare_model_scope_is_isolated_from_global_overrides(self) -> None:
        from sim import llm
        cfg_file = self.tmp_dir / ".ashare_model_cfg.json"
        cfg_file.write_text(json.dumps({
            "base": "https://ashare.example.com/v1",
            "model": "ashare-model",
            "key": "sk-ashare-secret",
        }), encoding="utf-8")
        before = (llm.OVERRIDE_BASE, llm.OVERRIDE_MODEL, llm.OVERRIDE_KEY)
        with patch.object(BT, "ASHARE_MODEL_CFG_FILE", cfg_file), \
                patch.multiple(llm, OVERRIDE_BASE="", OVERRIDE_MODEL="", OVERRIDE_KEY=""):
            with BT._ashare_model_scope():
                self.assertEqual(llm._base(), "https://ashare.example.com/v1")
                self.assertEqual(llm._model(), "ashare-model")
                self.assertEqual(
                    llm._key("https://ashare.example.com/v1"), "sk-ashare-secret",
                )
            # 退出上下文即恢复全局默认，绝不残留。
            self.assertEqual(llm.OVERRIDE_BASE, "")
        self.assertEqual(
            (llm.OVERRIDE_BASE, llm.OVERRIDE_MODEL, llm.OVERRIDE_KEY), before,
        )

    def test_rezone_trace_alignment_after_opening_skip(self) -> None:
        ep = {
            "steps": [
                {"event": "skip", "bar_index": 5, "from_bar": 6},
                {"bar_index": 7, "decision": {"action": "hold"}},
                {"event": "init_zone", "bar_index": 10},
                {"event": "rezone", "bar_index": 14},
            ],
            "meta": {
                "plan_trace": {"user": "initial-skipped"},
                "rezone_traces": [{"user": "post-skip"}, {"user": "later"}],
            },
        }
        BT._attach_rezone_trace_bar_indices(ep)
        traces = ep["meta"]["rezone_traces"]
        self.assertEqual([t["bar_index"] for t in traces], [10, 14])
        self.assertEqual([t["step_index"] for t in traces], [2, 3])
        self.assertEqual([t["event_type"] for t in traces], ["init_zone", "rezone"])
        # 初始 plan 精确绑定到它真正触发的 skip 步，而不是补定区/后续 rezone。
        self.assertEqual(ep["meta"]["plan_trace"]["bar_index"], 5)
        self.assertEqual(ep["meta"]["plan_trace"]["step_index"], 0)
        self.assertEqual(ep["meta"]["plan_trace"]["event_type"], "skip")

    def test_chart_price_unit_and_by_split_decider(self) -> None:
        out = _HarnessCase._run(self, episode_id="ashare_train_priceunit")
        self.assertIsNotNone(out["ep"])
        saved = json.loads(
            (out["ep_dir"] / "ashare_train_priceunit.json").read_text(encoding="utf-8")
        )
        self.assertEqual(saved["meta"]["chart"]["price_unit"], "real")

        ep_dir = self.tmp_dir / "split_decider_eps"
        cards_dir = self.tmp_dir / "split_decider_cards"
        sel_dir = self.tmp_dir / "split_decider_sel"
        ep_dir.mkdir(parents=True, exist_ok=True)
        for idx, (split, decider) in enumerate((
            ("train", "ai"), ("train", "dummy"), ("test", "ai"),
        )):
            (ep_dir / f"ep_{idx}.json").write_text(json.dumps({
                "episode_id": f"ep_{idx}",
                "net_R": 0.1,
                "steps": [{
                    "bar_index": 1,
                    "decision": {"action": "filled"},
                }],
                "meta": {"split": split, "decider": decider},
            }), encoding="utf-8")
        summary = BT.update_summary_json(
            ep_dir, ep_dir / "summary.json", cards_dir, sel_dir,
        )
        self.assertEqual(
            sorted(summary["by_split_decider"]),
            ["test_ai", "train_ai", "train_dummy"],
        )
        self.assertEqual(summary["by_split_decider"]["train_ai"]["episodes"], 1)

    def test_selector_failure_is_counted_and_not_silently_skipped(self) -> None:
        class _FailedSelector:
            def select(self, pool, cards_text=""):
                return {
                    "select": "skip",
                    "status": "llm_error",
                    "thesis": "模型调用失败",
                    "error_detail": "boom",
                    "prompt_audit": {"ok": True, "leaks": []},
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0},
                }

        out = _HarnessCase._run(
            self, episode_id="ashare_train_selfail", selector=_FailedSelector(),
        )
        self.assertIsNone(out["ep"])
        self.assertEqual(out["status"].get("status"), "selector_error")
        self.assertEqual(out["status"].get("errors"), 1)
        self.assertIn("boom", out["status"].get("last_error", ""))
        skips = self.tmp_dir / "episodes_ashare_train_selfail" / "selection_skips.jsonl"
        self.assertTrue(skips.exists())
        self.assertIn("llm_error", skips.read_text(encoding="utf-8"))

    def test_batch_selector_error_is_not_marked_completed(self) -> None:
        dates = _weekdays(2023, 1, 2, 100)
        ep_dir = self.tmp_dir / "batch_selector_error"
        calls: list[int] = []

        class _FixedRandom:
            def __init__(self, seed=None):
                pass

            def choice(self, seq):
                return seq[0]

        def _fake_ep(cache, as_of, **kwargs):
            calls.append(int(as_of))
            status = kwargs.get("status_out")
            if status is not None:
                status["status"] = "selector_error"
                status["errors"] = 1
                status["last_error"] = "selector llm_error: boom"
            return None

        cache = _HarnessCache(dates, _make_df60(dates))
        with patch.object(BT, "AShareCache", return_value=cache), \
                patch.object(BT, "EPISODES_DIR", ep_dir), \
                patch.object(BT, "update_summary_json", return_value={}), \
                patch.object(BT.random, "Random", _FixedRandom), \
                patch.object(BT, "run_ashare_episode", side_effect=_fake_ep):
            res = BT.run_backtest_batch("train", 1, "dummy", seed=1, no_sync=True)

        self.assertEqual(res["completed"], 0)
        self.assertEqual(res["errors"], 20)
        self.assertEqual(res["attempted"], 20)
        self.assertIn("boom", res["last_error"] or "")
        # 同一截面反复失败，证明确实没有被误标为 completed 而跳过。
        self.assertEqual(len(calls), 20)
        self.assertEqual(len(set(calls)), 1)

    def test_stop_event_is_honored_before_selection(self) -> None:
        import threading
        stop = threading.Event()
        stop.set()
        with self.assertRaises(InterruptedError):
            _HarnessCase._run(
                self, episode_id="ashare_train_stop", stop_event=stop,
            )

    def test_offline_trading_calendar_gap_marks_data_missing(self) -> None:
        dates = _weekdays(2023, 11, 1, 40)
        sparse = _make_df60(dates[:10])   # 只有 10/40 天，覆盖不足
        out = _HarnessCase._run(
            self,
            episode_id="ashare_train_gap",
            trading_dates=dates,
            df60=sparse,
        )
        self.assertIsNone(out["ep"])
        self.assertEqual(out["status"].get("status"), "data_missing")
        self.assertIn("覆盖不足", out["status"].get("data_missing_reason", ""))

    def test_trading_card_failure_does_not_skip_selection_card(self) -> None:
        with patch.object(
            BT, "_save_ashare_trading_cards",
            side_effect=RuntimeError("compress boom"),
        ):
            out = _HarnessCase._run(self, episode_id="ashare_train_cardsplit")
        self.assertIsNotNone(out["ep"])
        cards = SelectionCardStore(out["sel_dir"]).load_cards()
        self.assertEqual(len(cards), 1)

    # ------------------------------------------------------------------
    # P0-1：OS 级跨进程锁 + JSON/CSV 补齐
    # ------------------------------------------------------------------
    def test_os_lock_is_handle_based_and_never_deletes_lock_file(self) -> None:
        ep_dir = self.tmp_dir / "os_lock_episodes"
        first = BT.acquire_run_lock(ep_dir, timeout=0)
        self.assertIsNotNone(first)
        lock_path = ep_dir / BT.ASHARE_RUN_LOCK_NAME
        self.assertTrue(lock_path.exists())
        # 进程仍存活时，即使 mtime 人为改成极旧，也绝不能被“超时抢锁”。
        try:
            old = time.time() - 10 * BT.RUN_LOCK_STALE_SEC
            os.utime(lock_path, (old, old))
            self.assertTrue(BT.ashare_run_lock_held(ep_dir))
            self.assertIsNone(BT.acquire_run_lock(ep_dir, timeout=0.15))
        finally:
            first.release()
        # release 只解锁/关闭自己的句柄，锁文件保留；文件存在 ≠ 仍被持有。
        self.assertTrue(lock_path.exists())
        self.assertFalse(BT.ashare_run_lock_held(ep_dir))
        second = BT.acquire_run_lock(ep_dir, timeout=0)
        self.assertIsNotNone(second)
        second.release()
        self.assertTrue(lock_path.exists())

    def test_update_summary_backfills_missing_episode_csv_rows(self) -> None:
        import csv as _csv

        ep_dir = self.tmp_dir / "backfill_eps"
        cards_dir = self.tmp_dir / "backfill_cards"
        sel_dir = self.tmp_dir / "backfill_sel"
        ep_dir.mkdir(parents=True)

        def _ep(ep_id: str, net: float) -> dict:
            return {
                "episode_id": ep_id,
                "cycle": "震荡区间",
                "upper": 10.0, "lower": 8.0, "atr": 0.5,
                "outcome": "止盈", "gross_R": net, "cost_R": 0.1,
                "net_R": net, "result_R": net,
                "steps": [],
                "meta": {"split": "train", "as_of_date": 20240102,
                         "decider": "dummy", "audit": {"passed": True}},
            }

        a = _ep("ep_a", 0.5)
        b = _ep("ep_b", -0.2)
        (ep_dir / "ep_a.json").write_text(json.dumps(a), encoding="utf-8")
        # 模拟“JSON 已落盘、CSV 尚未写入”就中断：CSV 里只有 A。
        BT._append_episode_csv(a, ep_dir / "episodes.csv")
        (ep_dir / "ep_b.json").write_text(json.dumps(b), encoding="utf-8")
        # 复制同 ID 的 JSON 也只能得到一行。
        (ep_dir / "ep_a_copy.json").write_text(json.dumps(a), encoding="utf-8")
        BT.update_summary_json(ep_dir, ep_dir / "summary.json", cards_dir, sel_dir)
        with (ep_dir / "episodes.csv").open("r", encoding="utf-8-sig", newline="") as fh:
            rows = list(_csv.DictReader(fh))
        self.assertEqual([r["episode_id"] for r in rows], ["ep_a", "ep_b"])
        # 再跑一次仍然幂等，不重复、不生成临时垃圾。
        BT.update_summary_json(ep_dir, ep_dir / "summary.json", cards_dir, sel_dir)
        with (ep_dir / "episodes.csv").open("r", encoding="utf-8-sig", newline="") as fh:
            rows2 = list(_csv.DictReader(fh))
        self.assertEqual([r["episode_id"] for r in rows2], ["ep_a", "ep_b"])
        self.assertEqual(
            [p.name for p in ep_dir.iterdir() if p.name.endswith(".tmp")], [],
        )

    def test_backfill_rejects_invalid_json_before_deduplicating(self) -> None:
        import csv

        ep_dir = self.tmp_dir / "invalid_csv"
        ep_dir.mkdir()
        csv_path = ep_dir / "episodes.csv"
        b = {"episode_id": "ep_b", "steps": [], "meta": {}, "upper": 10.0, "net_R": -0.2}
        (ep_dir / "a.json").write_text(json.dumps(b), encoding="utf-8")
        invalid = {
            "phantom": {"episode_id": "phantom"},
            "bad_steps": dict(b, episode_id="bad_steps", steps={}),
            "bad_meta": dict(b, episode_id="bad_meta", meta=[]),
            "bad_id": dict(b, episode_id=123),
            "blank_id": dict(b, episode_id="  "),
            "bad_num": dict(b, episode_id="bad_num", net_R=float("inf")),
            "bad_eval": dict(b, episode_id="bad_eval", meta={"forward_eval": {"excess_5d": "bad"}}),
            "z_bad_duplicate": dict(b, upper="bad"),
        }
        for name, payload in invalid.items():
            (ep_dir / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")

        self.assertEqual(BT._backfill_episode_csv(ep_dir, csv_path), 1)
        self.assertEqual(BT._backfill_episode_csv(ep_dir, csv_path), 0)
        with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual([row["episode_id"] for row in rows], ["ep_b"])
        self.assertEqual(float(rows[0]["upper"]), 10.0)
        self.assertEqual(float(rows[0]["net_R"]), -0.2)

    # ------------------------------------------------------------------
    # P0-3：多次 skip + init_zone + rezone 的 trace 精确绑定
    # ------------------------------------------------------------------
    def test_plan_trace_binding_uses_complete_skip_init_rezone_sequence(self) -> None:
        ep = {
            "steps": [
                {"event": "skip", "bar_index": 19},
                {"event": "init_zone", "bar_index": 25},
                {"event": "skip", "bar_index": 32},
                {"event": "rezone", "bar_index": 41},
                {"event": "skip", "bar_index": 47},
                {"bar_index": 48, "decision": {"action": "hold"}},
            ],
            "meta": {
                "plan_trace": {"user": "t0"},
                "rezone_traces": [
                    {"user": "t1"}, {"user": "t2"},
                    {"user": "t3"}, {"user": "t4"},
                ],
            },
        }
        BT._attach_rezone_trace_bar_indices(ep)
        all_traces = [ep["meta"]["plan_trace"], *ep["meta"]["rezone_traces"]]
        self.assertEqual([t["bar_index"] for t in all_traces], [19, 25, 32, 41, 47])
        self.assertEqual([t["step_index"] for t in all_traces], [0, 1, 2, 3, 4])
        self.assertEqual(
            [t["event_type"] for t in all_traces],
            ["skip", "init_zone", "skip", "rezone", "skip"],
        )

    # ------------------------------------------------------------------
    # P1-1-offline：离线严格覆盖复用 has_60m_coverage
    # ------------------------------------------------------------------
    def test_offline_coverage_uses_strict_cache_method_when_calendar_exists(self) -> None:
        dates = _weekdays(2023, 11, 1, 8)
        frame = _make_df60(dates)

        class _StrictCache:
            def __init__(self, ok: bool) -> None:
                self.ok = ok
                self.calls: list[tuple] = []

            def get_trading_dates(self, lo, hi):
                return [d for d in dates if lo <= d <= hi]

            def has_60m_coverage(self, code, begin, end, trading_dates=None):
                self.calls.append((code, begin, end, list(trading_dates or [])))
                return self.ok

        strict = _StrictCache(False)
        ok, reason = BT._offline_60m_coverage_ok(
            strict, "600001.SH", dates[0], dates[-1], dates, frame,
        )
        self.assertFalse(ok)
        self.assertIn("严格覆盖不足", reason)
        self.assertEqual(len(strict.calls), 1)
        self.assertEqual(strict.calls[0][3], dates)

        # 没有 calendar 数据的合成 cache 仍兼容旧的回退校验。
        class _NoCalendar:
            def get_trading_dates(self, lo, hi):
                return []

        ok2, _ = BT._offline_60m_coverage_ok(
            _NoCalendar(), "600001.SH", dates[0], dates[-1], dates, frame,
        )
        self.assertTrue(ok2)

    # ------------------------------------------------------------------
    # P1-3：真实元价区间必须先归一化再算 zone_pos
    # ------------------------------------------------------------------
    def test_card_provider_normalizes_real_zone_before_zone_pos(self) -> None:
        anonymizer = EpisodeAnonymizer(
            alias="S01", sector_name="银行", real_code="600001.SH",
            real_name="示例股份", anchor_close=10.0,
            anchor_trade_date=20240102,
        )
        real_zone = {"upper": 11.0, "lower": 9.0, "price_unit": "real"}
        zone = BT._normalize_card_zone(real_zone, anonymizer)
        self.assertIsNotNone(zone)
        self.assertAlmostEqual(zone["upper"], 110.0)
        self.assertAlmostEqual(zone["lower"], 90.0)
        # 真实区间原对象保持真实价，供回放/step.extra[pre_zone] 使用。
        self.assertEqual(real_zone, {"upper": 11.0, "lower": 9.0, "price_unit": "real"})

        win = pd.DataFrame({
            "close": [100.0], "high": [101.0], "low": [99.0],
            "ema20": [100.0], "atr": [1.0], "volume": [1000.0],
        })
        ctx = BT.extract_ashare_card_context(win, None, zone=zone)
        self.assertAlmostEqual(ctx["zone_pos"], 0.5)

        # 抽卡区间统一入口：真实 pre_zone 先归一化，绝不直接交给归一化行情。
        provider_zone = BT._card_provider_zone(
            real_zone, None, win, anonymizer,
        )
        self.assertAlmostEqual(provider_zone["upper"], 110.0)
        self.assertAlmostEqual(provider_zone["lower"], 90.0)

    # ------------------------------------------------------------------
    # P1-4-cfg：完整模型配置快照 + 只配置 key/base 也不串全局
    # ------------------------------------------------------------------
    def test_model_config_snapshot_fills_defaults_without_global_leak(self) -> None:
        from sim import llm

        cfg_file = self.tmp_dir / ".ashare_model_cfg_key_only.json"
        cfg_file.write_text(json.dumps({"key": "sk-ashare"}), encoding="utf-8")
        legacy_base = BT._normalize_model_base(llm._LEGACY_BASE)
        with patch.object(BT, "ASHARE_MODEL_CFG_FILE", cfg_file), \
                patch.multiple(
                    llm,
                    OVERRIDE_BASE="https://global.example/v1",
                    OVERRIDE_MODEL="global-model",
                    OVERRIDE_KEY="sk-global",
                ):
            snap = BT._ashare_model_config_snapshot()
            self.assertEqual(snap["base"], legacy_base)
            self.assertEqual(snap["model"], llm._LEGACY_MODEL)
            self.assertEqual(snap["key"], "sk-ashare")
            with BT._ashare_model_scope(snap):
                self.assertEqual(llm._base(), legacy_base)
                self.assertEqual(llm._model(), llm._LEGACY_MODEL)
                self.assertEqual(llm._key(legacy_base), "sk-ashare")
            self.assertIsNone(BT._ASHARE_MODEL_CFG_CTX.get())

        cfg_file2 = self.tmp_dir / ".ashare_model_cfg_base_only.json"
        cfg_file2.write_text(
            json.dumps({"base": "https://ashare.example/v1"}), encoding="utf-8",
        )
        with patch.object(BT, "ASHARE_MODEL_CFG_FILE", cfg_file2), \
                patch.multiple(
                    llm,
                    OVERRIDE_BASE="https://global.example/v1",
                    OVERRIDE_MODEL="global-model",
                    OVERRIDE_KEY="sk-global",
                ):
            snap2 = BT._ashare_model_config_snapshot()
            self.assertEqual(snap2["base"], "https://ashare.example/v1")
            self.assertEqual(snap2["model"], llm.MODEL)
            self.assertEqual(snap2["key"], "")
            with BT._ashare_model_scope(snap2):
                self.assertEqual(llm._model(), llm.MODEL)

    def test_batch_without_ashare_config_pins_effective_model(self) -> None:
        from sim import llm

        def model():
            return llm._base(), llm._model(), llm._key(llm._base())

        original = ("https://first.example/v1", "first-model", "first-key")
        replacement = ("https://second.example/v1", "second-model", "second-key")

        def batch_impl(*args, **kwargs):
            self.assertEqual(model(), original)
            llm.OVERRIDE_BASE, llm.OVERRIDE_MODEL, llm.OVERRIDE_KEY = replacement
            for _ in range(2):
                with BT._ashare_model_scope():
                    self.assertEqual(model(), original)
            return {"completed": 2}

        cfg = self.tmp_dir / ".ashare_model_cfg.json"
        cache = MagicMock()
        with patch.object(BT, "ASHARE_MODEL_CFG_FILE", cfg), \
                patch.object(BT, "EPISODES_DIR", self.tmp_dir / "model_batch"), \
                patch.object(BT, "AShareCache", return_value=cache), \
                patch.object(BT, "_run_backtest_batch_impl", side_effect=batch_impl), \
                patch.multiple(llm, **dict(zip(("OVERRIDE_BASE", "OVERRIDE_MODEL", "OVERRIDE_KEY"), original))):
            self.assertEqual(BT.run_backtest_batch("train", 2, no_sync=True), {"completed": 2})
            self.assertEqual(model(), replacement)
        cache.close.assert_called_once()

    # ------------------------------------------------------------------
    # P1-5：终态直接消费 terminal_status，open_unsellable 不再误标已平仓
    # ------------------------------------------------------------------
    def test_terminal_position_display_honors_open_unsellable(self) -> None:
        status, pct, summary = BT._terminal_position_display(
            "open_unsellable", "跌停无法卖出", -0.2,
        )
        self.assertEqual(status, "unsellable")
        self.assertEqual(pct, 100)
        self.assertIn("持仓不可卖", summary)
        self.assertNotIn("已平仓", summary)
        status2, pct2, summary2 = BT._terminal_position_display(
            "unfilled", "未成交超时", None,
        )
        self.assertEqual((status2, pct2), ("flat", 0))
        self.assertIn("未成交结束", summary2)
        self.assertNotIn("已平仓", BT._terminal_position_display("", "完成", None)[2])
        status3, _, summary3 = BT._terminal_position_display(
            "exited", "止盈", 1.2,
        )
        self.assertEqual(status3, "closed")
        self.assertIn("已平仓", summary3)


if __name__ == "__main__":
    unittest.main()
