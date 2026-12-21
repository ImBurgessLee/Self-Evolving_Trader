"""Unit tests for the A-share data platform layer (no live AmazingData login)."""
from __future__ import annotations

import datetime
import json
import os
import re
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

from ashare import anonymizer as A
from ashare import calendar as CAL
from ashare import config as C
from ashare import galaxy_data as GD
from ashare.cache import AShareCache, _wilder_atr
from ashare.galaxy_data import (
    FactorDataUnavailable,
    GalaxyDataClient,
    _norm_date_int,
    normalize_60m_timestamps,
    select_pilot_codes,
)
from ashare.selection_cards import SelectionCardStore
from ashare.backtest import ashare_context_similarity, extract_ashare_card_context
from sim.ai_decider import AIDecider
from sim.engine import BarDecision, EpisodeState, Order, Position, ZonePlan


def _make_daily_records(
    code: str,
    dates: list[int],
    closes: list[float],
    adj_factors: list[float] | None = None,
    suspended: set[int] | None = None,
) -> list[dict]:
    susp = suspended or set()
    factors = adj_factors if adj_factors is not None else [1.0] * len(dates)
    recs: list[dict] = []
    prev_c = closes[0]
    for d, c, af in zip(dates, closes, factors):
        hi_lim, lo_lim = CAL.calc_limits(prev_c)
        is_susp = 1 if d in susp else 0
        recs.append(
            {
                "code": code,
                "trade_date": d,
                "open": c - 0.2,
                "high": c + 0.5,
                "low": c - 0.5,
                "close": c,
                "volume": 0.0 if is_susp else 100000.0,
                "amount": 0.0 if is_susp else c * 100000.0,
                "adj_factor": af,
                "pre_close": prev_c,
                "high_limited": hi_lim,
                "low_limited": lo_lim,
                "is_st": 0,
                "is_suspended": is_susp,
            }
        )
        prev_c = c
    return recs


def _make_60m_records(code: str, dates: list[int], base_close: float = 20.0) -> list[dict]:
    recs: list[dict] = []
    px = base_close
    for d in dates:
        for slot in ("09:30", "10:30", "13:00", "14:00"):
            ts = CAL.date_hm_to_ts(d, slot)
            close_ts = CAL.bar_close_time(ts, "60m")
            recs.append(
                {
                    "code": code,
                    "ts": ts,
                    "close_ts": close_ts,
                    "trade_date": d,
                    "slot": slot,
                    "open": round(px, 2),
                    "high": round(px + 0.4, 2),
                    "low": round(px - 0.3, 2),
                    "close": round(px + 0.1, 2),
                    "volume": 25000.0,
                    "amount": (px + 0.1) * 25000.0,
                }
            )
            px += 0.1
    return recs


class TestConfig(unittest.TestCase):
    def test_constants_exist_and_valid(self) -> None:
        self.assertEqual(C.PRIMARY_TF, "60m")
        self.assertEqual(C.HIGH_TF, "1d")
        self.assertEqual(C.MAIN_INDICES, ["000001.SH", "000300.SH"])
        self.assertEqual(C.LIMIT_RATE_MAIN, 0.10)
        self.assertEqual(C.LIMIT_RATE_ST, 0.05)
        self.assertEqual(C.MIN_GAP_FILL_RR, 0.5)
        self.assertEqual(C.TRAIN_START, 20210101)
        self.assertEqual(C.TRAIN_END, 20241231)
        self.assertEqual(C.TEST_START, 20250101)
        self.assertEqual(C.TEST_END, 20261231)
        self.assertEqual(len(C.CYCLES), 5)
        self.assertEqual(len(C.SELECTION_REGIMES), 4)
        self.assertEqual(C.TZ_CN.utcoffset(None), datetime.timedelta(hours=8))

    def test_self_evolving_card_constants(self) -> None:
        self.assertEqual(C.CARDS_PER_SIDE, 5)
        self.assertEqual(C.CARD_WIN_R, 0.0)
        self.assertEqual(C.CARD_LOSS_R, 0.0)
        self.assertEqual(C.COMPRESS_TRIGGER, 45)
        self.assertEqual(C.COMPRESS_KEEP, 30)
        self.assertEqual(C.SELECTION_COMPRESS_TRIGGER, 40)
        self.assertEqual(C.SELECTION_COMPRESS_KEEP, 24)
        self.assertEqual(C.OVERLAP_EXCLUDE_DAYS, 0)

    def test_is_mainboard(self) -> None:
        valid = [
            "600519.SH", "601318.SH", "603288.SH", "605499.SH",
            "000001.SZ", "001979.SZ", "002594.SZ", "003816.SZ",
            "600036.sh", " 000858.sz ",
        ]
        for code in valid:
            with self.subTest(code=code):
                self.assertTrue(C.is_mainboard(code))

        invalid = [
            "688981.SH", "689009.SH",  # STAR
            "300750.SZ", "301269.SZ",  # ChiNext
            "430047.BJ", "832982.BJ", "920001.BJ",  # BSE
            "600519.SZ", "000001.SH",  # Wrong exchange
            "900901.SH", "200002.SZ",  # B-share
            "510300.SH", "159915.SZ",  # ETF
            "60051.SH", "6005190.SH", "ABC123.SH", "600519", "",
        ]
        for code in invalid:
            with self.subTest(code=code):
                self.assertFalse(C.is_mainboard(code))


class TestAshareCardContext(unittest.TestCase):
    """Unit-free, strictly causal card context used by similarity retrieval."""

    def _frames(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        rows60 = []
        for i in range(25):
            px = 100.0 + i * 0.5
            rows60.append({
                "time": i, "close_time": i + 1,
                "trade_date": 20240102 + i // 4,
                "open": px - 0.2, "high": px + 0.5, "low": px - 0.5, "close": px,
                "volume": 1000.0 if i < 19 else 2000.0,
                "atr": 1.0, "ema20": px - 1.0,
            })
        rows1d = [
            {"trade_date": 20240102 + i, "close": 100.0 + i, "ema20": 100.0}
            for i in range(5)
        ]
        return pd.DataFrame(rows60), pd.DataFrame(rows1d)

    def test_context_is_causal_and_unit_free(self) -> None:
        df60, df1d = self._frames()
        pre_state = {
            "position": {"side": "buy", "entry": 100.0, "sl": 97.0,
                         "tp1": 104.0, "tp2": 108.0, "half_closed": True},
            "pending": {"kind": "stop", "side": "buy", "entry": 101.0,
                        "sl": 98.0, "tp1": 105.0, "tp2": 109.0},
            "t1_locked": True,
        }
        ctx = extract_ashare_card_context(
            df60, df1d,
            zone={"upper": 120.0, "lower": 100.0},
            sector_ctx={"market_regime": "震荡偏强", "sector_rank": 1, "sector_total": 9},
            pre_state=pre_state,
            rel_label="D0 10:30",
        )
        self.assertEqual(ctx["market_regime"], "震荡偏强")
        self.assertEqual(ctx["sector_rank_bucket"], "top")
        self.assertEqual(ctx["daily_trend"], "up")
        self.assertAlmostEqual(ctx["dist_ema20_atr"], 1.0, places=6)
        self.assertAlmostEqual(ctx["zone_pos"], 0.6, places=6)
        self.assertAlmostEqual(ctx["vol_ratio"], round(2000.0 / 1300.0, 3), places=6)
        self.assertTrue(ctx["has_position"])
        self.assertTrue(ctx["has_pending"])
        self.assertTrue(ctx["half_closed"])
        self.assertTrue(ctx["t1_locked"])
        self.assertEqual(ctx["session_slot"], "10:30")
        dumped = json.dumps(ctx, ensure_ascii=False)
        self.assertNotIn("20240102", dumped)
        self.assertNotIn("trade_date", dumped)
        self.assertNotIn("600", dumped)

    def test_similarity_scales_and_group_average(self) -> None:
        query = {
            "daily_trend": "up", "dist_ema20_atr": 0.0, "zone_pos": 0.0,
            "vol_ratio": 1.0, "has_position": False,
        }
        exact = dict(query)
        self.assertEqual(ashare_context_similarity(query, exact), 1.0)
        half = dict(query, dist_ema20_atr=1.0, zone_pos=0.5, vol_ratio=1.75)
        sim = ashare_context_similarity(query, half)
        # daily_trend + has_position exact = 1; numerics are 0.5 each.
        self.assertAlmostEqual(sim, 0.75, places=6)
        self.assertEqual(ashare_context_similarity(query, None), 0.0)
        self.assertEqual(ashare_context_similarity({}, exact), 0.0)
        self.assertEqual(
            ashare_context_similarity(query, dict(query, daily_trend="down")) < 1.0,
            True,
        )


class TestCalendar(unittest.TestCase):
    def test_round_price_half_up(self) -> None:
        self.assertEqual(CAL.round_price(10.005), 10.01)
        self.assertEqual(CAL.round_price(10.015), 10.02)
        self.assertEqual(CAL.round_price(2.345), 2.35)
        self.assertEqual(CAL.round_price(2.344), 2.34)
        self.assertEqual(CAL.round_price(float("nan")), 0.0)

    def test_calc_limits(self) -> None:
        self.assertEqual(CAL.calc_limits(10.00), (11.00, 9.00))
        self.assertEqual(CAL.calc_limits(10.05), (11.06, 9.05))  # exact Decimal ROUND_HALF_UP
        self.assertEqual(CAL.calc_limits(10.00, rate=0.05), (10.50, 9.50))
        self.assertEqual(CAL.calc_limits(0.0), (0.0, 0.0))
        self.assertEqual(CAL.calc_limits(-5.0), (0.0, 0.0))
        self.assertEqual(CAL.calc_limits(float("nan")), (0.0, 0.0))
        up, dn = CAL.calc_limits(0.01)
        self.assertGreaterEqual(dn, 0.01)
        self.assertEqual(up, 0.01)

    def test_date_hm_ts_round_trip(self) -> None:
        ts = CAL.date_hm_to_ts(20250102, "09:30")
        td, hm = CAL.ts_to_date_hm(ts)
        self.assertEqual((td, hm), (20250102, "09:30"))
        # Verify UTC+8 offset: 09:30 CST == 01:30 UTC
        dt_utc = datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc)
        self.assertEqual((dt_utc.hour, dt_utc.minute), (1, 30))

    def test_slot_from_dt(self) -> None:
        self.assertEqual(CAL.slot_from_dt(datetime.datetime(2025, 1, 2, 9, 30)), "09:30")
        self.assertEqual(CAL.slot_from_dt(datetime.datetime(2025, 1, 2, 10, 30)), "10:30")
        self.assertEqual(CAL.slot_from_dt(datetime.datetime(2025, 1, 2, 11, 30)), "10:30")
        self.assertEqual(CAL.slot_from_dt(datetime.datetime(2025, 1, 2, 13, 0)), "13:00")
        self.assertEqual(CAL.slot_from_dt(datetime.datetime(2025, 1, 2, 14, 0)), "14:00")
        self.assertEqual(CAL.slot_from_dt(datetime.datetime(2025, 1, 2, 15, 0)), "14:00")
        self.assertEqual(CAL.slot_from_dt("2025-01-02 13:00:00"), "13:00")
        self.assertEqual(CAL.slot_from_dt("15:00"), "14:00")
        self.assertEqual(CAL.slot_from_dt(CAL.date_hm_to_ts(20250102, "09:30")), "09:30")
        with self.assertRaises(ValueError):
            CAL.slot_from_dt("20:00")

    def test_bar_close_time(self) -> None:
        t0930 = CAL.date_hm_to_ts(20250102, "09:30")
        t1030 = CAL.date_hm_to_ts(20250102, "10:30")
        t1300 = CAL.date_hm_to_ts(20250102, "13:00")
        t1400 = CAL.date_hm_to_ts(20250102, "14:00")
        self.assertEqual(CAL.ts_to_date_hm(CAL.bar_close_time(t0930, "60m")), (20250102, "10:30"))
        self.assertEqual(CAL.ts_to_date_hm(CAL.bar_close_time(t1030, "60m")), (20250102, "11:30"))
        self.assertEqual(CAL.ts_to_date_hm(CAL.bar_close_time(t1300, "60m")), (20250102, "14:00"))
        self.assertEqual(CAL.ts_to_date_hm(CAL.bar_close_time(t1400, "60m")), (20250102, "15:00"))
        self.assertEqual(CAL.bar_close_time(t0930, "30m"), t0930 + 1800)
        self.assertEqual(CAL.ts_to_date_hm(CAL.bar_close_time(t0930, "1d")), (20250102, "15:00"))

    def test_extract_hm_converts_tz_aware_values_to_china_timezone(self) -> None:
        # 01:30 UTC == 09:30 CST; 07:00 UTC == 15:00 CST.
        utc_0930 = pd.Timestamp("2025-01-02 01:30:00", tz="UTC")
        utc_1500 = pd.Timestamp("2025-01-02 07:00:00", tz="UTC")
        self.assertEqual(CAL._extract_hm(utc_0930), "09:30")
        self.assertEqual(CAL._extract_hm(utc_1500), "15:00")
        dt_utc = datetime.datetime(2025, 1, 2, 1, 30, tzinfo=datetime.timezone.utc)
        self.assertEqual(CAL._extract_hm(dt_utc), "09:30")
        self.assertEqual(CAL._extract_hm("2025-01-02 01:30:00+00:00"), "09:30")
        # Naive values are already China local time and must not be shifted twice.
        self.assertEqual(CAL._extract_hm(datetime.datetime(2025, 1, 2, 15, 0)), "15:00")
        self.assertEqual(CAL._extract_hm(datetime.time(11, 30)), "11:30")
        self.assertEqual(CAL._extract_hm(CAL.date_hm_to_ts(20250102, "15:00")), "15:00")

    def test_daily_closed_before_no_lookahead(self) -> None:
        dates = [20250102, 20250103, 20250106]
        df = pd.DataFrame(
            {
                "trade_date": dates,
                "close_time": [CAL.date_hm_to_ts(d, "15:00") for d in dates],
                "close": [10.0, 11.0, 12.0],
            }
        )
        # During 20250103 10:30 bar close, 20250103 daily is NOT closed yet!
        ref = CAL.date_hm_to_ts(20250103, "10:30")
        closed = CAL.daily_closed_before(df, ref)
        self.assertEqual(list(closed["trade_date"]), [20250102])

        # At 20250103 15:00 exact close, 20250103 daily IS closed
        ref_close = CAL.date_hm_to_ts(20250103, "15:00")
        closed2 = CAL.daily_closed_before(df, ref_close)
        self.assertEqual(list(closed2["trade_date"]), [20250102, 20250103])
        self.assertEqual(list(CAL.daily_closed_before(df, ref_close, n=1)["trade_date"]), [20250103])

        # Before all daily bars -> empty DataFrame
        early = CAL.daily_closed_before(df, CAL.date_hm_to_ts(20250101, "15:00"))
        self.assertTrue(early.empty)
        self.assertEqual(list(early.columns), list(df.columns))

    def test_format_relative_labels_and_gap(self) -> None:
        cal_dates = [20250102, 20250103, 20250106, 20250107]
        df = pd.DataFrame(
            [
                {"trade_date": 20250102, "slot": "09:30", "open": 100.0, "close": 100.0},
                {"trade_date": 20250103, "slot": "14:00", "open": 100.2, "close": 100.0},  # +0.2% no gap
                {"trade_date": 20250106, "slot": "09:30", "open": 101.4, "close": 102.0},  # +1.4% gap
                {"trade_date": 20250107, "slot": "09:30", "open": 100.98, "close": 101.0},  # -1.0% gap
            ]
        )
        labels = CAL.format_relative_labels(df, anchor_trade_date=20250103, trading_dates=cal_dates)
        self.assertEqual(labels[0], "D-1 10:30")
        self.assertEqual(labels[1], "D0 15:00")
        self.assertNotIn("跳空", labels[1])
        self.assertEqual(labels[2], "D+1 10:30 跳空+1.4%")
        self.assertEqual(labels[3], "D+2 10:30 跳空-1.0%")
        for lbl in labels:
            self.assertIsNone(re.search(r"202\d", lbl))


class TestCache(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "test_ashare.sqlite"
        self.cache = AShareCache(self.db_path)

    def tearDown(self) -> None:
        self.cache.close()
        self._tmp.cleanup()

    def test_crud_and_stats(self) -> None:
        dates = [20240102, 20240103, 20240104, 20240105, 20240108, 20240109]
        self.assertEqual(self.cache.upsert_calendar(dates), len(dates))
        self.assertEqual(self.cache.get_trading_dates(20240103, 20240108), [20240103, 20240104, 20240105, 20240108])

        self.cache.upsert_stock_meta(
            [
                {"code": "600519.SH", "name": "贵州茅台", "industry_code": "801120.SI", "industry_name": "食品饮料", "list_date": 20010827},
                {"code": "300750.SZ", "name": "宁德时代", "industry_code": "801730.SI", "industry_name": "电力设备", "list_date": 20180611},
            ]
        )
        self.assertEqual(self.cache.get_stock_meta("600519.SH")["name"], "贵州茅台")
        self.assertIsNone(self.cache.get_stock_meta("000001.SZ"))
        self.assertEqual(len(self.cache.get_stock_meta()), 2)

        self.cache.upsert_daily_bars(_make_daily_records("600519.SH", dates, [100, 101, 102, 103, 104, 105]))
        self.cache.upsert_bars_60m(_make_60m_records("600519.SH", dates, 100.0))
        self.cache.upsert_index_daily(
            [
                {"code": "000300.SH", "trade_date": d, "open": 3500 + i, "high": 3510 + i, "low": 3490 + i, "close": 3500 + i * 10, "volume": 1e8, "amount": 1e11}
                for i, d in enumerate(dates)
            ]
        )

        cs = self.cache.get_cross_section(20240104)
        self.assertEqual(len(cs), 1)
        self.assertEqual(cs.iloc[0]["industry_name"], "食品饮料")

        idx_win = self.cache.get_index_window("000300.SH", 20240108, n_days=3)
        self.assertEqual(list(idx_win["trade_date"]), [20240104, 20240105, 20240108])

        st = self.cache.stats()
        self.assertEqual(st["stock_count"], 2)
        self.assertEqual(st["mainboard_count"], 1)
        self.assertEqual(st["daily_rows"], 6)
        self.assertEqual(st["bars_60m_rows"], 24)
        self.assertEqual(st["index_count"], 1)
        self.assertEqual(st["calendar_days"], 6)
        self.assertEqual((st["min_date"], st["max_date"]), (20240102, 20240109))

    def test_point_in_time_forward_adjustment_no_future_leak(self) -> None:
        # Simulate a 2-for-1 split on 20240105: raw close halves 200 -> 100, adj_factor doubles 1.0 -> 2.0
        dates = [20240102, 20240103, 20240104, 20240105, 20240108]
        raw_closes = [200.0, 202.0, 204.0, 102.0, 104.0]
        factors = [1.0, 1.0, 1.0, 2.0, 2.0]
        self.cache.upsert_calendar(dates)
        self.cache.upsert_daily_bars(_make_daily_records("600000.SH", dates, raw_closes, adj_factors=factors))

        # Before split (as_of=20240104): historical prices MUST remain unadjusted (~200-204)
        pre = self.cache.load_daily_adjusted("600000.SH", as_of_date=20240104)
        self.assertEqual(list(pre["trade_date"]), [20240102, 20240103, 20240104])
        np.testing.assert_allclose(pre["close"].values, [200.0, 202.0, 204.0])

        # Verify adding a LATER split (adj_factor=4.0 on 20240109) does NOT change as_of=20240104 view
        self.cache.upsert_daily_bars(_make_daily_records("600000.SH", [20240109], [52.0], adj_factors=[4.0]))
        pre_after = self.cache.load_daily_adjusted("600000.SH", as_of_date=20240104)
        np.testing.assert_allclose(pre_after["close"].values, pre["close"].values)

        # Post-split (as_of=20240108): pre-split prices halved cleanly to match post-split basis!
        post = self.cache.load_daily_adjusted("600000.SH", as_of_date=20240108)
        np.testing.assert_allclose(post["close"].values, [100.0, 101.0, 102.0, 102.0, 104.0])

        # Missing adj_factor on as_of_date falls back to latest factor <= as_of_date
        fallback = self.cache.load_daily_adjusted("600000.SH", as_of_date=20240106)
        np.testing.assert_allclose(fallback["close"].values, [100.0, 101.0, 102.0, 102.0])

        # Forward returns across split remain exact economic returns: 204 -> 102*2 == 0%, 204 -> 104*2 == +1.96%
        fwd = self.cache.get_forward_daily_returns("600000.SH", as_of_date=20240104, horizons=(1, 2, 10))
        self.assertAlmostEqual(fwd["ret_1d"], 0.0, places=6)
        self.assertAlmostEqual(fwd["ret_2d"], 104.0 / 102.0 - 1.0, places=6)
        self.assertIsNone(fwd["ret_10d"])

    def test_load_60m_adjusted_and_indicators(self) -> None:
        dates = [20240102 + i for i in range(6)]
        self.cache.upsert_calendar(dates)
        factors = [1.0, 1.0, 1.0, 2.0, 2.0, 2.0]
        self.cache.upsert_daily_bars(_make_daily_records("000001.SZ", dates, [20.0, 20.2, 20.4, 10.2, 10.4, 10.6], adj_factors=factors))
        bars = _make_60m_records("000001.SZ", dates, 20.0)
        self.cache.upsert_bars_60m(bars)

        df = self.cache.load_60m_adjusted("000001.SZ", as_of_date=dates[-1])
        expected_cols = {
            "time", "close_time", "trade_date", "slot",
            "open", "high", "low", "close",
            "volume", "tick_volume", "amount",
            "pre_close", "high_limited", "low_limited",
            "is_st", "is_suspended", "atr", "ema20",
        }
        self.assertTrue(expected_cols.issubset(set(df.columns)))
        # First bar (factor 1.0, anchor 2.0) must be scaled by 0.5
        self.assertAlmostEqual(df["open"].iloc[0], bars[0]["open"] * 0.5, places=6)
        # Wilder 14 ATR starts at index 13; EMA20 starts at index 19
        self.assertTrue(pd.isna(df["atr"].iloc[12]))
        self.assertTrue(pd.notna(df["atr"].iloc[13]))
        self.assertTrue(pd.isna(df["ema20"].iloc[18]))
        self.assertTrue(pd.notna(df["ema20"].iloc[19]))
        np.testing.assert_allclose(df["tick_volume"].values, df["volume"].values)

    def test_industry_ranks(self) -> None:
        dates = [20240102 + i for i in range(6)]
        self.cache.upsert_stock_meta(
            [
                {"code": "600519.SH", "name": "A", "industry_code": "IND_A", "industry_name": "食品饮料", "list_date": 20010101},
                {"code": "601318.SH", "name": "B", "industry_code": "IND_B", "industry_name": "非银金融", "list_date": 20070101},
            ]
        )
        rows = []
        for i, d in enumerate(dates):
            rows.append({"code": "000300.SH", "trade_date": d, "open": 100, "high": 100, "low": 100, "close": 100 + i, "volume": 1, "amount": 1})
            rows.append({"code": "IND_A", "trade_date": d, "open": 100, "high": 100, "low": 100, "close": 100.0 + i * 2, "volume": 1, "amount": 1})  # +10%
            rows.append({"code": "IND_B", "trade_date": d, "open": 100, "high": 100, "low": 100, "close": 100.0 - i * 1, "volume": 1, "amount": 1})  # -5%
        self.cache.upsert_index_daily(rows)
        ranks = self.cache.get_industry_ranks(dates[-1], lookback=5)
        self.assertEqual(list(ranks.columns), ["code", "name", "ret_5d", "ret_20d"])
        self.assertEqual(list(ranks["code"]), ["IND_A", "IND_B"])
        self.assertEqual(list(ranks["name"]), ["食品饮料", "非银金融"])
        self.assertAlmostEqual(ranks.iloc[0]["ret_5d"], 0.10, places=6)
        self.assertAlmostEqual(ranks.iloc[1]["ret_5d"], -0.05, places=6)

    def test_has_60m_coverage(self) -> None:
        dates = [20240102, 20240103, 20240104, 20240105]
        self.cache.upsert_calendar(dates)
        self.cache.upsert_daily_bars(_make_daily_records("600519.SH", dates, [10, 10, 10, 10], suspended={20240104}))
        self.assertFalse(self.cache.has_60m_coverage("600519.SH", 20240102, 20240105))
        # Only non-suspended days present -> covered!
        self.cache.upsert_bars_60m(_make_60m_records("600519.SH", [20240102, 20240103, 20240105]))
        self.assertTrue(self.cache.has_60m_coverage("600519.SH", 20240102, 20240105))
        # Partial coverage -> False
        self.assertFalse(self.cache.has_60m_coverage("600000.SH", 20240102, 20240105))

    def test_has_60m_coverage_requires_all_four_slots(self) -> None:
        dates = [20240102, 20240103]
        self.cache.upsert_calendar(dates)
        self.cache.upsert_daily_bars(_make_daily_records("600519.SH", dates, [10.0, 10.0]))

        # Day 1 has every slot; day 2 only has two -> coverage must fail.
        partial = [
            r for r in _make_60m_records("600519.SH", dates)
            if not (r["trade_date"] == 20240103 and r["slot"] in ("13:00", "14:00"))
        ]
        self.cache.upsert_bars_60m(partial)
        self.assertFalse(self.cache.has_60m_coverage("600519.SH", 20240102, 20240103))

        # Fill the remaining two slots -> full coverage now passes.
        self.cache.upsert_bars_60m(_make_60m_records("600519.SH", dates))
        self.assertTrue(self.cache.has_60m_coverage("600519.SH", 20240102, 20240103))

    def test_calendar_aligned_forward_returns_and_maturity_date(self) -> None:
        dates = [20240102, 20240103, 20240104, 20240105, 20240108, 20240109, 20240110, 20240111]
        self.cache.upsert_calendar(dates)
        # Stock is missing 20240105 / 20240108 / 20240109 -> horizon must not shift.
        stock_dates = [20240102, 20240103, 20240104, 20240110, 20240111]
        stock_closes = [10.0, 10.5, 11.0, 12.0, 12.5]
        self.cache.upsert_daily_bars(_make_daily_records("600000.SH", stock_dates, stock_closes))
        # Benchmark also missing 20240105 -> exact-date lookup must return None (never mismatched).
        self.cache.upsert_index_daily(
            [
                {"code": "000300.SH", "trade_date": d, "open": c, "high": c, "low": c,
                 "close": c, "volume": 1e8, "amount": 1e10}
                for d, c in zip([20240102, 20240103, 20240104, 20240110, 20240111],
                                [100.0, 101.0, 102.0, 105.0, 106.0])
            ]
        )

        # Calendar pos 2 = 20240104; +1 -> 20240105 (row missing), +4 -> 20240110, +5 -> 20240111.
        fwd = self.cache.get_forward_daily_returns("600000.SH", 20240104, horizons=(1, 4, 5))
        self.assertIsNone(fwd["ret_1d"])
        self.assertEqual(fwd["date_1d"], 20240105)      # exact calendar target, no row -> None
        self.assertAlmostEqual(fwd["ret_4d"], 12.0 / 11.0 - 1.0, places=8)
        self.assertEqual(fwd["date_4d"], 20240110)
        self.assertAlmostEqual(fwd["ret_5d"], 12.5 / 11.0 - 1.0, places=8)
        self.assertEqual(fwd["date_5d"], 20240111)
        self.assertEqual(fwd["max_maturity_date"], 20240111)

        bench = self.cache.get_index_forward_returns_by_dates(
            "000300.SH", 20240104, {1: 20240105, 4: 20240110, 5: 20240111},
        )
        self.assertIsNone(bench[1])
        self.assertAlmostEqual(bench[4], 105.0 / 102.0 - 1.0, places=8)
        self.assertAlmostEqual(bench[5], 106.0 / 102.0 - 1.0, places=8)

    def test_get_stock_daily_window_and_threads(self) -> None:
        dates = [20240101 + i for i in range(1, 26)]
        self.cache.upsert_calendar(dates)
        self.cache.upsert_daily_bars(_make_daily_records("600036.SH", dates, [30.0 + i * 0.1 for i in range(25)]))
        win = self.cache.get_stock_daily_window("600036.SH", dates[-1], n_days=10)
        self.assertEqual(len(win), 10)
        self.assertEqual(int(win["trade_date"].iloc[-1]), dates[-1])
        self.assertTrue(win["ema20"].notna().any())

        errors: list[Exception] = []

        def worker() -> None:
            try:
                for _ in range(10):
                    _ = self.cache.stats()
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])

    def test_upsert_daily_bars_null_factor_and_coalesce_guard(self) -> None:
        base = {
            "code": "600000.SH", "trade_date": 20240102,
            "open": 10.0, "high": 10.5, "low": 9.5, "close": 10.0,
            "volume": 1000.0, "amount": 10000.0,
        }
        self.cache.upsert_daily_bars([dict(base)])
        row = self.cache.get_cross_section(20240102).iloc[0]
        # Missing adj_factor / limit prices / pre_close must be NULL, never 1.0 or 0.0.
        for col in ("adj_factor", "pre_close", "high_limited", "low_limited"):
            self.assertTrue(pd.isna(row[col]), msg=f"{col} must be NULL")
        # 未提供 is_st（None）时必须存 NULL，而不是伪造 0。
        self.assertTrue(pd.isna(row["is_st"]))

        self.cache.upsert_daily_bars([dict(
            base, adj_factor=2.0, pre_close=10.0,
            high_limited=11.0, low_limited=9.0,
        )])
        row2 = self.cache.get_cross_section(20240102).iloc[0]
        self.assertAlmostEqual(float(row2["adj_factor"]), 2.0)
        self.assertAlmostEqual(float(row2["pre_close"]), 10.0)

        # A re-ingest without is_st must store NULL and preserve the historical ST=1.
        self.cache.upsert_daily_bars([dict(
            base, adj_factor=2.0, pre_close=10.0,
            high_limited=11.0, low_limited=9.0, is_st=1,
        )])
        row_st = self.cache.get_cross_section(20240102).iloc[0]
        self.assertEqual(int(row_st["is_st"]), 1)

        # Re-ingesting the same bar without factors/limits/ST flags must NOT wipe
        # valid history (ON CONFLICT COALESCE): adj_factor, pre_close, both limit
        # prices and is_st=1 are all protected from an empty response.
        self.cache.upsert_daily_bars([dict(base)])
        row3 = self.cache.get_cross_section(20240102).iloc[0]
        self.assertAlmostEqual(float(row3["adj_factor"]), 2.0)
        self.assertAlmostEqual(float(row3["pre_close"]), 10.0)
        self.assertAlmostEqual(float(row3["high_limited"]), 11.0)
        self.assertAlmostEqual(float(row3["low_limited"]), 9.0)
        self.assertEqual(int(row3["is_st"]), 1)

        # Non-positive factor values are treated as missing, never overwriting 2.0.
        self.cache.upsert_daily_bars([dict(base, adj_factor=0.0)])
        row4 = self.cache.get_cross_section(20240102).iloc[0]
        self.assertAlmostEqual(float(row4["adj_factor"]), 2.0)

    def test_read_side_forward_fills_factors_and_fails_closed(self) -> None:
        dates = [20240102, 20240103, 20240104]
        # Only 20240102 carries a valid factor; later rows are NULL in the DB.
        self.cache.upsert_daily_bars(_make_daily_records(
            "600001.SH", dates, [10.0, 10.2, 10.4], adj_factors=[2.0, None, None]))
        df = self.cache.load_daily_adjusted("600001.SH", as_of_date=dates[-1])
        # Forward-fill 2.0/2.0 == 1.0 for every row (a naive 1.0 default would halve them).
        np.testing.assert_allclose(df["close"].values, [10.0, 10.2, 10.4])

        # A window that starts AFTER the only stored factor row must still look back
        # into DB history instead of falling back to ratio 1.0 / unadjusted prices.
        later = self.cache.load_daily_adjusted(
            "600001.SH", as_of_date=dates[-1], start_date=dates[1])
        np.testing.assert_allclose(later["close"].values, [10.2, 10.4])

        # Whole segment without any valid factor -> fail-closed, neither daily nor 60m.
        self.cache.upsert_daily_bars(_make_daily_records(
            "600002.SH", dates, [10.0, 10.0, 10.0],
            adj_factors=[None, None, None]))
        self.cache.upsert_bars_60m(_make_60m_records("600002.SH", dates))
        with self.assertRaises(ValueError):
            self.cache.load_daily_adjusted("600002.SH", as_of_date=dates[-1])
        with self.assertRaises(ValueError):
            self.cache.load_60m_adjusted("600002.SH", as_of_date=dates[-1])

    def test_upsert_60m_bars_dedupes_by_code_date_slot(self) -> None:
        d = 20240102
        self.cache.upsert_daily_bars(_make_daily_records("600519.SH", [d], [10.0]))
        recs = _make_60m_records("600519.SH", [d])
        # Duplicate 09:30 slot with a different ts: only the last one may survive.
        dup = dict(recs[0], ts=recs[0]["ts"] + 1, close=99.0)
        self.cache.upsert_bars_60m(recs + [dup])
        self.assertEqual(self.cache.stats()["bars_60m_rows"], 4)
        df = self.cache.load_60m_adjusted("600519.SH", as_of_date=d)
        self.assertEqual(len(df), 4)
        slot_930 = df[df["slot"] == "09:30"].iloc[0]
        self.assertAlmostEqual(float(slot_930["close"]), 99.0)

    def test_has_60m_coverage_trading_dates_and_slot_integrity(self) -> None:
        d1, d2 = 20240102, 20240103
        self.cache.upsert_calendar([d1, d2])
        self.cache.upsert_daily_bars(_make_daily_records("600519.SH", [d1], [10.0]))
        self.cache.upsert_bars_60m(_make_60m_records("600519.SH", [d1]))

        self.assertTrue(self.cache.has_60m_coverage(
            "600519.SH", d1, d1, trading_dates=[d1]))
        self.assertFalse(self.cache.has_60m_coverage(
            "600519.SH", d1, d2, trading_dates=[d1, d2]))
        # Trading dates outside [begin, end] leave nothing to verify -> fail-closed.
        self.assertFalse(self.cache.has_60m_coverage(
            "600519.SH", d1, d1, trading_dates=[20240109]))
        self.assertFalse(self.cache.has_60m_coverage(
            "600519.SH", d1, d1, trading_dates=[]))

        # Duplicate canonical slot (bypassing upsert dedupe) must invalidate coverage.
        self.cache._conn.execute(
            "INSERT INTO bars_60m(code, ts, close_ts, trade_date, slot, "
            "open, high, low, close, volume, amount) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            ("600519.SH", 123456789, 123456789, d1, "09:30",
             10.0, 10.1, 9.9, 10.0, 100.0, 1000.0),
        )
        self.cache._conn.commit()
        self.assertFalse(self.cache.has_60m_coverage(
            "600519.SH", d1, d1, trading_dates=[d1]))

        # An extra non-canonical slot is also rejected even with the 4 canonical ones.
        self.cache._conn.execute(
            "DELETE FROM bars_60m WHERE ts = ?", (123456789,))
        self.cache._conn.execute(
            "INSERT INTO bars_60m(code, ts, close_ts, trade_date, slot, "
            "open, high, low, close, volume, amount) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            ("600519.SH", 123456790, 123456790, d1, "11:30",
             10.0, 10.1, 9.9, 10.0, 100.0, 1000.0),
        )
        self.cache._conn.commit()
        self.assertFalse(self.cache.has_60m_coverage(
            "600519.SH", d1, d1, trading_dates=[d1]))

    def test_upsert_daily_bars_is_suspended_coalesce(self) -> None:
        base = {
            "code": "600000.SH", "trade_date": 20240102,
            "open": 10.0, "high": 10.5, "low": 9.5, "close": 10.0,
            "volume": 1000.0, "amount": 10000.0,
        }
        self.cache.upsert_daily_bars([dict(base, is_suspended=1)])
        row = self.cache.get_cross_section(20240102).iloc[0]
        self.assertEqual(int(row["is_suspended"]), 1)

        # A re-ingest without the suspension field must store NULL and let the
        # ON CONFLICT COALESCE preserve the confirmed historical marker.
        self.cache.upsert_daily_bars([dict(base, close=10.1)])
        row2 = self.cache.get_cross_section(20240102).iloc[0]
        self.assertEqual(int(row2["is_suspended"]), 1)
        self.assertAlmostEqual(float(row2["close"]), 10.1)

        # NaN is also "unknown": it must not overwrite the stored marker.
        self.cache.upsert_daily_bars([dict(base, is_suspended=float("nan"))])
        self.assertEqual(
            int(self.cache.get_cross_section(20240102).iloc[0]["is_suspended"]), 1)

        # An explicitly known resumption (0) is a real state change and applies.
        self.cache.upsert_daily_bars([dict(base, is_suspended=0)])
        self.assertEqual(
            int(self.cache.get_cross_section(20240102).iloc[0]["is_suspended"]), 0)

        # Brand-new rows without a flag stay NULL (unknown), never 0.
        self.cache.upsert_daily_bars([dict(base, trade_date=20240103)])
        fresh = self.cache.get_cross_section(20240103).iloc[0]
        self.assertTrue(pd.isna(fresh["is_suspended"]))

    def test_has_60m_coverage_calendar_denominator_and_missing_daily(self) -> None:
        d1, d2, d3 = 20240102, 20240103, 20240104
        self.cache.upsert_calendar([d1, d2, d3])
        # d3 is confirmed suspended; d1/d3 have daily rows.
        self.cache.upsert_daily_bars(_make_daily_records(
            "600519.SH", [d1, d3], [10.0, 10.0], suspended={d3}))
        # 60m rows exist for d2, but d2 has NO daily status row: the day cannot
        # be proven complete, even though 4 slots are present.
        self.cache.upsert_bars_60m(_make_60m_records("600519.SH", [d1, d2]))
        self.assertFalse(self.cache.has_60m_coverage("600519.SH", d1, d3))
        self.assertFalse(self.cache.has_60m_coverage(
            "600519.SH", d1, d3, trading_dates=[d1, d2, d3]))

        # Add the missing daily status row for d2 -> coverage now passes.
        self.cache.upsert_daily_bars(_make_daily_records("600519.SH", [d2], [10.0]))
        self.assertTrue(self.cache.has_60m_coverage("600519.SH", d1, d3))
        # Explicit trading_dates still drop the confirmed suspended day.
        self.assertTrue(self.cache.has_60m_coverage(
            "600519.SH", d1, d3, trading_dates=[d1, d3]))

    def test_wilder_atr_ignores_non_positive_and_nan_prices(self) -> None:
        rows = [
            {"high": 10.0 + i * 0.1, "low": 9.0 + i * 0.1, "close": 9.5 + i * 0.1}
            for i in range(20)
        ]
        rows[15] = {"high": 0.0, "low": float("nan"), "close": -1.0}
        atr = _wilder_atr(pd.DataFrame(rows), 14)
        self.assertTrue(pd.notna(atr.iloc[14]))
        # 坏行不参与 TR：既不能把 ATR 污染成 NaN，也不能让它突然爆量。
        self.assertAlmostEqual(
            float(atr.iloc[15]), float(atr.iloc[14]), places=6)
        self.assertTrue(pd.notna(atr.iloc[16]))
        self.assertGreater(float(atr.iloc[16]), 0.0)
        self.assertLess(float(atr.iloc[16]), 5.0)

    def test_resumed_daily_atr_uses_close_before_suspension(self) -> None:
        code = "600519.SH"
        dates = list(range(20240102, 20240118))
        records = _make_daily_records(code, dates[:14] + dates[-1:], [10.0] * 15)
        records[-1].update(open=19.0, high=20.0, low=19.0, close=19.5)
        self.cache.upsert_daily_bars(records)
        GD._upsert_suspension_status_rows(
            self.cache, [{"code": code, "trade_date": dates[-2], "is_st": 0}],
        )
        adjusted = self.cache.load_daily_adjusted(code, dates[-1])
        self.assertEqual(list(adjusted["trade_date"]), dates)
        self.assertTrue(pd.isna(adjusted.iloc[-2]["close"]))
        self.assertEqual(int(adjusted.iloc[-2]["is_suspended"]), 1)
        self.assertAlmostEqual(adjusted.iloc[-1]["atr"], (13 * 1.0 + 10.0) / 14)
        self.assertAlmostEqual(_wilder_atr(adjusted, 1).iloc[-1], 10.0)

    def test_stale_index_window_and_industry_ranks_log_warnings(self) -> None:
        dates = [20240102, 20240103]
        self.cache.upsert_stock_meta([{
            "code": "600519.SH", "name": "A",
            "industry_code": "IND_A", "industry_name": "食品饮料",
            "list_date": 20010101,
        }])
        self.cache.upsert_index_daily([
            {"code": "000300.SH", "trade_date": d, "open": 100, "high": 100,
             "low": 100, "close": 100.0, "volume": 1, "amount": 1}
            for d in dates
        ] + [
            {"code": "IND_A", "trade_date": d, "open": 100, "high": 100,
             "low": 100, "close": 100.0 + i, "volume": 1, "amount": 1}
            for i, d in enumerate(dates)
        ])

        with self.assertLogs("ashare.cache", level="WARNING") as cm:
            win = self.cache.get_index_window("000300.SH", 20240110, n_days=5)
        self.assertEqual(int(win["trade_date"].iloc[-1]), 20240103)
        self.assertTrue(any("stale" in msg for msg in cm.output), cm.output)

        with self.assertLogs("ashare.cache", level="WARNING") as cm2:
            ranks = self.cache.get_industry_ranks(20240110, lookback=5)
        self.assertFalse(ranks.empty)
        self.assertTrue(any("stale" in msg for msg in cm2.output), cm2.output)


class TestGalaxyDataOffline(unittest.TestCase):
    def test_normalize_60m_timestamps_open_and_close_styles(self) -> None:
        open_dts = [
            datetime.datetime(2025, 1, 2, 9, 30),
            datetime.datetime(2025, 1, 2, 10, 30),
            datetime.datetime(2025, 1, 2, 13, 0),
            datetime.datetime(2025, 1, 2, 14, 0),
        ]
        close_dts = [
            datetime.datetime(2025, 1, 2, 10, 30),
            datetime.datetime(2025, 1, 2, 11, 30),
            datetime.datetime(2025, 1, 2, 14, 0),
            datetime.datetime(2025, 1, 2, 15, 0),
        ]
        res_open = normalize_60m_timestamps(open_dts)
        res_close = normalize_60m_timestamps(close_dts)
        self.assertEqual(res_open, res_close)
        self.assertEqual([r[3] for r in res_open], ["09:30", "10:30", "13:00", "14:00"])

    def test_missing_credentials_raises_without_leaking(self) -> None:
        with mock.patch.dict(os.environ, {"AD_USERNAME": "SECRET_USER_XYZ"}, clear=True):
            client = GalaxyDataClient()
            with self.assertRaises(RuntimeError) as ctx:
                client.__enter__()
            msg = str(ctx.exception)
            self.assertIn("AD_PASSWORD", msg)
            self.assertNotIn("SECRET_USER_XYZ", msg)

    def test_enter_skips_trade_center_init_and_restores_hook(self) -> None:
        init_cgst_calls: list[tuple] = []

        def fake_orig_init_cgst(username, password):
            init_cgst_calls.append((username, password))

        fake_trade = SimpleNamespace(init_cgst=fake_orig_init_cgst)
        login_calls: list[dict] = []

        # Build a fake login function whose __globals__ mimics AmazingData.login.tgw_login.login
        ns: dict = {"trade": fake_trade, "login_calls": login_calls}
        exec(
            "def fake_login(username, password, host, port):\n"
            "    trade.init_cgst(username, password)\n"
            "    login_calls.append({'username': username, 'host': host, 'port': port})\n"
            "    return True\n",
            ns,
        )

        fake_base = mock.Mock()
        fake_base.get_calendar.return_value = [20250102, 20250103]
        fake_ad = SimpleNamespace(
            login=ns["fake_login"],
            logout=mock.Mock(),
            BaseData=lambda: fake_base,
            MarketData=lambda cal: mock.Mock(),
            InfoData=lambda: mock.Mock(),
        )

        env = {
            "AD_USERNAME": "u_test",
            "AD_PASSWORD": "p_test",
            "AD_HOST": "127.0.0.1",
            "AD_PORT": "8600",
        }
        with mock.patch.dict(os.environ, env, clear=False), mock.patch.dict(sys.modules, {"AmazingData": fake_ad}):
            with GalaxyDataClient() as client:
                self.assertEqual(client._calendar, [20250102, 20250103])

        self.assertEqual(len(login_calls), 1)
        self.assertEqual(init_cgst_calls, [])
        self.assertIs(fake_trade.init_cgst, fake_orig_init_cgst)

    def test_enter_restores_trade_center_hook_on_login_error(self) -> None:
        def fake_orig_init_cgst(username, password):
            raise AssertionError("trade.init_cgst should not be called")

        fake_trade = SimpleNamespace(init_cgst=fake_orig_init_cgst)
        ns: dict = {"trade": fake_trade}
        exec(
            "def failing_login(username, password, host, port):\n"
            "    trade.init_cgst(username, password)\n"
            "    raise RuntimeError('tgw failure')\n",
            ns,
        )
        fake_ad = SimpleNamespace(login=ns["failing_login"])
        env = {
            "AD_USERNAME": "u_test",
            "AD_PASSWORD": "p_test",
            "AD_HOST": "127.0.0.1",
            "AD_PORT": "8600",
        }
        with mock.patch.dict(os.environ, env, clear=False), mock.patch.dict(sys.modules, {"AmazingData": fake_ad}):
            with self.assertRaisesRegex(RuntimeError, "tgw failure"):
                GalaxyDataClient().__enter__()
        self.assertIs(fake_trade.init_cgst, fake_orig_init_cgst)

    def test_select_pilot_codes_stratified_and_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = AShareCache(Path(tmp) / "pilot.sqlite")
            try:
                meta = [
                    {"code": "600519.SH", "name": "贵州茅台", "industry_code": "SW1", "industry_name": "食品", "list_date": 20010101},
                    {"code": "000858.SZ", "name": "五粮液", "industry_code": "SW1", "industry_name": "食品", "list_date": 19980101},
                    {"code": "601318.SH", "name": "中国平安", "industry_code": "SW2", "industry_name": "金融", "list_date": 20070101},
                    {"code": "600036.SH", "name": "招商银行", "industry_code": "SW2", "industry_name": "金融", "list_date": 20020101},
                    {"code": "600900.SH", "name": "长江电力", "industry_code": "SW3", "industry_name": "公用", "list_date": 20030101},
                    {"code": "300750.SZ", "name": "宁德时代", "industry_code": "SW4", "industry_name": "电新", "list_date": 20180101},  # excluded
                ]
                cache.upsert_stock_meta(meta)
                pick1 = select_pilot_codes(cache, n_target=3, seed=42)
                pick2 = select_pilot_codes(cache, n_target=3, seed=42)
                self.assertEqual(pick1, pick2)
                self.assertEqual(len(pick1), 3)
                # Should pick 1 from each mainboard industry (SW1, SW2, SW3), preferring leaders
                self.assertEqual(set(pick1), {"600519.SH", "601318.SH", "600900.SH"})
            finally:
                cache.close()

    def test_mocked_client_sync_workflow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = AShareCache(Path(tmp) / "sync.sqlite")
            try:
                client = GalaxyDataClient(local_info_dir=Path(tmp) / "info")
                client._ad = SimpleNamespace(constant=SimpleNamespace(Period=SimpleNamespace(day=SimpleNamespace(value=10000), min60=SimpleNamespace(value=10006))))
                client._base = mock.Mock()
                client._market = mock.Mock()
                client._info = mock.Mock()

                client._base.get_calendar.return_value = [20250102, 20250103]
                client._base.get_code_list.return_value = ["600519.SH", "300750.SZ", "000001.SZ"]
                client._base.get_code_info.return_value = pd.DataFrame(
                    {"symbol": ["贵州茅台", "宁德时代", "平安银行"]},
                    index=["600519.SH", "300750.SZ", "000001.SZ"],
                )
                client._info.get_stock_basic.return_value = pd.DataFrame(
                    [
                        {"MARKET_CODE": "600519.SH", "LISTDATE": 20010827, "SECURITY_NAME": "贵州茅台"},
                        {"MARKET_CODE": "000001.SZ", "LISTDATE": 19910403, "SECURITY_NAME": "平安银行"},
                    ]
                )
                client._info.get_industry_base_info.return_value = pd.DataFrame(
                    [{"INDEX_CODE": "801120.SI", "LEVEL_TYPE": 1, "LEVEL1_NAME": "食品饮料"}]
                )
                client._info.get_industry_constituent.return_value = {
                    "801120.SI": pd.DataFrame([{"CON_CODE": "600519.SH", "OUTDATE": None, "INDEX_NAME": "食品饮料"}])
                }

                self.assertEqual(client.sync_calendar(cache), 2)
                main_codes = client.sync_universe_meta(cache, local_info_dir=Path(tmp) / "info")
                self.assertEqual(main_codes, ["000001.SZ", "600519.SH"])

                day_df = pd.DataFrame(
                    [
                        {"kline_time": datetime.datetime(2025, 1, 2), "open": 10.0, "high": 10.5, "low": 9.8, "close": 10.2, "volume": 1000, "amount": 10000},
                        {"kline_time": datetime.datetime(2025, 1, 3), "open": 10.2, "high": 10.8, "low": 10.0, "close": 10.6, "volume": 1200, "amount": 12000},
                    ]
                )
                client._market.query_kline.return_value = {"600519.SH": day_df, "000001.SZ": day_df, "000001.SH": day_df, "000300.SH": day_df}
                client._info.get_industry_daily.return_value = {
                    "801120.SI": pd.DataFrame([{"TRADE_DATE": "20250102", "OPEN": 100, "HIGH": 102, "LOW": 99, "CLOSE": 101, "VOLUME": 10, "AMOUNT": 1000}])
                }
                client._base.get_backward_factor.return_value = pd.DataFrame({"600519.SH": [1.0, 1.0], "000001.SZ": [1.0, 1.0]}, index=[20250102, 20250103])
                client._info.get_history_stock_status.side_effect = RuntimeError("unavailable")

                idx_res = client.sync_indices(cache, 20250102, 20250103)
                self.assertEqual(idx_res["main_indices"], 2)
                self.assertEqual(idx_res["industry_indices"], 1)

                n_daily = client.sync_daily_bars(cache, main_codes, 20250102, 20250103)
                self.assertEqual(n_daily, 4)

                # ensure_60m_bars fetches once then skips on cached coverage
                bar_60m_df = pd.DataFrame(
                    [
                        {"kline_time": datetime.datetime(2025, 1, 2, 10, 30), "open": 10.0, "high": 10.2, "low": 9.9, "close": 10.1, "volume": 100, "amount": 1000},
                        {"kline_time": datetime.datetime(2025, 1, 2, 11, 30), "open": 10.1, "high": 10.3, "low": 10.0, "close": 10.2, "volume": 100, "amount": 1000},
                        {"kline_time": datetime.datetime(2025, 1, 2, 14, 0), "open": 10.2, "high": 10.4, "low": 10.1, "close": 10.3, "volume": 100, "amount": 1000},
                        {"kline_time": datetime.datetime(2025, 1, 2, 15, 0), "open": 10.1, "high": 10.3, "low": 10.0, "close": 10.2, "volume": 100, "amount": 1000},
                        {"kline_time": datetime.datetime(2025, 1, 3, 10, 30), "open": 10.2, "high": 10.4, "low": 10.1, "close": 10.3, "volume": 100, "amount": 1000},
                        {"kline_time": datetime.datetime(2025, 1, 3, 11, 30), "open": 10.3, "high": 10.5, "low": 10.2, "close": 10.4, "volume": 100, "amount": 1000},
                        {"kline_time": datetime.datetime(2025, 1, 3, 14, 0), "open": 10.4, "high": 10.6, "low": 10.3, "close": 10.5, "volume": 100, "amount": 1000},
                        {"kline_time": datetime.datetime(2025, 1, 3, 15, 0), "open": 10.3, "high": 10.5, "low": 10.2, "close": 10.4, "volume": 100, "amount": 1000},
                    ]
                )
                client._market.query_kline.return_value = {"600519.SH": bar_60m_df}
                # Full 4-slot coverage per active day is now required before skipping a refetch.
                self.assertEqual(client.ensure_60m_bars(cache, "600519.SH", 20250102, 20250103), 8)
                client._market.query_kline.reset_mock()
                self.assertEqual(client.ensure_60m_bars(cache, "600519.SH", 20250102, 20250103), 0)
                client._market.query_kline.assert_not_called()
            finally:
                cache.close()

    def _mock_sync_client(self, tmp: str) -> GalaxyDataClient:
        client = GalaxyDataClient(local_info_dir=Path(tmp) / "info")
        client._ad = SimpleNamespace(constant=SimpleNamespace(
            Period=SimpleNamespace(
                day=SimpleNamespace(value=10000),
                min60=SimpleNamespace(value=10006),
            )))
        client._base = mock.Mock()
        client._market = mock.Mock()
        client._info = mock.Mock()
        return client

    def test_norm_date_int_distinguishes_8_10_13_digit_values(self) -> None:
        self.assertEqual(_norm_date_int(20250102), 20250102)
        self.assertEqual(_norm_date_int("20250102"), 20250102)
        self.assertEqual(_norm_date_int(20250102.0), 20250102)
        self.assertEqual(_norm_date_int(np.int64(20250102)), 20250102)
        # 10-digit epoch seconds and 13-digit epoch milliseconds (both UTC+8).
        self.assertEqual(_norm_date_int(1704153600), 20240102)
        self.assertEqual(_norm_date_int(1704153600000), 20240102)
        self.assertEqual(_norm_date_int("1704153600"), 20240102)
        self.assertEqual(_norm_date_int("1704153600000"), 20240102)
        self.assertEqual(_norm_date_int(pd.Timestamp("2025-01-02 09:30")), 20250102)
        self.assertEqual(_norm_date_int(datetime.datetime(2025, 1, 2, 15, 0)), 20250102)
        for bad in (None, 0, True, False, float("nan"), "20240230", "nan", "", "N/A"):
            self.assertIsNone(_norm_date_int(bad), msg=repr(bad))

    def test_get_factors_for_batch_reraises_with_exc_info(self) -> None:
        client = GalaxyDataClient()
        client._base = mock.Mock()
        client._base.get_backward_factor.side_effect = RuntimeError("factor boom")
        with self.assertLogs("ashare.galaxy_data", level="ERROR") as cm:
            with self.assertRaisesRegex(RuntimeError, "factor boom"):
                client._get_factors_for_batch(["600519.SH"], "/tmp/info")
        self.assertEqual(client._factor_cache, {})
        errors = [rec for rec in cm.records if rec.levelname == "ERROR"]
        self.assertTrue(errors)
        self.assertIsNotNone(errors[0].exc_info)
        self.assertTrue(any("traceback" in line.lower() or "RuntimeError" in line
                            for line in cm.output), cm.output)

    def test_sync_daily_missing_status_does_not_guess_st_or_pre_close(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = AShareCache(Path(tmp) / "status.sqlite")
            try:
                # A stale current name containing "ST" must never drive historical ST flags.
                cache.upsert_stock_meta([{
                    "code": "600519.SH", "name": "ST茅台", "industry_code": "",
                    "industry_name": "", "list_date": 20010827,
                }])
                client = self._mock_sync_client(tmp)
                day_df = pd.DataFrame([
                    {"kline_time": datetime.datetime(2025, 1, 2), "open": 10.0,
                     "high": 10.5, "low": 9.8, "close": 10.2,
                     "volume": 1000, "amount": 10000},
                    {"kline_time": datetime.datetime(2025, 1, 3), "open": 10.2,
                     "high": 10.8, "low": 10.0, "close": 10.6,
                     "volume": 1200, "amount": 12000},
                ])
                client._market.query_kline.return_value = {"600519.SH": day_df}
                client._base.get_backward_factor.return_value = pd.DataFrame(
                    {"600519.SH": [1.0, 1.0]}, index=[20250102, 20250103])
                client._info.get_history_stock_status.side_effect = RuntimeError("status down")

                self.assertEqual(
                    client.sync_daily_bars(cache, ["600519.SH"], 20250102, 20250103), 2)
                row = cache.get_cross_section(20250102).iloc[0]
                # 历史状态未知时必须写 NULL，绝不伪造非 ST（0）。
                self.assertTrue(pd.isna(row["is_st"]))
                # No fabricated stale pre_close / limit prices.
                self.assertTrue(pd.isna(row["pre_close"]))
                self.assertTrue(pd.isna(row["high_limited"]))
                self.assertTrue(pd.isna(row["low_limited"]))
                self.assertAlmostEqual(float(row["adj_factor"]), 1.0)

                # 历史已知 ST=1 后再次同步仍缺状态：NULL 必须由 COALESCE 保留 1。
                cache.upsert_daily_bars([{
                    "code": "600519.SH", "trade_date": 20250102,
                    "open": 10.0, "high": 10.5, "low": 9.8, "close": 10.2,
                    "volume": 1000.0, "amount": 10000.0, "adj_factor": 1.0,
                    "is_st": 1,
                }])
                self.assertEqual(
                    client.sync_daily_bars(cache, ["600519.SH"], 20250102, 20250103), 2)
                row_resync = cache.get_cross_section(20250102).iloc[0]
                self.assertEqual(int(row_resync["is_st"]), 1)
            finally:
                cache.close()

    def test_sync_daily_missing_factor_blocks_write_and_preserves_old_factor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = AShareCache(Path(tmp) / "factor.sqlite")
            try:
                cache.upsert_daily_bars([{
                    "code": "600519.SH", "trade_date": 20250102,
                    "open": 10.0, "high": 10.5, "low": 9.8, "close": 10.2,
                    "volume": 1000.0, "amount": 10000.0, "adj_factor": 3.0,
                }])
                client = self._mock_sync_client(tmp)
                client._market.query_kline.return_value = {"600519.SH": pd.DataFrame([
                    {"kline_time": datetime.datetime(2025, 1, 2), "open": 10.0,
                     "high": 10.5, "low": 9.8, "close": 10.2,
                     "volume": 1000, "amount": 10000},
                ])}
                # Factor service returns nothing: the whole batch must be blocked
                # before any row is written (no adj_factor=None into the new day).
                client._base.get_backward_factor.return_value = pd.DataFrame()
                client._info.get_history_stock_status.side_effect = RuntimeError("status down")

                with self.assertRaisesRegex(
                    FactorDataUnavailable, "no non-empty positive finite factor"
                ):
                    client.sync_daily_bars(cache, ["600519.SH"], 20250102, 20250102)
                row = cache.get_cross_section(20250102).iloc[0]
                self.assertAlmostEqual(float(row["adj_factor"]), 3.0)
                # No duplicate/new row was inserted by the failed sync.
                self.assertEqual(len(cache.get_cross_section(20250102)), 1)
            finally:
                cache.close()

    def test_sync_daily_empty_factor_on_new_ex_date_prevents_fake_minus_50pct(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = AShareCache(Path(tmp) / "exdiv.sqlite")
            try:
                old_d, new_d = 20250102, 20250103
                cache.upsert_calendar([old_d, new_d])
                # Existing history carries the pre-ex-date factor 2.0.
                cache.upsert_daily_bars([{
                    "code": "600519.SH", "trade_date": old_d,
                    "open": 10.0, "high": 10.5, "low": 9.8, "close": 10.2,
                    "volume": 1000.0, "amount": 10000.0,
                    "adj_factor": 2.0, "pre_close": 10.0,
                    "high_limited": 11.0, "low_limited": 9.0, "is_st": 0,
                }])

                client = self._mock_sync_client(tmp)
                # New ex-dividend day: raw price halves (10.2 -> 5.1), factor must
                # become 1.0.  An empty factor response cannot provide it.
                client._market.query_kline.return_value = {"600519.SH": pd.DataFrame([
                    {"kline_time": datetime.datetime(2025, 1, 2), "open": 10.0,
                     "high": 10.5, "low": 9.8, "close": 10.2,
                     "volume": 1000, "amount": 10000},
                    {"kline_time": datetime.datetime(2025, 1, 3), "open": 5.1,
                     "high": 5.25, "low": 5.05, "close": 5.15,
                     "volume": 1200, "amount": 6000},
                ])}
                client._base.get_backward_factor.return_value = pd.DataFrame()
                client._info.get_history_stock_status.side_effect = RuntimeError("status down")

                with self.assertRaises(FactorDataUnavailable):
                    client.sync_daily_bars(cache, ["600519.SH"], old_d, new_d)

                # The new day must not be written at all: writing adj_factor=NULL
                # would make the read side forward-fill 2.0 and fake a -50% crash.
                self.assertTrue(cache.get_cross_section(new_d).empty)
                old_row = cache.get_cross_section(old_d).iloc[0]
                self.assertAlmostEqual(float(old_row["adj_factor"]), 2.0)
                fwd = cache.get_forward_daily_returns(
                    "600519.SH", old_d, horizons=(1,))
                self.assertIsNone(fwd["ret_1d"])
                self.assertEqual(fwd["date_1d"], new_d)
            finally:
                cache.close()

    def test_get_factors_for_batch_blocks_missing_code_column(self) -> None:
        client = self._mock_sync_client(".")
        client._base.get_backward_factor.return_value = pd.DataFrame(
            {"600519.SH": [1.0]}, index=[20250102])
        with self.assertRaisesRegex(FactorDataUnavailable, "000001.SZ"):
            client._get_factors_for_batch(["600519.SH", "000001.SZ"], ".")
        self.assertIn("600519.SH", client._factor_cache)

    def test_sync_daily_st_status_uses_limit_rate_st(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = AShareCache(Path(tmp) / "st.sqlite")
            try:
                client = self._mock_sync_client(tmp)
                client._market.query_kline.return_value = {"600519.SH": pd.DataFrame([
                    {"kline_time": datetime.datetime(2025, 1, 2), "open": 10.0,
                     "high": 10.4, "low": 9.6, "close": 10.0,
                     "volume": 1000, "amount": 10000},
                ])}
                client._base.get_backward_factor.return_value = pd.DataFrame(
                    {"600519.SH": [1.0]}, index=[20250102])
                client._info.get_history_stock_status.return_value = pd.DataFrame([{
                    "MARKET_CODE": "600519.SH", "TRADE_DATE": 20250102,
                    "IS_ST_SEC": 1, "IS_SUSP_SEC": 0,
                    "PRECLOSE": 10.0, "HIGH_LIMITED": 0.0, "LOW_LIMITED": 0.0,
                }])

                client.sync_daily_bars(cache, ["600519.SH"], 20250102, 20250102)
                row = cache.get_cross_section(20250102).iloc[0]
                self.assertEqual(int(row["is_st"]), 1)
                self.assertAlmostEqual(float(row["high_limited"]), 10.5, places=6)
                self.assertAlmostEqual(float(row["low_limited"]), 9.5, places=6)
            finally:
                cache.close()

    def test_sync_daily_partial_factor_failure_keeps_healthy_and_old_rows(self) -> None:
        for isolated_error in (False, True):
            with self.subTest(isolated_error=isolated_error):
                self._check_partial_factor_failure(isolated_error)

    def _check_partial_factor_failure(self, isolated_error: bool) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = AShareCache(Path(tmp) / "partial_factor.sqlite")
            try:
                # Old rows for the eventually-failing code must survive verbatim.
                cache.upsert_daily_bars([{
                    "code": "000001.SZ", "trade_date": 20250102,
                    "open": 20.0, "high": 20.5, "low": 19.5, "close": 20.0,
                    "volume": 1000.0, "amount": 20000.0,
                    "adj_factor": 2.0, "is_suspended": 1, "is_st": 0,
                }])
                client = self._mock_sync_client(tmp)
                day_df = pd.DataFrame([
                    {"kline_time": datetime.datetime(2025, 1, 2), "open": 10.0,
                     "high": 10.5, "low": 9.8, "close": 10.2,
                     "volume": 1000, "amount": 10000},
                    {"kline_time": datetime.datetime(2025, 1, 3), "open": 10.2,
                     "high": 10.8, "low": 10.0, "close": 10.6,
                     "volume": 1200, "amount": 12000},
                ])
                client._market.query_kline.return_value = {
                    "600519.SH": day_df, "000001.SZ": day_df,
                }
                # 000001.SZ is missing from the factor payload (e.g. an
                # incomplete shared local HDF5); the targeted refetch also fails.
                healthy_factors = pd.DataFrame(
                    {"600519.SH": [1.0, 1.0]}, index=[20250102, 20250103])

                def fetch_factors(codes, **kwargs):
                    if isolated_error and codes == ["000001.SZ"]:
                        raise OSError("isolated symbol unavailable")
                    return healthy_factors

                client._base.get_backward_factor.side_effect = fetch_factors
                client._info.get_history_stock_status.side_effect = RuntimeError("status down")

                written = client.sync_daily_bars(
                    cache, ["600519.SH", "000001.SZ"], 20250102, 20250103)
                # Healthy stock writes both days; failing stock writes nothing.
                self.assertEqual(written, 2)
                self.assertEqual(
                    [f["code"] for f in client.last_factor_failures], ["000001.SZ"])
                self.assertEqual(
                    client.last_factor_failures[0]["reason"],
                    "factor_fetch_error" if isolated_error else "missing_factor",
                )

                healthy = cache.get_cross_section(20250103)
                self.assertEqual(list(healthy["code"]), ["600519.SH"])
                self.assertAlmostEqual(
                    float(healthy.iloc[0]["adj_factor"]), 1.0)

                # The failed code keeps its old 20250102 row untouched and has
                # no 20250103 row (its stale factor could fabricate a fake move).
                old = cache.get_cross_section(20250102)
                old = old[old["code"] == "000001.SZ"].iloc[0]
                self.assertAlmostEqual(float(old["adj_factor"]), 2.0)
                self.assertAlmostEqual(float(old["close"]), 20.0)
                self.assertEqual(int(old["is_suspended"]), 1)
                self.assertTrue(
                    cache.get_cross_section(20250103)
                    .pipe(lambda d: d[d["code"] == "000001.SZ"]).empty
                )
            finally:
                cache.close()

    def test_sync_daily_bypasses_incomplete_shared_hdf5_factor_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = AShareCache(Path(tmp) / "shared_h5.sqlite")
            try:
                # Simulate the pilot-era shared HDF5: it only knows 600519.SH.
                info_dir = (Path(tmp) / "info").resolve()
                h5_dir = info_dir / "basedata" / "backward_factor"
                h5_dir.mkdir(parents=True)
                h5_path = h5_dir / "backward_factor.h5"
                pd.DataFrame(
                    {"600519.SH": [1.0, 1.0]}, index=[20250102, 20250103],
                ).to_hdf(h5_path, key="backward_factor", mode="w")

                client = self._mock_sync_client(tmp)
                day_df = pd.DataFrame([
                    {"kline_time": datetime.datetime(2025, 1, 2), "open": 10.0,
                     "high": 10.5, "low": 9.8, "close": 10.2,
                     "volume": 1000, "amount": 10000},
                    {"kline_time": datetime.datetime(2025, 1, 3), "open": 10.2,
                     "high": 10.8, "low": 10.0, "close": 10.6,
                     "volume": 1200, "amount": 12000},
                ])
                client._market.query_kline.return_value = {
                    "600519.SH": day_df, "000001.SZ": day_df,
                }
                calls: list[tuple[list[str], Path, bool]] = []

                def fake_factor(codes, local_path, is_local=True):
                    calls.append((list(codes), Path(local_path).resolve(), is_local))
                    return pd.DataFrame(
                        {"600519.SH": [1.0, 1.0], "000001.SZ": [1.0, 1.0]},
                        index=[20250102, 20250103],
                    )

                client._base.get_backward_factor.side_effect = fake_factor
                client._info.get_history_stock_status.side_effect = RuntimeError("status down")

                written = client.sync_daily_bars(
                    cache, ["600519.SH", "000001.SZ"], 20250102, 20250103)
                self.assertEqual(written, 4)
                self.assertEqual(client.last_factor_failures, [])
                # The incomplete shared store was never passed to AmazingData,
                # so its original pilot-only contents must remain intact.
                for _codes, path, _is_local in calls:
                    self.assertNotEqual(path, info_dir)
                self.assertEqual(
                    list(pd.read_hdf(h5_path, key="backward_factor").columns),
                    ["600519.SH"],
                )
            finally:
                cache.close()

    def test_sync_daily_factor_prefix_missing_skips_only_that_stock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = AShareCache(Path(tmp) / "prefix_factor.sqlite")
            try:
                client = self._mock_sync_client(tmp)
                day_df = pd.DataFrame([
                    {"kline_time": datetime.datetime(2025, 1, 2), "open": 10.0,
                     "high": 10.5, "low": 9.8, "close": 10.2,
                     "volume": 1000, "amount": 10000},
                    {"kline_time": datetime.datetime(2025, 1, 3), "open": 10.2,
                     "high": 10.8, "low": 10.0, "close": 10.6,
                     "volume": 1200, "amount": 12000},
                ])
                client._market.query_kline.return_value = {
                    "600519.SH": day_df, "000001.SZ": day_df,
                }
                # 000001.SZ's factor series starts only on the second bar date:
                # forward-filling it backwards would fabricate a stale factor.
                client._base.get_backward_factor.return_value = pd.DataFrame(
                    {"600519.SH": [1.0, 1.0], "000001.SZ": [float("nan"), 1.0]},
                    index=[20250102, 20250103],
                )
                client._info.get_history_stock_status.side_effect = RuntimeError("status down")

                written = client.sync_daily_bars(
                    cache, ["600519.SH", "000001.SZ"], 20250102, 20250103)
                self.assertEqual(written, 2)
                self.assertEqual(
                    [f["code"] for f in client.last_factor_failures], ["000001.SZ"])
                self.assertEqual(
                    client.last_factor_failures[0]["reason"], "factor_prefix_missing")
                self.assertTrue(
                    cache.get_cross_section(20250102)
                    .pipe(lambda d: d[d["code"] == "000001.SZ"]).empty
                )
                self.assertEqual(len(cache.get_cross_section(20250103)), 1)
            finally:
                cache.close()

    def test_sync_daily_stale_factor_tail_refuses_write_after_isolated_refetch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = AShareCache(Path(tmp) / "tail_factor.sqlite")
            try:
                client = self._mock_sync_client(tmp)
                day_df = pd.DataFrame([
                    {"kline_time": datetime.datetime(2025, 1, 2), "open": 10.0,
                     "high": 10.5, "low": 9.8, "close": 10.2,
                     "volume": 1000, "amount": 10000},
                    {"kline_time": datetime.datetime(2025, 1, 3), "open": 10.2,
                     "high": 10.8, "low": 10.0, "close": 10.6,
                     "volume": 1200, "amount": 12000},
                ])
                client._market.query_kline.return_value = {"600519.SH": day_df}
                # Factor series only covers the window's first day, so the
                # second day (potential ex-rights day) would reuse a stale
                # factor if forward-filled.  Both the initial fetch and the
                # isolated targeted refetch return this stale series.
                stale = pd.DataFrame(
                    {"600519.SH": [1.0]}, index=[20250102])
                client._base.get_backward_factor.return_value = stale
                client._info.get_history_stock_status.side_effect = RuntimeError("status down")

                written = client.sync_daily_bars(
                    cache, ["600519.SH"], 20250102, 20250103)
                self.assertEqual(written, 0)
                self.assertEqual(
                    [f["code"] for f in client.last_factor_failures],
                    ["600519.SH"])
                self.assertEqual(
                    client.last_factor_failures[0]["reason"],
                    "factor_tail_missing")
                # No bar may be written with a factor that stops before the tail.
                self.assertTrue(cache.get_cross_section(20250102).empty)
                # At least one targeted isolated refetch was attempted.
                self.assertGreaterEqual(
                    client._base.get_backward_factor.call_count, 2)
            finally:
                cache.close()

    def test_sync_daily_stale_factor_tail_refetch_can_repair_and_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = AShareCache(Path(tmp) / "tail_repair.sqlite")
            try:
                client = self._mock_sync_client(tmp)
                day_df = pd.DataFrame([
                    {"kline_time": datetime.datetime(2025, 1, 2), "open": 10.0,
                     "high": 10.5, "low": 9.8, "close": 10.2,
                     "volume": 1000, "amount": 10000},
                    {"kline_time": datetime.datetime(2025, 1, 3), "open": 5.1,
                     "high": 5.25, "low": 5.05, "close": 5.15,
                     "volume": 1200, "amount": 6000},
                ])
                client._market.query_kline.return_value = {"600519.SH": day_df}
                client._base.get_backward_factor.side_effect = [
                    pd.DataFrame({"600519.SH": [2.0]}, index=[20250102]),
                    pd.DataFrame({"600519.SH": [2.0, 1.0]},
                                 index=[20250102, 20250103]),
                ]
                client._info.get_history_stock_status.side_effect = RuntimeError("status down")

                written = client.sync_daily_bars(
                    cache, ["600519.SH"], 20250102, 20250103)
                self.assertEqual(written, 2)
                self.assertEqual(client.last_factor_failures, [])
                tail = cache.get_cross_section(20250103).iloc[0]
                self.assertAlmostEqual(float(tail["adj_factor"]), 1.0)
                self.assertAlmostEqual(float(tail["close"]), 5.15)
            finally:
                cache.close()

    def test_sync_daily_first_factor_population_uses_isolated_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = AShareCache(Path(tmp) / "first_factor.sqlite")
            try:
                client = self._mock_sync_client(tmp)
                client._market.query_kline.return_value = {"600519.SH": pd.DataFrame([
                    {"kline_time": datetime.datetime(2025, 1, 2), "open": 10.0,
                     "high": 10.5, "low": 9.8, "close": 10.2,
                     "volume": 1000, "amount": 10000},
                ])}
                calls: list[Path] = []

                def fake_factor(codes, local_path, is_local=True):
                    calls.append(Path(local_path).resolve())
                    return pd.DataFrame(
                        {"600519.SH": [1.0]}, index=[20250102])

                client._base.get_backward_factor.side_effect = fake_factor
                client._info.get_history_stock_status.side_effect = RuntimeError("status down")

                self.assertEqual(
                    client.sync_daily_bars(
                        cache, ["600519.SH"], 20250102, 20250102), 1)
                info_dir = (Path(tmp) / "info").resolve()
                self.assertTrue(calls)
                # 首次没有共享 HDF5 时也必须走隔离临时路径，避免并发写冲突。
                for path in calls:
                    self.assertNotEqual(path, info_dir)
            finally:
                cache.close()

    def test_sync_daily_suspended_day_without_kline_writes_status_row(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = AShareCache(Path(tmp) / "susp_status.sqlite")
            try:
                d1, d2, d3 = 20250102, 20250103, 20250106
                cache.upsert_calendar([d1, d2, d3])
                client = self._mock_sync_client(tmp)
                # d2 is confirmed suspended and has no daily K-line at all.
                client._market.query_kline.return_value = {"600519.SH": pd.DataFrame([
                    {"kline_time": datetime.datetime(2025, 1, 2), "open": 10.0,
                     "high": 10.5, "low": 9.8, "close": 10.2,
                     "volume": 1000, "amount": 10000},
                    {"kline_time": datetime.datetime(2025, 1, 6), "open": 10.2,
                     "high": 10.8, "low": 10.0, "close": 10.6,
                     "volume": 1200, "amount": 12000},
                ])}
                client._base.get_backward_factor.return_value = pd.DataFrame(
                    {"600519.SH": [1.0, 1.0]}, index=[d1, d3])
                client._info.get_history_stock_status.return_value = pd.DataFrame([
                    {"MARKET_CODE": "600519.SH", "TRADE_DATE": d1,
                     "IS_ST_SEC": 0, "IS_SUSP_SEC": 0, "PRECLOSE": 10.0,
                     "HIGH_LIMITED": 11.0, "LOW_LIMITED": 9.0},
                    {"MARKET_CODE": "600519.SH", "TRADE_DATE": d2,
                     "IS_ST_SEC": 0, "IS_SUSP_SEC": 1, "PRECLOSE": 10.0,
                     "HIGH_LIMITED": 0.0, "LOW_LIMITED": 0.0},
                    {"MARKET_CODE": "600519.SH", "TRADE_DATE": d3,
                     "IS_ST_SEC": 0, "IS_SUSP_SEC": 0, "PRECLOSE": 10.0,
                     "HIGH_LIMITED": 11.0, "LOW_LIMITED": 9.0},
                ])

                written = client.sync_daily_bars(
                    cache, ["600519.SH"], d1, d3)
                self.assertEqual(written, 3)  # 2 bars + 1 suspension status row
                self.assertEqual(client.last_factor_failures, [])
                susp = cache.get_cross_section(d2)
                self.assertEqual(list(susp["code"]), ["600519.SH"])
                self.assertEqual(int(susp.iloc[0]["is_suspended"]), 1)
                for col in ("open", "high", "low", "close"):
                    self.assertTrue(pd.isna(susp.iloc[0][col]), col)

                # has_60m_coverage must exclude the confirmed suspension day.
                cache.upsert_bars_60m(_make_60m_records("600519.SH", [d1, d3]))
                self.assertTrue(
                    cache.has_60m_coverage("600519.SH", d1, d3))
            finally:
                cache.close()

    def test_sync_daily_single_side_official_limit_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = AShareCache(Path(tmp) / "one_side.sqlite")
            try:
                client = self._mock_sync_client(tmp)
                client._market.query_kline.return_value = {"600519.SH": pd.DataFrame([
                    {"kline_time": datetime.datetime(2025, 1, 2), "open": 10.0,
                     "high": 10.5, "low": 9.8, "close": 10.2,
                     "volume": 1000, "amount": 10000},
                    {"kline_time": datetime.datetime(2025, 1, 3), "open": 10.2,
                     "high": 10.8, "low": 10.0, "close": 10.6,
                     "volume": 1200, "amount": 12000},
                ])}
                client._base.get_backward_factor.return_value = pd.DataFrame(
                    {"600519.SH": [1.0, 1.0]}, index=[20250102, 20250103])
                client._info.get_history_stock_status.return_value = pd.DataFrame([
                    {"MARKET_CODE": "600519.SH", "TRADE_DATE": 20250102,
                     "IS_ST_SEC": 0, "IS_SUSP_SEC": 0, "PRECLOSE": 10.0,
                     "HIGH_LIMITED": 11.2, "LOW_LIMITED": float("nan")},
                    {"MARKET_CODE": "600519.SH", "TRADE_DATE": 20250103,
                     "IS_ST_SEC": 0, "IS_SUSP_SEC": 0, "PRECLOSE": 10.0,
                     "HIGH_LIMITED": float("nan"), "LOW_LIMITED": 8.8},
                ])

                client.sync_daily_bars(cache, ["600519.SH"], 20250102, 20250103)
                d1 = cache.get_cross_section(20250102).iloc[0]
                # Official upper limit wins; only the missing lower side is calc'd.
                self.assertAlmostEqual(float(d1["high_limited"]), 11.2, places=6)
                self.assertAlmostEqual(float(d1["low_limited"]), 9.0, places=6)
                d2 = cache.get_cross_section(20250103).iloc[0]
                self.assertAlmostEqual(float(d2["high_limited"]), 11.0, places=6)
                self.assertAlmostEqual(float(d2["low_limited"]), 8.8, places=6)
            finally:
                cache.close()

    def test_sync_daily_nan_status_flags_stay_null_and_preserve_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = AShareCache(Path(tmp) / "nan_status.sqlite")
            try:
                cache.upsert_daily_bars([{
                    "code": "600519.SH", "trade_date": 20250102,
                    "open": 10.0, "high": 10.5, "low": 9.8, "close": 10.2,
                    "volume": 1000.0, "amount": 10000.0,
                    "adj_factor": 1.0, "is_st": 1, "is_suspended": 1,
                }])
                client = self._mock_sync_client(tmp)
                client._market.query_kline.return_value = {"600519.SH": pd.DataFrame([
                    {"kline_time": datetime.datetime(2025, 1, 2), "open": 10.0,
                     "high": 10.5, "low": 9.8, "close": 10.2,
                     "volume": 1000, "amount": 10000},
                    {"kline_time": datetime.datetime(2025, 1, 3), "open": 10.2,
                     "high": 10.8, "low": 10.0, "close": 10.6,
                     "volume": 1200, "amount": 12000},
                ])}
                client._base.get_backward_factor.return_value = pd.DataFrame(
                    {"600519.SH": [1.0, 1.0]}, index=[20250102, 20250103])
                client._info.get_history_stock_status.return_value = pd.DataFrame([
                    {"MARKET_CODE": "600519.SH", "TRADE_DATE": 20250102,
                     "IS_ST_SEC": float("nan"), "IS_SUSP_SEC": None,
                     "PRECLOSE": 10.0, "HIGH_LIMITED": 11.0, "LOW_LIMITED": 9.0},
                    {"MARKET_CODE": "600519.SH", "TRADE_DATE": 20250103,
                     "IS_ST_SEC": float("nan"), "IS_SUSP_SEC": float("nan"),
                     "PRECLOSE": 10.0, "HIGH_LIMITED": 11.0, "LOW_LIMITED": 9.0},
                ])

                client.sync_daily_bars(cache, ["600519.SH"], 20250102, 20250103)
                # Existing confirmed markers survive the NaN status re-sync.
                d1 = cache.get_cross_section(20250102).iloc[0]
                self.assertEqual(int(d1["is_st"]), 1)
                self.assertEqual(int(d1["is_suspended"]), 1)
                # Brand-new rows store NULL, never a fabricated 0.
                d2 = cache.get_cross_section(20250103).iloc[0]
                self.assertTrue(pd.isna(d2["is_st"]))
                self.assertTrue(pd.isna(d2["is_suspended"]))
            finally:
                cache.close()

    def test_sync_daily_factor_service_exception_raises_factor_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = AShareCache(Path(tmp) / "factor_down.sqlite")
            try:
                client = self._mock_sync_client(tmp)
                client._market.query_kline.return_value = {"600519.SH": pd.DataFrame([
                    {"kline_time": datetime.datetime(2025, 1, 2), "open": 10.0,
                     "high": 10.5, "low": 9.8, "close": 10.2,
                     "volume": 1000, "amount": 10000},
                ])}
                client._base.get_backward_factor.side_effect = RuntimeError("factor down")
                client._info.get_history_stock_status.return_value = pd.DataFrame([{
                    "MARKET_CODE": "000001.SZ", "TRADE_DATE": 20250102, "IS_SUSP_SEC": 1,
                }])
                for failure in (OSError("factor down"), None):
                    with self.subTest(failure=failure):
                        client._base.get_backward_factor.side_effect = failure
                        client._base.get_backward_factor.return_value = pd.DataFrame()
                        with self.assertRaises(FactorDataUnavailable):
                            client.sync_daily_bars(
                                cache, ["600519.SH", "000001.SZ"], 20250102, 20250102)
                        self.assertEqual(
                            [f["code"] for f in client.last_factor_failures], ["600519.SH"])
                        rows = cache.get_cross_section(20250102)
                        self.assertEqual(list(rows["code"]), ["000001.SZ"])
                        self.assertEqual(int(rows.iloc[0]["is_suspended"]), 1)
                        self.assertTrue(pd.isna(rows.iloc[0]["close"]))
            finally:
                cache.close()

    def test_ensure_60m_bars_rechecks_coverage_after_fetch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = AShareCache(Path(tmp) / "recheck.sqlite")
            try:
                cache.upsert_calendar([20250102])
                cache.upsert_daily_bars(_make_daily_records("600519.SH", [20250102], [10.0]))
                client = self._mock_sync_client(tmp)
                partial = pd.DataFrame([
                    {"kline_time": datetime.datetime(2025, 1, 2, 10, 30),
                     "open": 10.0, "high": 10.2, "low": 9.9, "close": 10.1,
                     "volume": 100, "amount": 1000},
                    {"kline_time": datetime.datetime(2025, 1, 2, 11, 30),
                     "open": 10.1, "high": 10.3, "low": 10.0, "close": 10.2,
                     "volume": 100, "amount": 1000},
                    {"kline_time": datetime.datetime(2025, 1, 2, 15, 0),
                     "open": 10.2, "high": 10.4, "low": 10.1, "close": 10.3,
                     "volume": 100, "amount": 1000},
                ])
                client._market.query_kline.return_value = {"600519.SH": partial}
                with self.assertRaisesRegex(RuntimeError, "coverage"):
                    client.ensure_60m_bars(cache, "600519.SH", 20250102, 20250102)

                client._market.query_kline.return_value = {}
                with self.assertRaisesRegex(RuntimeError, "no 60m bars"):
                    client.ensure_60m_bars(cache, "600519.SH", 20250102, 20250102)
            finally:
                cache.close()

    def test_main_returns_nonzero_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            argv = [
                "--mode", "pilot", "--db", str(Path(tmp) / "main_fail.sqlite"),
                "--start", "20250101", "--end", "20250103",
            ]
            with mock.patch.object(GD, "GalaxyDataClient",
                                   side_effect=RuntimeError("login down")):
                with self.assertLogs("ashare.galaxy_data", level="ERROR") as cm:
                    rc = GD.main(argv)
            self.assertEqual(rc, 1)
            self.assertTrue(any("login down" in line or "Galaxy sync failed" in line
                                for line in cm.output), cm.output)


class TestAnonymizer(unittest.TestCase):
    def setUp(self) -> None:
        self.anon = A.EpisodeAnonymizer(
            alias="标的A",
            sector_name="消费板块",
            real_code="600519.SH",
            real_name="贵州茅台",
            anchor_close=200.0,
            anchor_trade_date=20250103,
        )

    def test_scale_unscale_round_trip(self) -> None:
        self.assertAlmostEqual(self.anon.scale, 0.5, places=8)
        self.assertAlmostEqual(self.anon.scale_price(200.0), 100.0, places=8)
        self.assertEqual(self.anon.unscale_price(100.0), 200.0)
        self.assertEqual(self.anon.unscale_price(self.anon.scale_price(123.45)), 123.45)

    def test_scale_df_and_state_do_not_mutate_inputs(self) -> None:
        df = pd.DataFrame(
            [
                {"trade_date": 20250102, "slot": "14:00", "open": 198.0, "high": 202.0, "low": 196.0, "close": 200.0, "volume": 5000.0, "ema20": 199.0, "atr": 4.0, "pre_close": 197.0, "high_limited": 216.7, "low_limited": 177.3},
                {"trade_date": 20250103, "slot": "09:30", "open": 204.0, "high": 206.0, "low": 200.0, "close": 204.0, "volume": 6000.0, "ema20": 200.0, "atr": 4.2, "pre_close": 200.0, "high_limited": 220.0, "low_limited": 180.0},
            ]
        )
        scaled = self.anon.scale_df(df, trading_dates=[20250102, 20250103])
        self.assertAlmostEqual(df["close"].iloc[0], 200.0)  # original untouched
        self.assertAlmostEqual(scaled["close"].iloc[0], 100.0)
        self.assertAlmostEqual(scaled["volume"].iloc[0], 5000.0)  # volume untouched
        self.assertAlmostEqual(scaled["atr"].iloc[0], 2.0)
        self.assertEqual(list(scaled["rel_label"]), ["D-1 15:00", "D0 10:30 跳空+2.0%"])

        state = EpisodeState(
            pending=Order(kind="limit", side="buy", entry=196.0, sl=190.0, tp1=204.0, tp2=210.0),
            position=Position(side="buy", entry=200.0, sl=194.0, tp1=208.0, tp2=216.0, initial_risk=6.0),
            risk=6.0,
        )
        ss = self.anon.scale_state(state)
        self.assertAlmostEqual(state.pending.entry, 196.0)  # original untouched
        self.assertAlmostEqual(ss.pending.entry, 98.0)
        self.assertAlmostEqual(ss.position.entry, 100.0)
        self.assertAlmostEqual(ss.position.initial_risk, 3.0)
        self.assertAlmostEqual(ss.risk, 3.0)

    def test_unscale_plan_and_decision(self) -> None:
        plan = ZonePlan(cycle="震荡区间", upper=105.0, lower=95.0, reason="test")
        up = self.anon.unscale_plan(plan)
        self.assertEqual((up.upper, up.lower), (210.0, 190.0))

        dec = BarDecision(action="place_limit", side="buy", entry=98.0, sl=95.0, tp1=102.0, tp2=105.0, upper=0.0, lower=96.0)
        ud = self.anon.unscale_decision(dec)
        self.assertEqual((ud.entry, ud.sl, ud.tp1, ud.tp2, ud.upper, ud.lower), (196.0, 190.0, 204.0, 210.0, 0.0, 192.0))

    def test_audit_no_leak(self) -> None:
        self.assertEqual(
            A.audit_no_leak("标的A D-1 15:00 收盘 100.25 成交量 20250000 指标 20.15", ["600519.SH"], ["贵州茅台"]),
            [],
        )
        self.assertTrue(A.audit_no_leak("买入 600519.SH", ["600519.SH"], ["贵州茅台"]))
        self.assertTrue(A.audit_no_leak("代码 600519 突破", ["600519.SH"], ["贵州茅台"]))
        self.assertTrue(A.audit_no_leak("关注贵州茅台走势", ["600519.SH"], ["贵州茅台"]))
        self.assertTrue(A.audit_no_leak("2024 年行情强势", ["600519.SH"], ["贵州茅台"]))
        self.assertTrue(A.audit_no_leak("日期 2025-01-02", ["600519.SH"], ["贵州茅台"]))
        self.assertTrue(A.audit_no_leak("日期 2025/1/2", ["600519.SH"], ["贵州茅台"]))
        self.assertTrue(A.audit_no_leak("日期 20250102", ["600519.SH"], ["贵州茅台"]))
        # 任意交易所后缀代码，即使不在禁用清单里也必须被抓到。
        self.assertTrue(A.audit_no_leak("参考 000858.SZ", [], []))
        # P0-4: 裸代码边界必须与小数位严格区分。
        # 0.301205 只是归一化价格，即使 301205.SZ 在禁用清单中也绝不误杀。
        self.assertEqual(
            A.audit_no_leak("归一化价格 0.301205", ["301205.SZ"], []), [])
        self.assertEqual(
            A.audit_no_leak("归一化价格 0.301205", ["301205"], []), [])
        # 句末标点不是小数：代码 600519. 必须在两条路径都命中。
        self.assertTrue(any(
            "600519" in v
            for v in A.audit_no_leak("代码 600519.", ["600519.SH"], [])))
        self.assertTrue(any(
            "600519" in v
            for v in A.audit_no_leak("代码 600519.", ["600519"], [])))

    def test_audit_free_text_and_card_payload(self) -> None:
        self.assertEqual(
            A.audit_free_text("D-1 15:00 成交量 20250000 指标 20.15 位置 0.62"),
            [],
        )
        self.assertTrue(A.audit_free_text("看好 600519 突破"))
        self.assertTrue(A.audit_free_text("参考 000858.SZ"))
        self.assertTrue(A.audit_free_text("类似 300750 的形态"))
        self.assertTrue(A.audit_free_text("688981 走势"))
        # 无禁区参数的裸 6 位数字：普通成交量不该误报。
        self.assertEqual(A.audit_free_text("成交量 123456 手"), [])
        # P0-4: 小数内部的 6 位数字不是裸代码；句末点号仍是裸代码。
        self.assertEqual(
            A.audit_free_text("归一化价格 0.301205", ["301205.SZ"], []), [])
        self.assertTrue(any(
            "Leaked bare A-share code: 600519" in v
            for v in A.audit_free_text("代码 600519.", ["600519.SH"], [])))

        leaky = {
            "thesis": "类似 600519 的形态", "reason": "回踩买入",
            "sector": "银行", "result": {"outcome": "止盈"},
            "features": {"sector": "银行"},
        }
        self.assertTrue(A.audit_card_payload(leaky))
        self.assertTrue(A.audit_card_payload(
            {"thesis": "趋势健康", "sector": "银行", "result": {"outcome": "止盈"}},
            "2024-05-01 复盘的交易例",
        ))

        clean = {
            "thesis": "趋势健康", "reason": "回踩买入", "zone_reason": "前高阻力",
            "zone_text": "阻力 104.00 支撑 96.00", "after": "第3根成交@100.0",
            "sector": "银行", "result": {"outcome": "止盈"},
            "features": {"sector": "银行"},
        }
        self.assertEqual(A.audit_card_payload(clean, "阻力 104.00 支撑 96.00"), [])

    def test_wrapper_clean_and_leaking(self) -> None:
        class _DummyDecider:
            def __init__(self, leak: bool = False) -> None:
                self.leak = leak
                self.usage = {"prompt": 10, "completion": 5, "calls": 0}
                self.last_trace = None

            def plan(self, warmup: pd.DataFrame) -> ZonePlan:
                self.usage["calls"] += 1
                txt = "600519.SH 2025-01-02" if self.leak else f"D0 close={warmup['close'].iloc[-1]:.2f}"
                self.last_trace = {"system": "sys", "user": txt}
                return ZonePlan(cycle="震荡区间", upper=105.0, lower=95.0)

            def decide(self, ctx: pd.DataFrame, state: EpisodeState) -> BarDecision:
                self.usage["calls"] += 1
                txt = "贵州茅台 突破" if self.leak else f"{ctx['rel_label'].iloc[-1]} hold"
                self.last_trace = {"system": "sys", "user": txt}
                return BarDecision(action="place_limit", side="buy", entry=99.0, sl=96.0, tp1=103.0, tp2=106.0)

        df = pd.DataFrame(
            [{"trade_date": 20250103, "slot": "14:00", "open": 198.0, "high": 202.0, "low": 196.0, "close": 200.0}]
        )
        clean_wrap = A.AnonymizedDeciderWrapper(_DummyDecider(leak=False), self.anon, trading_dates=[20250103])
        plan = clean_wrap.plan(df)
        dec = clean_wrap.decide(df, EpisodeState())
        self.assertEqual((plan.upper, plan.lower), (210.0, 190.0))
        self.assertEqual((dec.entry, dec.sl, dec.tp1, dec.tp2), (198.0, 192.0, 206.0, 212.0))
        self.assertEqual(clean_wrap.usage["calls"], 2)
        self.assertTrue(clean_wrap.audit_summary()["passed"])
        self.assertEqual(clean_wrap.audit_summary()["checks_run"], 4)

        leak_wrap = A.AnonymizedDeciderWrapper(_DummyDecider(leak=True), self.anon, trading_dates=[20250103])
        leak_wrap.plan(df)
        leak_wrap.decide(df, EpisodeState())
        summary = leak_wrap.audit_summary()
        self.assertFalse(summary["passed"])
        self.assertGreaterEqual(len(summary["violations"]), 2)

    def test_pre_call_audit_blocks_outbound_llm_call(self) -> None:
        class _LeakyPlanPrompt:
            @staticmethod
            def build_plan_prompt(warmup: pd.DataFrame, **kwargs):
                return ("system: 600519.SH 突破", "user: 贵州茅台 2025-01-02 放量")

        df = pd.DataFrame(
            [{"trade_date": 20250103, "slot": "14:00", "open": 198.0, "high": 202.0,
              "low": 196.0, "close": 200.0, "atr": 4.0, "ema20": 199.0, "volume": 5000.0}]
        )
        ai = AIDecider(prompt_builder=_LeakyPlanPrompt)
        wrap = A.AnonymizedDeciderWrapper(ai, self.anon, trading_dates=[20250103])
        self.assertIs(ai.pre_call_audit.__self__, wrap)
        self.assertIs(ai.pre_call_audit.__func__, A.AnonymizedDeciderWrapper._pre_call_audit)

        with mock.patch("sim.llm.chat") as fake_chat:
            with self.assertRaises(A.PromptLeakError) as ctx:
                wrap.plan(df)
        # P0-2: audit raises BEFORE any outbound request.
        fake_chat.assert_not_called()
        self.assertEqual(fake_chat.call_count, 0)
        self.assertTrue(ctx.exception.violations)
        summary = wrap.audit_summary()
        self.assertFalse(summary["passed"])
        self.assertEqual(summary["checks_run"], 2)  # system + user audited once


class TestSelectionCards(unittest.TestCase):
    def test_selection_card_available_at_blocks_2024_to_2025_leak(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SelectionCardStore(tmp)

            # A Dec-2024 trade whose 20d result only matures in Jan-2025 must never train.
            dec_2024 = {
                "card_id": "leak_dec2024", "regime": "震荡偏强", "split": "train",
                "as_of_date": 20241220, "end_trade_date": 20241220,
                "forward_eval": {"excess_10d": 1.0, "excess_20d": 2.0,
                                 "date_5d": 20241227, "date_10d": 20250103,
                                 "date_20d": 20250120},
            }
            self.assertFalse(store.save_card(dec_2024))
            self.assertEqual(store.load_cards("震荡偏强"), [])

            # Non-train cards are rejected outright.
            self.assertFalse(store.save_card({
                "card_id": "test_card", "regime": "震荡偏强", "split": "test",
                "as_of_date": 20241201, "end_trade_date": 20241220,
                "forward_eval": {"date_20d": 20241220},
            }))

            # Even a legacy card written straight to disk must be excluded by pick_cards.
            leak = {
                "card_id": "legacy_leak", "regime": "震荡偏强", "split": "train",
                "end_trade_date": 20241220,
                "forward_eval": {"excess_20d": 5.0, "date_20d": 20250120},
            }
            path = Path(tmp) / "震荡偏强.jsonl"
            path.write_text(json.dumps(leak, ensure_ascii=False) + "\n", encoding="utf-8")
            self.assertEqual(store.pick_cards("震荡偏强", 20250106), [])

            # A matured train card is persisted with available_at and then returned.
            saved = store.save_card({
                "card_id": "matured_2024", "regime": "震荡偏强", "split": "train",
                "as_of_date": 20241101, "end_trade_date": 20241101,
                "forward_eval": {"excess_5d": 0.5, "excess_10d": 1.5, "excess_20d": 2.5,
                                 "date_5d": 20241108, "date_10d": 20241115,
                                 "date_20d": 20241129},
            })
            self.assertIsInstance(saved, dict)
            self.assertEqual(saved["available_at"], 20241129)
            picked = store.pick_cards("震荡偏强", 20250106)
            self.assertEqual([c["card_id"] for c in picked], ["matured_2024"])

    def test_selection_card_store_recomputes_maturity_and_blocks_content_leaks(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SelectionCardStore(tmp)
            regime = "震荡偏强"
            path = Path(tmp) / f"{regime}.jsonl"

            # 1) 顶层 available_at 是旧的 20241220，但 20 日结果 20250115 才揭晓：
            #    写卡必须拒绝（超过 TRAIN_END），读卡也绝不能返回。
            stale = {
                "card_id": "stale_available_at", "regime": regime, "split": "train",
                "as_of_date": 20241210, "end_trade_date": 20241220,
                "available_at": 20241220,
                "thesis": "趋势突破",
                "forward_eval": {"excess_20d": 4.0, "date_20d": 20250115},
            }
            self.assertFalse(store.save_card(stale))
            path.write_text(json.dumps(stale, ensure_ascii=False) + "\n", encoding="utf-8")
            self.assertEqual(store.pick_cards(regime, 20250102), [])

            # 2) 旧卡有 excess_20d 却缺 date_20d：无法证明成熟 -> 写卡/读卡都拒绝。
            legacy = {
                "card_id": "legacy_no_date", "regime": regime, "split": "train",
                "as_of_date": 20241101, "end_trade_date": 20241201,
                "thesis": "动量延续",
                "forward_eval": {"excess_20d": 3.5},
            }
            self.assertFalse(store.save_card(legacy))
            path.write_text(json.dumps(legacy, ensure_ascii=False) + "\n", encoding="utf-8")
            self.assertEqual(store.pick_cards(regime, 20250102), [])

            # 3) thesis 里写出任意 6 位股票代码或日历日期 -> 写卡、读卡、渲染全部拦截。
            def _leaky(card_id: str, thesis: str) -> dict:
                return {
                    "card_id": card_id, "regime": regime, "split": "train",
                    "as_of_date": 20241101, "end_trade_date": 20241201,
                    "thesis": thesis,
                    "forward_eval": {"excess_20d": 3.0, "date_20d": 20241201},
                }

            leak_code = _leaky("leak_code", "看好 600519 突破")
            leak_date = _leaky("leak_date", "2024-05-01 复盘")
            self.assertFalse(store.save_card(leak_code))
            self.assertFalse(store.save_card(leak_date))
            path.write_text(
                json.dumps(leak_code, ensure_ascii=False) + "\n"
                + json.dumps(leak_date, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            self.assertEqual(store.pick_cards(regime, 20250102), [])
            self.assertEqual(store.format_cards_text([leak_code, leak_date]), "")

            # 4) 真正成熟且干净的卡仍然可用。
            good = {
                "card_id": "good_card", "regime": regime, "split": "train",
                "as_of_date": 20241101, "end_trade_date": 20241201,
                "thesis": "趋势健康且靠近均线",
                "forward_eval": {"excess_20d": 2.0, "date_20d": 20241201},
            }
            self.assertIsInstance(store.save_card(good), dict)
            picked = store.pick_cards(regime, 20250102)
            self.assertEqual([c["card_id"] for c in picked], ["good_card"])
            txt = store.format_cards_text(picked)
            self.assertIn("趋势健康且靠近均线", txt)
            self.assertEqual(A.audit_no_leak(txt, [], []), [])


class TestRound3StrictDatesAndAnonymizer(unittest.TestCase):
    """Round-3 Codex findings: strict calendar dates + BSE/bar-volume audits."""

    def test_strict_calendar_parser_rejects_invalid_dates(self) -> None:
        from ashare.backtest import _to_date_int, _trading_card_available_at

        for bad in (
            0, -1, 20240230, 99999999, True, False, None,
            19900100, 21010101, "0", "20240230", "", float("nan"),
            float("inf"),
        ):
            self.assertIsNone(_to_date_int(bad), msg=f"{bad!r} must be rejected")
        self.assertEqual(_to_date_int(20240102), 20240102)
        self.assertEqual(_to_date_int(20240102.0), 20240102)
        self.assertEqual(_to_date_int("2024-01-02"), 20240102)
        self.assertEqual(_to_date_int("20240102"), 20240102)

        legacy_mfe = {
            "card_id": "legacy_mfe", "cycle": "上涨通道", "split": "train",
            "meta": {"split": "train", "available_at": 20240110,
                     "end_trade_date": 20240110},
            "after": "第3根成交@100.00，最大浮盈7.276R",
        }
        # Missing label_end_trade_date -> cannot prove MFE/MAE stopped at exit.
        self.assertIsNone(_trading_card_available_at(legacy_mfe))
        # Invalid calendar label end -> same fail-closed result.
        legacy_mfe["meta"]["label_end_trade_date"] = 20240230
        self.assertIsNone(_trading_card_available_at(legacy_mfe))
        # Any non-empty malformed raw date field also poisons the card.
        legacy_mfe["meta"]["label_end_trade_date"] = 20240115
        legacy_mfe["available_at"] = "0"
        self.assertIsNone(_trading_card_available_at(legacy_mfe))
        del legacy_mfe["available_at"]
        self.assertEqual(_trading_card_available_at(legacy_mfe), 20240115)

    def test_bse_and_chinese_adjacent_codes_are_audited(self) -> None:
        for text in ("920002", "830799", "920002.BJ突破", "430047", "688981"):
            self.assertTrue(A.audit_free_text(text), msg=text)
        self.assertTrue(A.audit_free_text("看好920002突破"))
        # Exchange suffix followed directly by CJK must still be caught.
        self.assertTrue(A.audit_no_leak("920002.BJ突破"))

    def test_card_payload_ignores_raw_bar_volumes_but_catches_narrative(self) -> None:
        card = {
            "thesis": "趋势健康",
            "reason": "突破回踩买入",
            "bars": "100.00,101.00,99.00,100.50,100.10,600519",
            "h1_bars": "50.00,51.00,49.00,50.50,50.10,600519",
        }
        rendered = (
            "60m 最近1根(开,高,低,收,ema20,量): " + card["bars"] + "\n"
            "1d大周期 最近1根(开,高,低,收,ema20,量): " + card["h1_bars"] + "\n"
            "当时的想法: 突破回踩买入"
        )
        self.assertEqual(
            A.audit_card_payload(card, rendered, forbidden_codes=["600519.SH"]),
            [],
        )
        leaky = dict(card, reason="看好 600519 突破")
        self.assertTrue(A.audit_card_payload(
            leaky,
            rendered.replace("突破回踩买入", "看好 600519 突破"),
            forbidden_codes=["600519.SH"],
        ))


if __name__ == "__main__":
    unittest.main()
