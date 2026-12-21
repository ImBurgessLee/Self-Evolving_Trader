"""Unit tests for the A-share data platform layer (no live AmazingData login)."""
from __future__ import annotations

import datetime
import os
import re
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
from ashare.cache import AShareCache
from ashare.galaxy_data import (
    GalaxyDataClient,
    normalize_60m_timestamps,
    select_pilot_codes,
)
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
        self.assertEqual(C.TRAIN_START, 20210101)
        self.assertEqual(C.TRAIN_END, 20241231)
        self.assertEqual(C.TEST_START, 20250101)
        self.assertEqual(C.TEST_END, 20261231)
        self.assertEqual(len(C.CYCLES), 5)
        self.assertEqual(len(C.SELECTION_REGIMES), 4)
        self.assertEqual(C.TZ_CN.utcoffset(None), datetime.timedelta(hours=8))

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
                        {"kline_time": datetime.datetime(2025, 1, 2, 15, 0), "open": 10.1, "high": 10.3, "low": 10.0, "close": 10.2, "volume": 100, "amount": 1000},
                        {"kline_time": datetime.datetime(2025, 1, 3, 10, 30), "open": 10.2, "high": 10.4, "low": 10.1, "close": 10.3, "volume": 100, "amount": 1000},
                        {"kline_time": datetime.datetime(2025, 1, 3, 15, 0), "open": 10.3, "high": 10.5, "low": 10.2, "close": 10.4, "volume": 100, "amount": 1000},
                    ]
                )
                client._market.query_kline.return_value = {"600519.SH": bar_60m_df}
                self.assertEqual(client.ensure_60m_bars(cache, "600519.SH", 20250102, 20250103), 4)
                client._market.query_kline.reset_mock()
                self.assertEqual(client.ensure_60m_bars(cache, "600519.SH", 20250102, 20250103), 0)
                client._market.query_kline.assert_not_called()
            finally:
                cache.close()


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


if __name__ == "__main__":
    unittest.main()
