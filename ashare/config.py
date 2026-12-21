"""Configuration constants and board classification for A-share platform."""
from __future__ import annotations

import datetime
from pathlib import Path

ROOT: Path = Path(__file__).resolve().parent.parent
TZ_CN: datetime.timezone = datetime.timezone(datetime.timedelta(hours=8))

# Dataset splits (YYYYMMDD ints)
TRAIN_START: int = 20210101
TRAIN_END: int = 20241231
TEST_START: int = 20250101
TEST_END: int = 20261231

# Timeframes & context windows
PRIMARY_TF: str = "60m"
HIGH_TF: str = "1d"
WARMUP_BARS: int = 120
CONTEXT_BARS: int = 80
HIGH_CONTEXT_BARS: int = 60
MAX_BARS: int = 80

# Universe & liquidity screening
DEFAULT_CANDIDATE_COUNT: int = 20
MIN_LIST_DAYS: int = 120
MIN_AVG_AMOUNT: float = 1.5e8
MAIN_INDICES: list[str] = ["000001.SH", "000300.SH"]

# Storage paths
CACHE_DB: Path = ROOT / "data" / "ashare_cache.sqlite"
INFO_CACHE_DIR: Path = ROOT / "data" / "galaxy_info"
EPISODES_DIR: Path = ROOT / "episodes_ashare"
EPISODES_CSV: Path = EPISODES_DIR / "episodes.csv"
SUMMARY_JSON: Path = EPISODES_DIR / "summary.json"
CARDS_DIR: Path = ROOT / "knowledge" / "cards_ashare"
SELECTION_CARDS_DIR: Path = ROOT / "knowledge" / "selection_cards"
SEED_DIR: Path = ROOT / "knowledge" / "seed_ashare"

# A-share transaction costs (bps) & price limit rate
BUY_COMMISSION_BPS: float = 2.5
SELL_COMMISSION_BPS: float = 2.5
SELL_STAMP_DUTY_BPS: float = 5.0
TRANSFER_FEE_BPS: float = 0.1
SLIPPAGE_BPS: float = 5.0
LIMIT_RATE_MAIN: float = 0.10
LIMIT_RATE_ST: float = 0.05

# 跳空开盘成交后的实际 TP1 盈亏比下限：低于该值说明挂单已被跳空毁掉。
MIN_GAP_FILL_RR: float = 0.5

# Regime / cycle taxonomies
CYCLES: list[str] = ["极速上涨", "极速下跌", "上涨通道", "下跌通道", "震荡区间"]
SELECTION_REGIMES: list[str] = ["强势上涨", "震荡偏强", "震荡偏弱", "弱势下跌"]

# Self-evolving trading-card loop
CARDS_PER_SIDE: int = 5
CARD_WIN_R: float = 0.0
CARD_LOSS_R: float = 0.0
COMPRESS_TRIGGER: int = 45
COMPRESS_KEEP: int = 30
SELECTION_COMPRESS_TRIGGER: int = 40
SELECTION_COMPRESS_KEEP: int = 24
OVERLAP_EXCLUDE_DAYS: int = 0

_SH_MAIN_PREFIXES: tuple[str, ...] = ("600", "601", "603", "605")
_SZ_MAIN_PREFIXES: tuple[str, ...] = ("000", "001", "002", "003")


def is_mainboard(code: str) -> bool:
    """Return True iff code is a Shanghai or Shenzhen main-board A-share.

    Includes:
      - SH: 600xxx.SH, 601xxx.SH, 603xxx.SH, 605xxx.SH
      - SZ: 000xxx.SZ, 001xxx.SZ, 002xxx.SZ, 003xxx.SZ
    Excludes ChiNext (300/301), STAR (688/689), BSE (.BJ), B-shares, ETFs, etc.
    """
    if not isinstance(code, str):
        return False
    norm = code.strip().upper()
    parts = norm.split(".")
    if len(parts) != 2:
        return False
    symbol, exchange = parts
    if len(symbol) != 6 or not symbol.isdigit():
        return False
    if exchange == "SH":
        return symbol.startswith(_SH_MAIN_PREFIXES)
    if exchange == "SZ":
        return symbol.startswith(_SZ_MAIN_PREFIXES)
    return False
