"""独立 A股工作台服务。启动：python -m ashare.server 然后打开 http://127.0.0.1:8877/ashare

零 Binance / MT5 依赖，仅绑定 127.0.0.1:8877（可用环境变量 ASHARE_PORT 覆盖）。
"""
from __future__ import annotations

import os
import sys
import logging
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import fastapi  # noqa: F401
except ImportError:
    _EXTRA_LIB = Path(__file__).resolve().parents[2] / "galaxy_ui_lib"
    if _EXTRA_LIB.is_dir() and str(_EXTRA_LIB) not in sys.path:
        sys.path.insert(0, str(_EXTRA_LIB))

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from web.ashare_routes import router as ashare_router

STATIC = ROOT / "web" / "static"
_LOGGER = logging.getLogger(__name__)
DEFAULT_PORT = 8877


def _parse_port(raw: object) -> int:
    """安全解析 ASHARE_PORT：非数字/非整数/越界均回退 8877 并记录 warning。"""
    if raw is None:
        # 未设置环境变量是正常默认路径，不应产生噪音 warning。
        return DEFAULT_PORT
    text = str(raw if raw is not None else "").strip()
    try:
        port = int(text)
    except (TypeError, ValueError):
        _LOGGER.warning("ASHARE_PORT=%r 不是合法整数，已回退默认端口 %d", raw, DEFAULT_PORT)
        return DEFAULT_PORT
    if port < 1 or port > 65535:
        _LOGGER.warning(
            "ASHARE_PORT=%r 超出合法范围 1..65535，已回退默认端口 %d", raw, DEFAULT_PORT
        )
        return DEFAULT_PORT
    return port


PORT = _parse_port(os.environ.get("ASHARE_PORT"))

app = FastAPI(title="Self-Evolving Trader · A股工作台")


@app.get("/")
def root_redirect():
    return RedirectResponse(url="/ashare", status_code=302)


app.include_router(ashare_router)
if STATIC.is_dir():
    app.mount("/static", StaticFiles(directory=STATIC), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
