"""Vercel Python FastAPI entrypoint serving /api/* inference endpoints and static CDN frontend."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from crop_yield.api import app  # noqa: E402

PUBLIC_DIR = ROOT / "public"
if PUBLIC_DIR.exists():
    app.mount("/", StaticFiles(directory=str(PUBLIC_DIR), html=True), name="static")
