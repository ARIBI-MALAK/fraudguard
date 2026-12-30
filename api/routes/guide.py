"""GET /guide - page web du guide du projet (docs/index.html)."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

GUIDE_FILE = Path(__file__).resolve().parents[2] / "docs" / "index.html"

router = APIRouter(tags=["guide"])


@router.get("/guide", include_in_schema=False)
def guide() -> FileResponse:
    if not GUIDE_FILE.is_file():
        raise HTTPException(status_code=404, detail="docs/index.html is missing")
    # Toujours la dernière version : le navigateur ne garde pas une ancienne copie.
    return FileResponse(GUIDE_FILE, media_type="text/html", headers={"Cache-Control": "no-store"})
