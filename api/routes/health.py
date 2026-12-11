"""GET /health — functional status only (no engine algorithm / version details)."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from api.schemas import ComponentStatus, HealthOut
from database.mongo import RepositoryUnavailableError

router = APIRouter(tags=["health"])


@router.get(
    "/health",
    response_model=HealthOut,
    summary="API, detection engine and database status",
    responses={503: {"model": HealthOut, "description": "A required component is unavailable."}},
)
def health(request: Request) -> JSONResponse:
    predictor = getattr(request.app.state, "predictor", None)
    repository = getattr(request.app.state, "repository", None)

    api = ComponentStatus(status="up", detail={"service": "fraudguard-api"})
    if predictor is None:
        engine = ComponentStatus(status="down", detail={"reason": "detection engine not loaded"})
    else:
        engine = ComponentStatus(status="up", detail={"ready": True})

    if repository is None:
        database = ComponentStatus(status="down", detail={"reason": "not configured"})
    else:
        try:
            repository.ping()
            database = ComponentStatus(status="up", detail={"ready": True})
        except RepositoryUnavailableError:
            database = ComponentStatus(status="down", detail={"reason": "unreachable"})

    ok = engine.status == "up" and database.status == "up"
    body = HealthOut(
        status="ok" if ok else "unavailable",
        api=api,
        detection_engine=engine,
        database=database,
        timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    return JSONResponse(status_code=200 if ok else 503, content=body.model_dump())
