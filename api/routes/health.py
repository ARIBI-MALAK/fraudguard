"""GET /health - 200 only if the model AND MongoDB are operational, else 503."""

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
    summary="API, model and MongoDB status",
    responses={503: {"model": HealthOut, "description": "The model or MongoDB is not operational."}},
)
def health(request: Request) -> JSONResponse:
    predictor = getattr(request.app.state, "predictor", None)
    repository = getattr(request.app.state, "repository", None)

    if predictor is None:
        model = ComponentStatus(status="down", detail={"reason": "model not loaded"})
    else:
        model = ComponentStatus(status="up", detail={"name": predictor.model_name, "version": predictor.model_version})

    if repository is None:
        mongodb = ComponentStatus(status="down", detail={"reason": "not configured"})
    else:
        try:
            repository.ping()
            mongodb = ComponentStatus(status="up", detail={"database": repository.database_name})
        except RepositoryUnavailableError:
            mongodb = ComponentStatus(status="down", detail={"database": repository.database_name, "reason": "unreachable"})

    ok = model.status == "up" and mongodb.status == "up"
    body = HealthOut(
        status="ok" if ok else "unavailable",
        model=model,
        mongodb=mongodb,
        timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    return JSONResponse(status_code=200 if ok else 503, content=body.model_dump())
