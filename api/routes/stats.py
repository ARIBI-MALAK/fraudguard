"""GET /stats/* - read-only aggregates for the dashboard."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query

from api.dependencies import get_repository
from api.errors import QueryValidationError
from api.schemas import ErrorOut, OverviewStatsOut, RiskStatsOut, TimeseriesOut
from database.mongo import TransactionRepository
from database.queries import StatsWindow, ensure_utc

router = APIRouter(prefix="/stats", tags=["stats"])


def _window_dict(window: StatsWindow) -> dict[str, str | None]:
    return {
        "from": ensure_utc(window.from_utc).isoformat(timespec="seconds") if window.from_utc else None,
        "to": ensure_utc(window.to_utc).isoformat(timespec="seconds") if window.to_utc else None,
    }


def _parse_window(from_utc: datetime | None, to_utc: datetime | None, *, default_days: int | None) -> StatsWindow:
    if from_utc is None and to_utc is None and default_days is not None:
        to_utc = datetime.now(timezone.utc)
        from_utc = to_utc - timedelta(days=default_days)
    if from_utc is not None and to_utc is not None and ensure_utc(from_utc) > ensure_utc(to_utc):
        raise QueryValidationError("'from' must be <= 'to'", "from")
    return StatsWindow(from_utc=from_utc, to_utc=to_utc)


@router.get(
    "/overview",
    response_model=OverviewStatsOut,
    summary="Global KPIs over an optional UTC window",
    responses={422: {"model": ErrorOut}, 503: {"model": ErrorOut}},
)
def stats_overview(
    repository: Annotated[TransactionRepository, Depends(get_repository)],
    from_utc: Annotated[datetime | None, Query(alias="from")] = None,
    to_utc: Annotated[datetime | None, Query(alias="to")] = None,
) -> OverviewStatsOut:
    window = _parse_window(from_utc, to_utc, default_days=None)
    return OverviewStatsOut.model_validate(repository.stats_overview(window))


@router.get(
    "/timeseries",
    response_model=TimeseriesOut,
    summary="Volume over time (hour or day buckets, UTC)",
    responses={422: {"model": ErrorOut}, 503: {"model": ErrorOut}},
)
def stats_timeseries(
    repository: Annotated[TransactionRepository, Depends(get_repository)],
    bucket: Literal["hour", "day"] = "hour",
    from_utc: Annotated[datetime | None, Query(alias="from")] = None,
    to_utc: Annotated[datetime | None, Query(alias="to")] = None,
) -> TimeseriesOut:
    window = _parse_window(from_utc, to_utc, default_days=7)
    return TimeseriesOut(bucket=bucket, points=repository.stats_timeseries(window, bucket), window=_window_dict(window))


@router.get(
    "/risk",
    response_model=RiskStatsOut,
    summary="Risk-score distribution and Amount vs risk scatter",
    responses={422: {"model": ErrorOut}, 503: {"model": ErrorOut}},
)
def stats_risk(
    repository: Annotated[TransactionRepository, Depends(get_repository)],
    from_utc: Annotated[datetime | None, Query(alias="from")] = None,
    to_utc: Annotated[datetime | None, Query(alias="to")] = None,
) -> RiskStatsOut:
    window = _parse_window(from_utc, to_utc, default_days=None)
    return RiskStatsOut.model_validate(repository.stats_risk(window))
