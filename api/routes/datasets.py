"""Dataset CSV import & profiling endpoints (Phases D1–D3) — isolated from operational MongoDB."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Query, UploadFile

from api.schemas import (
    DatasetLimitsOut,
    DatasetListOut,
    DatasetMetadataOut,
    DatasetProfileOut,
    DatasetValidationOut,
    ErrorOut,
)
from src.config import get_settings
from src.data.imports import (
    dataset_upload_limits,
    get_import,
    list_imports,
    store_csv_upload,
    stream_upload_to_file,
)
from src.data.profiling import get_profile, profile_dataset
from src.data.validation import get_validation, validate_dataset

router = APIRouter(prefix="/datasets", tags=["datasets"])


@router.get(
    "/limits",
    response_model=DatasetLimitsOut,
    summary="Upload limits configured by the backend",
)
def get_dataset_limits() -> DatasetLimitsOut:
    return DatasetLimitsOut.model_validate(dataset_upload_limits(get_settings()))


@router.post(
    "/upload",
    response_model=DatasetMetadataOut,
    status_code=201,
    summary="Upload and store an isolated CSV dataset",
    responses={
        409: {"model": ErrorOut, "description": "Duplicate SHA-256"},
        422: {"model": ErrorOut},
        503: {"model": ErrorOut},
    },
)
async def upload_dataset(
    file: Annotated[UploadFile, File(description="CSV file of card transactions")],
) -> DatasetMetadataOut:
    settings = get_settings()
    max_bytes = int(settings.dataset_max_upload_bytes)
    root = Path(settings.dataset_imports_dir)
    root.mkdir(parents=True, exist_ok=True)
    staging = root / f".upload-{uuid.uuid4().hex}.csv"
    try:
        size, digest = await stream_upload_to_file(
            file,
            dest=staging,
            max_bytes=max_bytes,
        )
        metadata = store_csv_upload(
            source_path=staging,
            file_size=size,
            sha256=digest,
            filename=file.filename,
            content_type=file.content_type,
            settings=settings,
        )
    finally:
        if staging.exists():
            try:
                staging.unlink()
            except OSError:
                pass
    return DatasetMetadataOut.model_validate(metadata)


@router.get(
    "",
    response_model=DatasetListOut,
    summary="List imported datasets",
    responses={503: {"model": ErrorOut}},
)
def list_datasets() -> DatasetListOut:
    items = list_imports(get_settings())
    return DatasetListOut(items=items, total=len(items))

@router.post(
    "/{dataset_id}/profile",
    response_model=DatasetProfileOut,
    summary="Generate (or regenerate) a profiling report for an imported dataset",
    responses={
        404: {"model": ErrorOut},
        422: {"model": ErrorOut},
        503: {"model": ErrorOut},
    },
)
def create_dataset_profile(
    dataset_id: str,
    force: Annotated[bool, Query(description="When true (default), regenerate even if a report exists.")] = True,
) -> DatasetProfileOut:
    report = profile_dataset(dataset_id, settings=get_settings(), force=force)
    return DatasetProfileOut.model_validate(report)


@router.get(
    "/{dataset_id}/profile",
    response_model=DatasetProfileOut,
    summary="Read a previously saved profiling report",
    responses={
        404: {"model": ErrorOut},
        422: {"model": ErrorOut},
        503: {"model": ErrorOut},
    },
)
def read_dataset_profile(dataset_id: str) -> DatasetProfileOut:
    return DatasetProfileOut.model_validate(get_profile(dataset_id, get_settings()))


@router.post(
    "/{dataset_id}/validate",
    response_model=DatasetValidationOut,
    summary="Validate an imported dataset and assess model compatibility",
    responses={
        404: {"model": ErrorOut},
        422: {"model": ErrorOut},
        503: {"model": ErrorOut},
    },
)
def create_dataset_validation(
    dataset_id: str,
    force: Annotated[bool, Query(description="When true (default), regenerate even if a report exists.")] = True,
) -> DatasetValidationOut:
    report = validate_dataset(dataset_id, settings=get_settings(), force=force)
    return DatasetValidationOut.model_validate(report)


@router.get(
    "/{dataset_id}/validation",
    response_model=DatasetValidationOut,
    summary="Read a previously saved validation report",
    responses={
        404: {"model": ErrorOut},
        422: {"model": ErrorOut},
        503: {"model": ErrorOut},
    },
)
def read_dataset_validation(dataset_id: str) -> DatasetValidationOut:
    return DatasetValidationOut.model_validate(get_validation(dataset_id, get_settings()))


@router.get(
    "/{dataset_id}",
    response_model=DatasetMetadataOut,
    summary="Get imported dataset metadata",
    responses={404: {"model": ErrorOut}, 422: {"model": ErrorOut}, 503: {"model": ErrorOut}},
)
def get_dataset(dataset_id: str) -> DatasetMetadataOut:
    return DatasetMetadataOut.model_validate(get_import(dataset_id, get_settings()))
