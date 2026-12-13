"""Isolated CSV dataset imports (Phase D1 / D1.1 hardening).

Storage lives under ``data/processed/imports/{dataset_id}/`` and never touches
MongoDB operational collections or the ULB source CSV.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator

from src.config import Settings, get_settings
from src.data.report import file_sha256

METADATA_FILE = "metadata.json"
ORIGINAL_FILE = "original.csv"
PROFILE_FILE = "profile_report.json"
VALIDATION_FILE = "validation_report.json"
STATUS_IMPORTED = "imported"
SHA_LOCKS_DIR = ".sha_locks"
READ_CHUNK_SIZE = 1024 * 1024
GITKEEP_FILE = ".gitkeep"
# Names preserved when wiping imports on API startup.
_IMPORTS_STARTUP_PRESERVE = frozenset({GITKEEP_FILE})

_DATASET_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_UNSAFE_NAME_RE = re.compile(r"[^\w.\- ]+", re.UNICODE)


class DatasetImportError(Exception):
    """Invalid upload (HTTP 422)."""

    def __init__(self, message: str, *, field: str = "file") -> None:
        super().__init__(message)
        self.message = message
        self.field = field


class DatasetDuplicateError(Exception):
    """Same SHA-256 already imported (HTTP 409)."""

    def __init__(self, message: str, *, dataset_id: str, sha256: str) -> None:
        super().__init__(message)
        self.message = message
        self.dataset_id = dataset_id
        self.sha256 = sha256


class DatasetImportNotFoundError(Exception):
    """Unknown dataset_id (HTTP 404)."""

    def __init__(self, dataset_id: str) -> None:
        super().__init__(dataset_id)
        self.dataset_id = dataset_id


class DatasetStorageError(Exception):
    """Storage failure (HTTP 503)."""


@dataclass(frozen=True)
class ImportPaths:
    root: Path
    dataset_dir: Path
    original_csv: Path
    metadata_json: Path
    profile_json: Path
    validation_json: Path


def imports_root(settings: Settings | None = None) -> Path:
    cfg = settings or get_settings()
    return Path(cfg.dataset_imports_dir)


def clean_imported_datasets(settings: Settings | None = None) -> dict[str, Any]:
    """Remove imported dataset directories under ``dataset_imports_dir``.

    Preserves ``.gitkeep``. Removes dataset folders (original.csv, metadata,
    profile/validation reports), ``.sha_locks``, and leftover ``.tmp-*`` /
    ``.upload-*`` staging paths. Never touches ULB raw CSV, MongoDB, models,
    or historical aggregates.

    Raises :class:`DatasetStorageError` if a deletion fails (locked file, etc.)
    so the API does not start with a half-cleaned imports tree.
    """
    cfg = settings or get_settings()
    root = Path(cfg.dataset_imports_dir)
    removed: list[str] = []
    errors: list[str] = []

    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise DatasetStorageError(
            f"Could not prepare dataset imports directory for cleanup: {root}"
        ) from exc

    try:
        children = list(root.iterdir())
    except OSError as exc:
        raise DatasetStorageError(f"Could not list dataset imports directory: {root}") from exc

    for child in children:
        if child.name in _IMPORTS_STARTUP_PRESERVE:
            continue
        try:
            if child.is_dir():
                shutil.rmtree(child)
            elif child.is_file() or child.is_symlink():
                child.unlink()
            else:
                # Unusual entry (e.g. broken symlink): try unlink then rmtree.
                try:
                    child.unlink()
                except OSError:
                    shutil.rmtree(child, ignore_errors=False)
            removed.append(child.name)
        except OSError as exc:
            errors.append(f"{child.name}: {exc}")

    if errors:
        raise DatasetStorageError(
            "Failed to clean dataset imports on startup (locked or inaccessible files): "
            + "; ".join(errors)
        )

    gitkeep = root / GITKEEP_FILE
    if not gitkeep.exists():
        try:
            gitkeep.touch()
        except OSError as exc:
            raise DatasetStorageError(
                "Dataset imports cleanup succeeded but .gitkeep could not be restored."
            ) from exc

    return {
        "cleaned": True,
        "imports_dir": str(root.resolve()),
        "removed": sorted(removed),
        "preserved": sorted(_IMPORTS_STARTUP_PRESERVE),
    }


def _ensure_imports_root(root: Path) -> Path:
    try:
        root.mkdir(parents=True, exist_ok=True)
        return root.resolve()
    except OSError as exc:
        raise DatasetStorageError("Could not prepare the dataset imports directory.") from exc


def _assert_under_root(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    root_resolved = root.resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise DatasetImportError("Invalid dataset path.", field="dataset_id") from exc
    return resolved


def validate_dataset_id(dataset_id: str) -> str:
    if not _DATASET_ID_RE.fullmatch(dataset_id or ""):
        raise DatasetImportError("Invalid dataset_id format.", field="dataset_id")
    return dataset_id


def sanitize_filename(filename: str | None) -> str:
    raw = (filename or "").replace("\\", "/").split("/")[-1].strip()
    if not raw or raw in {".", ".."}:
        return "upload.csv"
    cleaned = _UNSAFE_NAME_RE.sub("_", raw).strip(" ._")
    if not cleaned:
        return "upload.csv"
    if not cleaned.lower().endswith(".csv"):
        cleaned = f"{cleaned}.csv"
    return cleaned[:180]


def _validate_extension_and_type(filename: str | None, content_type: str | None) -> None:
    name = (filename or "").lower()
    if not name.endswith(".csv"):
        raise DatasetImportError("Only CSV files are accepted (.csv extension required).", field="file")
    if content_type:
        ct = content_type.split(";")[0].strip().lower()
        allowed = {
            "text/csv",
            "application/csv",
            "application/vnd.ms-excel",
            "application/octet-stream",
            "text/plain",
        }
        if ct and ct not in allowed:
            raise DatasetImportError(
                f"Unsupported content type '{ct}'. Expected a CSV upload.",
                field="file",
            )


def _rm_tree(path: Path | None) -> None:
    if path is None:
        return
    try:
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        elif path.exists():
            path.unlink(missing_ok=True)
    except OSError:
        pass


def _size_limit_message(max_bytes: int) -> str:
    mib = max_bytes / (1024 * 1024)
    return (
        f"File exceeds the maximum allowed size of {max_bytes} bytes "
        f"({mib:.0f} MiB)."
    )


async def read_upload_limited(
    chunks: AsyncIterator[bytes],
    *,
    max_bytes: int,
) -> bytes:
    """Assemble upload bytes while enforcing ``max_bytes`` during the read.

    Prefer :func:`stream_upload_to_file` for large uploads to avoid holding the
    whole file in RAM; this helper remains for tests and small payloads.
    """
    parts: list[bytes] = []
    total = 0
    async for chunk in chunks:
        if not chunk:
            continue
        total += len(chunk)
        if total > max_bytes:
            raise DatasetImportError(_size_limit_message(max_bytes), field="file")
        parts.append(chunk)
    if total == 0:
        raise DatasetImportError("The uploaded file is empty.", field="file")
    return b"".join(parts)


async def read_upload_file_limited(
    upload: Any,
    *,
    max_bytes: int,
    chunk_size: int = READ_CHUNK_SIZE,
) -> bytes:
    """Read a Starlette/FastAPI UploadFile by chunks with a hard size cap."""

    async def _iter() -> AsyncIterator[bytes]:
        while True:
            piece = await upload.read(chunk_size)
            if not piece:
                break
            yield piece

    try:
        return await read_upload_limited(_iter(), max_bytes=max_bytes)
    finally:
        try:
            await upload.close()
        except Exception:
            pass


async def stream_upload_to_file(
    upload: Any,
    *,
    dest: Path,
    max_bytes: int,
    chunk_size: int = READ_CHUNK_SIZE,
) -> tuple[int, str]:
    """Stream an UploadFile to ``dest`` by chunks; return ``(size, sha256)``.

    Stops immediately when ``max_bytes`` is exceeded and deletes ``dest``.
    Never keeps the full payload as a single in-memory buffer.
    """
    hasher = hashlib.sha256()
    total = 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with dest.open("wb") as out:
            while True:
                piece = await upload.read(chunk_size)
                if not piece:
                    break
                total += len(piece)
                if total > max_bytes:
                    raise DatasetImportError(_size_limit_message(max_bytes), field="file")
                hasher.update(piece)
                out.write(piece)
        if total == 0:
            raise DatasetImportError("The uploaded file is empty.", field="file")
        return total, hasher.hexdigest()
    except Exception:
        try:
            dest.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    finally:
        try:
            await upload.close()
        except Exception:
            pass


def _decode_csv_text(payload: bytes) -> str:
    """Accept UTF-8 / UTF-8-SIG only (no silent latin-1 fallback)."""
    if not payload:
        raise DatasetImportError("The uploaded file is empty.", field="file")
    if payload.startswith((b"\xff\xfe", b"\xfe\xff", b"\x00\x00")):
        raise DatasetImportError(
            "Unsupported encoding. CSV files must be UTF-8 or UTF-8-SIG.",
            field="file",
        )
    if b"\x00" in payload:
        raise DatasetImportError("Binary content is not allowed. Upload a UTF-8 CSV file.", field="file")
    try:
        return payload.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DatasetImportError(
            "Unsupported encoding. CSV files must be UTF-8 or UTF-8-SIG.",
            field="file",
        ) from exc


def _validate_csv_encoding_prefix(path: Path, *, sample_bytes: int = 64 * 1024) -> None:
    try:
        with path.open("rb") as handle:
            sample = handle.read(sample_bytes)
    except OSError as exc:
        raise DatasetStorageError("Could not read the uploaded CSV.") from exc
    if not sample:
        raise DatasetImportError("The uploaded file is empty.", field="file")
    if sample.startswith((b"\xff\xfe", b"\xfe\xff", b"\x00\x00")):
        raise DatasetImportError(
            "Unsupported encoding. CSV files must be UTF-8 or UTF-8-SIG.",
            field="file",
        )
    if b"\x00" in sample:
        raise DatasetImportError("Binary content is not allowed. Upload a UTF-8 CSV file.", field="file")
    try:
        sample.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DatasetImportError(
            "Unsupported encoding. CSV files must be UTF-8 or UTF-8-SIG.",
            field="file",
        ) from exc


def _finalize_header(header: list[str] | None) -> list[str]:
    if not header or not any(str(cell).strip() for cell in header):
        raise DatasetImportError("CSV header row is missing or empty.", field="file")
    columns = [str(cell).strip() for cell in header]
    if any(not name for name in columns):
        raise DatasetImportError("CSV header contains empty column names.", field="file")
    if len(set(columns)) != len(columns):
        raise DatasetImportError("CSV header contains duplicate column names.", field="file")
    return columns


def _inspect_csv(payload: bytes) -> tuple[int, int, list[str]]:
    """Return row_count (data rows), column_count, header names (in-memory path)."""
    text = _decode_csv_text(payload)
    if not text.strip():
        raise DatasetImportError("The CSV content is empty.", field="file")
    try:
        reader = csv.reader(io.StringIO(text))
        header = next(reader, None)
    except csv.Error as exc:
        raise DatasetImportError(f"Invalid CSV structure: {exc}", field="file") from exc
    columns = _finalize_header(header)
    row_count = 0
    try:
        for row in reader:
            if not row or not any(str(cell).strip() for cell in row):
                continue
            row_count += 1
    except csv.Error as exc:
        raise DatasetImportError(f"Invalid CSV structure while reading rows: {exc}", field="file") from exc
    return row_count, len(columns), columns


def _inspect_csv_file(path: Path) -> tuple[int, int, list[str]]:
    """Inspect a CSV on disk without loading the whole file into a bytes buffer."""
    _validate_csv_encoding_prefix(path)
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            try:
                header = next(reader, None)
            except csv.Error as exc:
                raise DatasetImportError(f"Invalid CSV structure: {exc}", field="file") from exc
            columns = _finalize_header(header)
            row_count = 0
            try:
                for row in reader:
                    if not row or not any(str(cell).strip() for cell in row):
                        continue
                    row_count += 1
            except csv.Error as exc:
                raise DatasetImportError(
                    f"Invalid CSV structure while reading rows: {exc}",
                    field="file",
                ) from exc
    except UnicodeDecodeError as exc:
        raise DatasetImportError(
            "Unsupported encoding. CSV files must be UTF-8 or UTF-8-SIG.",
            field="file",
        ) from exc
    except OSError as exc:
        raise DatasetStorageError("Could not inspect the uploaded CSV.") from exc
    return row_count, len(columns), columns


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _paths_for(dataset_id: str, settings: Settings | None = None) -> ImportPaths:
    root = _ensure_imports_root(imports_root(settings))
    dataset_dir = _assert_under_root(root / dataset_id, root)
    return ImportPaths(
        root=root,
        dataset_dir=dataset_dir,
        original_csv=dataset_dir / ORIGINAL_FILE,
        metadata_json=dataset_dir / METADATA_FILE,
        profile_json=dataset_dir / PROFILE_FILE,
        validation_json=dataset_dir / VALIDATION_FILE,
    )


def import_paths(dataset_id: str, settings: Settings | None = None) -> ImportPaths:
    """Public resolver for an imported dataset directory (validates id + path)."""
    return _paths_for(validate_dataset_id(dataset_id), settings)


def _sha_lock_path(root: Path, sha256: str) -> Path:
    if not _SHA_RE.fullmatch(sha256):
        raise DatasetImportError("Invalid content digest.", field="file")
    locks = root / SHA_LOCKS_DIR
    locks.mkdir(parents=True, exist_ok=True)
    return locks / sha256


def _read_lock_owner(lock_path: Path) -> str:
    try:
        return lock_path.read_text(encoding="utf-8").strip() or "unknown"
    except OSError:
        return "unknown"


def _claim_sha_lock(root: Path, sha256: str, dataset_id: str) -> Path:
    """Exclusively claim a SHA-256 slot (safe against concurrent uploads)."""
    lock_path = _sha_lock_path(root, sha256)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    try:
        fd = os.open(str(lock_path), flags)
    except FileExistsError as exc:
        raise DatasetDuplicateError(
            "This CSV was already imported (identical SHA-256).",
            dataset_id=_read_lock_owner(lock_path),
            sha256=sha256,
        ) from exc
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(dataset_id)
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as exc:
        _rm_tree(lock_path)
        raise DatasetStorageError("Could not claim dataset digest lock.") from exc
    return lock_path


def _release_sha_lock(lock_path: Path | None) -> None:
    if lock_path is None:
        return
    try:
        lock_path.unlink(missing_ok=True)
    except OSError:
        pass


def _read_metadata(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetStorageError("Could not read dataset metadata.") from exc


def find_by_sha256(sha256: str, settings: Settings | None = None) -> dict[str, Any] | None:
    root = imports_root(settings)
    if not root.exists():
        return None
    lock_path = root / SHA_LOCKS_DIR / sha256
    if lock_path.is_file():
        dataset_id = _read_lock_owner(lock_path)
        if dataset_id and _DATASET_ID_RE.fullmatch(dataset_id):
            meta_path = root / dataset_id / METADATA_FILE
            if meta_path.is_file():
                return _read_metadata(meta_path)
            return {"dataset_id": dataset_id, "sha256": sha256, "status": STATUS_IMPORTED}
    try:
        for child in root.iterdir():
            if child.name.startswith(".") or not child.is_dir():
                continue
            meta_path = child / METADATA_FILE
            if not meta_path.is_file():
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if meta.get("sha256") == sha256:
                return meta
    except OSError as exc:
        raise DatasetStorageError("Could not scan imported datasets.") from exc
    return None


def list_imports(settings: Settings | None = None) -> list[dict[str, Any]]:
    root = imports_root(settings)
    if not root.exists():
        return []
    items: list[dict[str, Any]] = []
    try:
        for child in root.iterdir():
            if child.name.startswith(".") or not child.is_dir():
                continue
            meta_path = child / METADATA_FILE
            if not meta_path.is_file():
                continue
            try:
                items.append(json.loads(meta_path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                continue
    except OSError as exc:
        raise DatasetStorageError("Could not list imported datasets.") from exc
    items.sort(key=lambda m: str(m.get("imported_at") or ""), reverse=True)
    return items


def get_import(dataset_id: str, settings: Settings | None = None) -> dict[str, Any]:
    dataset_id = validate_dataset_id(dataset_id)
    paths = _paths_for(dataset_id, settings)
    if not paths.metadata_json.is_file():
        raise DatasetImportNotFoundError(dataset_id)
    return _read_metadata(paths.metadata_json)


def dataset_upload_limits(settings: Settings | None = None) -> dict[str, Any]:
    """Public limits for clients (Streamlit must display these, not a hard-coded value)."""
    cfg = settings or get_settings()
    max_bytes = int(cfg.dataset_max_upload_bytes)
    return {
        "max_upload_bytes": max_bytes,
        "max_upload_mib": round(max_bytes / (1024 * 1024), 2),
        "chunk_size_bytes": READ_CHUNK_SIZE,
        "encoding": ["utf-8", "utf-8-sig"],
        "note": "Uploads are streamed by chunks and rejected as soon as the size cap is exceeded.",
    }


def store_csv_upload(
    *,
    payload: bytes | None = None,
    filename: str | None,
    content_type: str | None = None,
    settings: Settings | None = None,
    source_path: Path | None = None,
    file_size: int | None = None,
    sha256: str | None = None,
) -> dict[str, Any]:
    """Validate and persist a CSV upload atomically. Never writes to MongoDB or ULB raw data.

    Prefer ``source_path`` (streamed to disk) for large files. ``payload`` remains supported
    for small in-memory uploads/tests.
    """
    cfg = settings or get_settings()
    max_bytes = int(cfg.dataset_max_upload_bytes)
    _validate_extension_and_type(filename, content_type)

    owned_temp: Path | None = None
    try:
        if source_path is not None:
            csv_src = Path(source_path)
            if not csv_src.is_file():
                raise DatasetImportError("The uploaded file is empty.", field="file")
            size = int(file_size if file_size is not None else csv_src.stat().st_size)
            if size <= 0:
                raise DatasetImportError("The uploaded file is empty.", field="file")
            if size > max_bytes:
                raise DatasetImportError(_size_limit_message(max_bytes), field="file")
            digest = sha256 or file_sha256(csv_src)
            row_count, column_count, _columns = _inspect_csv_file(csv_src)
        else:
            if not payload:
                raise DatasetImportError("The uploaded file is empty.", field="file")
            if len(payload) > max_bytes:
                raise DatasetImportError(_size_limit_message(max_bytes), field="file")
            row_count, column_count, _columns = _inspect_csv(payload)
            digest = sha256 or _sha256_bytes(payload)
            size = len(payload)
            # Spill to a temp file so the rest of the path is identical (single write strategy).
            root_early = _ensure_imports_root(imports_root(cfg))
            owned_temp = root_early / f".upload-bytes-{uuid.uuid4().hex}.csv"
            try:
                owned_temp.write_bytes(payload)
            except OSError as exc:
                raise DatasetStorageError("Could not store the uploaded dataset.") from exc
            csv_src = owned_temp

        existing = find_by_sha256(digest, cfg)
        if existing is not None:
            raise DatasetDuplicateError(
                "This CSV was already imported (identical SHA-256).",
                dataset_id=str(existing.get("dataset_id")),
                sha256=digest,
            )

        root = _ensure_imports_root(imports_root(cfg))
        dataset_id = uuid.uuid4().hex
        safe_name = sanitize_filename(filename)
        imported_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        metadata = {
            "dataset_id": dataset_id,
            "filename": safe_name,
            "sha256": digest,
            "file_size": size,
            "row_count": row_count,
            "column_count": column_count,
            "imported_at": imported_at,
            "status": STATUS_IMPORTED,
            "source": "imported_dataset",
            "stored_as": ORIGINAL_FILE,
        }

        lock_path: Path | None = None
        tmp_dir: Path | None = None
        final_dir: Path | None = None
        success = False
        try:
            try:
                lock_path = _claim_sha_lock(root, digest, dataset_id)
            except DatasetDuplicateError as exc:
                again = find_by_sha256(digest, cfg)
                if again is not None:
                    raise DatasetDuplicateError(
                        "This CSV was already imported (identical SHA-256).",
                        dataset_id=str(again.get("dataset_id")),
                        sha256=digest,
                    ) from exc
                raise

            tmp_dir = root / f".tmp-{uuid.uuid4().hex}"
            tmp_dir.mkdir(parents=True, exist_ok=False)
            original_csv = tmp_dir / ORIGINAL_FILE
            metadata_json = tmp_dir / METADATA_FILE
            # Move/copy from streamed source without re-buffering the whole file in Python.
            try:
                os.replace(str(csv_src), str(original_csv))
                if owned_temp is not None and csv_src == owned_temp:
                    owned_temp = None
                elif source_path is not None and Path(source_path) == csv_src:
                    # Caller-owned upload temp was consumed.
                    pass
            except OSError:
                shutil.copyfile(str(csv_src), str(original_csv))
            written_sha = file_sha256(original_csv)
            if written_sha != digest:
                raise DatasetStorageError("Integrity check failed after storing the CSV.")
            if original_csv.stat().st_size != size:
                raise DatasetStorageError("Stored CSV size does not match the uploaded size.")
            metadata_json.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

            final_dir = root / dataset_id
            if final_dir.exists():
                raise DatasetStorageError("Dataset directory already exists.")
            os.replace(str(tmp_dir), str(final_dir))
            tmp_dir = None  # moved

            published = final_dir / ORIGINAL_FILE
            if not published.is_file() or file_sha256(published) != digest or published.stat().st_size != size:
                raise DatasetStorageError("Published dataset failed integrity verification.")
            meta_published = final_dir / METADATA_FILE
            if not meta_published.is_file():
                raise DatasetStorageError("Published dataset metadata is missing.")
            success = True
            return metadata
        except (DatasetDuplicateError, DatasetImportError, DatasetStorageError):
            raise
        except OSError as exc:
            raise DatasetStorageError("Could not store the uploaded dataset.") from exc
        finally:
            if not success:
                _rm_tree(tmp_dir)
                _rm_tree(final_dir)
                _release_sha_lock(lock_path)
    finally:
        if owned_temp is not None:
            _rm_tree(owned_temp)
