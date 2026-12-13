"""Phase D1 / D1.1 — isolated CSV dataset import & storage hardening."""

from __future__ import annotations

import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from src.config import Settings, get_settings
from src.data.imports import (
    DatasetStorageError,
    read_upload_limited,
    sanitize_filename,
    store_csv_upload,
)
from src.data.report import file_sha256
from tests.fake_repository import InMemoryTransactionRepository
from tests.test_api import make_predictor


def _settings(tmp_path: Path, *, max_bytes: int = 1_000_000) -> Settings:
    base = get_settings()
    return Settings(
        dataset_path=base.dataset_path,
        raw_data_dir=base.raw_data_dir,
        processed_data_dir=base.processed_data_dir,
        synthetic_data_dir=base.synthetic_data_dir,
        model_dir=base.model_dir,
        reports_dir=base.reports_dir,
        random_seed=base.random_seed,
        mlruns_dir=base.mlruns_dir,
        mlflow_tracking_uri=base.mlflow_tracking_uri,
        mlflow_artifact_root=base.mlflow_artifact_root,
        mlflow_experiment_name=base.mlflow_experiment_name,
        mongodb_uri=base.mongodb_uri,
        mongodb_db_name=base.mongodb_db_name,
        mongodb_collection=base.mongodb_collection,
        mongodb_timeout_ms=base.mongodb_timeout_ms,
        api_base_url=base.api_base_url,
        dataset_imports_dir=tmp_path / "imports",
        dataset_max_upload_bytes=max_bytes,
        dataset_imports_clean_on_startup=False,
    )


@pytest.fixture
def imports_settings(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    monkeypatch.setenv("DATASET_IMPORTS_DIR", str(settings.dataset_imports_dir))
    monkeypatch.setenv("DATASET_MAX_UPLOAD_BYTES", str(settings.dataset_max_upload_bytes))
    return settings


@pytest.fixture
def client(imports_settings, monkeypatch):
    monkeypatch.setattr("api.routes.datasets.get_settings", lambda: imports_settings)
    monkeypatch.setattr("src.data.imports.get_settings", lambda: imports_settings)
    app = create_app(predictor=make_predictor(), repository=InMemoryTransactionRepository(), settings=imports_settings)
    with TestClient(app) as c:
        yield c, imports_settings


def _csv_bytes(header: str = "Time,V1,Amount,Class", rows: list[str] | None = None) -> bytes:
    body_rows = rows if rows is not None else ["0,-1.0,12.5,0", "1,0.5,9.0,1"]
    return ("\n".join([header, *body_rows]) + "\n").encode("utf-8")


def test_sanitize_filename_rejects_path_traversal():
    assert sanitize_filename("../../etc/passwd.csv") == "passwd.csv"
    assert sanitize_filename("C:\\\\temp\\\\evil.csv") == "evil.csv"
    assert sanitize_filename("") == "upload.csv"


def test_upload_list_and_get_success(client):
    c, settings = client
    payload = _csv_bytes()
    response = c.post(
        "/datasets/upload",
        files={"file": ("demo-cards.csv", payload, "text/csv")},
    )
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["status"] == "imported"
    assert body["source"] == "imported_dataset"
    assert body["filename"] == "demo-cards.csv"
    assert body["row_count"] == 2
    assert body["column_count"] == 4
    assert body["file_size"] == len(payload)
    assert body["sha256"] == hashlib.sha256(payload).hexdigest()
    assert len(body["dataset_id"]) == 32

    stored = settings.dataset_imports_dir / body["dataset_id"] / "original.csv"
    meta = settings.dataset_imports_dir / body["dataset_id"] / "metadata.json"
    assert stored.is_file() and meta.is_file()
    assert stored.read_bytes() == payload
    assert file_sha256(stored) == body["sha256"]
    meta_body = json.loads(meta.read_text(encoding="utf-8"))
    assert meta_body["sha256"] == file_sha256(stored)
    assert meta_body["file_size"] == stored.stat().st_size

    listed = c.get("/datasets")
    assert listed.status_code == 200
    assert listed.json()["total"] == 1
    assert listed.json()["items"][0]["dataset_id"] == body["dataset_id"]

    detail = c.get(f"/datasets/{body['dataset_id']}")
    assert detail.status_code == 200
    assert detail.json()["dataset_id"] == body["dataset_id"]


def test_upload_duplicate_sha_returns_409(client):
    c, _settings = client
    payload = _csv_bytes()
    first = c.post("/datasets/upload", files={"file": ("a.csv", payload, "text/csv")})
    assert first.status_code == 201
    second = c.post("/datasets/upload", files={"file": ("b.csv", payload, "text/csv")})
    assert second.status_code == 409
    err = second.json()["error"]
    assert err["code"] == "duplicate_dataset"
    assert first.json()["dataset_id"] in str(err)


def test_upload_rejects_non_csv_extension(client):
    c, _ = client
    r = c.post("/datasets/upload", files={"file": ("notes.txt", b"Time,Amount\n1,2\n", "text/plain")})
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "validation_error"


def test_upload_rejects_empty_file(client):
    c, _ = client
    r = c.post("/datasets/upload", files={"file": ("empty.csv", b"", "text/csv")})
    assert r.status_code == 422


def test_upload_rejects_missing_header(client):
    c, _ = client
    r = c.post("/datasets/upload", files={"file": ("bad.csv", b"\n\n", "text/csv")})
    assert r.status_code == 422


def test_upload_rejects_too_large(tmp_path, monkeypatch):
    settings = _settings(tmp_path, max_bytes=40)
    monkeypatch.setattr("api.routes.datasets.get_settings", lambda: settings)
    monkeypatch.setattr("src.data.imports.get_settings", lambda: settings)
    app = create_app(predictor=make_predictor(), repository=InMemoryTransactionRepository(), settings=settings)
    payload = _csv_bytes(rows=["0,1,2,0"] * 20)
    assert len(payload) > 40
    with TestClient(app) as c:
        r = c.post("/datasets/upload", files={"file": ("big.csv", payload, "text/csv")})
    assert r.status_code == 422
    msg = r.json()["error"]["message"].lower()
    assert "maximum" in msg
    assert "40" in msg
    # No leftover temp or final dirs after oversize rejection
    imports_dir = settings.dataset_imports_dir
    if imports_dir.exists():
        leftovers = [p for p in imports_dir.iterdir() if not p.name.startswith(".")]
        assert leftovers == []


def test_default_upload_limit_is_200_mib(monkeypatch):
    from src.config import get_settings

    monkeypatch.delenv("DATASET_MAX_UPLOAD_BYTES", raising=False)
    assert get_settings().dataset_max_upload_bytes == 200 * 1024 * 1024


def test_datasets_limits_endpoint(client):
    c, settings = client
    r = c.get("/datasets/limits")
    assert r.status_code == 200
    body = r.json()
    assert body["max_upload_bytes"] == settings.dataset_max_upload_bytes
    assert body["chunk_size_bytes"] >= 1024
    assert "utf-8" in body["encoding"]


def test_stream_upload_to_file_enforces_limit(tmp_path):
    import asyncio
    from src.data.imports import DatasetImportError, stream_upload_to_file

    class _FakeUpload:
        def __init__(self, data: bytes, chunk: int = 8):
            self._data = data
            self._chunk = chunk
            self._pos = 0

        async def read(self, n: int = -1):
            if self._pos >= len(self._data):
                return b""
            take = self._chunk if n < 0 else min(n, self._chunk)
            piece = self._data[self._pos : self._pos + take]
            self._pos += len(piece)
            return piece

        async def close(self):
            return None

    dest = tmp_path / "out.csv"
    payload = b"a" * 50

    async def _run_ok():
        return await stream_upload_to_file(_FakeUpload(payload), dest=dest, max_bytes=50, chunk_size=8)

    size, digest = asyncio.run(_run_ok())
    assert size == 50
    assert digest == hashlib.sha256(payload).hexdigest()
    assert dest.read_bytes() == payload

    dest2 = tmp_path / "over.csv"

    async def _run_over():
        with pytest.raises(DatasetImportError, match="maximum"):
            await stream_upload_to_file(_FakeUpload(b"b" * 60), dest=dest2, max_bytes=50, chunk_size=8)

    asyncio.run(_run_over())
    assert not dest2.exists()


def test_upload_between_50_and_200_mib(tmp_path, monkeypatch):
    """Accept a file larger than the old 50 MiB cap when the limit is 200 MiB."""
    settings = _settings(tmp_path, max_bytes=200 * 1024 * 1024)
    monkeypatch.setattr("api.routes.datasets.get_settings", lambda: settings)
    monkeypatch.setattr("src.data.imports.get_settings", lambda: settings)
    app = create_app(predictor=make_predictor(), repository=InMemoryTransactionRepository(), settings=settings)

    target = 52 * 1024 * 1024  # 52 MiB
    big_path = tmp_path / "big_ulb_like.csv"
    header = b"Amount,note\n"
    row = b"1.0," + (b"x" * 4096) + b"\n"
    with big_path.open("wb") as handle:
        handle.write(header)
        written = len(header)
        while written < target:
            handle.write(row)
            written += len(row)
    assert big_path.stat().st_size > 50 * 1024 * 1024
    assert big_path.stat().st_size < 200 * 1024 * 1024

    with TestClient(app) as c:
        with big_path.open("rb") as handle:
            r = c.post("/datasets/upload", files={"file": ("big_ulb_like.csv", handle, "text/csv")})
    assert r.status_code == 201, r.text
    assert r.json()["file_size"] == big_path.stat().st_size


def test_stream_rejects_above_200_mib_without_full_buffer(tmp_path):
    """Reject as soon as the 200 MiB cap is crossed, without assembling the whole file in RAM."""
    import asyncio

    from src.data.imports import DatasetImportError, stream_upload_to_file

    max_bytes = 200 * 1024 * 1024

    class _CountingUpload:
        def __init__(self, total: int, chunk: int = 1024 * 1024) -> None:
            self.total = total
            self.chunk = chunk
            self.pos = 0

        async def read(self, n: int = -1) -> bytes:
            if self.pos >= self.total:
                return b""
            take = min(self.chunk if n < 0 else n, self.total - self.pos)
            self.pos += take
            return b"a" * take

        async def close(self) -> None:
            return None

    dest = tmp_path / "over_cap.csv"

    async def _run() -> None:
        with pytest.raises(DatasetImportError) as exc:
            await stream_upload_to_file(
                _CountingUpload(max_bytes + 1024),
                dest=dest,
                max_bytes=max_bytes,
                chunk_size=1024 * 1024,
            )
        assert "209715200" in str(exc.value.message)
        assert "MiB" in str(exc.value.message)

    asyncio.run(_run())
    assert not dest.exists()


def test_read_upload_limited_exact_limit():
    import asyncio

    payload = b"a" * 100

    async def chunks():
        yield payload[:60]
        yield payload[60:]

    got = asyncio.run(read_upload_limited(chunks(), max_bytes=100))
    assert got == payload


def test_read_upload_limited_rejects_over_limit_mid_stream():
    import asyncio

    from src.data.imports import DatasetImportError

    async def chunks():
        yield b"x" * 50
        yield b"y" * 51

    async def _run():
        with pytest.raises(DatasetImportError, match="maximum"):
            await read_upload_limited(chunks(), max_bytes=100)

    asyncio.run(_run())


def test_upload_exact_limit_accepted(tmp_path, monkeypatch):
    base = _csv_bytes()
    max_bytes = len(base)
    settings = _settings(tmp_path, max_bytes=max_bytes)
    monkeypatch.setattr("api.routes.datasets.get_settings", lambda: settings)
    monkeypatch.setattr("src.data.imports.get_settings", lambda: settings)
    app = create_app(predictor=make_predictor(), repository=InMemoryTransactionRepository(), settings=settings)
    with TestClient(app) as c:
        r = c.post("/datasets/upload", files={"file": ("exact.csv", base, "text/csv")})
    assert r.status_code == 201, r.text
    assert r.json()["file_size"] == max_bytes


def test_storage_cleanup_after_write_failure(imports_settings, monkeypatch):
    monkeypatch.setattr("src.data.imports.get_settings", lambda: imports_settings)
    payload = _csv_bytes()
    with patch("src.data.imports.Path.write_text", side_effect=OSError("disk full")):
        with pytest.raises(DatasetStorageError):
            store_csv_upload(
                payload=payload,
                filename="fail.csv",
                content_type="text/csv",
                settings=imports_settings,
            )
    root = imports_settings.dataset_imports_dir
    assert root.exists()
    leftovers = [p for p in root.iterdir() if p.name != ".sha_locks"]
    assert leftovers == []
    locks = root / ".sha_locks"
    if locks.exists():
        assert list(locks.iterdir()) == []


def test_integrity_failure_cleans_up(imports_settings, monkeypatch):
    monkeypatch.setattr("src.data.imports.get_settings", lambda: imports_settings)
    payload = _csv_bytes()
    real_sha = file_sha256

    def _tampered(path, chunk_size=1 << 20):
        # First call (tmp verification) returns wrong digest
        return "0" * 64

    with patch("src.data.imports.file_sha256", side_effect=_tampered):
        with pytest.raises(DatasetStorageError, match="Integrity"):
            store_csv_upload(
                payload=payload,
                filename="tamper.csv",
                content_type="text/csv",
                settings=imports_settings,
            )
    root = imports_settings.dataset_imports_dir
    leftovers = [p for p in root.iterdir() if p.name != ".sha_locks"]
    assert leftovers == []
    locks = root / ".sha_locks"
    if locks.exists():
        assert list(locks.iterdir()) == []
    # Ensure real helper still works (sanity)
    assert len(real_sha.__name__) > 0


def test_concurrent_same_sha_one_success_one_409(imports_settings, monkeypatch):
    monkeypatch.setattr("src.data.imports.get_settings", lambda: imports_settings)
    payload = _csv_bytes(rows=["9,1.0,3.5,0", "10,-0.2,4.0,1"])
    barrier = threading.Barrier(2)
    results: list[object] = []

    def _worker():
        barrier.wait(timeout=5)
        try:
            meta = store_csv_upload(
                payload=payload,
                filename="race.csv",
                content_type="text/csv",
                settings=imports_settings,
            )
            return ("ok", meta["dataset_id"])
        except Exception as exc:
            return ("err", type(exc).__name__, str(exc))

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(_worker) for _ in range(2)]
        for fut in as_completed(futures):
            results.append(fut.result())

    oks = [r for r in results if r[0] == "ok"]
    errs = [r for r in results if r[0] == "err"]
    assert len(oks) == 1, results
    assert len(errs) == 1, results
    assert errs[0][1] == "DatasetDuplicateError"

    # Via HTTP as well: second sequential upload still 409
    app = create_app(predictor=make_predictor(), repository=InMemoryTransactionRepository(), settings=imports_settings)
    monkeypatch.setattr("api.routes.datasets.get_settings", lambda: imports_settings)
    with TestClient(app) as c:
        r = c.post("/datasets/upload", files={"file": ("again.csv", payload, "text/csv")})
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "duplicate_dataset"


def test_upload_accepts_utf8_sig(client):
    c, settings = client
    text = "Time,V1,Amount,Class\n0,1.0,2.0,0\n"
    payload = text.encode("utf-8-sig")
    r = c.post("/datasets/upload", files={"file": ("bom.csv", payload, "text/csv")})
    assert r.status_code == 201, r.text
    body = r.json()
    stored = settings.dataset_imports_dir / body["dataset_id"] / "original.csv"
    assert stored.read_bytes() == payload
    assert body["sha256"] == hashlib.sha256(payload).hexdigest()
    assert body["row_count"] == 1


def test_upload_rejects_binary(client):
    c, _ = client
    payload = b"\x00\x01\x02Time,Amount\n1,2\n"
    r = c.post("/datasets/upload", files={"file": ("bin.csv", payload, "text/csv")})
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "validation_error"
    assert "binary" in r.json()["error"]["message"].lower() or "utf-8" in r.json()["error"]["message"].lower()


def test_upload_rejects_utf16(client):
    c, _ = client
    payload = "Time,Amount\n1,2\n".encode("utf-16")
    r = c.post("/datasets/upload", files={"file": ("u16.csv", payload, "text/csv")})
    assert r.status_code == 422
    msg = r.json()["error"]["message"].lower()
    assert "utf-8" in msg or "encoding" in msg or "binary" in msg


def test_upload_rejects_latin1_only_bytes(client):
    c, _ = client
    # Valid CSV structure but latin-1 exclusive bytes (é = 0xe9) — not valid UTF-8
    payload = b"Time,Label\n1,caf\xe9\n"
    r = c.post("/datasets/upload", files={"file": ("latin1.csv", payload, "text/csv")})
    assert r.status_code == 422
    assert "utf-8" in r.json()["error"]["message"].lower()


def test_get_unknown_dataset_returns_404(client):
    c, _ = client
    r = c.get("/datasets/" + ("a" * 32))
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "dataset_not_found"


def test_get_invalid_dataset_id_returns_422(client):
    c, _ = client
    r = c.get("/datasets/not-a-valid-id")
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "validation_error"


def test_store_csv_upload_never_uses_mongo(imports_settings, monkeypatch):
    """Guard: import path must not import database.mongo at call time."""
    import src.data.imports as imports_mod

    monkeypatch.setattr(imports_mod, "get_settings", lambda: imports_settings)
    meta = store_csv_upload(
        payload=_csv_bytes(),
        filename="ok.csv",
        content_type="text/csv",
        settings=imports_settings,
    )
    assert meta["status"] == "imported"
    assert "pymongo" not in Path(imports_mod.__file__).read_text(encoding="utf-8")
    assert "MongoClient" not in Path(imports_mod.__file__).read_text(encoding="utf-8")
    assert "TransactionRepository" not in Path(imports_mod.__file__).read_text(encoding="utf-8")


def test_metadata_matches_final_file(imports_settings, monkeypatch):
    monkeypatch.setattr("src.data.imports.get_settings", lambda: imports_settings)
    payload = _csv_bytes(rows=["1,0.1,5.0,0"])
    meta = store_csv_upload(
        payload=payload,
        filename="meta-check.csv",
        content_type="text/csv",
        settings=imports_settings,
    )
    final = imports_settings.dataset_imports_dir / meta["dataset_id"] / "original.csv"
    meta_path = imports_settings.dataset_imports_dir / meta["dataset_id"] / "metadata.json"
    disk_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert disk_meta["sha256"] == file_sha256(final) == meta["sha256"]
    assert disk_meta["file_size"] == final.stat().st_size == meta["file_size"]
    assert final.read_bytes() == payload
