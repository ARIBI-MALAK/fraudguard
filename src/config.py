"""Project-wide configuration.

Values come from environment variables (optionally loaded from a ``.env`` file in
the project root) with safe defaults, so the project runs without any setup.
Copy ``.env.example`` to ``.env`` to override anything.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# <project root> = parent of the "src" folder.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

# Load .env if present. Real environment variables take precedence over the file.
load_dotenv(PROJECT_ROOT / ".env", override=False)


def resolve_path(value: str | os.PathLike[str]) -> Path:
    """Return an absolute path; relative paths are anchored at the project root."""
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True)
class Settings:
    dataset_path: Path
    raw_data_dir: Path
    processed_data_dir: Path
    synthetic_data_dir: Path
    model_dir: Path
    reports_dir: Path
    random_seed: int
    mlruns_dir: Path
    mlflow_tracking_uri: str
    mlflow_artifact_root: str
    mlflow_experiment_name: str
    # --- MongoDB (Phase 5). The URI may contain credentials: never log or return it. ---
    mongodb_uri: str
    mongodb_db_name: str
    mongodb_collection: str
    mongodb_timeout_ms: int
    # --- Dashboard / clients (Phase 6) ---
    api_base_url: str
    # --- Dataset imports (Phase D1) — isolated from Mongo ops / ULB raw CSV ---
    dataset_imports_dir: Path
    dataset_max_upload_bytes: int
    dataset_imports_clean_on_startup: bool


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def get_settings() -> Settings:
    """Build settings from the current environment (re-read on every call)."""
    # MLflow: local SQLite backend inside mlruns/ (the plain-folder file store is in
    # maintenance mode in MLflow 3.x). Artifacts live in mlruns/artifacts/.
    mlruns_dir = resolve_path(os.getenv("MLRUNS_DIR", "mlruns"))
    default_uri = "sqlite:///" + (mlruns_dir / "mlflow.db").as_posix()
    processed = PROJECT_ROOT / "data" / "processed"
    return Settings(
        dataset_path=resolve_path(os.getenv("DATASET_PATH", "data/raw/creditcard.csv")),
        raw_data_dir=PROJECT_ROOT / "data" / "raw",
        processed_data_dir=processed,
        synthetic_data_dir=PROJECT_ROOT / "data" / "synthetic",
        model_dir=resolve_path(os.getenv("MODEL_DIR", "models")),
        reports_dir=PROJECT_ROOT / "reports",
        random_seed=int(os.getenv("RANDOM_SEED", "42")),
        mlruns_dir=mlruns_dir,
        mlflow_tracking_uri=os.getenv("MLFLOW_TRACKING_URI", default_uri),
        mlflow_artifact_root=(mlruns_dir / "artifacts").as_uri(),
        mlflow_experiment_name=os.getenv("MLFLOW_EXPERIMENT_NAME", "Financial_Fraud_Detection"),
        mongodb_uri=os.getenv("MONGODB_URI", "mongodb://localhost:27017"),
        mongodb_db_name=os.getenv("MONGODB_DB_NAME", "fraud_detection_db"),
        mongodb_collection=os.getenv("MONGODB_COLLECTION", "transactions"),
        mongodb_timeout_ms=int(os.getenv("MONGODB_TIMEOUT_MS", "3000")),
        api_base_url=os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/"),
        dataset_imports_dir=resolve_path(os.getenv("DATASET_IMPORTS_DIR", "data/processed/imports")),
        # Default 200 MiB — large enough for the ULB creditcard.csv (~150 MiB); still configurable.
        dataset_max_upload_bytes=int(os.getenv("DATASET_MAX_UPLOAD_BYTES", str(200 * 1024 * 1024))),
        # Wipe Analyzer imports once at API process startup (never on import / HTTP).
        dataset_imports_clean_on_startup=_env_bool("DATASET_IMPORTS_CLEAN_ON_STARTUP", True),
    )
