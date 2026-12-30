"""Client HTTP du Dashboard : parle uniquement à l'API FastAPI (jamais à MongoDB)."""

from __future__ import annotations

from typing import Any
from urllib.parse import urljoin

import requests

from src.config import get_settings


class ApiError(Exception):
    """Erreur renvoyée par l'API ou problème de connexion."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
        details: list | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.details = details or []

    @property
    def is_conflict(self) -> bool:
        return self.status_code == 409

    @property
    def is_not_found(self) -> bool:
        return self.status_code == 404

    @property
    def is_validation(self) -> bool:
        return self.status_code == 422

    @property
    def is_unavailable(self) -> bool:
        return self.status_code == 503 or self.code in {"connection_error", "timeout", "network_error"}


class ApiClient:
    def __init__(self, base_url: str | None = None, timeout: float = 8.0) -> None:
        self.base_url = (base_url or get_settings().api_base_url).rstrip("/") + "/"
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({"Accept": "application/json"})

    def _url(self, path: str) -> str:
        return urljoin(self.base_url, path.lstrip("/"))

    def _request(self, method: str, path: str, **kwargs) -> Any:
        timeout = kwargs.pop("timeout", self.timeout)
        try:
            response = self.session.request(method, self._url(path), timeout=timeout, **kwargs)
        except requests.Timeout as exc:
            raise ApiError("Délai d'attente dépassé : l'API ne répond pas.", code="timeout") from exc
        except requests.ConnectionError as exc:
            raise ApiError(
                "Impossible de joindre l'API. Vérifiez qu'elle est démarrée (uvicorn) et que API_BASE_URL est correct.",
                code="connection_error",
            ) from exc
        except requests.RequestException as exc:
            raise ApiError("Erreur réseau lors de l'appel à l'API.", code="network_error") from exc

        if response.status_code >= 400:
            payload: dict[str, Any] = {}
            try:
                payload = response.json()
            except ValueError:
                pass
            error = payload.get("error") if isinstance(payload, dict) else None
            if isinstance(error, dict):
                raise ApiError(
                    str(error.get("message") or "Erreur API"),
                    status_code=response.status_code,
                    code=error.get("code"),
                    details=error.get("details") or [],
                )
            raise ApiError(f"Erreur HTTP {response.status_code}", status_code=response.status_code, code="http_error")
        if response.status_code == 204 or not response.content:
            return None
        return response.json()

    # --- santé / prédiction -----------------------------------------------------------------

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def predict(self, body: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/predict", json=body)

    # --- transactions -----------------------------------------------------------------------

    def list_transactions(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._request("GET", "/transactions", params=_clean(params))

    def get_transaction(self, transaction_id: str) -> dict[str, Any]:
        return self._request("GET", f"/transactions/{transaction_id}")

    def get_explanation(self, transaction_id: str) -> dict[str, Any]:
        # Le premier calcul charge la bibliothèque d'explication : il peut être plus long.
        return self._request("GET", f"/transactions/{transaction_id}/explanation", timeout=45)

    # --- revue humaine ----------------------------------------------------------------------

    def list_pending_reviews(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._request("GET", "/reviews/pending", params=_clean(params))

    def submit_review(self, transaction_id: str, body: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", f"/transactions/{transaction_id}/review", json=body)

    def list_review_history(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._request("GET", "/reviews/history", params=_clean(params))

    # --- statistiques -----------------------------------------------------------------------

    def stats_overview(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._request("GET", "/stats/overview", params=_clean(params))

    def stats_timeseries(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._request("GET", "/stats/timeseries", params=_clean(params))

    def stats_risk(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._request("GET", "/stats/risk", params=_clean(params))

    def stats_operational(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._request("GET", "/stats/operational", params=_clean(params))

    def stats_historical(self) -> dict[str, Any]:
        return self._request("GET", "/stats/historical")

    # --- datasets importés (Analyzer) -------------------------------------------------------

    def list_datasets(self) -> dict[str, Any]:
        return self._request("GET", "/datasets")

    def get_dataset_limits(self) -> dict[str, Any]:
        return self._request("GET", "/datasets/limits")

    def get_dataset(self, dataset_id: str) -> dict[str, Any]:
        return self._request("GET", f"/datasets/{dataset_id}")

    def upload_dataset(
        self,
        filename: str,
        content: bytes,
        content_type: str = "text/csv",
    ) -> dict[str, Any]:
        files = {"file": (filename, content, content_type or "text/csv")}
        # Large CSVs (e.g. ULB ~150 MiB) need a longer timeout than interactive calls.
        return self._request("POST", "/datasets/upload", files=files, timeout=max(self.timeout, 300.0))

    def get_dataset_profile(self, dataset_id: str) -> dict[str, Any]:
        return self._request("GET", f"/datasets/{dataset_id}/profile")

    def create_dataset_profile(self, dataset_id: str, *, force: bool = True) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/datasets/{dataset_id}/profile",
            params={"force": str(force).lower()},
            timeout=max(self.timeout, 120.0),
        )

    def get_dataset_validation(self, dataset_id: str) -> dict[str, Any]:
        return self._request("GET", f"/datasets/{dataset_id}/validation")

    def create_dataset_validation(self, dataset_id: str, *, force: bool = True) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/datasets/{dataset_id}/validate",
            params={"force": str(force).lower()},
            timeout=max(self.timeout, 120.0),
        )

    def get_dataset_external_compatibility(
        self, dataset_id: str, *, refresh: bool = False
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            f"/datasets/{dataset_id}/external-compatibility",
            params={"refresh": str(refresh).lower()},
        )

    def get_dataset_external_predictions(self, dataset_id: str) -> dict[str, Any]:
        return self._request("GET", f"/datasets/{dataset_id}/external-predictions")

    def create_dataset_external_predictions(
        self,
        dataset_id: str,
        *,
        force: bool = False,
        chunk_size: int = 2000,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/datasets/{dataset_id}/external-predictions",
            params={"force": str(force).lower(), "chunk_size": chunk_size},
            timeout=max(self.timeout, 600.0),
        )

    def get_dataset_external_prediction_results(
        self, dataset_id: str, *, offset: int = 0, limit: int = 50
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            f"/datasets/{dataset_id}/external-predictions/results",
            params={"offset": offset, "limit": limit},
        )

    def export_dataset_external_predictions_url(self, dataset_id: str) -> str:
        base = self.base_url.rstrip("/")
        return f"{base}/datasets/{dataset_id}/external-predictions/export"

    def get_dataset_external_analytics(
        self, dataset_id: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            f"/datasets/{dataset_id}/external-predictions/analytics",
            params=_clean(params),
            timeout=max(self.timeout, 180.0),
        )

    def get_dataset_external_analytics_rows(
        self, dataset_id: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            f"/datasets/{dataset_id}/external-predictions/analytics/rows",
            params=_clean(params),
            timeout=max(self.timeout, 180.0),
        )

    def get_dataset_external_analytics_export(
        self, dataset_id: str, kind: str, params: dict[str, Any] | None = None
    ) -> tuple[bytes, str, str | None]:
        suffix = {
            "csv": "export",
            "stats": "export-stats",
            "report": "export-report",
        }.get(kind, "export")
        timeout = max(self.timeout, 180.0)
        response = self.session.get(
            self._url(f"/datasets/{dataset_id}/external-predictions/analytics/{suffix}"),
            params=_clean(params),
            timeout=timeout,
        )
        if response.status_code >= 400:
            payload: dict[str, Any] = {}
            try:
                payload = response.json()
            except ValueError:
                pass
            error = payload.get("error") if isinstance(payload, dict) else None
            if isinstance(error, dict):
                raise ApiError(
                    str(error.get("message") or "Erreur API"),
                    status_code=response.status_code,
                    code=error.get("code"),
                    details=error.get("details") or [],
                )
            raise ApiError(f"Erreur HTTP {response.status_code}", status_code=response.status_code)
        count = response.headers.get("X-Export-Row-Count")
        return response.content, response.headers.get("content-type") or "", count


    def get_dataset_external_evaluation_labels(self, dataset_id: str) -> dict[str, Any]:
        return self._request(
            "GET",
            f"/datasets/{dataset_id}/external-evaluation/labels",
            timeout=max(self.timeout, 180.0),
        )

    def create_dataset_external_evaluation(
        self,
        dataset_id: str,
        *,
        label_column: str,
        mapping: dict[str, str] | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/datasets/{dataset_id}/external-evaluation",
            params={"force": str(force).lower()},
            json={
                "label_column": label_column,
                "mapping": mapping or {"0": "NON_FRAUD", "1": "FRAUD"},
            },
            timeout=max(self.timeout, 180.0),
        )

    def get_dataset_external_evaluation(self, dataset_id: str) -> dict[str, Any]:
        return self._request("GET", f"/datasets/{dataset_id}/external-evaluation")

    def get_dataset_external_evaluation_export(self, dataset_id: str) -> bytes:
        timeout = max(self.timeout, 180.0)
        response = self.session.get(
            self._url(f"/datasets/{dataset_id}/external-evaluation/export"),
            timeout=timeout,
        )
        if response.status_code >= 400:
            payload: dict[str, Any] = {}
            try:
                payload = response.json()
            except ValueError:
                pass
            error = payload.get("error") if isinstance(payload, dict) else None
            if isinstance(error, dict):
                raise ApiError(
                    str(error.get("message") or "Erreur API"),
                    status_code=response.status_code,
                    code=error.get("code"),
                    details=error.get("details") or [],
                )
            raise ApiError(f"Erreur HTTP {response.status_code}", status_code=response.status_code)
        return response.content

    def get_dataset_external_human_reviews(
        self,
        dataset_id: str,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            f"/datasets/{dataset_id}/external-human-reviews",
            params=_clean(params),
            timeout=max(self.timeout, 180.0),
        )

    def create_dataset_external_human_review(
        self,
        dataset_id: str,
        *,
        row_index: int,
        status: str,
        comment: str | None,
        reviewer_id: str = "demo-analyst",
        expected_version: int | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "row_index": row_index,
            "status": status,
            "comment": comment,
            "reviewer_id": reviewer_id,
        }
        if expected_version is not None:
            body["expected_version"] = expected_version
        return self._request(
            "POST",
            f"/datasets/{dataset_id}/external-human-reviews",
            json=body,
            timeout=max(self.timeout, 60.0),
        )


def _clean(params: dict[str, Any] | None) -> dict[str, Any] | None:
    if not params:
        return None
    return {k: v for k, v in params.items() if v is not None and v != ""}


def get_client() -> ApiClient:
    return ApiClient()
