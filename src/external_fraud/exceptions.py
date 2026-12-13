"""Errors for the external fraud inference engine (D5.3)."""


class ExternalFraudInferenceError(Exception):
    """Base error for external inference."""


class ArtifactError(ExternalFraudInferenceError):
    """Model / preprocessor bundle missing or incompatible."""


class InvalidTransactionError(ExternalFraudInferenceError):
    """Raw transaction failed validation (messages never include cell values)."""

    def __init__(self, message: str, *, field: str | None = None) -> None:
        super().__init__(message)
        self.field = field


class MissingFieldError(InvalidTransactionError):
    """A required raw field is absent."""


class FeatureContractError(ExternalFraudInferenceError):
    """Engineered feature matrix does not match the trained model contract."""