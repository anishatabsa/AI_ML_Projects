"""Custom exception hierarchy for the Heart Disease Prediction System.

Using specific exception types (rather than letting raw KeyError / ValueError
propagate, as the Assignment I notebook does) lets callers (API layer, CLI,
tests) handle failure modes precisely and return correct HTTP status codes.
"""


class HeartDiseaseSystemError(Exception):
    """Base class for all domain-specific errors in this system."""


class DataValidationError(HeartDiseaseSystemError):
    """Raised when input or training data fails schema/quality validation."""


class ModelNotFoundError(HeartDiseaseSystemError):
    """Raised when a requested model artifact does not exist on disk."""


class ModelTrainingError(HeartDiseaseSystemError):
    """Raised when model training fails or produces an unusable model."""


class InferenceError(HeartDiseaseSystemError):
    """Raised when inference cannot be completed for a given input."""
