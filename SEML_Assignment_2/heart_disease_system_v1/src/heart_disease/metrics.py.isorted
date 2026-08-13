"""Model quality metrics for Objective 2.8(a).

Reports at least two model quality metrics beyond a single accuracy number:
ROC-AUC (primary, per Assignment I Goal G1), Recall/F1 (secondary, per Goal
G2), and Brier score as a calibration metric (how well predicted
probabilities match observed outcomes — important for a clinical
risk-scoring tool where the probability itself, not just the class label,
is shown to the clinician).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class ModelQualityReport:
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    brier_score: float

    def as_dict(self) -> dict:
        return {
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "roc_auc": self.roc_auc,
            "brier_score": self.brier_score,
        }


def evaluate_model_quality(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray
) -> ModelQualityReport:
    """Compute the full model quality metric suite for a binary classifier."""
    report = ModelQualityReport(
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        roc_auc=float(roc_auc_score(y_true, y_prob)),
        brier_score=float(brier_score_loss(y_true, y_prob)),
    )
    logger.info("Model quality metrics: %s", report.as_dict())
    return report
