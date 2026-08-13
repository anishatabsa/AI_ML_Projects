"""Pydantic request/response schemas for the REST API.

Pydantic validation on the request model is the primary *security /
robustness* control for this system: it rejects malformed or
out-of-distribution input (wrong types, out-of-range clinical values)
before it ever reaches the model, which both prevents crashes and reduces
the attack surface for adversarial/garbage inputs (see Objective 2.9).
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class PatientFeatures(BaseModel):
    """13 clinical features required by the model, with clinically
    plausible bounds enforced at the API boundary."""

    age: int = Field(..., ge=0, le=120, description="Age in years")
    sex: int = Field(..., ge=0, le=1, description="0 = female, 1 = male")
    cp: int = Field(..., ge=0, le=3, description="Chest pain type (0-3)")
    trestbps: int = Field(..., ge=60, le=260, description="Resting blood pressure (mm Hg)")
    chol: int = Field(..., ge=80, le=700, description="Serum cholesterol (mg/dl)")
    fbs: int = Field(..., ge=0, le=1, description="Fasting blood sugar > 120 mg/dl (1=true)")
    restecg: int = Field(..., ge=0, le=2, description="Resting ECG results (0-2)")
    thalach: int = Field(..., ge=50, le=250, description="Max heart rate achieved")
    exang: int = Field(..., ge=0, le=1, description="Exercise-induced angina (1=yes)")
    oldpeak: float = Field(..., ge=0.0, le=10.0, description="ST depression induced by exercise")
    slope: int = Field(..., ge=0, le=2, description="Slope of peak exercise ST segment")
    ca: int = Field(..., ge=0, le=4, description="Number of major vessels colored by fluoroscopy")
    thal: int = Field(..., ge=1, le=3, description="Thalassemia type")

    model_config = {
        "json_schema_extra": {
            "example": {
                "age": 63,
                "sex": 1,
                "cp": 3,
                "trestbps": 145,
                "chol": 233,
                "fbs": 1,
                "restecg": 0,
                "thalach": 150,
                "exang": 0,
                "oldpeak": 2.3,
                "slope": 0,
                "ca": 0,
                "thal": 1,
            }
        }
    }


class PredictionRequest(BaseModel):
    patient_id: str = Field(
        ..., min_length=1, max_length=64, description="Unique patient identifier"
    )
    features: PatientFeatures


class PredictionResponse(BaseModel):
    patient_id: str
    prediction: str
    prediction_label: int
    probability: float
    risk_score_pct: float
    risk_tier: str
    recommendation: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str


class ErrorResponse(BaseModel):
    detail: str
