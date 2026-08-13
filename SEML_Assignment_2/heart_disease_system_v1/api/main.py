"""FastAPI application exposing the heart disease inference service.

Objective 1.5 — API design practices followed here:
  * Clear, resource-oriented endpoints (/health, /predict, /predictions).
  * Explicit request/response Pydantic schemas (heart_disease.schemas).
  * Correct HTTP status codes per failure mode (422 validation, 503 model
    unavailable, 500 unexpected inference error) instead of always 200/500.
  * A global exception handler translates domain exceptions into the
    ErrorResponse schema so clients get consistent, structured errors.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from heart_disease import __version__
from heart_disease.exceptions import DataValidationError, InferenceError, ModelNotFoundError
from heart_disease.inference import InferenceService
from heart_disease.logging_config import get_logger
from heart_disease.repositories import ModelRepository, PredictionRepository
from heart_disease.schemas import HealthResponse, PredictionRequest, PredictionResponse

logger = get_logger(__name__)

_model_repository = ModelRepository()
_prediction_repository = PredictionRepository()
_inference_service = InferenceService(
    model_repository=_model_repository, prediction_repository=_prediction_repository
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Heart Disease Prediction API starting up (version=%s)", __version__)
    yield
    logger.info("Heart Disease Prediction API shutting down")


app = FastAPI(
    title="Heart Disease Prediction API",
    description="Exposes the Assignment II production inference pipeline over REST.",
    version=__version__,
    lifespan=lifespan,
)


@app.exception_handler(DataValidationError)
async def handle_validation_error(request: Request, exc: DataValidationError) -> JSONResponse:
    logger.warning("422 validation error on %s: %s", request.url.path, exc)
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, content={"detail": str(exc)}
    )


@app.exception_handler(ModelNotFoundError)
async def handle_model_not_found(request: Request, exc: ModelNotFoundError) -> JSONResponse:
    logger.error("503 model unavailable on %s: %s", request.url.path, exc)
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content={"detail": str(exc)}
    )


@app.exception_handler(InferenceError)
async def handle_inference_error(request: Request, exc: InferenceError) -> JSONResponse:
    logger.error("500 inference error on %s: %s", request.url.path, exc)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, content={"detail": str(exc)}
    )


@app.get("/health", response_model=HealthResponse, tags=["Operations"])
async def health() -> HealthResponse:
    """Liveness/readiness probe. Reports whether a trained model is on disk."""
    return HealthResponse(status="ok", model_loaded=_model_path_exists(), version=__version__)


def _model_path_exists() -> bool:
    from heart_disease.config import settings

    return (_model_repository.model_dir / f"{settings.model_name}.pkl").exists()


@app.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    tags=["Inference"],
    summary="Predict heart disease risk for a single patient",
)
async def predict(payload: PredictionRequest) -> PredictionResponse:
    """Run inference for one patient's 13 clinical features.

    Returns 200 with a structured risk assessment on success, 422 if the
    payload fails validation, 503 if no trained model is available, and
    500 for unexpected inference failures.
    """
    result = _inference_service.predict(payload.patient_id, payload.features.model_dump())
    return PredictionResponse(**result)


@app.get("/predictions", tags=["Operations"], summary="Recent prediction audit log")
async def predictions() -> list[dict]:
    """Returns the in-memory prediction audit log (PredictionRepository)."""
    log_df = _prediction_repository.get_log()
    if log_df.empty:
        return []
    return log_df.to_dict(orient="records")


@app.get("/", include_in_schema=False)
async def root():
    return {"service": "heart-disease-prediction-api", "docs": "/docs"}
