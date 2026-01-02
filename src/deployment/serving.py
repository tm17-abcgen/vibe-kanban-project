"""Model serving module with FastAPI."""

import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import structlog
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.base import BaseEstimator

from src.config import get_config
from src.models.registry import ModelRegistry, ModelStage

logger = structlog.get_logger(__name__)


class PredictionRequest(BaseModel):
    """Request model for predictions."""

    features: list[dict[str, Any]] = Field(..., description="List of feature dictionaries")
    model_version: str | None = Field(None, description="Specific model version to use")

    class Config:
        json_schema_extra = {
            "example": {
                "features": [{"feature1": 1.0, "feature2": 2.0}],
                "model_version": None,
            }
        }


class PredictionResponse(BaseModel):
    """Response model for predictions."""

    predictions: list[Any] = Field(..., description="Model predictions")
    probabilities: list[list[float]] | None = Field(None, description="Class probabilities")
    model_version: str = Field(..., description="Model version used")
    latency_ms: float = Field(..., description="Inference latency in milliseconds")
    timestamp: str = Field(..., description="Prediction timestamp")


class HealthResponse(BaseModel):
    """Response model for health check."""

    status: str
    model_loaded: bool
    model_version: str | None
    uptime_seconds: float
    total_predictions: int


class ModelMetrics(BaseModel):
    """Metrics for the deployed model."""

    total_predictions: int
    avg_latency_ms: float
    p95_latency_ms: float
    error_count: int
    last_prediction_time: str | None


@dataclass
class PredictionLog:
    """Log entry for a prediction."""

    timestamp: str
    input_features: list[dict[str, Any]]
    predictions: list[Any]
    latency_ms: float
    model_version: str


class DriftDetector:
    """Simple drift detector for monitoring feature distributions."""

    def __init__(self, reference_data: pd.DataFrame | None = None, threshold: float = 0.1) -> None:
        """Initialize drift detector.

        Args:
            reference_data: Reference dataset for comparison.
            threshold: Drift threshold.
        """
        self.reference_data = reference_data
        self.threshold = threshold
        self._reference_stats: dict[str, dict[str, float]] = {}

        if reference_data is not None:
            self._compute_reference_stats()

    def _compute_reference_stats(self) -> None:
        """Compute statistics from reference data."""
        if self.reference_data is None:
            return

        for col in self.reference_data.columns:
            if pd.api.types.is_numeric_dtype(self.reference_data[col]):
                self._reference_stats[col] = {
                    "mean": float(self.reference_data[col].mean()),
                    "std": float(self.reference_data[col].std()),
                    "min": float(self.reference_data[col].min()),
                    "max": float(self.reference_data[col].max()),
                }

    def set_reference(self, reference_data: pd.DataFrame) -> None:
        """Set reference data for drift detection.

        Args:
            reference_data: Reference dataset.
        """
        self.reference_data = reference_data
        self._compute_reference_stats()

    def detect_drift(self, current_data: pd.DataFrame) -> dict[str, Any]:
        """Detect drift in current data compared to reference.

        Args:
            current_data: Current data to check.

        Returns:
            Drift detection results.
        """
        if not self._reference_stats:
            return {"drift_detected": False, "message": "No reference data available"}

        drift_scores: dict[str, float] = {}

        for col in current_data.columns:
            if col not in self._reference_stats:
                continue

            ref_stats = self._reference_stats[col]
            current_mean = current_data[col].mean()
            current_std = current_data[col].std()

            if ref_stats["std"] > 0:
                mean_drift = abs(current_mean - ref_stats["mean"]) / ref_stats["std"]
                drift_scores[col] = float(mean_drift)

        max_drift = max(drift_scores.values()) if drift_scores else 0
        drift_detected = max_drift > self.threshold

        return {
            "drift_detected": drift_detected,
            "max_drift_score": max_drift,
            "drift_scores": drift_scores,
            "threshold": self.threshold,
        }


class ModelServer:
    """Model serving infrastructure."""

    def __init__(self) -> None:
        """Initialize ModelServer."""
        self.config = get_config()
        self.registry = ModelRegistry()
        self._model: BaseEstimator | None = None
        self._model_version: str | None = None
        self._start_time = datetime.now()

        self._prediction_count = 0
        self._error_count = 0
        self._latencies: deque[float] = deque(maxlen=1000)
        self._prediction_logs: deque[PredictionLog] = deque(maxlen=10000)
        self._last_prediction_time: str | None = None

        self._drift_detector = DriftDetector(
            threshold=self.config.deployment.monitoring.drift_threshold
        )

        self.app = self._create_app()

    def _create_app(self) -> FastAPI:
        """Create FastAPI application.

        Returns:
            Configured FastAPI app.
        """
        app = FastAPI(
            title="ML Lifecycle Model Server",
            description="Production model serving API",
            version="0.1.0",
        )

        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

        @app.on_event("startup")
        async def startup_event() -> None:
            """Load model on startup."""
            try:
                self.load_production_model()
            except Exception as e:
                logger.warning("Could not load production model on startup", error=str(e))

        @app.get("/health", response_model=HealthResponse)
        async def health_check() -> HealthResponse:
            """Health check endpoint."""
            uptime = (datetime.now() - self._start_time).total_seconds()
            return HealthResponse(
                status="healthy" if self._model is not None else "degraded",
                model_loaded=self._model is not None,
                model_version=self._model_version,
                uptime_seconds=uptime,
                total_predictions=self._prediction_count,
            )

        @app.get("/metrics", response_model=ModelMetrics)
        async def get_metrics() -> ModelMetrics:
            """Get model serving metrics."""
            latencies = list(self._latencies)
            avg_latency = np.mean(latencies) if latencies else 0
            p95_latency = np.percentile(latencies, 95) if latencies else 0

            return ModelMetrics(
                total_predictions=self._prediction_count,
                avg_latency_ms=float(avg_latency),
                p95_latency_ms=float(p95_latency),
                error_count=self._error_count,
                last_prediction_time=self._last_prediction_time,
            )

        @app.post("/predict", response_model=PredictionResponse)
        async def predict(
            request: PredictionRequest,
            background_tasks: BackgroundTasks,
        ) -> PredictionResponse:
            """Make predictions."""
            if self._model is None:
                raise HTTPException(status_code=503, detail="Model not loaded")

            start_time = time.perf_counter()

            try:
                df = pd.DataFrame(request.features)
                predictions = self._model.predict(df)
                predictions_list = predictions.tolist()

                probabilities = None
                if hasattr(self._model, "predict_proba"):
                    try:
                        proba = self._model.predict_proba(df)
                        probabilities = proba.tolist()
                    except Exception:
                        pass

                latency_ms = (time.perf_counter() - start_time) * 1000

                self._prediction_count += 1
                self._latencies.append(latency_ms)
                self._last_prediction_time = datetime.now().isoformat()

                if self.config.deployment.monitoring.log_predictions:
                    log_entry = PredictionLog(
                        timestamp=self._last_prediction_time,
                        input_features=request.features,
                        predictions=predictions_list,
                        latency_ms=latency_ms,
                        model_version=self._model_version or "unknown",
                    )
                    self._prediction_logs.append(log_entry)

                if self.config.deployment.monitoring.drift_detection:
                    background_tasks.add_task(self._check_drift, df)

                return PredictionResponse(
                    predictions=predictions_list,
                    probabilities=probabilities,
                    model_version=self._model_version or "unknown",
                    latency_ms=latency_ms,
                    timestamp=self._last_prediction_time,
                )

            except Exception as e:
                self._error_count += 1
                logger.error("Prediction error", error=str(e))
                raise HTTPException(status_code=500, detail=str(e))

        @app.post("/reload")
        async def reload_model(version: str | None = None) -> dict[str, str]:
            """Reload the model."""
            try:
                if version:
                    self.load_model(version=version)
                else:
                    self.load_production_model()
                return {"status": "success", "model_version": self._model_version or "unknown"}
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))

        @app.get("/drift")
        async def get_drift_status() -> dict[str, Any]:
            """Get current drift status."""
            recent_logs = list(self._prediction_logs)[-100:]
            if not recent_logs:
                return {"drift_detected": False, "message": "Not enough data"}

            features = []
            for log in recent_logs:
                features.extend(log.input_features)

            if not features:
                return {"drift_detected": False, "message": "No features to analyze"}

            df = pd.DataFrame(features)
            return self._drift_detector.detect_drift(df)

        @app.get("/model/info")
        async def get_model_info() -> dict[str, Any]:
            """Get information about the loaded model."""
            if self._model is None:
                raise HTTPException(status_code=503, detail="Model not loaded")

            info: dict[str, Any] = {
                "model_version": self._model_version,
                "model_type": type(self._model).__name__,
            }

            if hasattr(self._model, "n_features_in_"):
                info["n_features"] = self._model.n_features_in_

            if hasattr(self._model, "feature_names_in_"):
                info["feature_names"] = list(self._model.feature_names_in_)

            if hasattr(self._model, "classes_"):
                info["classes"] = list(self._model.classes_)

            return info

        return app

    def load_production_model(self) -> None:
        """Load the production model from registry."""
        logger.info("Loading production model")

        model = self.registry.get_production_model()
        if model is None:
            raise ValueError("No production model available")

        version = self.registry.get_model_version(stage=ModelStage.PRODUCTION)
        self._model = model
        self._model_version = version.version if version else "unknown"

        logger.info("Production model loaded", version=self._model_version)

    def load_model(self, version: str | None = None, stage: ModelStage | None = None) -> None:
        """Load a specific model version.

        Args:
            version: Specific version to load.
            stage: Stage to load from.
        """
        logger.info("Loading model", version=version, stage=stage)

        if version:
            self._model = self.registry.load_model(version=version)
            self._model_version = version
        elif stage:
            self._model = self.registry.load_model(stage=stage)
            version_info = self.registry.get_model_version(stage=stage)
            self._model_version = version_info.version if version_info else "unknown"
        else:
            self.load_production_model()

        logger.info("Model loaded", version=self._model_version)

    def set_model(self, model: BaseEstimator, version: str = "local") -> None:
        """Set a model directly (for testing).

        Args:
            model: Model to serve.
            version: Version identifier.
        """
        self._model = model
        self._model_version = version
        logger.info("Model set directly", version=version)

    def set_reference_data(self, reference_data: pd.DataFrame) -> None:
        """Set reference data for drift detection.

        Args:
            reference_data: Reference dataset.
        """
        self._drift_detector.set_reference(reference_data)
        logger.info("Reference data set for drift detection", num_rows=len(reference_data))

    def _check_drift(self, data: pd.DataFrame) -> None:
        """Background task to check for drift.

        Args:
            data: Current data to check.
        """
        if len(self._prediction_logs) < 100:
            return

        result = self._drift_detector.detect_drift(data)
        if result["drift_detected"]:
            logger.warning(
                "Data drift detected",
                max_drift_score=result["max_drift_score"],
                drift_scores=result["drift_scores"],
            )

    def get_prediction_logs(self, limit: int = 100) -> list[dict[str, Any]]:
        """Get recent prediction logs.

        Args:
            limit: Maximum number of logs to return.

        Returns:
            List of prediction log entries.
        """
        logs = list(self._prediction_logs)[-limit:]
        return [
            {
                "timestamp": log.timestamp,
                "input_features": log.input_features,
                "predictions": log.predictions,
                "latency_ms": log.latency_ms,
                "model_version": log.model_version,
            }
            for log in logs
        ]

    def run(self, host: str | None = None, port: int | None = None) -> None:
        """Run the server.

        Args:
            host: Host to bind to.
            port: Port to bind to.
        """
        import uvicorn

        host = host or self.config.deployment.host
        port = port or self.config.deployment.port

        logger.info("Starting model server", host=host, port=port)
        uvicorn.run(self.app, host=host, port=port)


def create_server() -> ModelServer:
    """Create a model server instance.

    Returns:
        Configured ModelServer.
    """
    return ModelServer()
