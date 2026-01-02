"""Model training module with MLflow experiment tracking."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
import structlog
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import GridSearchCV, cross_val_score

from src.config import get_config

logger = structlog.get_logger(__name__)


@dataclass
class TrainingResult:
    """Result of model training."""

    model: BaseEstimator
    model_type: str
    params: dict[str, Any]
    metrics: dict[str, float]
    training_time: float
    run_id: str | None = None
    artifact_path: str | None = None


@dataclass
class HyperparameterConfig:
    """Configuration for hyperparameter tuning."""

    param_grid: dict[str, list[Any]]
    cv_folds: int = 5
    scoring: str | None = None
    n_jobs: int = -1


class BaseModel(ABC):
    """Abstract base class for ML models."""

    def __init__(self, **params: Any) -> None:
        """Initialize model with parameters.

        Args:
            **params: Model parameters.
        """
        self.params = params
        self._model: BaseEstimator | None = None

    @property
    @abstractmethod
    def model_type(self) -> str:
        """Return the model type identifier."""
        pass

    @property
    @abstractmethod
    def task_type(self) -> str:
        """Return the task type (classification, regression)."""
        pass

    @abstractmethod
    def _create_model(self) -> BaseEstimator:
        """Create the underlying sklearn model."""
        pass

    def fit(self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray) -> "BaseModel":
        """Fit the model to training data.

        Args:
            X: Feature matrix.
            y: Target vector.

        Returns:
            Self for method chaining.
        """
        self._model = self._create_model()
        self._model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Make predictions.

        Args:
            X: Feature matrix.

        Returns:
            Array of predictions.

        Raises:
            RuntimeError: If model hasn't been fitted.
        """
        if self._model is None:
            raise RuntimeError("Model must be fitted before prediction")
        return self._model.predict(X)

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Get probability predictions (classification only).

        Args:
            X: Feature matrix.

        Returns:
            Array of probability predictions.

        Raises:
            RuntimeError: If model hasn't been fitted.
            AttributeError: If model doesn't support probabilities.
        """
        if self._model is None:
            raise RuntimeError("Model must be fitted before prediction")
        if not hasattr(self._model, "predict_proba"):
            raise AttributeError(f"{self.model_type} doesn't support predict_proba")
        return self._model.predict_proba(X)

    def get_sklearn_model(self) -> BaseEstimator:
        """Get the underlying sklearn model.

        Returns:
            The sklearn model instance.

        Raises:
            RuntimeError: If model hasn't been fitted.
        """
        if self._model is None:
            raise RuntimeError("Model must be fitted first")
        return self._model


class RandomForestClassifierModel(BaseModel):
    """Random Forest classifier wrapper."""

    @property
    def model_type(self) -> str:
        return "random_forest_classifier"

    @property
    def task_type(self) -> str:
        return "classification"

    def _create_model(self) -> BaseEstimator:
        return RandomForestClassifier(**self.params)


class RandomForestRegressorModel(BaseModel):
    """Random Forest regressor wrapper."""

    @property
    def model_type(self) -> str:
        return "random_forest_regressor"

    @property
    def task_type(self) -> str:
        return "regression"

    def _create_model(self) -> BaseEstimator:
        return RandomForestRegressor(**self.params)


class XGBoostClassifierModel(BaseModel):
    """XGBoost classifier wrapper."""

    @property
    def model_type(self) -> str:
        return "xgboost_classifier"

    @property
    def task_type(self) -> str:
        return "classification"

    def _create_model(self) -> BaseEstimator:
        from xgboost import XGBClassifier

        return XGBClassifier(**self.params)


class XGBoostRegressorModel(BaseModel):
    """XGBoost regressor wrapper."""

    @property
    def model_type(self) -> str:
        return "xgboost_regressor"

    @property
    def task_type(self) -> str:
        return "regression"

    def _create_model(self) -> BaseEstimator:
        from xgboost import XGBRegressor

        return XGBRegressor(**self.params)


MODEL_REGISTRY: dict[str, type[BaseModel]] = {
    "random_forest_classifier": RandomForestClassifierModel,
    "random_forest_regressor": RandomForestRegressorModel,
    "xgboost_classifier": XGBoostClassifierModel,
    "xgboost_regressor": XGBoostRegressorModel,
}


class ModelTrainer:
    """Model training orchestrator with MLflow integration."""

    def __init__(self, experiment_name: str | None = None) -> None:
        """Initialize ModelTrainer.

        Args:
            experiment_name: MLflow experiment name. Uses config default if None.
        """
        self.config = get_config()
        self.experiment_name = experiment_name or self.config.training.experiment_name

        mlflow.set_tracking_uri(self.config.registry.tracking_uri)
        mlflow.set_experiment(self.experiment_name)

        self._current_run_id: str | None = None

    def create_model(self, model_type: str, **params: Any) -> BaseModel:
        """Create a model instance.

        Args:
            model_type: Type of model to create.
            **params: Model parameters.

        Returns:
            BaseModel instance.

        Raises:
            ValueError: If model type is not supported.
        """
        if model_type not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model type: {model_type}. Available: {list(MODEL_REGISTRY.keys())}")

        return MODEL_REGISTRY[model_type](**params)

    def train(
        self,
        model: BaseModel,
        X_train: pd.DataFrame | np.ndarray,
        y_train: pd.Series | np.ndarray,
        X_val: pd.DataFrame | np.ndarray | None = None,
        y_val: pd.Series | np.ndarray | None = None,
        run_name: str | None = None,
        tags: dict[str, str] | None = None,
    ) -> TrainingResult:
        """Train a model with MLflow tracking.

        Args:
            model: Model to train.
            X_train: Training features.
            y_train: Training targets.
            X_val: Optional validation features.
            y_val: Optional validation targets.
            run_name: Optional name for the MLflow run.
            tags: Optional tags for the MLflow run.

        Returns:
            TrainingResult with trained model and metrics.
        """
        run_name = run_name or f"{model.model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        with mlflow.start_run(run_name=run_name) as run:
            self._current_run_id = run.info.run_id

            mlflow.log_params(model.params)
            mlflow.set_tag("model_type", model.model_type)
            mlflow.set_tag("task_type", model.task_type)

            if tags:
                for key, value in tags.items():
                    mlflow.set_tag(key, value)

            logger.info(
                "Starting model training",
                model_type=model.model_type,
                run_id=self._current_run_id,
                train_size=len(X_train),
            )

            start_time = datetime.now()
            model.fit(X_train, y_train)
            training_time = (datetime.now() - start_time).total_seconds()

            mlflow.log_metric("training_time_seconds", training_time)

            metrics: dict[str, float] = {"training_time_seconds": training_time}

            cv_scores = cross_val_score(
                model.get_sklearn_model(),
                X_train,
                y_train,
                cv=self.config.training.cross_validation_folds,
                scoring="accuracy" if model.task_type == "classification" else "neg_mean_squared_error",
            )
            metrics["cv_mean_score"] = float(cv_scores.mean())
            metrics["cv_std_score"] = float(cv_scores.std())
            mlflow.log_metric("cv_mean_score", metrics["cv_mean_score"])
            mlflow.log_metric("cv_std_score", metrics["cv_std_score"])

            if X_val is not None and y_val is not None:
                y_pred = model.predict(X_val)

                if model.task_type == "classification":
                    from sklearn.metrics import accuracy_score, f1_score

                    metrics["val_accuracy"] = float(accuracy_score(y_val, y_pred))
                    metrics["val_f1"] = float(f1_score(y_val, y_pred, average="weighted"))
                    mlflow.log_metric("val_accuracy", metrics["val_accuracy"])
                    mlflow.log_metric("val_f1", metrics["val_f1"])
                else:
                    from sklearn.metrics import mean_squared_error, r2_score

                    metrics["val_mse"] = float(mean_squared_error(y_val, y_pred))
                    metrics["val_r2"] = float(r2_score(y_val, y_pred))
                    mlflow.log_metric("val_mse", metrics["val_mse"])
                    mlflow.log_metric("val_r2", metrics["val_r2"])

            mlflow.sklearn.log_model(
                model.get_sklearn_model(),
                artifact_path="model",
                registered_model_name=None,
            )

            logger.info(
                "Model training complete",
                model_type=model.model_type,
                run_id=self._current_run_id,
                metrics=metrics,
            )

            return TrainingResult(
                model=model.get_sklearn_model(),
                model_type=model.model_type,
                params=model.params,
                metrics=metrics,
                training_time=training_time,
                run_id=self._current_run_id,
                artifact_path=f"runs:/{self._current_run_id}/model",
            )

    def tune_hyperparameters(
        self,
        model_type: str,
        X_train: pd.DataFrame | np.ndarray,
        y_train: pd.Series | np.ndarray,
        hp_config: HyperparameterConfig,
        run_name: str | None = None,
    ) -> TrainingResult:
        """Tune hyperparameters using grid search.

        Args:
            model_type: Type of model to tune.
            X_train: Training features.
            y_train: Training targets.
            hp_config: Hyperparameter configuration.
            run_name: Optional name for the MLflow run.

        Returns:
            TrainingResult with best model and parameters.
        """
        run_name = run_name or f"{model_type}_tuning_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        base_model = self.create_model(model_type)
        sklearn_model = base_model._create_model()

        with mlflow.start_run(run_name=run_name) as run:
            self._current_run_id = run.info.run_id

            mlflow.set_tag("model_type", model_type)
            mlflow.set_tag("tuning", "grid_search")

            logger.info(
                "Starting hyperparameter tuning",
                model_type=model_type,
                run_id=self._current_run_id,
                param_grid=hp_config.param_grid,
            )

            start_time = datetime.now()

            grid_search = GridSearchCV(
                sklearn_model,
                hp_config.param_grid,
                cv=hp_config.cv_folds,
                scoring=hp_config.scoring,
                n_jobs=hp_config.n_jobs,
                verbose=1,
            )

            grid_search.fit(X_train, y_train)

            training_time = (datetime.now() - start_time).total_seconds()

            best_params = grid_search.best_params_
            best_score = grid_search.best_score_

            mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
            mlflow.log_metric("best_cv_score", best_score)
            mlflow.log_metric("training_time_seconds", training_time)

            mlflow.sklearn.log_model(
                grid_search.best_estimator_,
                artifact_path="model",
            )

            logger.info(
                "Hyperparameter tuning complete",
                model_type=model_type,
                best_params=best_params,
                best_score=best_score,
            )

            return TrainingResult(
                model=grid_search.best_estimator_,
                model_type=model_type,
                params=best_params,
                metrics={"cv_score": float(best_score), "training_time_seconds": training_time},
                training_time=training_time,
                run_id=self._current_run_id,
                artifact_path=f"runs:/{self._current_run_id}/model",
            )

    def load_model(self, run_id: str, artifact_path: str = "model") -> BaseEstimator:
        """Load a model from MLflow.

        Args:
            run_id: MLflow run ID.
            artifact_path: Path to the model artifact.

        Returns:
            Loaded sklearn model.
        """
        model_uri = f"runs:/{run_id}/{artifact_path}"
        return mlflow.sklearn.load_model(model_uri)

    def save_model_local(self, model: BaseEstimator, path: str | Path) -> Path:
        """Save model to local file.

        Args:
            model: Model to save.
            path: Path to save the model.

        Returns:
            Path to the saved model.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, path)
        logger.info("Model saved locally", path=str(path))
        return path

    def load_model_local(self, path: str | Path) -> BaseEstimator:
        """Load model from local file.

        Args:
            path: Path to the model file.

        Returns:
            Loaded model.
        """
        return joblib.load(path)
