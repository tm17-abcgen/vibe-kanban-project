"""Model evaluation module for comprehensive model assessment."""

import json
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import structlog
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from src.config import get_config

logger = structlog.get_logger(__name__)


class TaskType(Enum):
    """ML task types."""

    CLASSIFICATION = "classification"
    REGRESSION = "regression"
    MULTICLASS = "multiclass"


@dataclass
class ClassificationMetrics:
    """Classification model metrics."""

    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float | None = None
    confusion_matrix: list[list[int]] | None = None
    classification_report: dict[str, Any] | None = None


@dataclass
class RegressionMetrics:
    """Regression model metrics."""

    mse: float
    rmse: float
    mae: float
    r2: float
    mape: float | None = None


@dataclass
class EvaluationResult:
    """Complete evaluation result."""

    model_type: str
    task_type: str
    metrics: ClassificationMetrics | RegressionMetrics
    evaluation_time: str
    dataset_size: int
    passed_threshold: bool
    threshold_details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert evaluation result to dictionary.

        Returns:
            Dictionary representation of the evaluation.
        """
        if isinstance(self.metrics, ClassificationMetrics):
            metrics_dict = {
                "accuracy": self.metrics.accuracy,
                "precision": self.metrics.precision,
                "recall": self.metrics.recall,
                "f1_score": self.metrics.f1_score,
                "roc_auc": self.metrics.roc_auc,
            }
        else:
            metrics_dict = {
                "mse": self.metrics.mse,
                "rmse": self.metrics.rmse,
                "mae": self.metrics.mae,
                "r2": self.metrics.r2,
                "mape": self.metrics.mape,
            }

        return {
            "model_type": self.model_type,
            "task_type": self.task_type,
            "metrics": metrics_dict,
            "evaluation_time": self.evaluation_time,
            "dataset_size": self.dataset_size,
            "passed_threshold": self.passed_threshold,
            "threshold_details": self.threshold_details,
        }


@dataclass
class ComparisonResult:
    """Result of comparing multiple models."""

    models: list[dict[str, Any]]
    best_model: str
    best_metric_value: float
    comparison_metric: str
    evaluation_time: str


class ModelEvaluator:
    """Model evaluation orchestrator."""

    def __init__(self) -> None:
        """Initialize ModelEvaluator with configuration."""
        self.config = get_config()
        self._evaluation_history: list[EvaluationResult] = []

    def evaluate_classification(
        self,
        model: BaseEstimator,
        X_test: pd.DataFrame | np.ndarray,
        y_test: pd.Series | np.ndarray,
        model_type: str = "unknown",
        average: str = "weighted",
    ) -> EvaluationResult:
        """Evaluate a classification model.

        Args:
            model: Trained model.
            X_test: Test features.
            y_test: Test labels.
            model_type: Type identifier for the model.
            average: Averaging strategy for multi-class metrics.

        Returns:
            EvaluationResult with classification metrics.
        """
        logger.info("Evaluating classification model", model_type=model_type, test_size=len(X_test))

        y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average=average, zero_division=0)
        recall = recall_score(y_test, y_pred, average=average, zero_division=0)
        f1 = f1_score(y_test, y_pred, average=average, zero_division=0)

        roc_auc = None
        if hasattr(model, "predict_proba"):
            try:
                y_proba = model.predict_proba(X_test)
                if len(np.unique(y_test)) == 2:
                    roc_auc = roc_auc_score(y_test, y_proba[:, 1])
                else:
                    roc_auc = roc_auc_score(y_test, y_proba, multi_class="ovr", average=average)
            except Exception as e:
                logger.warning("Could not compute ROC AUC", error=str(e))

        cm = confusion_matrix(y_test, y_pred).tolist()
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

        metrics = ClassificationMetrics(
            accuracy=float(accuracy),
            precision=float(precision),
            recall=float(recall),
            f1_score=float(f1),
            roc_auc=float(roc_auc) if roc_auc is not None else None,
            confusion_matrix=cm,
            classification_report=report,
        )

        threshold_config = self.config.evaluation.threshold
        passed = True
        threshold_details: dict[str, Any] = {}

        if "min_accuracy" in threshold_config:
            passed_accuracy = accuracy >= threshold_config["min_accuracy"]
            threshold_details["accuracy"] = {
                "value": accuracy,
                "threshold": threshold_config["min_accuracy"],
                "passed": passed_accuracy,
            }
            passed = passed and passed_accuracy

        if "min_f1_score" in threshold_config:
            passed_f1 = f1 >= threshold_config["min_f1_score"]
            threshold_details["f1_score"] = {
                "value": f1,
                "threshold": threshold_config["min_f1_score"],
                "passed": passed_f1,
            }
            passed = passed and passed_f1

        result = EvaluationResult(
            model_type=model_type,
            task_type="classification",
            metrics=metrics,
            evaluation_time=datetime.now().isoformat(),
            dataset_size=len(X_test),
            passed_threshold=passed,
            threshold_details=threshold_details,
        )

        self._evaluation_history.append(result)

        logger.info(
            "Classification evaluation complete",
            model_type=model_type,
            accuracy=accuracy,
            f1_score=f1,
            passed_threshold=passed,
        )

        return result

    def evaluate_regression(
        self,
        model: BaseEstimator,
        X_test: pd.DataFrame | np.ndarray,
        y_test: pd.Series | np.ndarray,
        model_type: str = "unknown",
    ) -> EvaluationResult:
        """Evaluate a regression model.

        Args:
            model: Trained model.
            X_test: Test features.
            y_test: Test labels.
            model_type: Type identifier for the model.

        Returns:
            EvaluationResult with regression metrics.
        """
        logger.info("Evaluating regression model", model_type=model_type, test_size=len(X_test))

        y_pred = model.predict(X_test)

        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        mape = None
        try:
            non_zero_mask = y_test != 0
            if non_zero_mask.sum() > 0:
                mape = float(np.mean(np.abs((y_test[non_zero_mask] - y_pred[non_zero_mask]) / y_test[non_zero_mask])) * 100)
        except Exception as e:
            logger.warning("Could not compute MAPE", error=str(e))

        metrics = RegressionMetrics(
            mse=float(mse),
            rmse=float(rmse),
            mae=float(mae),
            r2=float(r2),
            mape=mape,
        )

        result = EvaluationResult(
            model_type=model_type,
            task_type="regression",
            metrics=metrics,
            evaluation_time=datetime.now().isoformat(),
            dataset_size=len(X_test),
            passed_threshold=True,
            threshold_details={},
        )

        self._evaluation_history.append(result)

        logger.info(
            "Regression evaluation complete",
            model_type=model_type,
            rmse=rmse,
            r2=r2,
        )

        return result

    def evaluate(
        self,
        model: BaseEstimator,
        X_test: pd.DataFrame | np.ndarray,
        y_test: pd.Series | np.ndarray,
        task_type: str | TaskType,
        model_type: str = "unknown",
    ) -> EvaluationResult:
        """Evaluate a model based on task type.

        Args:
            model: Trained model.
            X_test: Test features.
            y_test: Test labels.
            task_type: Type of ML task.
            model_type: Type identifier for the model.

        Returns:
            EvaluationResult with appropriate metrics.
        """
        if isinstance(task_type, str):
            task_type = TaskType(task_type)

        if task_type == TaskType.CLASSIFICATION or task_type == TaskType.MULTICLASS:
            return self.evaluate_classification(model, X_test, y_test, model_type)
        elif task_type == TaskType.REGRESSION:
            return self.evaluate_regression(model, X_test, y_test, model_type)
        else:
            raise ValueError(f"Unknown task type: {task_type}")

    def compare_models(
        self,
        models: list[tuple[str, BaseEstimator]],
        X_test: pd.DataFrame | np.ndarray,
        y_test: pd.Series | np.ndarray,
        task_type: str | TaskType,
        comparison_metric: str | None = None,
    ) -> ComparisonResult:
        """Compare multiple models on the same dataset.

        Args:
            models: List of (model_name, model) tuples.
            X_test: Test features.
            y_test: Test labels.
            task_type: Type of ML task.
            comparison_metric: Metric to use for comparison.

        Returns:
            ComparisonResult with rankings.
        """
        if isinstance(task_type, str):
            task_type = TaskType(task_type)

        if comparison_metric is None:
            comparison_metric = "f1_score" if task_type in (TaskType.CLASSIFICATION, TaskType.MULTICLASS) else "r2"

        logger.info(
            "Comparing models",
            num_models=len(models),
            comparison_metric=comparison_metric,
        )

        results: list[dict[str, Any]] = []

        for model_name, model in models:
            eval_result = self.evaluate(model, X_test, y_test, task_type, model_name)

            if isinstance(eval_result.metrics, ClassificationMetrics):
                metric_value = getattr(eval_result.metrics, comparison_metric, 0)
            else:
                metric_value = getattr(eval_result.metrics, comparison_metric, 0)

            results.append({
                "model_name": model_name,
                "metric_value": metric_value,
                "metrics": eval_result.to_dict()["metrics"],
            })

        results.sort(key=lambda x: x["metric_value"], reverse=True)

        comparison = ComparisonResult(
            models=results,
            best_model=results[0]["model_name"],
            best_metric_value=results[0]["metric_value"],
            comparison_metric=comparison_metric,
            evaluation_time=datetime.now().isoformat(),
        )

        logger.info(
            "Model comparison complete",
            best_model=comparison.best_model,
            best_metric=comparison.best_metric_value,
        )

        return comparison

    def save_evaluation(self, result: EvaluationResult, output_dir: str | Path) -> Path:
        """Save evaluation result to file.

        Args:
            result: EvaluationResult to save.
            output_dir: Directory to save the result.

        Returns:
            Path to the saved file.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{result.model_type}_evaluation_{timestamp}.json"
        output_path = output_dir / filename

        with open(output_path, "w") as f:
            json.dump(result.to_dict(), f, indent=2)

        logger.info("Evaluation saved", output_path=str(output_path))
        return output_path

    def get_evaluation_history(self) -> list[EvaluationResult]:
        """Get all evaluation results from this session.

        Returns:
            List of EvaluationResult objects.
        """
        return self._evaluation_history.copy()

    def generate_report(
        self,
        result: EvaluationResult,
        include_plots: bool = False,
    ) -> dict[str, Any]:
        """Generate a comprehensive evaluation report.

        Args:
            result: EvaluationResult to report on.
            include_plots: Whether to include plot data.

        Returns:
            Dictionary containing the report.
        """
        report: dict[str, Any] = {
            "summary": {
                "model_type": result.model_type,
                "task_type": result.task_type,
                "evaluation_time": result.evaluation_time,
                "dataset_size": result.dataset_size,
                "passed_threshold": result.passed_threshold,
            },
            "metrics": result.to_dict()["metrics"],
            "thresholds": result.threshold_details,
        }

        if isinstance(result.metrics, ClassificationMetrics) and result.metrics.classification_report:
            report["detailed_classification"] = result.metrics.classification_report

        if include_plots and isinstance(result.metrics, ClassificationMetrics):
            report["confusion_matrix"] = result.metrics.confusion_matrix

        return report
