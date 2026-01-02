"""Staging environment for model validation before production deployment."""

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import structlog
from sklearn.base import BaseEstimator

from src.config import get_config
from src.models.evaluation import ModelEvaluator, EvaluationResult, TaskType
from src.models.registry import ModelRegistry, ModelStage, ModelVersion

logger = structlog.get_logger(__name__)


@dataclass
class StagingTestResult:
    """Result of a staging test."""

    test_name: str
    passed: bool
    message: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class StagingValidationResult:
    """Complete staging validation result."""

    model_name: str
    model_version: str
    validation_time: str
    overall_passed: bool
    test_results: list[StagingTestResult]
    performance_metrics: dict[str, float]
    recommendation: str

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary.

        Returns:
            Dictionary representation.
        """
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "validation_time": self.validation_time,
            "overall_passed": self.overall_passed,
            "test_results": [
                {
                    "test_name": t.test_name,
                    "passed": t.passed,
                    "message": t.message,
                    "details": t.details,
                }
                for t in self.test_results
            ],
            "performance_metrics": self.performance_metrics,
            "recommendation": self.recommendation,
        }


class StagingEnvironment:
    """Staging environment for pre-production model validation."""

    def __init__(self) -> None:
        """Initialize StagingEnvironment with configuration."""
        self.config = get_config()
        self.registry = ModelRegistry()
        self.evaluator = ModelEvaluator()
        self.staging_path = Path("data/staging")
        self.staging_path.mkdir(parents=True, exist_ok=True)

    def validate_model(
        self,
        model: BaseEstimator,
        X_test: pd.DataFrame | np.ndarray,
        y_test: pd.Series | np.ndarray,
        task_type: str | TaskType,
        model_name: str,
        model_version: str,
        production_model: BaseEstimator | None = None,
    ) -> StagingValidationResult:
        """Validate a model in staging.

        Args:
            model: Model to validate.
            X_test: Test features.
            y_test: Test labels.
            task_type: Type of ML task.
            model_name: Name of the model.
            model_version: Version of the model.
            production_model: Current production model for comparison.

        Returns:
            StagingValidationResult with all test outcomes.
        """
        logger.info(
            "Starting staging validation",
            model_name=model_name,
            model_version=model_version,
        )

        test_results: list[StagingTestResult] = []

        eval_result = self.evaluator.evaluate(model, X_test, y_test, task_type, model_name)
        performance_metrics = eval_result.to_dict()["metrics"]

        perf_test = self._test_performance_threshold(eval_result)
        test_results.append(perf_test)

        pred_test = self._test_prediction_consistency(model, X_test)
        test_results.append(pred_test)

        latency_test = self._test_inference_latency(model, X_test)
        test_results.append(latency_test)

        if production_model is not None:
            comparison_test = self._test_production_comparison(
                model, production_model, X_test, y_test, task_type
            )
            test_results.append(comparison_test)

        overall_passed = all(t.passed for t in test_results)

        if overall_passed:
            recommendation = "APPROVE: Model passes all staging tests and is ready for production."
        else:
            failed_tests = [t.test_name for t in test_results if not t.passed]
            recommendation = f"REJECT: Model failed the following tests: {', '.join(failed_tests)}"

        result = StagingValidationResult(
            model_name=model_name,
            model_version=model_version,
            validation_time=datetime.now().isoformat(),
            overall_passed=overall_passed,
            test_results=test_results,
            performance_metrics=performance_metrics,
            recommendation=recommendation,
        )

        logger.info(
            "Staging validation complete",
            model_name=model_name,
            model_version=model_version,
            overall_passed=overall_passed,
            recommendation=recommendation,
        )

        return result

    def _test_performance_threshold(self, eval_result: EvaluationResult) -> StagingTestResult:
        """Test if model meets performance thresholds.

        Args:
            eval_result: Evaluation result from the model.

        Returns:
            StagingTestResult for performance threshold test.
        """
        threshold = self.config.staging.performance_threshold
        metrics = eval_result.to_dict()["metrics"]

        if eval_result.task_type == "classification":
            primary_metric = metrics.get("accuracy", 0)
            metric_name = "accuracy"
        else:
            primary_metric = metrics.get("r2", 0)
            metric_name = "r2"

        passed = primary_metric >= threshold

        return StagingTestResult(
            test_name="performance_threshold",
            passed=passed,
            message=f"{metric_name.upper()} {primary_metric:.4f} {'meets' if passed else 'below'} threshold {threshold}",
            details={
                "metric_name": metric_name,
                "metric_value": primary_metric,
                "threshold": threshold,
            },
        )

    def _test_prediction_consistency(
        self,
        model: BaseEstimator,
        X_test: pd.DataFrame | np.ndarray,
        n_runs: int = 5,
    ) -> StagingTestResult:
        """Test if model predictions are consistent across runs.

        Args:
            model: Model to test.
            X_test: Test features.
            n_runs: Number of prediction runs.

        Returns:
            StagingTestResult for consistency test.
        """
        sample_size = min(100, len(X_test))
        if isinstance(X_test, pd.DataFrame):
            sample = X_test.iloc[:sample_size]
        else:
            sample = X_test[:sample_size]

        predictions = []
        for _ in range(n_runs):
            pred = model.predict(sample)
            predictions.append(pred)

        consistent = all(np.array_equal(predictions[0], p) for p in predictions[1:])

        return StagingTestResult(
            test_name="prediction_consistency",
            passed=consistent,
            message=f"Predictions {'are' if consistent else 'are NOT'} consistent across {n_runs} runs",
            details={"n_runs": n_runs, "sample_size": sample_size},
        )

    def _test_inference_latency(
        self,
        model: BaseEstimator,
        X_test: pd.DataFrame | np.ndarray,
        max_latency_ms: float = 100.0,
        n_warmup: int = 3,
        n_trials: int = 10,
    ) -> StagingTestResult:
        """Test model inference latency.

        Args:
            model: Model to test.
            X_test: Test features.
            max_latency_ms: Maximum acceptable latency in milliseconds.
            n_warmup: Number of warmup runs.
            n_trials: Number of timed trials.

        Returns:
            StagingTestResult for latency test.
        """
        import time

        sample_size = min(100, len(X_test))
        if isinstance(X_test, pd.DataFrame):
            sample = X_test.iloc[:sample_size]
        else:
            sample = X_test[:sample_size]

        for _ in range(n_warmup):
            model.predict(sample)

        latencies = []
        for _ in range(n_trials):
            start = time.perf_counter()
            model.predict(sample)
            end = time.perf_counter()
            latencies.append((end - start) * 1000)

        avg_latency = np.mean(latencies)
        p95_latency = np.percentile(latencies, 95)

        passed = p95_latency <= max_latency_ms

        return StagingTestResult(
            test_name="inference_latency",
            passed=passed,
            message=f"P95 latency {p95_latency:.2f}ms {'meets' if passed else 'exceeds'} threshold {max_latency_ms}ms",
            details={
                "avg_latency_ms": float(avg_latency),
                "p95_latency_ms": float(p95_latency),
                "max_latency_ms": max_latency_ms,
                "sample_size": sample_size,
            },
        )

    def _test_production_comparison(
        self,
        candidate_model: BaseEstimator,
        production_model: BaseEstimator,
        X_test: pd.DataFrame | np.ndarray,
        y_test: pd.Series | np.ndarray,
        task_type: str | TaskType,
        min_improvement: float = 0.0,
    ) -> StagingTestResult:
        """Compare candidate model against production model.

        Args:
            candidate_model: New model to validate.
            production_model: Current production model.
            X_test: Test features.
            y_test: Test labels.
            task_type: Type of ML task.
            min_improvement: Minimum required improvement.

        Returns:
            StagingTestResult for comparison test.
        """
        if isinstance(task_type, str):
            task_type = TaskType(task_type)

        candidate_pred = candidate_model.predict(X_test)
        production_pred = production_model.predict(X_test)

        if task_type == TaskType.CLASSIFICATION:
            from sklearn.metrics import accuracy_score

            candidate_score = accuracy_score(y_test, candidate_pred)
            production_score = accuracy_score(y_test, production_pred)
            metric_name = "accuracy"
        else:
            from sklearn.metrics import r2_score

            candidate_score = r2_score(y_test, candidate_pred)
            production_score = r2_score(y_test, production_pred)
            metric_name = "r2"

        improvement = candidate_score - production_score
        passed = improvement >= min_improvement

        if passed:
            if improvement > 0:
                message = f"Candidate improves {metric_name} by {improvement:.4f} ({candidate_score:.4f} vs {production_score:.4f})"
            else:
                message = f"Candidate matches production {metric_name} ({candidate_score:.4f} vs {production_score:.4f})"
        else:
            message = f"Candidate {metric_name} {candidate_score:.4f} below production {production_score:.4f}"

        return StagingTestResult(
            test_name="production_comparison",
            passed=passed,
            message=message,
            details={
                "candidate_score": float(candidate_score),
                "production_score": float(production_score),
                "improvement": float(improvement),
                "min_improvement": min_improvement,
                "metric_name": metric_name,
            },
        )

    def promote_to_production(
        self,
        model_name: str | None = None,
        version: str | None = None,
        validation_result: StagingValidationResult | None = None,
    ) -> ModelVersion:
        """Promote a model from staging to production.

        Args:
            model_name: Name of the model.
            version: Version to promote.
            validation_result: Optional validation result to verify.

        Returns:
            Updated ModelVersion in production.

        Raises:
            ValueError: If validation result shows failure.
        """
        if validation_result and not validation_result.overall_passed:
            raise ValueError(
                f"Cannot promote model that failed staging validation: {validation_result.recommendation}"
            )

        model_version = self.registry.transition_stage(
            model_name=model_name,
            version=version,
            stage=ModelStage.PRODUCTION,
            archive_existing=True,
        )

        logger.info(
            "Model promoted to production",
            model_name=model_version.name,
            version=model_version.version,
        )

        return model_version

    def run_shadow_mode(
        self,
        staging_model: BaseEstimator,
        production_model: BaseEstimator,
        X: pd.DataFrame | np.ndarray,
    ) -> dict[str, Any]:
        """Run models in shadow mode to compare predictions.

        Args:
            staging_model: Staging model to test.
            production_model: Current production model.
            X: Input features.

        Returns:
            Comparison results.
        """
        staging_predictions = staging_model.predict(X)
        production_predictions = production_model.predict(X)

        agreement = np.mean(staging_predictions == production_predictions)

        discrepancies = np.where(staging_predictions != production_predictions)[0]

        return {
            "total_predictions": len(X),
            "agreement_rate": float(agreement),
            "num_discrepancies": len(discrepancies),
            "discrepancy_indices": discrepancies[:100].tolist(),
        }

    def run_canary_deployment(
        self,
        staging_model: BaseEstimator,
        production_model: BaseEstimator,
        X: pd.DataFrame | np.ndarray,
    ) -> dict[str, Any]:
        """Simulate canary deployment with traffic split.

        Args:
            staging_model: Staging model for canary traffic.
            production_model: Production model for remaining traffic.
            X: Input features.

        Returns:
            Canary deployment results.
        """
        canary_percentage = self.config.staging.canary_percentage
        n_samples = len(X)
        n_canary = int(n_samples * canary_percentage / 100)

        if isinstance(X, pd.DataFrame):
            canary_samples = X.iloc[:n_canary]
            production_samples = X.iloc[n_canary:]
        else:
            canary_samples = X[:n_canary]
            production_samples = X[n_canary:]

        canary_predictions = staging_model.predict(canary_samples)
        production_predictions = production_model.predict(production_samples)

        return {
            "canary_percentage": canary_percentage,
            "canary_samples": n_canary,
            "production_samples": n_samples - n_canary,
            "canary_predictions": canary_predictions.tolist()[:10],
            "production_predictions": production_predictions.tolist()[:10],
        }

    def save_validation_result(
        self,
        result: StagingValidationResult,
        output_path: str | Path | None = None,
    ) -> Path:
        """Save validation result to file.

        Args:
            result: Validation result to save.
            output_path: Optional output path.

        Returns:
            Path to saved file.
        """
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{result.model_name}_v{result.model_version}_staging_{timestamp}.json"
            output_path = self.staging_path / filename

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w") as f:
            json.dump(result.to_dict(), f, indent=2)

        logger.info("Staging validation result saved", output_path=str(output_path))
        return output_path
