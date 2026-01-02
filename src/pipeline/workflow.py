"""End-to-end ML pipeline orchestration."""

import json
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import structlog

from src.config import get_config
from src.data.ingestion import DataIngestion
from src.data.processing import DataProcessor, create_default_processor
from src.data.validation import DataValidator, create_default_validator
from src.features.feature_store import FeatureStore, FeatureGroup
from src.models.training import ModelTrainer, HyperparameterConfig
from src.models.evaluation import ModelEvaluator, TaskType, EvaluationResult
from src.models.registry import ModelRegistry, ModelStage
from src.deployment.staging import StagingEnvironment, StagingValidationResult
from src.deployment.serving import ModelServer

logger = structlog.get_logger(__name__)


class PipelineStage(Enum):
    """Pipeline execution stages."""

    DATA_INGESTION = "data_ingestion"
    DATA_VALIDATION = "data_validation"
    DATA_PROCESSING = "data_processing"
    FEATURE_ENGINEERING = "feature_engineering"
    MODEL_TRAINING = "model_training"
    MODEL_EVALUATION = "model_evaluation"
    MODEL_REGISTRATION = "model_registration"
    STAGING_VALIDATION = "staging_validation"
    DEPLOYMENT = "deployment"


@dataclass
class StageResult:
    """Result of a single pipeline stage."""

    stage: PipelineStage
    success: bool
    start_time: str
    end_time: str
    duration_seconds: float
    message: str
    artifacts: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


@dataclass
class PipelineResult:
    """Result of the complete pipeline execution."""

    pipeline_id: str
    start_time: str
    end_time: str
    total_duration_seconds: float
    success: bool
    stages_completed: int
    stages_total: int
    stage_results: list[StageResult]
    final_model_version: str | None = None
    deployment_status: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary.

        Returns:
            Dictionary representation.
        """
        return {
            "pipeline_id": self.pipeline_id,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "total_duration_seconds": self.total_duration_seconds,
            "success": self.success,
            "stages_completed": self.stages_completed,
            "stages_total": self.stages_total,
            "stage_results": [
                {
                    "stage": r.stage.value,
                    "success": r.success,
                    "start_time": r.start_time,
                    "end_time": r.end_time,
                    "duration_seconds": r.duration_seconds,
                    "message": r.message,
                    "error": r.error,
                }
                for r in self.stage_results
            ],
            "final_model_version": self.final_model_version,
            "deployment_status": self.deployment_status,
        }


class MLPipeline:
    """End-to-end ML pipeline orchestrator."""

    def __init__(
        self,
        pipeline_id: str | None = None,
        config_path: str | Path | None = None,
    ) -> None:
        """Initialize MLPipeline.

        Args:
            pipeline_id: Unique identifier for this pipeline run.
            config_path: Path to configuration file.
        """
        self.config = get_config()
        self.pipeline_id = pipeline_id or datetime.now().strftime("%Y%m%d_%H%M%S")

        self.ingestion = DataIngestion()
        self.processor = create_default_processor()
        self.validator = create_default_validator()
        self.feature_store = FeatureStore()
        self.trainer = ModelTrainer()
        self.evaluator = ModelEvaluator()
        self.registry = ModelRegistry()
        self.staging = StagingEnvironment()

        self._stage_results: list[StageResult] = []
        self._data: pd.DataFrame | None = None
        self._processed_data: pd.DataFrame | None = None
        self._features: pd.DataFrame | None = None
        self._X_train: pd.DataFrame | None = None
        self._X_test: pd.DataFrame | None = None
        self._y_train: pd.Series | None = None
        self._y_test: pd.Series | None = None
        self._model: Any = None
        self._training_result: Any = None
        self._evaluation_result: EvaluationResult | None = None
        self._model_version: str | None = None
        self._staging_result: StagingValidationResult | None = None

        self._callbacks: dict[PipelineStage, list[Callable]] = {stage: [] for stage in PipelineStage}

    def _execute_stage(
        self,
        stage: PipelineStage,
        func: Callable[[], dict[str, Any]],
    ) -> StageResult:
        """Execute a pipeline stage with timing and error handling.

        Args:
            stage: Pipeline stage to execute.
            func: Function to execute.

        Returns:
            StageResult with execution details.
        """
        start_time = datetime.now()
        logger.info(f"Starting stage: {stage.value}", pipeline_id=self.pipeline_id)

        try:
            artifacts = func()

            for callback in self._callbacks[stage]:
                callback(stage, artifacts)

            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()

            result = StageResult(
                stage=stage,
                success=True,
                start_time=start_time.isoformat(),
                end_time=end_time.isoformat(),
                duration_seconds=duration,
                message=f"Stage {stage.value} completed successfully",
                artifacts=artifacts,
            )

            logger.info(
                f"Stage completed: {stage.value}",
                pipeline_id=self.pipeline_id,
                duration_seconds=duration,
            )

        except Exception as e:
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()

            result = StageResult(
                stage=stage,
                success=False,
                start_time=start_time.isoformat(),
                end_time=end_time.isoformat(),
                duration_seconds=duration,
                message=f"Stage {stage.value} failed",
                error=str(e),
            )

            logger.error(
                f"Stage failed: {stage.value}",
                pipeline_id=self.pipeline_id,
                error=str(e),
            )

        self._stage_results.append(result)
        return result

    def add_callback(self, stage: PipelineStage, callback: Callable) -> None:
        """Add a callback for a pipeline stage.

        Args:
            stage: Stage to add callback for.
            callback: Callback function.
        """
        self._callbacks[stage].append(callback)

    def run(
        self,
        data_source: str | Path | pd.DataFrame,
        target_column: str,
        task_type: str | TaskType = TaskType.CLASSIFICATION,
        model_type: str = "random_forest_classifier",
        feature_group: FeatureGroup | None = None,
        hyperparameter_config: HyperparameterConfig | None = None,
        deploy_to_production: bool = False,
        skip_stages: list[PipelineStage] | None = None,
    ) -> PipelineResult:
        """Run the complete ML pipeline.

        Args:
            data_source: Data source (file path or DataFrame).
            target_column: Name of the target column.
            task_type: Type of ML task.
            model_type: Type of model to train.
            feature_group: Optional feature group for engineering.
            hyperparameter_config: Optional hyperparameter tuning config.
            deploy_to_production: Whether to deploy to production.
            skip_stages: Stages to skip.

        Returns:
            PipelineResult with execution summary.
        """
        skip_stages = skip_stages or []
        pipeline_start = datetime.now()

        logger.info(
            "Starting ML pipeline",
            pipeline_id=self.pipeline_id,
            target_column=target_column,
            task_type=task_type if isinstance(task_type, str) else task_type.value,
            model_type=model_type,
        )

        if PipelineStage.DATA_INGESTION not in skip_stages:
            result = self._execute_stage(
                PipelineStage.DATA_INGESTION,
                lambda: self._stage_data_ingestion(data_source),
            )
            if not result.success:
                return self._finalize_pipeline(pipeline_start, False)

        if PipelineStage.DATA_VALIDATION not in skip_stages:
            result = self._execute_stage(
                PipelineStage.DATA_VALIDATION,
                lambda: self._stage_data_validation(),
            )
            if not result.success:
                return self._finalize_pipeline(pipeline_start, False)

        if PipelineStage.DATA_PROCESSING not in skip_stages:
            result = self._execute_stage(
                PipelineStage.DATA_PROCESSING,
                lambda: self._stage_data_processing(target_column),
            )
            if not result.success:
                return self._finalize_pipeline(pipeline_start, False)

        if PipelineStage.FEATURE_ENGINEERING not in skip_stages and feature_group:
            result = self._execute_stage(
                PipelineStage.FEATURE_ENGINEERING,
                lambda: self._stage_feature_engineering(feature_group, target_column),
            )
            if not result.success:
                return self._finalize_pipeline(pipeline_start, False)

        if PipelineStage.MODEL_TRAINING not in skip_stages:
            result = self._execute_stage(
                PipelineStage.MODEL_TRAINING,
                lambda: self._stage_model_training(model_type, task_type, hyperparameter_config),
            )
            if not result.success:
                return self._finalize_pipeline(pipeline_start, False)

        if PipelineStage.MODEL_EVALUATION not in skip_stages:
            result = self._execute_stage(
                PipelineStage.MODEL_EVALUATION,
                lambda: self._stage_model_evaluation(task_type),
            )
            if not result.success:
                return self._finalize_pipeline(pipeline_start, False)

        if PipelineStage.MODEL_REGISTRATION not in skip_stages:
            result = self._execute_stage(
                PipelineStage.MODEL_REGISTRATION,
                lambda: self._stage_model_registration(),
            )
            if not result.success:
                return self._finalize_pipeline(pipeline_start, False)

        if PipelineStage.STAGING_VALIDATION not in skip_stages:
            result = self._execute_stage(
                PipelineStage.STAGING_VALIDATION,
                lambda: self._stage_staging_validation(task_type),
            )
            if not result.success:
                return self._finalize_pipeline(pipeline_start, False)

        if PipelineStage.DEPLOYMENT not in skip_stages and deploy_to_production:
            result = self._execute_stage(
                PipelineStage.DEPLOYMENT,
                lambda: self._stage_deployment(),
            )

        return self._finalize_pipeline(pipeline_start, True)

    def _stage_data_ingestion(self, data_source: str | Path | pd.DataFrame) -> dict[str, Any]:
        """Data ingestion stage.

        Args:
            data_source: Data source.

        Returns:
            Stage artifacts.
        """
        if isinstance(data_source, pd.DataFrame):
            self._data = data_source
            metadata = {
                "source_type": "dataframe",
                "num_rows": len(data_source),
                "num_columns": len(data_source.columns),
            }
        else:
            self._data, metadata = self.ingestion.load(data_source)

        return {
            "num_rows": len(self._data),
            "num_columns": len(self._data.columns),
            "columns": list(self._data.columns),
            "metadata": metadata,
        }

    def _stage_data_validation(self) -> dict[str, Any]:
        """Data validation stage.

        Returns:
            Stage artifacts.
        """
        if self._data is None:
            raise ValueError("No data available for validation")

        self.validator.create_schema_expectations(self._data)
        report = self.validator.validate(self._data, dataset_name=self.pipeline_id)

        return {
            "total_checks": report.total_checks,
            "passed_checks": report.passed_checks,
            "failed_checks": report.failed_checks,
            "overall_success": report.overall_success,
        }

    def _stage_data_processing(self, target_column: str) -> dict[str, Any]:
        """Data processing stage.

        Args:
            target_column: Target column name.

        Returns:
            Stage artifacts.
        """
        if self._data is None:
            raise ValueError("No data available for processing")

        self._processed_data = self.processor.fit_transform(self._data)

        self._X_train, self._X_test, self._y_train, self._y_test = self.processor.create_train_test_split(
            self._processed_data,
            target_column=target_column,
            stratify=True,
        )

        return {
            "processed_rows": len(self._processed_data),
            "train_size": len(self._X_train),
            "test_size": len(self._X_test),
            "features": list(self._X_train.columns),
        }

    def _stage_feature_engineering(
        self,
        feature_group: FeatureGroup,
        target_column: str,
    ) -> dict[str, Any]:
        """Feature engineering stage.

        Args:
            feature_group: Feature group to apply.
            target_column: Target column name.

        Returns:
            Stage artifacts.
        """
        self.feature_store.register_feature_group(feature_group)

        if self._X_train is None or self._X_test is None:
            raise ValueError("No training data available")

        train_with_target = self._X_train.copy()
        train_with_target[target_column] = self._y_train.values

        self._features = self.feature_store.get_features(train_with_target, feature_group.name)

        feature_columns = [c for c in self._features.columns if c != target_column]
        self._X_train = self._features[feature_columns]

        test_with_target = self._X_test.copy()
        test_with_target[target_column] = self._y_test.values
        test_features = self.feature_store.get_features(test_with_target, feature_group.name)
        self._X_test = test_features[feature_columns]

        return {
            "feature_group": feature_group.name,
            "num_features": len(feature_columns),
            "features": feature_columns,
        }

    def _stage_model_training(
        self,
        model_type: str,
        task_type: str | TaskType,
        hyperparameter_config: HyperparameterConfig | None,
    ) -> dict[str, Any]:
        """Model training stage.

        Args:
            model_type: Type of model.
            task_type: Type of ML task.
            hyperparameter_config: Optional hyperparameter config.

        Returns:
            Stage artifacts.
        """
        if self._X_train is None or self._y_train is None:
            raise ValueError("No training data available")

        if hyperparameter_config:
            self._training_result = self.trainer.tune_hyperparameters(
                model_type=model_type,
                X_train=self._X_train,
                y_train=self._y_train,
                hp_config=hyperparameter_config,
                run_name=f"{self.pipeline_id}_tuning",
            )
        else:
            model = self.trainer.create_model(model_type)
            self._training_result = self.trainer.train(
                model=model,
                X_train=self._X_train,
                y_train=self._y_train,
                X_val=self._X_test,
                y_val=self._y_test,
                run_name=f"{self.pipeline_id}_training",
            )

        self._model = self._training_result.model

        return {
            "model_type": self._training_result.model_type,
            "params": self._training_result.params,
            "metrics": self._training_result.metrics,
            "run_id": self._training_result.run_id,
        }

    def _stage_model_evaluation(self, task_type: str | TaskType) -> dict[str, Any]:
        """Model evaluation stage.

        Args:
            task_type: Type of ML task.

        Returns:
            Stage artifacts.
        """
        if self._model is None or self._X_test is None or self._y_test is None:
            raise ValueError("No model or test data available")

        self._evaluation_result = self.evaluator.evaluate(
            model=self._model,
            X_test=self._X_test,
            y_test=self._y_test,
            task_type=task_type,
            model_type=self._training_result.model_type if self._training_result else "unknown",
        )

        return {
            "metrics": self._evaluation_result.to_dict()["metrics"],
            "passed_threshold": self._evaluation_result.passed_threshold,
            "threshold_details": self._evaluation_result.threshold_details,
        }

    def _stage_model_registration(self) -> dict[str, Any]:
        """Model registration stage.

        Returns:
            Stage artifacts.
        """
        if self._training_result is None or self._training_result.run_id is None:
            raise ValueError("No training result available")

        model_version = self.registry.register_model(
            run_id=self._training_result.run_id,
            description=f"Pipeline {self.pipeline_id}",
            tags={"pipeline_id": self.pipeline_id},
        )

        self._model_version = model_version.version

        self.registry.transition_stage(
            version=model_version.version,
            stage=ModelStage.STAGING,
        )

        return {
            "model_name": model_version.name,
            "model_version": model_version.version,
            "stage": ModelStage.STAGING.value,
        }

    def _stage_staging_validation(self, task_type: str | TaskType) -> dict[str, Any]:
        """Staging validation stage.

        Args:
            task_type: Type of ML task.

        Returns:
            Stage artifacts.
        """
        if self._model is None or self._X_test is None or self._y_test is None:
            raise ValueError("No model or test data available")

        production_model = self.registry.get_production_model()

        self._staging_result = self.staging.validate_model(
            model=self._model,
            X_test=self._X_test,
            y_test=self._y_test,
            task_type=task_type,
            model_name=self.registry.model_name,
            model_version=self._model_version or "unknown",
            production_model=production_model,
        )

        return {
            "overall_passed": self._staging_result.overall_passed,
            "test_results": [
                {"name": t.test_name, "passed": t.passed, "message": t.message}
                for t in self._staging_result.test_results
            ],
            "recommendation": self._staging_result.recommendation,
        }

    def _stage_deployment(self) -> dict[str, Any]:
        """Deployment stage.

        Returns:
            Stage artifacts.
        """
        if self._staging_result is None:
            raise ValueError("No staging result available")

        if not self._staging_result.overall_passed:
            return {
                "deployed": False,
                "reason": "Staging validation failed",
            }

        model_version = self.staging.promote_to_production(
            version=self._model_version,
            validation_result=self._staging_result,
        )

        return {
            "deployed": True,
            "model_version": model_version.version,
            "stage": ModelStage.PRODUCTION.value,
        }

    def _finalize_pipeline(self, start_time: datetime, success: bool) -> PipelineResult:
        """Finalize pipeline execution.

        Args:
            start_time: Pipeline start time.
            success: Whether pipeline succeeded.

        Returns:
            PipelineResult.
        """
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()

        completed = sum(1 for r in self._stage_results if r.success)
        total = len(self._stage_results)

        deployment_status = None
        for result in self._stage_results:
            if result.stage == PipelineStage.DEPLOYMENT:
                deployment_status = "deployed" if result.artifacts.get("deployed") else "not_deployed"

        pipeline_result = PipelineResult(
            pipeline_id=self.pipeline_id,
            start_time=start_time.isoformat(),
            end_time=end_time.isoformat(),
            total_duration_seconds=duration,
            success=success,
            stages_completed=completed,
            stages_total=total,
            stage_results=self._stage_results,
            final_model_version=self._model_version,
            deployment_status=deployment_status,
        )

        logger.info(
            "Pipeline execution complete",
            pipeline_id=self.pipeline_id,
            success=success,
            duration_seconds=duration,
            stages_completed=completed,
            stages_total=total,
        )

        return pipeline_result

    def save_result(self, result: PipelineResult, output_path: str | Path | None = None) -> Path:
        """Save pipeline result to file.

        Args:
            result: Pipeline result to save.
            output_path: Optional output path.

        Returns:
            Path to saved file.
        """
        if output_path is None:
            output_dir = Path("artifacts/pipelines")
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / f"{result.pipeline_id}_result.json"

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w") as f:
            json.dump(result.to_dict(), f, indent=2)

        logger.info("Pipeline result saved", output_path=str(output_path))
        return output_path


def run_pipeline(
    data_source: str | Path | pd.DataFrame,
    target_column: str,
    task_type: str = "classification",
    model_type: str = "random_forest_classifier",
    deploy: bool = False,
) -> PipelineResult:
    """Convenience function to run the ML pipeline.

    Args:
        data_source: Data source (file path or DataFrame).
        target_column: Name of the target column.
        task_type: Type of ML task.
        model_type: Type of model to train.
        deploy: Whether to deploy to production.

    Returns:
        PipelineResult.
    """
    pipeline = MLPipeline()
    return pipeline.run(
        data_source=data_source,
        target_column=target_column,
        task_type=task_type,
        model_type=model_type,
        deploy_to_production=deploy,
    )
