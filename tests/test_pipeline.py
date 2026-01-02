"""Tests for ML pipeline orchestration."""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from src.pipeline.workflow import MLPipeline, PipelineStage, PipelineResult


@pytest.fixture
def sample_dataframe() -> pd.DataFrame:
    """Generate sample DataFrame for testing."""
    X, y = make_classification(
        n_samples=200,
        n_features=5,
        n_informative=3,
        random_state=42,
    )

    df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(5)])
    df["target"] = y
    return df


class TestMLPipeline:
    """Tests for MLPipeline."""

    def test_pipeline_initialization(self) -> None:
        """Test pipeline initialization."""
        pipeline = MLPipeline(pipeline_id="test_pipeline")

        assert pipeline.pipeline_id == "test_pipeline"
        assert pipeline._data is None
        assert len(pipeline._stage_results) == 0

    def test_data_ingestion_stage(self, sample_dataframe: pd.DataFrame) -> None:
        """Test data ingestion from DataFrame."""
        pipeline = MLPipeline()

        result = pipeline._execute_stage(
            PipelineStage.DATA_INGESTION,
            lambda: pipeline._stage_data_ingestion(sample_dataframe),
        )

        assert result.success
        assert result.stage == PipelineStage.DATA_INGESTION
        assert pipeline._data is not None
        assert len(pipeline._data) == 200

    def test_data_validation_stage(self, sample_dataframe: pd.DataFrame) -> None:
        """Test data validation stage."""
        pipeline = MLPipeline()
        pipeline._data = sample_dataframe

        result = pipeline._execute_stage(
            PipelineStage.DATA_VALIDATION,
            lambda: pipeline._stage_data_validation(),
        )

        assert result.success
        assert "total_checks" in result.artifacts
        assert "overall_success" in result.artifacts

    def test_data_processing_stage(self, sample_dataframe: pd.DataFrame) -> None:
        """Test data processing stage."""
        pipeline = MLPipeline()
        pipeline._data = sample_dataframe

        result = pipeline._execute_stage(
            PipelineStage.DATA_PROCESSING,
            lambda: pipeline._stage_data_processing("target"),
        )

        assert result.success
        assert pipeline._X_train is not None
        assert pipeline._X_test is not None
        assert pipeline._y_train is not None
        assert pipeline._y_test is not None

    def test_partial_pipeline_run(self, sample_dataframe: pd.DataFrame) -> None:
        """Test running pipeline with skipped stages."""
        pipeline = MLPipeline()

        result = pipeline.run(
            data_source=sample_dataframe,
            target_column="target",
            task_type="classification",
            model_type="random_forest_classifier",
            skip_stages=[
                PipelineStage.MODEL_REGISTRATION,
                PipelineStage.STAGING_VALIDATION,
                PipelineStage.DEPLOYMENT,
            ],
        )

        assert result.success
        assert result.stages_completed > 0
        assert result.final_model_version is None

    def test_pipeline_callback(self, sample_dataframe: pd.DataFrame) -> None:
        """Test pipeline callbacks."""
        pipeline = MLPipeline()
        callback_called = {"called": False}

        def callback(stage: PipelineStage, artifacts: dict) -> None:
            callback_called["called"] = True
            callback_called["stage"] = stage
            callback_called["artifacts"] = artifacts

        pipeline.add_callback(PipelineStage.DATA_INGESTION, callback)

        pipeline._execute_stage(
            PipelineStage.DATA_INGESTION,
            lambda: pipeline._stage_data_ingestion(sample_dataframe),
        )

        assert callback_called["called"]
        assert callback_called["stage"] == PipelineStage.DATA_INGESTION

    def test_pipeline_result_serialization(self) -> None:
        """Test pipeline result to_dict conversion."""
        from src.pipeline.workflow import StageResult

        stage_result = StageResult(
            stage=PipelineStage.DATA_INGESTION,
            success=True,
            start_time="2024-01-01T00:00:00",
            end_time="2024-01-01T00:00:01",
            duration_seconds=1.0,
            message="Test",
            artifacts={"key": "value"},
        )

        result = PipelineResult(
            pipeline_id="test",
            start_time="2024-01-01T00:00:00",
            end_time="2024-01-01T00:00:10",
            total_duration_seconds=10.0,
            success=True,
            stages_completed=1,
            stages_total=1,
            stage_results=[stage_result],
        )

        result_dict = result.to_dict()

        assert result_dict["pipeline_id"] == "test"
        assert result_dict["success"]
        assert len(result_dict["stage_results"]) == 1


class TestPipelineStages:
    """Tests for individual pipeline stages."""

    def test_stage_enum_values(self) -> None:
        """Test pipeline stage enum values."""
        assert PipelineStage.DATA_INGESTION.value == "data_ingestion"
        assert PipelineStage.MODEL_TRAINING.value == "model_training"
        assert PipelineStage.DEPLOYMENT.value == "deployment"

    def test_stage_execution_timing(self, sample_dataframe: pd.DataFrame) -> None:
        """Test that stage execution records timing."""
        pipeline = MLPipeline()

        result = pipeline._execute_stage(
            PipelineStage.DATA_INGESTION,
            lambda: pipeline._stage_data_ingestion(sample_dataframe),
        )

        assert result.start_time is not None
        assert result.end_time is not None
        assert result.duration_seconds >= 0

    def test_stage_failure_handling(self) -> None:
        """Test stage failure handling."""
        pipeline = MLPipeline()

        def failing_stage() -> dict:
            raise ValueError("Test error")

        result = pipeline._execute_stage(
            PipelineStage.DATA_INGESTION,
            failing_stage,
        )

        assert not result.success
        assert result.error == "Test error"
