"""Model registry for versioning and managing ML models."""

import json
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

import mlflow
from mlflow.tracking import MlflowClient
import structlog

from src.config import get_config

logger = structlog.get_logger(__name__)


class ModelStage(Enum):
    """Model lifecycle stages."""

    NONE = "None"
    STAGING = "Staging"
    PRODUCTION = "Production"
    ARCHIVED = "Archived"


@dataclass
class ModelVersion:
    """Information about a specific model version."""

    name: str
    version: str
    stage: ModelStage
    run_id: str
    created_at: str
    description: str | None = None
    tags: dict[str, str] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary.

        Returns:
            Dictionary representation.
        """
        return {
            "name": self.name,
            "version": self.version,
            "stage": self.stage.value,
            "run_id": self.run_id,
            "created_at": self.created_at,
            "description": self.description,
            "tags": self.tags,
            "metrics": self.metrics,
        }


@dataclass
class RegisteredModel:
    """Information about a registered model."""

    name: str
    description: str | None
    created_at: str
    last_updated: str
    versions: list[ModelVersion] = field(default_factory=list)
    latest_version: ModelVersion | None = None
    production_version: ModelVersion | None = None
    staging_version: ModelVersion | None = None


class ModelRegistry:
    """Model registry for managing model versions and deployments."""

    def __init__(self) -> None:
        """Initialize ModelRegistry with MLflow configuration."""
        self.config = get_config()
        mlflow.set_tracking_uri(self.config.registry.tracking_uri)
        self.client = MlflowClient()
        self.model_name = self.config.registry.model_name

    def register_model(
        self,
        run_id: str,
        model_name: str | None = None,
        artifact_path: str = "model",
        description: str | None = None,
        tags: dict[str, str] | None = None,
    ) -> ModelVersion:
        """Register a model from an MLflow run.

        Args:
            run_id: MLflow run ID containing the model.
            model_name: Name for the registered model.
            artifact_path: Path to the model artifact within the run.
            description: Optional description for the model version.
            tags: Optional tags for the model version.

        Returns:
            ModelVersion with registration details.
        """
        model_name = model_name or self.model_name
        model_uri = f"runs:/{run_id}/{artifact_path}"

        logger.info(
            "Registering model",
            run_id=run_id,
            model_name=model_name,
            artifact_path=artifact_path,
        )

        try:
            self.client.get_registered_model(model_name)
        except mlflow.exceptions.MlflowException:
            self.client.create_registered_model(
                name=model_name,
                description=description or f"Registered model: {model_name}",
            )

        result = mlflow.register_model(model_uri, model_name)

        if description:
            self.client.update_model_version(
                name=model_name,
                version=result.version,
                description=description,
            )

        if tags:
            for key, value in tags.items():
                self.client.set_model_version_tag(
                    name=model_name,
                    version=result.version,
                    key=key,
                    value=value,
                )

        run = self.client.get_run(run_id)
        metrics = run.data.metrics

        model_version = ModelVersion(
            name=model_name,
            version=result.version,
            stage=ModelStage.NONE,
            run_id=run_id,
            created_at=datetime.now().isoformat(),
            description=description,
            tags=tags or {},
            metrics=metrics,
        )

        logger.info(
            "Model registered",
            model_name=model_name,
            version=result.version,
        )

        return model_version

    def transition_stage(
        self,
        model_name: str | None = None,
        version: str | None = None,
        stage: ModelStage | str = ModelStage.STAGING,
        archive_existing: bool = True,
    ) -> ModelVersion:
        """Transition a model version to a new stage.

        Args:
            model_name: Name of the registered model.
            version: Version to transition.
            stage: Target stage.
            archive_existing: Whether to archive existing models in target stage.

        Returns:
            Updated ModelVersion.
        """
        model_name = model_name or self.model_name

        if isinstance(stage, str):
            stage = ModelStage(stage)

        if version is None:
            versions = self.client.get_latest_versions(model_name, stages=["None"])
            if not versions:
                raise ValueError(f"No versions found for model {model_name}")
            version = versions[0].version

        logger.info(
            "Transitioning model stage",
            model_name=model_name,
            version=version,
            target_stage=stage.value,
        )

        if archive_existing and stage in (ModelStage.STAGING, ModelStage.PRODUCTION):
            existing = self.client.get_latest_versions(model_name, stages=[stage.value])
            for v in existing:
                if v.version != version:
                    self.client.transition_model_version_stage(
                        name=model_name,
                        version=v.version,
                        stage=ModelStage.ARCHIVED.value,
                    )
                    logger.info(
                        "Archived existing model",
                        model_name=model_name,
                        version=v.version,
                    )

        self.client.transition_model_version_stage(
            name=model_name,
            version=version,
            stage=stage.value,
        )

        mv = self.client.get_model_version(model_name, version)

        return ModelVersion(
            name=model_name,
            version=version,
            stage=stage,
            run_id=mv.run_id,
            created_at=str(mv.creation_timestamp),
            description=mv.description,
        )

    def get_model_version(
        self,
        model_name: str | None = None,
        version: str | None = None,
        stage: ModelStage | str | None = None,
    ) -> ModelVersion | None:
        """Get a specific model version.

        Args:
            model_name: Name of the registered model.
            version: Specific version to retrieve.
            stage: Stage to get latest version from.

        Returns:
            ModelVersion if found, None otherwise.
        """
        model_name = model_name or self.model_name

        try:
            if version:
                mv = self.client.get_model_version(model_name, version)
            elif stage:
                if isinstance(stage, str):
                    stage = ModelStage(stage)
                versions = self.client.get_latest_versions(model_name, stages=[stage.value])
                if not versions:
                    return None
                mv = versions[0]
            else:
                versions = self.client.get_latest_versions(model_name)
                if not versions:
                    return None
                mv = max(versions, key=lambda v: int(v.version))

            return ModelVersion(
                name=model_name,
                version=mv.version,
                stage=ModelStage(mv.current_stage),
                run_id=mv.run_id,
                created_at=str(mv.creation_timestamp),
                description=mv.description,
            )
        except mlflow.exceptions.MlflowException:
            return None

    def load_model(
        self,
        model_name: str | None = None,
        version: str | None = None,
        stage: ModelStage | str | None = None,
    ) -> Any:
        """Load a model from the registry.

        Args:
            model_name: Name of the registered model.
            version: Specific version to load.
            stage: Stage to load from.

        Returns:
            Loaded model.
        """
        model_name = model_name or self.model_name

        if version:
            model_uri = f"models:/{model_name}/{version}"
        elif stage:
            if isinstance(stage, str):
                stage = ModelStage(stage)
            model_uri = f"models:/{model_name}/{stage.value}"
        else:
            model_uri = f"models:/{model_name}/latest"

        logger.info("Loading model from registry", model_uri=model_uri)
        return mlflow.sklearn.load_model(model_uri)

    def list_versions(
        self,
        model_name: str | None = None,
        stages: list[ModelStage | str] | None = None,
    ) -> list[ModelVersion]:
        """List all versions of a model.

        Args:
            model_name: Name of the registered model.
            stages: Filter by stages.

        Returns:
            List of ModelVersion objects.
        """
        model_name = model_name or self.model_name

        stage_values = None
        if stages:
            stage_values = [s.value if isinstance(s, ModelStage) else s for s in stages]

        try:
            if stage_values:
                versions = self.client.get_latest_versions(model_name, stages=stage_values)
            else:
                versions = self.client.search_model_versions(f"name='{model_name}'")

            return [
                ModelVersion(
                    name=model_name,
                    version=v.version,
                    stage=ModelStage(v.current_stage),
                    run_id=v.run_id,
                    created_at=str(v.creation_timestamp),
                    description=v.description,
                )
                for v in versions
            ]
        except mlflow.exceptions.MlflowException:
            return []

    def get_production_model(self, model_name: str | None = None) -> Any | None:
        """Get the current production model.

        Args:
            model_name: Name of the registered model.

        Returns:
            Loaded production model or None.
        """
        model_name = model_name or self.model_name

        version = self.get_model_version(model_name, stage=ModelStage.PRODUCTION)
        if version is None:
            return None

        return self.load_model(model_name, version=version.version)

    def get_staging_model(self, model_name: str | None = None) -> Any | None:
        """Get the current staging model.

        Args:
            model_name: Name of the registered model.

        Returns:
            Loaded staging model or None.
        """
        model_name = model_name or self.model_name

        version = self.get_model_version(model_name, stage=ModelStage.STAGING)
        if version is None:
            return None

        return self.load_model(model_name, version=version.version)

    def compare_versions(
        self,
        model_name: str | None = None,
        version1: str | None = None,
        version2: str | None = None,
    ) -> dict[str, Any]:
        """Compare metrics between two model versions.

        Args:
            model_name: Name of the registered model.
            version1: First version to compare.
            version2: Second version to compare.

        Returns:
            Comparison dictionary.
        """
        model_name = model_name or self.model_name

        v1 = self.get_model_version(model_name, version=version1)
        v2 = self.get_model_version(model_name, version=version2)

        if v1 is None or v2 is None:
            raise ValueError("One or both versions not found")

        run1 = self.client.get_run(v1.run_id)
        run2 = self.client.get_run(v2.run_id)

        all_metrics = set(run1.data.metrics.keys()) | set(run2.data.metrics.keys())

        comparison: dict[str, Any] = {
            "version1": {
                "version": v1.version,
                "stage": v1.stage.value,
                "metrics": run1.data.metrics,
            },
            "version2": {
                "version": v2.version,
                "stage": v2.stage.value,
                "metrics": run2.data.metrics,
            },
            "differences": {},
        }

        for metric in all_metrics:
            val1 = run1.data.metrics.get(metric)
            val2 = run2.data.metrics.get(metric)

            if val1 is not None and val2 is not None:
                diff = val2 - val1
                comparison["differences"][metric] = {
                    "version1": val1,
                    "version2": val2,
                    "difference": diff,
                    "improved": diff > 0,
                }

        return comparison

    def delete_version(
        self,
        model_name: str | None = None,
        version: str | None = None,
    ) -> bool:
        """Delete a model version.

        Args:
            model_name: Name of the registered model.
            version: Version to delete.

        Returns:
            True if deleted successfully.
        """
        model_name = model_name or self.model_name

        if version is None:
            raise ValueError("Version must be specified for deletion")

        try:
            self.client.delete_model_version(model_name, version)
            logger.info("Model version deleted", model_name=model_name, version=version)
            return True
        except mlflow.exceptions.MlflowException as e:
            logger.error("Failed to delete model version", error=str(e))
            return False

    def export_model_info(
        self,
        model_name: str | None = None,
        output_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Export model registry information.

        Args:
            model_name: Name of the registered model.
            output_path: Optional path to save the export.

        Returns:
            Dictionary with model information.
        """
        model_name = model_name or self.model_name

        versions = self.list_versions(model_name)

        export_data = {
            "model_name": model_name,
            "exported_at": datetime.now().isoformat(),
            "total_versions": len(versions),
            "versions": [v.to_dict() for v in versions],
            "production_version": None,
            "staging_version": None,
        }

        prod_version = self.get_model_version(model_name, stage=ModelStage.PRODUCTION)
        if prod_version:
            export_data["production_version"] = prod_version.to_dict()

        staging_version = self.get_model_version(model_name, stage=ModelStage.STAGING)
        if staging_version:
            export_data["staging_version"] = staging_version.to_dict()

        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w") as f:
                json.dump(export_data, f, indent=2)
            logger.info("Model info exported", output_path=str(output_path))

        return export_data
