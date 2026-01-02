"""Configuration management for ML Lifecycle."""

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class DataConfig(BaseModel):
    """Data configuration settings."""

    raw_data_path: str = "data/raw"
    processed_data_path: str = "data/processed"
    validation_results_path: str = "data/validation"
    train_test_split: float = 0.2
    random_seed: int = 42


class FeatureConfig(BaseModel):
    """Feature store configuration."""

    feature_store_path: str = "data/features"
    cache_enabled: bool = True
    cache_ttl_hours: int = 24


class ValidationConfig(BaseModel):
    """Data validation configuration."""

    enabled: bool = True
    fail_on_error: bool = True
    expectations_suite: str = "default_suite"
    checks: list[str] = Field(
        default_factory=lambda: ["null_check", "type_check", "range_check", "distribution_check"]
    )


class TrainingConfig(BaseModel):
    """Model training configuration."""

    experiment_name: str = "ml-lifecycle-experiments"
    default_model: str = "random_forest"
    hyperparameter_tuning: bool = True
    cross_validation_folds: int = 5
    models: dict[str, dict[str, Any]] = Field(default_factory=dict)


class EvaluationConfig(BaseModel):
    """Model evaluation configuration."""

    metrics: dict[str, list[str]] = Field(default_factory=dict)
    threshold: dict[str, float] = Field(default_factory=dict)


class RegistryConfig(BaseModel):
    """Model registry configuration."""

    backend: str = "mlflow"
    tracking_uri: str = "mlruns"
    artifact_location: str = "artifacts"
    model_name: str = "ml-lifecycle-model"
    stages: list[str] = Field(
        default_factory=lambda: ["None", "Staging", "Production", "Archived"]
    )


class StagingConfig(BaseModel):
    """Staging environment configuration."""

    enabled: bool = True
    validation_dataset: str = "data/staging/validation.csv"
    performance_threshold: float = 0.9
    shadow_mode: bool = True
    canary_percentage: int = 10


class DeploymentHealthCheck(BaseModel):
    """Health check configuration."""

    enabled: bool = True
    interval_seconds: int = 30


class DeploymentMonitoring(BaseModel):
    """Deployment monitoring configuration."""

    enabled: bool = True
    log_predictions: bool = True
    drift_detection: bool = True
    drift_threshold: float = 0.1


class DeploymentConfig(BaseModel):
    """Deployment configuration."""

    backend: str = "fastapi"
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 4
    health_check: DeploymentHealthCheck = Field(default_factory=DeploymentHealthCheck)
    monitoring: DeploymentMonitoring = Field(default_factory=DeploymentMonitoring)


class LoggingConfig(BaseModel):
    """Logging configuration."""

    level: str = "INFO"
    format: str = "json"
    output: list[str] = Field(default_factory=lambda: ["console", "file"])
    file_path: str = "logs/ml-lifecycle.log"
    rotation: str = "daily"
    retention_days: int = 30


class ProjectConfig(BaseModel):
    """Project-level configuration."""

    name: str = "ml-lifecycle"
    version: str = "0.1.0"
    environment: str = "development"


class Config(BaseModel):
    """Main configuration container."""

    project: ProjectConfig = Field(default_factory=ProjectConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    registry: RegistryConfig = Field(default_factory=RegistryConfig)
    staging: StagingConfig = Field(default_factory=StagingConfig)
    deployment: DeploymentConfig = Field(default_factory=DeploymentConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)


def load_config(config_path: str | Path = "config/config.yaml") -> Config:
    """Load configuration from YAML file.

    Args:
        config_path: Path to the configuration file.

    Returns:
        Config object with all settings.
    """
    config_path = Path(config_path)

    if config_path.exists():
        with open(config_path) as f:
            config_dict = yaml.safe_load(f)
        return Config(**config_dict)

    return Config()


# Global configuration instance
_config: Config | None = None


def get_config() -> Config:
    """Get the global configuration instance.

    Returns:
        Config object with all settings.
    """
    global _config
    if _config is None:
        _config = load_config()
    return _config


def set_config(config: Config) -> None:
    """Set the global configuration instance.

    Args:
        config: Config object to set as global.
    """
    global _config
    _config = config
