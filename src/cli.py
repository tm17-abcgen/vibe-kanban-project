"""Command-line interface for ML Lifecycle."""

import json
from pathlib import Path

import click
import structlog

from src.config import get_config, load_config, set_config

logger = structlog.get_logger(__name__)


@click.group()
@click.option("--config", "-c", type=click.Path(exists=True), help="Path to config file")
@click.pass_context
def main(ctx: click.Context, config: str | None) -> None:
    """ML Lifecycle - End-to-end ML workflow management."""
    ctx.ensure_object(dict)

    if config:
        cfg = load_config(config)
        set_config(cfg)
        ctx.obj["config"] = cfg
    else:
        ctx.obj["config"] = get_config()


@main.command()
@click.argument("data_source", type=click.Path(exists=True))
@click.option("--target", "-t", required=True, help="Target column name")
@click.option("--task-type", type=click.Choice(["classification", "regression"]), default="classification")
@click.option("--model-type", "-m", default="random_forest_classifier", help="Model type to train")
@click.option("--deploy/--no-deploy", default=False, help="Deploy to production after training")
@click.option("--output", "-o", type=click.Path(), help="Output path for pipeline result")
def train(
    data_source: str,
    target: str,
    task_type: str,
    model_type: str,
    deploy: bool,
    output: str | None,
) -> None:
    """Train a model using the ML pipeline."""
    from src.pipeline.workflow import MLPipeline

    click.echo(f"Starting ML pipeline for {data_source}")
    click.echo(f"Target: {target}, Task: {task_type}, Model: {model_type}")

    pipeline = MLPipeline()
    result = pipeline.run(
        data_source=data_source,
        target_column=target,
        task_type=task_type,
        model_type=model_type,
        deploy_to_production=deploy,
    )

    if output:
        pipeline.save_result(result, output)

    click.echo("\nPipeline Results:")
    click.echo(f"  Pipeline ID: {result.pipeline_id}")
    click.echo(f"  Success: {result.success}")
    click.echo(f"  Duration: {result.total_duration_seconds:.2f}s")
    click.echo(f"  Stages: {result.stages_completed}/{result.stages_total}")

    if result.final_model_version:
        click.echo(f"  Model Version: {result.final_model_version}")

    if not result.success:
        for stage_result in result.stage_results:
            if not stage_result.success:
                click.echo(f"\nFailed Stage: {stage_result.stage.value}")
                click.echo(f"  Error: {stage_result.error}")


@main.command()
@click.option("--host", default="0.0.0.0", help="Host to bind to")
@click.option("--port", "-p", default=8000, type=int, help="Port to bind to")
@click.option("--model-version", "-v", help="Specific model version to serve")
def serve(host: str, port: int, model_version: str | None) -> None:
    """Start the model serving API."""
    from src.deployment.serving import ModelServer

    click.echo(f"Starting model server on {host}:{port}")

    server = ModelServer()

    if model_version:
        server.load_model(version=model_version)
    else:
        try:
            server.load_production_model()
        except ValueError:
            click.echo("Warning: No production model available. Server starting in degraded mode.")

    server.run(host=host, port=port)


@main.command()
@click.option("--model-name", help="Model name to list versions for")
@click.option("--stage", type=click.Choice(["None", "Staging", "Production", "Archived"]))
def list_models(model_name: str | None, stage: str | None) -> None:
    """List registered models and versions."""
    from src.models.registry import ModelRegistry, ModelStage

    registry = ModelRegistry()

    stages = [ModelStage(stage)] if stage else None
    versions = registry.list_versions(model_name=model_name, stages=stages)

    if not versions:
        click.echo("No models found.")
        return

    click.echo("\nRegistered Model Versions:")
    click.echo("-" * 60)

    for v in versions:
        click.echo(f"  Version: {v.version}")
        click.echo(f"    Stage: {v.stage.value}")
        click.echo(f"    Run ID: {v.run_id}")
        click.echo(f"    Created: {v.created_at}")
        if v.description:
            click.echo(f"    Description: {v.description}")
        click.echo()


@main.command()
@click.argument("version")
@click.option("--model-name", help="Model name")
@click.option("--stage", type=click.Choice(["Staging", "Production"]), default="Staging")
def promote(version: str, model_name: str | None, stage: str) -> None:
    """Promote a model version to a new stage."""
    from src.models.registry import ModelRegistry, ModelStage

    registry = ModelRegistry()
    target_stage = ModelStage(stage)

    result = registry.transition_stage(
        model_name=model_name,
        version=version,
        stage=target_stage,
    )

    click.echo(f"Model {result.name} version {result.version} promoted to {result.stage.value}")


@main.command()
@click.argument("version")
@click.argument("data_source", type=click.Path(exists=True))
@click.option("--target", "-t", required=True, help="Target column name")
@click.option("--task-type", type=click.Choice(["classification", "regression"]), default="classification")
@click.option("--output", "-o", type=click.Path(), help="Output path for validation result")
def validate(
    version: str,
    data_source: str,
    target: str,
    task_type: str,
    output: str | None,
) -> None:
    """Validate a model in staging."""
    import pandas as pd
    from src.deployment.staging import StagingEnvironment
    from src.models.registry import ModelRegistry

    registry = ModelRegistry()
    staging = StagingEnvironment()

    click.echo(f"Loading model version {version}")
    model = registry.load_model(version=version)

    click.echo(f"Loading validation data from {data_source}")
    df = pd.read_csv(data_source)
    X = df.drop(columns=[target])
    y = df[target]

    production_model = registry.get_production_model()

    click.echo("Running staging validation...")
    result = staging.validate_model(
        model=model,
        X_test=X,
        y_test=y,
        task_type=task_type,
        model_name=registry.model_name,
        model_version=version,
        production_model=production_model,
    )

    if output:
        staging.save_validation_result(result, output)

    click.echo("\nValidation Results:")
    click.echo(f"  Overall Passed: {result.overall_passed}")
    click.echo(f"  Recommendation: {result.recommendation}")

    click.echo("\nTest Results:")
    for test in result.test_results:
        status = "PASS" if test.passed else "FAIL"
        click.echo(f"  [{status}] {test.test_name}: {test.message}")


@main.command()
@click.argument("data_source", type=click.Path(exists=True))
@click.option("--output", "-o", type=click.Path(), help="Output path for validation report")
def validate_data(data_source: str, output: str | None) -> None:
    """Validate a dataset."""
    import pandas as pd
    from src.data.validation import DataValidator

    click.echo(f"Loading data from {data_source}")
    df = pd.read_csv(data_source)

    validator = DataValidator()
    validator.create_schema_expectations(df)

    click.echo("Running data validation...")
    report = validator.validate(df, dataset_name=Path(data_source).stem)

    if output:
        validator.save_report(report)

    click.echo("\nValidation Results:")
    click.echo(f"  Total Checks: {report.total_checks}")
    click.echo(f"  Passed: {report.passed_checks}")
    click.echo(f"  Failed: {report.failed_checks}")
    click.echo(f"  Overall Success: {report.overall_success}")

    if report.failed_checks > 0:
        click.echo("\nFailed Checks:")
        for result in report.results:
            if not result.success:
                click.echo(f"  - {result.check_name}: {result.message}")


@main.command()
def info() -> None:
    """Show ML Lifecycle information and configuration."""
    config = get_config()

    click.echo("\nML Lifecycle Configuration")
    click.echo("=" * 40)
    click.echo(f"Project: {config.project.name} v{config.project.version}")
    click.echo(f"Environment: {config.project.environment}")
    click.echo()
    click.echo("Data Settings:")
    click.echo(f"  Raw Data Path: {config.data.raw_data_path}")
    click.echo(f"  Processed Data Path: {config.data.processed_data_path}")
    click.echo(f"  Train/Test Split: {config.data.train_test_split}")
    click.echo()
    click.echo("Training Settings:")
    click.echo(f"  Experiment Name: {config.training.experiment_name}")
    click.echo(f"  Default Model: {config.training.default_model}")
    click.echo(f"  CV Folds: {config.training.cross_validation_folds}")
    click.echo()
    click.echo("Registry Settings:")
    click.echo(f"  Backend: {config.registry.backend}")
    click.echo(f"  Tracking URI: {config.registry.tracking_uri}")
    click.echo(f"  Model Name: {config.registry.model_name}")
    click.echo()
    click.echo("Deployment Settings:")
    click.echo(f"  Backend: {config.deployment.backend}")
    click.echo(f"  Host: {config.deployment.host}")
    click.echo(f"  Port: {config.deployment.port}")


if __name__ == "__main__":
    main()
