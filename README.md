# ML Lifecycle

A comprehensive end-to-end Machine Learning lifecycle workflow implementation covering data processing, validation, model training, evaluation, versioning, staging, and deployment.

## Overview

This project provides a complete MLOps framework that follows industry best practices for:

- **Data Processing**: Ingestion, cleaning, transformation, and validation
- **Feature Engineering**: Feature store with caching and versioning
- **Model Training**: Experiment tracking with MLflow, hyperparameter tuning
- **Model Evaluation**: Comprehensive metrics and threshold checking
- **Model Versioning**: MLflow Model Registry integration
- **Staging**: Pre-production validation and A/B testing
- **Deployment**: FastAPI-based model serving with monitoring

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        ML Lifecycle Pipeline                         │
├─────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐       │
│  │   Data   │───▶│   Data   │───▶│ Feature  │───▶│  Model   │       │
│  │ Ingest   │    │ Validate │    │  Engin.  │    │ Training │       │
│  └──────────┘    └──────────┘    └──────────┘    └──────────┘       │
│                                                        │             │
│                                                        ▼             │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐       │
│  │  Deploy  │◀───│ Staging  │◀───│ Registry │◀───│ Evaluate │       │
│  │  (API)   │    │ Validate │    │ Version  │    │          │       │
│  └──────────┘    └──────────┘    └──────────┘    └──────────┘       │
│                                                                       │
└─────────────────────────────────────────────────────────────────────┘
```

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/example/ml-lifecycle.git
cd ml-lifecycle

# Install dependencies
pip install -e .

# Install dev dependencies
pip install -e ".[dev]"
```

### Run a Training Pipeline

```bash
# Using CLI
ml-lifecycle train data/train.csv --target label --model-type random_forest_classifier

# Using Python
from src.pipeline.workflow import run_pipeline

result = run_pipeline(
    data_source="data/train.csv",
    target_column="label",
    task_type="classification",
    model_type="random_forest_classifier",
    deploy=True,
)
```

### Start the Model Server

```bash
# Using CLI
ml-lifecycle serve --port 8000

# Using Docker
docker-compose -f docker/docker-compose.yaml up
```

### Make Predictions

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"features": [{"feature1": 1.0, "feature2": 2.0}]}'
```

## Project Structure

```
ml-lifecycle/
├── src/
│   ├── data/                 # Data processing
│   │   ├── ingestion.py      # Data loading from various sources
│   │   ├── processing.py     # Data transformation
│   │   └── validation.py     # Data validation (Great Expectations style)
│   ├── features/             # Feature engineering
│   │   └── feature_store.py  # Feature store implementation
│   ├── models/               # Model training & evaluation
│   │   ├── training.py       # MLflow-integrated training
│   │   ├── evaluation.py     # Model evaluation metrics
│   │   └── registry.py       # Model versioning
│   ├── deployment/           # Deployment infrastructure
│   │   ├── staging.py        # Staging validation
│   │   └── serving.py        # FastAPI model server
│   ├── pipeline/             # Orchestration
│   │   └── workflow.py       # E2E pipeline
│   ├── config.py             # Configuration management
│   └── cli.py                # Command-line interface
├── config/
│   ├── config.yaml           # Main configuration
│   └── logging.yaml          # Logging configuration
├── tests/                    # Test suite
├── docker/                   # Docker configuration
├── pyproject.toml            # Project dependencies
└── README.md
```

## Key Features

### Data Processing

```python
from src.data.ingestion import DataIngestion
from src.data.processing import DataProcessor, MissingValueHandler, Normalizer

# Load data
ingestion = DataIngestion()
df, metadata = ingestion.load("data/raw/dataset.csv")

# Process data
processor = DataProcessor()
processor.add_transformer(MissingValueHandler(strategy="mean"))
processor.add_transformer(Normalizer(method="minmax"))
processed_df = processor.fit_transform(df)
```

### Data Validation

```python
from src.data.validation import DataValidator, ExpectColumnValuesToNotBeNull

validator = DataValidator()
validator.add_expectation(ExpectColumnValuesToNotBeNull("important_column", mostly=0.99))
report = validator.validate(df, dataset_name="my_dataset")
```

### Feature Engineering

```python
from src.features.feature_store import FeatureStore, Feature, FeatureGroup

feature_group = FeatureGroup(
    name="user_features",
    description="User behavior features",
)
feature_group.add_feature(Feature(
    name="avg_session_duration",
    description="Average session duration",
    dtype="float64",
    source_columns=["session_duration"],
    transformation=lambda df: df["session_duration"].rolling(7).mean(),
))

store = FeatureStore()
store.register_feature_group(feature_group)
features = store.get_features(df, "user_features")
```

### Model Training with MLflow

```python
from src.models.training import ModelTrainer, HyperparameterConfig

trainer = ModelTrainer(experiment_name="my-experiment")
model = trainer.create_model("random_forest_classifier", n_estimators=100)

result = trainer.train(
    model=model,
    X_train=X_train,
    y_train=y_train,
    X_val=X_val,
    y_val=y_val,
)

# With hyperparameter tuning
hp_config = HyperparameterConfig(
    param_grid={"n_estimators": [100, 200], "max_depth": [10, 20]},
    cv_folds=5,
)
result = trainer.tune_hyperparameters("random_forest_classifier", X_train, y_train, hp_config)
```

### Model Registry

```python
from src.models.registry import ModelRegistry, ModelStage

registry = ModelRegistry()

# Register model
version = registry.register_model(run_id=result.run_id, description="My model")

# Promote to staging
registry.transition_stage(version=version.version, stage=ModelStage.STAGING)

# Load production model
model = registry.get_production_model()
```

### Staging Validation

```python
from src.deployment.staging import StagingEnvironment

staging = StagingEnvironment()

result = staging.validate_model(
    model=new_model,
    X_test=X_test,
    y_test=y_test,
    task_type="classification",
    model_name="my-model",
    model_version="2",
    production_model=current_production_model,
)

if result.overall_passed:
    staging.promote_to_production(version="2")
```

### Model Serving

```python
from src.deployment.serving import ModelServer

server = ModelServer()
server.load_production_model()
server.run(host="0.0.0.0", port=8000)
```

## Configuration

The main configuration file is `config/config.yaml`:

```yaml
project:
  name: "ml-lifecycle"
  environment: "development"

data:
  train_test_split: 0.2
  random_seed: 42

training:
  experiment_name: "ml-lifecycle-experiments"
  cross_validation_folds: 5

evaluation:
  threshold:
    min_accuracy: 0.8
    min_f1_score: 0.75

deployment:
  port: 8000
  monitoring:
    drift_detection: true
    drift_threshold: 0.1
```

## CLI Commands

```bash
# Train a model
ml-lifecycle train data.csv --target label --model-type xgboost_classifier

# Start model server
ml-lifecycle serve --port 8000

# List registered models
ml-lifecycle list-models

# Promote model to staging/production
ml-lifecycle promote 2 --stage Production

# Validate a model
ml-lifecycle validate 2 validation_data.csv --target label

# Validate data
ml-lifecycle validate-data data.csv

# Show configuration
ml-lifecycle info
```

## Docker Deployment

```bash
# Build and run
cd docker
docker-compose up -d

# View logs
docker-compose logs -f ml-server

# Scale workers
docker-compose up -d --scale ml-server=3
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/metrics` | GET | Serving metrics |
| `/predict` | POST | Make predictions |
| `/reload` | POST | Reload model |
| `/drift` | GET | Drift detection status |
| `/model/info` | GET | Model information |

## Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html

# Run specific test file
pytest tests/test_pipeline.py -v
```

## Best Practices Implemented

Based on [MLOps best practices](https://instatus.com/blog/mlops-playbook):

1. **Version Control**: Git for code, DVC for data, MLflow for models
2. **Automated Pipelines**: End-to-end pipeline with clear stages
3. **Experiment Tracking**: MLflow integration for all experiments
4. **Model Registry**: Centralized model versioning and staging
5. **Monitoring**: Drift detection and prediction logging
6. **Reproducibility**: Configurable random seeds and versioned artifacts

## Sources

- [The MLOps Playbook: 6 Best Practices for Success in 2025](https://instatus.com/blog/mlops-playbook)
- [8 MLOps Best Practices for Scalable, Reliable ML Deployment](https://cloud.folio3.com/blog/mlops-best-practices/)
- [MLOps in 2025: Best Practices and Tools](https://medium.com/@sarahzouinina/mlops-in-2025-best-practices-and-tools-for-smarter-machine-learning-operations-bc81cf1b5429)

## License

MIT License
