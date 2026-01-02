# ML Lifecycle Makefile
# =====================

.PHONY: help install dev-install test lint format type-check clean docker-build docker-up docker-down serve train

# Default target
help:
	@echo "ML Lifecycle - Available Commands"
	@echo "=================================="
	@echo ""
	@echo "Setup:"
	@echo "  install        Install package dependencies"
	@echo "  dev-install    Install package with dev dependencies"
	@echo ""
	@echo "Development:"
	@echo "  test           Run test suite"
	@echo "  lint           Run linting (ruff)"
	@echo "  format         Format code (black + ruff)"
	@echo "  type-check     Run type checking (mypy)"
	@echo "  clean          Clean build artifacts"
	@echo ""
	@echo "Docker:"
	@echo "  docker-build   Build Docker image"
	@echo "  docker-up      Start Docker services"
	@echo "  docker-down    Stop Docker services"
	@echo ""
	@echo "Application:"
	@echo "  serve          Start model server"
	@echo "  train          Run training pipeline (requires DATA and TARGET)"
	@echo ""

# Installation
install:
	pip install -e .

dev-install:
	pip install -e ".[dev]"

# Testing
test:
	pytest tests/ -v --cov=src --cov-report=term-missing

test-fast:
	pytest tests/ -v -x --ff

# Code Quality
lint:
	ruff check src/ tests/

format:
	black src/ tests/
	ruff check --fix src/ tests/

type-check:
	mypy src/

# Cleaning
clean:
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	rm -rf .pytest_cache/
	rm -rf .mypy_cache/
	rm -rf .ruff_cache/
	rm -rf htmlcov/
	rm -rf .coverage
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete

# Docker
docker-build:
	docker build -t ml-lifecycle -f docker/Dockerfile .

docker-up:
	docker-compose -f docker/docker-compose.yaml up -d

docker-down:
	docker-compose -f docker/docker-compose.yaml down

docker-logs:
	docker-compose -f docker/docker-compose.yaml logs -f

# Application
serve:
	python -m src.cli serve

train:
ifndef DATA
	$(error DATA is required. Usage: make train DATA=path/to/data.csv TARGET=column_name)
endif
ifndef TARGET
	$(error TARGET is required. Usage: make train DATA=path/to/data.csv TARGET=column_name)
endif
	python -m src.cli train $(DATA) --target $(TARGET)

# MLflow
mlflow-ui:
	mlflow ui --backend-store-uri mlruns

# Shortcuts
t: test
l: lint
f: format
