"""Tests for model training and evaluation modules."""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import RandomForestClassifier

from src.models.training import (
    ModelTrainer,
    RandomForestClassifierModel,
    RandomForestRegressorModel,
    HyperparameterConfig,
)
from src.models.evaluation import (
    ModelEvaluator,
    TaskType,
    ClassificationMetrics,
    RegressionMetrics,
)


@pytest.fixture
def classification_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate classification dataset."""
    X, y = make_classification(
        n_samples=200,
        n_features=10,
        n_informative=5,
        n_redundant=2,
        random_state=42,
    )
    X_train, X_test = X[:150], X[150:]
    y_train, y_test = y[:150], y[150:]
    return X_train, X_test, y_train, y_test


@pytest.fixture
def regression_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate regression dataset."""
    X, y = make_regression(
        n_samples=200,
        n_features=10,
        n_informative=5,
        random_state=42,
    )
    X_train, X_test = X[:150], X[150:]
    y_train, y_test = y[:150], y[150:]
    return X_train, X_test, y_train, y_test


class TestModelTraining:
    """Tests for model training."""

    def test_random_forest_classifier(
        self, classification_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ) -> None:
        """Test Random Forest classifier training."""
        X_train, X_test, y_train, y_test = classification_data

        model = RandomForestClassifierModel(n_estimators=10, random_state=42)
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        assert len(predictions) == len(X_test)
        assert set(predictions).issubset({0, 1})

    def test_random_forest_regressor(
        self, regression_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ) -> None:
        """Test Random Forest regressor training."""
        X_train, X_test, y_train, y_test = regression_data

        model = RandomForestRegressorModel(n_estimators=10, random_state=42)
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        assert len(predictions) == len(X_test)

    def test_predict_proba(
        self, classification_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ) -> None:
        """Test probability predictions."""
        X_train, X_test, y_train, y_test = classification_data

        model = RandomForestClassifierModel(n_estimators=10, random_state=42)
        model.fit(X_train, y_train)

        probas = model.predict_proba(X_test)
        assert probas.shape == (len(X_test), 2)
        assert np.allclose(probas.sum(axis=1), 1.0)

    def test_model_not_fitted_error(self) -> None:
        """Test error when predicting without fitting."""
        model = RandomForestClassifierModel()

        with pytest.raises(RuntimeError):
            model.predict(np.array([[1, 2, 3]]))


class TestModelEvaluator:
    """Tests for model evaluation."""

    def test_classification_evaluation(
        self, classification_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ) -> None:
        """Test classification model evaluation."""
        X_train, X_test, y_train, y_test = classification_data

        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X_train, y_train)

        evaluator = ModelEvaluator()
        result = evaluator.evaluate_classification(model, X_test, y_test)

        assert isinstance(result.metrics, ClassificationMetrics)
        assert 0 <= result.metrics.accuracy <= 1
        assert 0 <= result.metrics.f1_score <= 1
        assert result.task_type == "classification"

    def test_regression_evaluation(
        self, regression_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ) -> None:
        """Test regression model evaluation."""
        from sklearn.ensemble import RandomForestRegressor

        X_train, X_test, y_train, y_test = regression_data

        model = RandomForestRegressor(n_estimators=10, random_state=42)
        model.fit(X_train, y_train)

        evaluator = ModelEvaluator()
        result = evaluator.evaluate_regression(model, X_test, y_test)

        assert isinstance(result.metrics, RegressionMetrics)
        assert result.metrics.mse >= 0
        assert result.metrics.rmse >= 0
        assert result.task_type == "regression"

    def test_model_comparison(
        self, classification_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ) -> None:
        """Test model comparison."""
        from sklearn.linear_model import LogisticRegression

        X_train, X_test, y_train, y_test = classification_data

        model1 = RandomForestClassifier(n_estimators=10, random_state=42)
        model1.fit(X_train, y_train)

        model2 = LogisticRegression(random_state=42)
        model2.fit(X_train, y_train)

        evaluator = ModelEvaluator()
        comparison = evaluator.compare_models(
            models=[("rf", model1), ("lr", model2)],
            X_test=X_test,
            y_test=y_test,
            task_type=TaskType.CLASSIFICATION,
        )

        assert len(comparison.models) == 2
        assert comparison.best_model in ["rf", "lr"]
        assert comparison.comparison_metric == "f1_score"

    def test_evaluation_threshold(
        self, classification_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ) -> None:
        """Test evaluation threshold checking."""
        X_train, X_test, y_train, y_test = classification_data

        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X_train, y_train)

        evaluator = ModelEvaluator()
        result = evaluator.evaluate_classification(model, X_test, y_test)

        assert isinstance(result.passed_threshold, bool)
        assert "threshold_details" in result.to_dict()
