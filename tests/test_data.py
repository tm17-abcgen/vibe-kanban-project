"""Tests for data processing modules."""

import numpy as np
import pandas as pd
import pytest

from src.data.processing import (
    DataProcessor,
    MissingValueHandler,
    OutlierHandler,
    Normalizer,
    TypeConverter,
    create_default_processor,
)
from src.data.validation import (
    DataValidator,
    ExpectColumnToExist,
    ExpectColumnValuesToNotBeNull,
    ExpectColumnValuesToBeBetween,
    ExpectTableRowCountToBeBetween,
    create_default_validator,
)


class TestMissingValueHandler:
    """Tests for MissingValueHandler."""

    def test_mean_strategy(self) -> None:
        """Test mean imputation strategy."""
        df = pd.DataFrame({"a": [1.0, 2.0, np.nan, 4.0], "b": [10, 20, 30, 40]})
        handler = MissingValueHandler(strategy="mean", columns=["a"])
        result = handler.fit_transform(df)

        assert result["a"].isna().sum() == 0
        assert result["a"].iloc[2] == pytest.approx(2.333, rel=0.01)

    def test_median_strategy(self) -> None:
        """Test median imputation strategy."""
        df = pd.DataFrame({"a": [1.0, 2.0, np.nan, 100.0]})
        handler = MissingValueHandler(strategy="median")
        result = handler.fit_transform(df)

        assert result["a"].isna().sum() == 0
        assert result["a"].iloc[2] == 2.0

    def test_constant_strategy(self) -> None:
        """Test constant imputation strategy."""
        df = pd.DataFrame({"a": [1.0, np.nan, 3.0]})
        handler = MissingValueHandler(strategy="constant", fill_value=0)
        result = handler.fit_transform(df)

        assert result["a"].iloc[1] == 0

    def test_drop_strategy(self) -> None:
        """Test drop strategy."""
        df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [1, 2, 3]})
        handler = MissingValueHandler(strategy="drop")
        result = handler.fit_transform(df)

        assert len(result) == 2


class TestOutlierHandler:
    """Tests for OutlierHandler."""

    def test_iqr_clip(self) -> None:
        """Test IQR-based outlier clipping."""
        df = pd.DataFrame({"a": [1, 2, 3, 4, 5, 100]})
        handler = OutlierHandler(method="iqr", threshold=1.5, strategy="clip")
        result = handler.fit_transform(df)

        assert result["a"].max() < 100

    def test_zscore_remove(self) -> None:
        """Test z-score based outlier removal."""
        df = pd.DataFrame({"a": [1, 2, 3, 4, 5, 100]})
        handler = OutlierHandler(method="zscore", threshold=2.0, strategy="remove")
        result = handler.fit_transform(df)

        assert len(result) < len(df)


class TestNormalizer:
    """Tests for Normalizer."""

    def test_minmax_normalization(self) -> None:
        """Test min-max normalization."""
        df = pd.DataFrame({"a": [0, 50, 100]})
        normalizer = Normalizer(method="minmax")
        result = normalizer.fit_transform(df)

        assert result["a"].min() == pytest.approx(0.0)
        assert result["a"].max() == pytest.approx(1.0)
        assert result["a"].iloc[1] == pytest.approx(0.5)

    def test_zscore_normalization(self) -> None:
        """Test z-score normalization."""
        df = pd.DataFrame({"a": [10, 20, 30, 40, 50]})
        normalizer = Normalizer(method="zscore")
        result = normalizer.fit_transform(df)

        assert result["a"].mean() == pytest.approx(0.0, abs=0.01)
        assert result["a"].std() == pytest.approx(1.0, abs=0.01)


class TestDataProcessor:
    """Tests for DataProcessor."""

    def test_pipeline_execution(self) -> None:
        """Test full pipeline execution."""
        df = pd.DataFrame({
            "a": [1.0, 2.0, np.nan, 4.0, 100.0],
            "b": ["x", "y", "z", "x", "y"],
        })

        processor = DataProcessor()
        processor.add_transformer(MissingValueHandler(strategy="mean", columns=["a"]))
        processor.add_transformer(OutlierHandler(method="iqr", columns=["a"]))

        result = processor.fit_transform(df)

        assert result["a"].isna().sum() == 0
        assert result["a"].max() < 100

    def test_train_test_split(self) -> None:
        """Test train/test split."""
        df = pd.DataFrame({
            "feature1": np.random.randn(100),
            "feature2": np.random.randn(100),
            "target": np.random.choice([0, 1], 100),
        })

        processor = DataProcessor()
        X_train, X_test, y_train, y_test = processor.create_train_test_split(
            df, target_column="target", test_size=0.2
        )

        assert len(X_train) == 80
        assert len(X_test) == 20
        assert "target" not in X_train.columns


class TestDataValidator:
    """Tests for DataValidator."""

    def test_column_exists(self) -> None:
        """Test column existence check."""
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})

        validator = DataValidator()
        validator.add_expectation(ExpectColumnToExist("a"))
        validator.add_expectation(ExpectColumnToExist("c"))

        report = validator.validate(df)

        assert report.total_checks == 2
        assert report.passed_checks == 1
        assert report.failed_checks == 1

    def test_not_null_check(self) -> None:
        """Test null value check."""
        df = pd.DataFrame({"a": [1, 2, None, 4, 5]})

        validator = DataValidator()
        validator.add_expectation(ExpectColumnValuesToNotBeNull("a", mostly=0.9))

        report = validator.validate(df)
        assert report.passed_checks == 1

    def test_range_check(self) -> None:
        """Test value range check."""
        df = pd.DataFrame({"a": [1, 2, 3, 4, 5]})

        validator = DataValidator()
        validator.add_expectation(ExpectColumnValuesToBeBetween("a", min_value=0, max_value=10))

        report = validator.validate(df)
        assert report.overall_success

    def test_row_count_check(self) -> None:
        """Test row count check."""
        df = pd.DataFrame({"a": [1, 2, 3]})

        validator = DataValidator()
        validator.add_expectation(ExpectTableRowCountToBeBetween(min_value=1, max_value=100))

        report = validator.validate(df)
        assert report.overall_success

    def test_create_default_validator(self) -> None:
        """Test default validator creation."""
        validator = create_default_validator()
        assert len(validator._expectations) > 0
