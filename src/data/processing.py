"""Data processing module for transforming and cleaning data."""

from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import structlog

from src.config import get_config

logger = structlog.get_logger(__name__)


class DataTransformer(ABC):
    """Abstract base class for data transformers."""

    @abstractmethod
    def fit(self, df: pd.DataFrame) -> "DataTransformer":
        """Fit the transformer to the data.

        Args:
            df: DataFrame to fit on.

        Returns:
            Self for method chaining.
        """
        pass

    @abstractmethod
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform the data.

        Args:
            df: DataFrame to transform.

        Returns:
            Transformed DataFrame.
        """
        pass

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform the data.

        Args:
            df: DataFrame to fit and transform.

        Returns:
            Transformed DataFrame.
        """
        return self.fit(df).transform(df)


class MissingValueHandler(DataTransformer):
    """Handle missing values in the data."""

    def __init__(
        self,
        strategy: str = "mean",
        fill_value: Any = None,
        columns: list[str] | None = None,
    ) -> None:
        """Initialize MissingValueHandler.

        Args:
            strategy: Strategy for handling missing values (mean, median, mode, constant, drop).
            fill_value: Value to use when strategy is 'constant'.
            columns: Columns to apply the transformation to. None means all columns.
        """
        self.strategy = strategy
        self.fill_value = fill_value
        self.columns = columns
        self._fill_values: dict[str, Any] = {}

    def fit(self, df: pd.DataFrame) -> "MissingValueHandler":
        """Compute fill values for missing data.

        Args:
            df: DataFrame to fit on.

        Returns:
            Self for method chaining.
        """
        columns = self.columns or list(df.columns)

        for col in columns:
            if col not in df.columns:
                continue

            if self.strategy == "mean" and pd.api.types.is_numeric_dtype(df[col]):
                self._fill_values[col] = df[col].mean()
            elif self.strategy == "median" and pd.api.types.is_numeric_dtype(df[col]):
                self._fill_values[col] = df[col].median()
            elif self.strategy == "mode":
                mode_result = df[col].mode()
                self._fill_values[col] = mode_result.iloc[0] if len(mode_result) > 0 else None
            elif self.strategy == "constant":
                self._fill_values[col] = self.fill_value

        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply missing value handling.

        Args:
            df: DataFrame to transform.

        Returns:
            Transformed DataFrame.
        """
        df = df.copy()

        if self.strategy == "drop":
            columns = self.columns or list(df.columns)
            df = df.dropna(subset=columns)
        else:
            for col, fill_value in self._fill_values.items():
                if col in df.columns and fill_value is not None:
                    df[col] = df[col].fillna(fill_value)

        return df


class OutlierHandler(DataTransformer):
    """Handle outliers in numeric data."""

    def __init__(
        self,
        method: str = "iqr",
        threshold: float = 1.5,
        strategy: str = "clip",
        columns: list[str] | None = None,
    ) -> None:
        """Initialize OutlierHandler.

        Args:
            method: Method for detecting outliers (iqr, zscore).
            threshold: Threshold for outlier detection.
            strategy: Strategy for handling outliers (clip, remove, none).
            columns: Columns to apply the transformation to.
        """
        self.method = method
        self.threshold = threshold
        self.strategy = strategy
        self.columns = columns
        self._bounds: dict[str, tuple[float, float]] = {}

    def fit(self, df: pd.DataFrame) -> "OutlierHandler":
        """Compute outlier bounds.

        Args:
            df: DataFrame to fit on.

        Returns:
            Self for method chaining.
        """
        columns = self.columns or [
            col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])
        ]

        for col in columns:
            if col not in df.columns:
                continue

            if self.method == "iqr":
                q1 = df[col].quantile(0.25)
                q3 = df[col].quantile(0.75)
                iqr = q3 - q1
                lower_bound = q1 - self.threshold * iqr
                upper_bound = q3 + self.threshold * iqr
            elif self.method == "zscore":
                mean = df[col].mean()
                std = df[col].std()
                lower_bound = mean - self.threshold * std
                upper_bound = mean + self.threshold * std
            else:
                raise ValueError(f"Unknown method: {self.method}")

            self._bounds[col] = (lower_bound, upper_bound)

        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply outlier handling.

        Args:
            df: DataFrame to transform.

        Returns:
            Transformed DataFrame.
        """
        df = df.copy()

        if self.strategy == "clip":
            for col, (lower, upper) in self._bounds.items():
                if col in df.columns:
                    df[col] = df[col].clip(lower=lower, upper=upper)
        elif self.strategy == "remove":
            mask = pd.Series(True, index=df.index)
            for col, (lower, upper) in self._bounds.items():
                if col in df.columns:
                    mask &= (df[col] >= lower) & (df[col] <= upper)
            df = df[mask]

        return df


class TypeConverter(DataTransformer):
    """Convert column data types."""

    def __init__(self, type_mapping: dict[str, str]) -> None:
        """Initialize TypeConverter.

        Args:
            type_mapping: Mapping of column names to target types.
        """
        self.type_mapping = type_mapping

    def fit(self, df: pd.DataFrame) -> "TypeConverter":
        """Fit (no-op for type conversion).

        Args:
            df: DataFrame to fit on.

        Returns:
            Self for method chaining.
        """
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply type conversions.

        Args:
            df: DataFrame to transform.

        Returns:
            Transformed DataFrame.
        """
        df = df.copy()

        for col, target_type in self.type_mapping.items():
            if col not in df.columns:
                continue

            if target_type == "datetime":
                df[col] = pd.to_datetime(df[col])
            elif target_type == "category":
                df[col] = df[col].astype("category")
            elif target_type == "numeric":
                df[col] = pd.to_numeric(df[col], errors="coerce")
            else:
                df[col] = df[col].astype(target_type)

        return df


class Normalizer(DataTransformer):
    """Normalize numeric columns."""

    def __init__(
        self,
        method: str = "minmax",
        columns: list[str] | None = None,
    ) -> None:
        """Initialize Normalizer.

        Args:
            method: Normalization method (minmax, zscore, robust).
            columns: Columns to normalize. None means all numeric columns.
        """
        self.method = method
        self.columns = columns
        self._params: dict[str, dict[str, float]] = {}

    def fit(self, df: pd.DataFrame) -> "Normalizer":
        """Compute normalization parameters.

        Args:
            df: DataFrame to fit on.

        Returns:
            Self for method chaining.
        """
        columns = self.columns or [
            col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])
        ]

        for col in columns:
            if col not in df.columns:
                continue

            if self.method == "minmax":
                self._params[col] = {
                    "min": df[col].min(),
                    "max": df[col].max(),
                }
            elif self.method == "zscore":
                self._params[col] = {
                    "mean": df[col].mean(),
                    "std": df[col].std(),
                }
            elif self.method == "robust":
                self._params[col] = {
                    "median": df[col].median(),
                    "iqr": df[col].quantile(0.75) - df[col].quantile(0.25),
                }

        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply normalization.

        Args:
            df: DataFrame to transform.

        Returns:
            Transformed DataFrame.
        """
        df = df.copy()

        for col, params in self._params.items():
            if col not in df.columns:
                continue

            if self.method == "minmax":
                range_val = params["max"] - params["min"]
                if range_val != 0:
                    df[col] = (df[col] - params["min"]) / range_val
            elif self.method == "zscore":
                if params["std"] != 0:
                    df[col] = (df[col] - params["mean"]) / params["std"]
            elif self.method == "robust":
                if params["iqr"] != 0:
                    df[col] = (df[col] - params["median"]) / params["iqr"]

        return df


class DataProcessor:
    """Data processing pipeline orchestrator."""

    def __init__(self) -> None:
        """Initialize DataProcessor with configuration."""
        self.config = get_config()
        self.processed_data_path = Path(self.config.data.processed_data_path)
        self.processed_data_path.mkdir(parents=True, exist_ok=True)
        self._transformers: list[DataTransformer] = []
        self._is_fitted = False

    def add_transformer(self, transformer: DataTransformer) -> "DataProcessor":
        """Add a transformer to the pipeline.

        Args:
            transformer: DataTransformer instance to add.

        Returns:
            Self for method chaining.
        """
        self._transformers.append(transformer)
        return self

    def fit(self, df: pd.DataFrame) -> "DataProcessor":
        """Fit all transformers to the data.

        Args:
            df: DataFrame to fit on.

        Returns:
            Self for method chaining.
        """
        logger.info("Fitting data processing pipeline", num_transformers=len(self._transformers))

        current_df = df.copy()
        for transformer in self._transformers:
            transformer.fit(current_df)
            current_df = transformer.transform(current_df)

        self._is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform the data through the pipeline.

        Args:
            df: DataFrame to transform.

        Returns:
            Transformed DataFrame.

        Raises:
            RuntimeError: If the pipeline hasn't been fitted.
        """
        if not self._is_fitted:
            raise RuntimeError("Pipeline must be fitted before transform")

        logger.info("Transforming data", num_rows=len(df))

        current_df = df.copy()
        for transformer in self._transformers:
            current_df = transformer.transform(current_df)

        logger.info("Data transformation complete", num_rows=len(current_df))
        return current_df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform the data.

        Args:
            df: DataFrame to fit and transform.

        Returns:
            Transformed DataFrame.
        """
        return self.fit(df).transform(df)

    def save_processed(
        self,
        df: pd.DataFrame,
        dataset_name: str,
        format: str = "parquet",
    ) -> Path:
        """Save processed data.

        Args:
            df: DataFrame to save.
            dataset_name: Name for the dataset.
            format: Output format (parquet, csv).

        Returns:
            Path to the saved file.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{dataset_name}_processed_{timestamp}.{format}"
        output_path = self.processed_data_path / filename

        if format == "parquet":
            df.to_parquet(output_path, index=False)
        elif format == "csv":
            df.to_csv(output_path, index=False)
        else:
            raise ValueError(f"Unsupported format: {format}")

        logger.info("Processed data saved", output_path=str(output_path), num_rows=len(df))
        return output_path

    def create_train_test_split(
        self,
        df: pd.DataFrame,
        target_column: str,
        test_size: float | None = None,
        random_state: int | None = None,
        stratify: bool = False,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Split data into training and test sets.

        Args:
            df: DataFrame to split.
            target_column: Name of the target column.
            test_size: Proportion of data for test set.
            random_state: Random seed for reproducibility.
            stratify: Whether to stratify the split by target.

        Returns:
            Tuple of (X_train, X_test, y_train, y_test).
        """
        from sklearn.model_selection import train_test_split

        test_size = test_size or self.config.data.train_test_split
        random_state = random_state or self.config.data.random_seed

        X = df.drop(columns=[target_column])
        y = df[target_column]

        stratify_col = y if stratify else None

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=stratify_col
        )

        logger.info(
            "Train/test split created",
            train_size=len(X_train),
            test_size=len(X_test),
            test_ratio=test_size,
        )

        return X_train, X_test, y_train, y_test


def create_default_processor() -> DataProcessor:
    """Create a default data processing pipeline.

    Returns:
        DataProcessor with common transformers.
    """
    processor = DataProcessor()
    processor.add_transformer(MissingValueHandler(strategy="mean"))
    processor.add_transformer(OutlierHandler(method="iqr", threshold=1.5, strategy="clip"))
    return processor
