"""Feature store for managing and serving ML features."""

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import structlog

from src.config import get_config

logger = structlog.get_logger(__name__)


@dataclass
class Feature:
    """Definition of a single feature."""

    name: str
    description: str
    dtype: str
    source_columns: list[str]
    transformation: Callable[[pd.DataFrame], pd.Series] | None = None
    version: str = "1.0.0"
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def compute(self, df: pd.DataFrame) -> pd.Series:
        """Compute the feature from source data.

        Args:
            df: DataFrame containing source columns.

        Returns:
            Series with computed feature values.
        """
        if self.transformation is not None:
            return self.transformation(df)

        if len(self.source_columns) == 1:
            return df[self.source_columns[0]]

        raise ValueError(f"Feature '{self.name}' requires a transformation function")

    def to_dict(self) -> dict[str, Any]:
        """Convert feature definition to dictionary.

        Returns:
            Dictionary representation of the feature.
        """
        return {
            "name": self.name,
            "description": self.description,
            "dtype": self.dtype,
            "source_columns": self.source_columns,
            "version": self.version,
            "tags": self.tags,
            "metadata": self.metadata,
        }


@dataclass
class FeatureGroup:
    """Group of related features."""

    name: str
    description: str
    features: list[Feature] = field(default_factory=list)
    entity_column: str | None = None
    timestamp_column: str | None = None
    version: str = "1.0.0"

    def add_feature(self, feature: Feature) -> "FeatureGroup":
        """Add a feature to the group.

        Args:
            feature: Feature to add.

        Returns:
            Self for method chaining.
        """
        self.features.append(feature)
        return self

    def compute_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute all features in the group.

        Args:
            df: DataFrame containing source data.

        Returns:
            DataFrame with computed features.
        """
        result = pd.DataFrame(index=df.index)

        if self.entity_column and self.entity_column in df.columns:
            result[self.entity_column] = df[self.entity_column]

        if self.timestamp_column and self.timestamp_column in df.columns:
            result[self.timestamp_column] = df[self.timestamp_column]

        for feature in self.features:
            result[feature.name] = feature.compute(df)

        return result

    def to_dict(self) -> dict[str, Any]:
        """Convert feature group to dictionary.

        Returns:
            Dictionary representation of the feature group.
        """
        return {
            "name": self.name,
            "description": self.description,
            "entity_column": self.entity_column,
            "timestamp_column": self.timestamp_column,
            "version": self.version,
            "features": [f.to_dict() for f in self.features],
        }


class FeatureTransform(ABC):
    """Abstract base class for feature transformations."""

    @abstractmethod
    def __call__(self, df: pd.DataFrame) -> pd.Series:
        """Apply the transformation.

        Args:
            df: DataFrame to transform.

        Returns:
            Series with transformed values.
        """
        pass


class RatioTransform(FeatureTransform):
    """Compute ratio between two columns."""

    def __init__(self, numerator: str, denominator: str) -> None:
        """Initialize ratio transform.

        Args:
            numerator: Column name for numerator.
            denominator: Column name for denominator.
        """
        self.numerator = numerator
        self.denominator = denominator

    def __call__(self, df: pd.DataFrame) -> pd.Series:
        return df[self.numerator] / df[self.denominator].replace(0, np.nan)


class BinningTransform(FeatureTransform):
    """Bin numeric values into categories."""

    def __init__(self, column: str, bins: list[float], labels: list[str] | None = None) -> None:
        """Initialize binning transform.

        Args:
            column: Column to bin.
            bins: Bin edges.
            labels: Labels for bins.
        """
        self.column = column
        self.bins = bins
        self.labels = labels

    def __call__(self, df: pd.DataFrame) -> pd.Series:
        return pd.cut(df[self.column], bins=self.bins, labels=self.labels)


class AggregateTransform(FeatureTransform):
    """Aggregate values using rolling window."""

    def __init__(self, column: str, window: int, agg_func: str = "mean") -> None:
        """Initialize aggregate transform.

        Args:
            column: Column to aggregate.
            window: Window size.
            agg_func: Aggregation function (mean, sum, min, max, std).
        """
        self.column = column
        self.window = window
        self.agg_func = agg_func

    def __call__(self, df: pd.DataFrame) -> pd.Series:
        rolling = df[self.column].rolling(window=self.window, min_periods=1)
        return getattr(rolling, self.agg_func)()


class LagTransform(FeatureTransform):
    """Create lagged feature."""

    def __init__(self, column: str, lag: int) -> None:
        """Initialize lag transform.

        Args:
            column: Column to lag.
            lag: Number of periods to lag.
        """
        self.column = column
        self.lag = lag

    def __call__(self, df: pd.DataFrame) -> pd.Series:
        return df[self.column].shift(self.lag)


class OneHotTransform(FeatureTransform):
    """One-hot encode categorical column."""

    def __init__(self, column: str, categories: list[Any] | None = None) -> None:
        """Initialize one-hot transform.

        Args:
            column: Column to encode.
            categories: Expected categories (optional).
        """
        self.column = column
        self.categories = categories

    def __call__(self, df: pd.DataFrame) -> pd.Series:
        dummies = pd.get_dummies(df[self.column], prefix=self.column)
        return dummies


@dataclass
class CachedFeature:
    """Cached feature data with metadata."""

    data: pd.DataFrame
    computed_at: datetime
    data_hash: str
    feature_group: str


class FeatureStore:
    """Feature store for managing, computing, and serving features."""

    def __init__(self) -> None:
        """Initialize FeatureStore with configuration."""
        self.config = get_config()
        self.store_path = Path(self.config.features.feature_store_path)
        self.store_path.mkdir(parents=True, exist_ok=True)

        self._feature_groups: dict[str, FeatureGroup] = {}
        self._cache: dict[str, CachedFeature] = {}
        self._cache_enabled = self.config.features.cache_enabled
        self._cache_ttl = timedelta(hours=self.config.features.cache_ttl_hours)

    def register_feature_group(self, feature_group: FeatureGroup) -> None:
        """Register a feature group with the store.

        Args:
            feature_group: FeatureGroup to register.
        """
        self._feature_groups[feature_group.name] = feature_group
        logger.info(
            "Feature group registered",
            group_name=feature_group.name,
            num_features=len(feature_group.features),
        )

        self._save_feature_group_metadata(feature_group)

    def _save_feature_group_metadata(self, feature_group: FeatureGroup) -> None:
        """Save feature group metadata to disk.

        Args:
            feature_group: FeatureGroup to save.
        """
        metadata_path = self.store_path / f"{feature_group.name}_metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(feature_group.to_dict(), f, indent=2)

    def _compute_data_hash(self, df: pd.DataFrame) -> str:
        """Compute hash of DataFrame.

        Args:
            df: DataFrame to hash.

        Returns:
            SHA256 hash of the DataFrame.
        """
        return hashlib.sha256(pd.util.hash_pandas_object(df).values.tobytes()).hexdigest()[:16]

    def _get_cache_key(self, group_name: str, data_hash: str) -> str:
        """Generate cache key.

        Args:
            group_name: Feature group name.
            data_hash: Hash of source data.

        Returns:
            Cache key string.
        """
        return f"{group_name}_{data_hash}"

    def _is_cache_valid(self, cache_key: str) -> bool:
        """Check if cache entry is valid.

        Args:
            cache_key: Cache key to check.

        Returns:
            True if cache is valid, False otherwise.
        """
        if not self._cache_enabled:
            return False

        if cache_key not in self._cache:
            return False

        cached = self._cache[cache_key]
        age = datetime.now() - cached.computed_at
        return age < self._cache_ttl

    def get_features(
        self,
        df: pd.DataFrame,
        feature_group_name: str,
        feature_names: list[str] | None = None,
    ) -> pd.DataFrame:
        """Get features from a feature group.

        Args:
            df: DataFrame with source data.
            feature_group_name: Name of the feature group.
            feature_names: Optional list of specific feature names to retrieve.

        Returns:
            DataFrame with requested features.

        Raises:
            KeyError: If feature group is not registered.
        """
        if feature_group_name not in self._feature_groups:
            raise KeyError(f"Feature group '{feature_group_name}' not found")

        feature_group = self._feature_groups[feature_group_name]
        data_hash = self._compute_data_hash(df)
        cache_key = self._get_cache_key(feature_group_name, data_hash)

        if self._is_cache_valid(cache_key):
            logger.info("Returning cached features", group_name=feature_group_name)
            cached_df = self._cache[cache_key].data
            if feature_names:
                return cached_df[[f for f in feature_names if f in cached_df.columns]]
            return cached_df

        logger.info("Computing features", group_name=feature_group_name)
        result = feature_group.compute_all(df)

        self._cache[cache_key] = CachedFeature(
            data=result,
            computed_at=datetime.now(),
            data_hash=data_hash,
            feature_group=feature_group_name,
        )

        if feature_names:
            return result[[f for f in feature_names if f in result.columns]]

        return result

    def materialize(
        self,
        df: pd.DataFrame,
        feature_group_name: str,
        output_format: str = "parquet",
    ) -> Path:
        """Materialize features to storage.

        Args:
            df: DataFrame with source data.
            feature_group_name: Name of the feature group.
            output_format: Output format (parquet, csv).

        Returns:
            Path to the materialized features.
        """
        features_df = self.get_features(df, feature_group_name)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{feature_group_name}_{timestamp}.{output_format}"
        output_path = self.store_path / filename

        if output_format == "parquet":
            features_df.to_parquet(output_path, index=False)
        elif output_format == "csv":
            features_df.to_csv(output_path, index=False)
        else:
            raise ValueError(f"Unsupported format: {output_format}")

        logger.info(
            "Features materialized",
            group_name=feature_group_name,
            output_path=str(output_path),
            num_rows=len(features_df),
        )

        return output_path

    def list_feature_groups(self) -> list[dict[str, Any]]:
        """List all registered feature groups.

        Returns:
            List of feature group metadata.
        """
        return [fg.to_dict() for fg in self._feature_groups.values()]

    def get_feature_group(self, name: str) -> FeatureGroup:
        """Get a feature group by name.

        Args:
            name: Feature group name.

        Returns:
            FeatureGroup instance.

        Raises:
            KeyError: If feature group not found.
        """
        if name not in self._feature_groups:
            raise KeyError(f"Feature group '{name}' not found")
        return self._feature_groups[name]

    def clear_cache(self) -> None:
        """Clear all cached features."""
        self._cache.clear()
        logger.info("Feature cache cleared")


def create_numeric_features(
    df: pd.DataFrame,
    numeric_columns: list[str] | None = None,
) -> FeatureGroup:
    """Create standard numeric features from columns.

    Args:
        df: DataFrame with source data.
        numeric_columns: Columns to create features from. If None, all numeric columns.

    Returns:
        FeatureGroup with numeric features.
    """
    if numeric_columns is None:
        numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()

    feature_group = FeatureGroup(
        name="numeric_features",
        description="Standard numeric features",
    )

    for col in numeric_columns:
        feature_group.add_feature(
            Feature(
                name=col,
                description=f"Numeric feature from {col}",
                dtype="float64",
                source_columns=[col],
            )
        )

        feature_group.add_feature(
            Feature(
                name=f"{col}_squared",
                description=f"Squared value of {col}",
                dtype="float64",
                source_columns=[col],
                transformation=lambda df, c=col: df[c] ** 2,
            )
        )

        feature_group.add_feature(
            Feature(
                name=f"{col}_log",
                description=f"Log transform of {col}",
                dtype="float64",
                source_columns=[col],
                transformation=lambda df, c=col: np.log1p(df[c].clip(lower=0)),
            )
        )

    return feature_group


def create_interaction_features(
    df: pd.DataFrame,
    column_pairs: list[tuple[str, str]],
) -> FeatureGroup:
    """Create interaction features between column pairs.

    Args:
        df: DataFrame with source data.
        column_pairs: List of column pairs to create interactions for.

    Returns:
        FeatureGroup with interaction features.
    """
    feature_group = FeatureGroup(
        name="interaction_features",
        description="Interaction features between columns",
    )

    for col1, col2 in column_pairs:
        feature_group.add_feature(
            Feature(
                name=f"{col1}_x_{col2}",
                description=f"Product of {col1} and {col2}",
                dtype="float64",
                source_columns=[col1, col2],
                transformation=lambda df, c1=col1, c2=col2: df[c1] * df[c2],
            )
        )

        feature_group.add_feature(
            Feature(
                name=f"{col1}_div_{col2}",
                description=f"Ratio of {col1} to {col2}",
                dtype="float64",
                source_columns=[col1, col2],
                transformation=RatioTransform(col1, col2),
            )
        )

    return feature_group
