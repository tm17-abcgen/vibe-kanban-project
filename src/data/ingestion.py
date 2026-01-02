"""Data ingestion module for loading data from various sources."""

import hashlib
import json
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import structlog

from src.config import get_config

logger = structlog.get_logger(__name__)


class DataSource(ABC):
    """Abstract base class for data sources."""

    @abstractmethod
    def load(self) -> pd.DataFrame:
        """Load data from the source.

        Returns:
            DataFrame containing the loaded data.
        """
        pass

    @abstractmethod
    def get_metadata(self) -> dict[str, Any]:
        """Get metadata about the data source.

        Returns:
            Dictionary containing metadata.
        """
        pass


class CSVDataSource(DataSource):
    """CSV file data source."""

    def __init__(self, file_path: str | Path, **kwargs: Any) -> None:
        """Initialize CSV data source.

        Args:
            file_path: Path to the CSV file.
            **kwargs: Additional arguments passed to pd.read_csv.
        """
        self.file_path = Path(file_path)
        self.kwargs = kwargs

    def load(self) -> pd.DataFrame:
        """Load data from CSV file.

        Returns:
            DataFrame containing the loaded data.
        """
        logger.info("Loading CSV data", file_path=str(self.file_path))
        return pd.read_csv(self.file_path, **self.kwargs)

    def get_metadata(self) -> dict[str, Any]:
        """Get metadata about the CSV file.

        Returns:
            Dictionary containing file metadata.
        """
        stat = self.file_path.stat()
        return {
            "source_type": "csv",
            "file_path": str(self.file_path),
            "file_size_bytes": stat.st_size,
            "modified_time": datetime.fromtimestamp(stat.st_mtime).isoformat(),
        }


class ParquetDataSource(DataSource):
    """Parquet file data source."""

    def __init__(self, file_path: str | Path, **kwargs: Any) -> None:
        """Initialize Parquet data source.

        Args:
            file_path: Path to the Parquet file.
            **kwargs: Additional arguments passed to pd.read_parquet.
        """
        self.file_path = Path(file_path)
        self.kwargs = kwargs

    def load(self) -> pd.DataFrame:
        """Load data from Parquet file.

        Returns:
            DataFrame containing the loaded data.
        """
        logger.info("Loading Parquet data", file_path=str(self.file_path))
        return pd.read_parquet(self.file_path, **self.kwargs)

    def get_metadata(self) -> dict[str, Any]:
        """Get metadata about the Parquet file.

        Returns:
            Dictionary containing file metadata.
        """
        stat = self.file_path.stat()
        return {
            "source_type": "parquet",
            "file_path": str(self.file_path),
            "file_size_bytes": stat.st_size,
            "modified_time": datetime.fromtimestamp(stat.st_mtime).isoformat(),
        }


class JSONDataSource(DataSource):
    """JSON file data source."""

    def __init__(self, file_path: str | Path, **kwargs: Any) -> None:
        """Initialize JSON data source.

        Args:
            file_path: Path to the JSON file.
            **kwargs: Additional arguments passed to pd.read_json.
        """
        self.file_path = Path(file_path)
        self.kwargs = kwargs

    def load(self) -> pd.DataFrame:
        """Load data from JSON file.

        Returns:
            DataFrame containing the loaded data.
        """
        logger.info("Loading JSON data", file_path=str(self.file_path))
        return pd.read_json(self.file_path, **self.kwargs)

    def get_metadata(self) -> dict[str, Any]:
        """Get metadata about the JSON file.

        Returns:
            Dictionary containing file metadata.
        """
        stat = self.file_path.stat()
        return {
            "source_type": "json",
            "file_path": str(self.file_path),
            "file_size_bytes": stat.st_size,
            "modified_time": datetime.fromtimestamp(stat.st_mtime).isoformat(),
        }


class DataIngestion:
    """Data ingestion orchestrator for loading and versioning data."""

    def __init__(self) -> None:
        """Initialize DataIngestion with configuration."""
        self.config = get_config()
        self.raw_data_path = Path(self.config.data.raw_data_path)
        self.raw_data_path.mkdir(parents=True, exist_ok=True)

    def _get_data_source(self, file_path: str | Path, **kwargs: Any) -> DataSource:
        """Get appropriate data source based on file extension.

        Args:
            file_path: Path to the data file.
            **kwargs: Additional arguments for the data source.

        Returns:
            DataSource instance for the file type.

        Raises:
            ValueError: If file type is not supported.
        """
        file_path = Path(file_path)
        extension = file_path.suffix.lower()

        source_map = {
            ".csv": CSVDataSource,
            ".parquet": ParquetDataSource,
            ".json": JSONDataSource,
        }

        if extension not in source_map:
            raise ValueError(f"Unsupported file type: {extension}")

        return source_map[extension](file_path, **kwargs)

    def _compute_data_hash(self, df: pd.DataFrame) -> str:
        """Compute hash of DataFrame for versioning.

        Args:
            df: DataFrame to hash.

        Returns:
            SHA256 hash of the DataFrame.
        """
        return hashlib.sha256(pd.util.hash_pandas_object(df).values.tobytes()).hexdigest()[:16]

    def load(
        self,
        source: str | Path | DataSource,
        dataset_name: str | None = None,
        **kwargs: Any,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Load data from a source.

        Args:
            source: File path or DataSource instance.
            dataset_name: Optional name for the dataset.
            **kwargs: Additional arguments for the data source.

        Returns:
            Tuple of (DataFrame, metadata dictionary).
        """
        if isinstance(source, DataSource):
            data_source = source
        else:
            data_source = self._get_data_source(source, **kwargs)

        df = data_source.load()
        source_metadata = data_source.get_metadata()

        data_hash = self._compute_data_hash(df)

        metadata = {
            "dataset_name": dataset_name or Path(source_metadata.get("file_path", "unknown")).stem,
            "ingestion_time": datetime.now().isoformat(),
            "data_hash": data_hash,
            "num_rows": len(df),
            "num_columns": len(df.columns),
            "columns": list(df.columns),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "source": source_metadata,
        }

        logger.info(
            "Data ingestion complete",
            dataset_name=metadata["dataset_name"],
            num_rows=metadata["num_rows"],
            num_columns=metadata["num_columns"],
            data_hash=data_hash,
        )

        return df, metadata

    def save_raw(
        self,
        df: pd.DataFrame,
        dataset_name: str,
        format: str = "parquet",
    ) -> Path:
        """Save raw data to the raw data directory.

        Args:
            df: DataFrame to save.
            dataset_name: Name for the dataset.
            format: Output format (parquet, csv).

        Returns:
            Path to the saved file.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{dataset_name}_{timestamp}.{format}"
        output_path = self.raw_data_path / filename

        if format == "parquet":
            df.to_parquet(output_path, index=False)
        elif format == "csv":
            df.to_csv(output_path, index=False)
        else:
            raise ValueError(f"Unsupported format: {format}")

        logger.info("Raw data saved", output_path=str(output_path))
        return output_path

    def save_metadata(self, metadata: dict[str, Any], dataset_name: str) -> Path:
        """Save metadata to a JSON file.

        Args:
            metadata: Metadata dictionary to save.
            dataset_name: Name for the dataset.

        Returns:
            Path to the saved metadata file.
        """
        metadata_path = self.raw_data_path / f"{dataset_name}_metadata.json"

        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2, default=str)

        logger.info("Metadata saved", metadata_path=str(metadata_path))
        return metadata_path

    def list_datasets(self) -> list[dict[str, Any]]:
        """List all datasets in the raw data directory.

        Returns:
            List of dataset information dictionaries.
        """
        datasets = []

        for metadata_file in self.raw_data_path.glob("*_metadata.json"):
            with open(metadata_file) as f:
                metadata = json.load(f)
            datasets.append(metadata)

        return sorted(datasets, key=lambda x: x.get("ingestion_time", ""), reverse=True)
