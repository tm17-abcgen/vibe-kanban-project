"""Data validation module using Great Expectations concepts."""

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import structlog

from src.config import get_config

logger = structlog.get_logger(__name__)


class ValidationSeverity(Enum):
    """Severity levels for validation results."""

    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class ValidationResult:
    """Result of a single validation check."""

    check_name: str
    success: bool
    message: str
    severity: ValidationSeverity = ValidationSeverity.ERROR
    details: dict[str, Any] = field(default_factory=dict)
    column: str | None = None


@dataclass
class ValidationReport:
    """Complete validation report for a dataset."""

    dataset_name: str
    validation_time: str
    total_checks: int
    passed_checks: int
    failed_checks: int
    results: list[ValidationResult]
    overall_success: bool

    def to_dict(self) -> dict[str, Any]:
        """Convert report to dictionary.

        Returns:
            Dictionary representation of the report.
        """
        return {
            "dataset_name": self.dataset_name,
            "validation_time": self.validation_time,
            "total_checks": self.total_checks,
            "passed_checks": self.passed_checks,
            "failed_checks": self.failed_checks,
            "overall_success": self.overall_success,
            "results": [
                {
                    "check_name": r.check_name,
                    "success": r.success,
                    "message": r.message,
                    "severity": r.severity.value,
                    "details": r.details,
                    "column": r.column,
                }
                for r in self.results
            ],
        }


class DataExpectation(ABC):
    """Abstract base class for data expectations."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the name of the expectation."""
        pass

    @abstractmethod
    def validate(self, df: pd.DataFrame) -> list[ValidationResult]:
        """Validate the dataframe against this expectation.

        Args:
            df: DataFrame to validate.

        Returns:
            List of validation results.
        """
        pass


class ExpectColumnToExist(DataExpectation):
    """Expect a column to exist in the dataframe."""

    def __init__(self, column: str) -> None:
        """Initialize expectation.

        Args:
            column: Column name that should exist.
        """
        self.column = column

    @property
    def name(self) -> str:
        return f"expect_column_to_exist_{self.column}"

    def validate(self, df: pd.DataFrame) -> list[ValidationResult]:
        success = self.column in df.columns
        return [
            ValidationResult(
                check_name=self.name,
                success=success,
                message=f"Column '{self.column}' {'exists' if success else 'does not exist'}",
                column=self.column,
            )
        ]


class ExpectColumnValuesToNotBeNull(DataExpectation):
    """Expect column values to not contain nulls."""

    def __init__(self, column: str, mostly: float = 1.0) -> None:
        """Initialize expectation.

        Args:
            column: Column to check.
            mostly: Minimum proportion of non-null values (0.0 to 1.0).
        """
        self.column = column
        self.mostly = mostly

    @property
    def name(self) -> str:
        return f"expect_column_values_to_not_be_null_{self.column}"

    def validate(self, df: pd.DataFrame) -> list[ValidationResult]:
        if self.column not in df.columns:
            return [
                ValidationResult(
                    check_name=self.name,
                    success=False,
                    message=f"Column '{self.column}' does not exist",
                    column=self.column,
                )
            ]

        null_count = df[self.column].isnull().sum()
        total_count = len(df)
        non_null_ratio = (total_count - null_count) / total_count if total_count > 0 else 1.0
        success = non_null_ratio >= self.mostly

        return [
            ValidationResult(
                check_name=self.name,
                success=success,
                message=f"Column '{self.column}' has {non_null_ratio:.2%} non-null values (required: {self.mostly:.2%})",
                column=self.column,
                details={"null_count": int(null_count), "total_count": total_count, "non_null_ratio": non_null_ratio},
            )
        ]


class ExpectColumnValuesToBeInSet(DataExpectation):
    """Expect column values to be in a given set."""

    def __init__(self, column: str, value_set: set[Any], mostly: float = 1.0) -> None:
        """Initialize expectation.

        Args:
            column: Column to check.
            value_set: Set of allowed values.
            mostly: Minimum proportion of values in set.
        """
        self.column = column
        self.value_set = value_set
        self.mostly = mostly

    @property
    def name(self) -> str:
        return f"expect_column_values_to_be_in_set_{self.column}"

    def validate(self, df: pd.DataFrame) -> list[ValidationResult]:
        if self.column not in df.columns:
            return [
                ValidationResult(
                    check_name=self.name,
                    success=False,
                    message=f"Column '{self.column}' does not exist",
                    column=self.column,
                )
            ]

        in_set = df[self.column].isin(self.value_set)
        valid_ratio = in_set.sum() / len(df) if len(df) > 0 else 1.0
        success = valid_ratio >= self.mostly

        unexpected_values = set(df[self.column][~in_set].dropna().unique())

        return [
            ValidationResult(
                check_name=self.name,
                success=success,
                message=f"Column '{self.column}' has {valid_ratio:.2%} values in set (required: {self.mostly:.2%})",
                column=self.column,
                details={"valid_ratio": valid_ratio, "unexpected_values": list(unexpected_values)[:10]},
            )
        ]


class ExpectColumnValuesToBeBetween(DataExpectation):
    """Expect column values to be between min and max."""

    def __init__(
        self,
        column: str,
        min_value: float | None = None,
        max_value: float | None = None,
        mostly: float = 1.0,
    ) -> None:
        """Initialize expectation.

        Args:
            column: Column to check.
            min_value: Minimum allowed value (inclusive).
            max_value: Maximum allowed value (inclusive).
            mostly: Minimum proportion of values in range.
        """
        self.column = column
        self.min_value = min_value
        self.max_value = max_value
        self.mostly = mostly

    @property
    def name(self) -> str:
        return f"expect_column_values_to_be_between_{self.column}"

    def validate(self, df: pd.DataFrame) -> list[ValidationResult]:
        if self.column not in df.columns:
            return [
                ValidationResult(
                    check_name=self.name,
                    success=False,
                    message=f"Column '{self.column}' does not exist",
                    column=self.column,
                )
            ]

        values = df[self.column].dropna()

        in_range = pd.Series(True, index=values.index)
        if self.min_value is not None:
            in_range &= values >= self.min_value
        if self.max_value is not None:
            in_range &= values <= self.max_value

        valid_ratio = in_range.sum() / len(values) if len(values) > 0 else 1.0
        success = valid_ratio >= self.mostly

        return [
            ValidationResult(
                check_name=self.name,
                success=success,
                message=f"Column '{self.column}' has {valid_ratio:.2%} values in range [{self.min_value}, {self.max_value}]",
                column=self.column,
                details={
                    "valid_ratio": valid_ratio,
                    "min_value": self.min_value,
                    "max_value": self.max_value,
                    "actual_min": float(values.min()) if len(values) > 0 else None,
                    "actual_max": float(values.max()) if len(values) > 0 else None,
                },
            )
        ]


class ExpectColumnValuesToBeUnique(DataExpectation):
    """Expect column values to be unique."""

    def __init__(self, column: str, mostly: float = 1.0) -> None:
        """Initialize expectation.

        Args:
            column: Column to check.
            mostly: Minimum proportion of unique values.
        """
        self.column = column
        self.mostly = mostly

    @property
    def name(self) -> str:
        return f"expect_column_values_to_be_unique_{self.column}"

    def validate(self, df: pd.DataFrame) -> list[ValidationResult]:
        if self.column not in df.columns:
            return [
                ValidationResult(
                    check_name=self.name,
                    success=False,
                    message=f"Column '{self.column}' does not exist",
                    column=self.column,
                )
            ]

        unique_count = df[self.column].nunique()
        total_count = len(df)
        unique_ratio = unique_count / total_count if total_count > 0 else 1.0
        success = unique_ratio >= self.mostly

        return [
            ValidationResult(
                check_name=self.name,
                success=success,
                message=f"Column '{self.column}' has {unique_ratio:.2%} unique values (required: {self.mostly:.2%})",
                column=self.column,
                details={"unique_count": unique_count, "total_count": total_count},
            )
        ]


class ExpectTableRowCountToBeBetween(DataExpectation):
    """Expect table row count to be between min and max."""

    def __init__(self, min_value: int | None = None, max_value: int | None = None) -> None:
        """Initialize expectation.

        Args:
            min_value: Minimum row count.
            max_value: Maximum row count.
        """
        self.min_value = min_value
        self.max_value = max_value

    @property
    def name(self) -> str:
        return "expect_table_row_count_to_be_between"

    def validate(self, df: pd.DataFrame) -> list[ValidationResult]:
        row_count = len(df)

        success = True
        if self.min_value is not None and row_count < self.min_value:
            success = False
        if self.max_value is not None and row_count > self.max_value:
            success = False

        return [
            ValidationResult(
                check_name=self.name,
                success=success,
                message=f"Table has {row_count} rows (expected: [{self.min_value}, {self.max_value}])",
                details={"row_count": row_count, "min_value": self.min_value, "max_value": self.max_value},
            )
        ]


class ExpectColumnMeanToBeBetween(DataExpectation):
    """Expect column mean to be between min and max."""

    def __init__(
        self,
        column: str,
        min_value: float | None = None,
        max_value: float | None = None,
    ) -> None:
        """Initialize expectation.

        Args:
            column: Column to check.
            min_value: Minimum mean value.
            max_value: Maximum mean value.
        """
        self.column = column
        self.min_value = min_value
        self.max_value = max_value

    @property
    def name(self) -> str:
        return f"expect_column_mean_to_be_between_{self.column}"

    def validate(self, df: pd.DataFrame) -> list[ValidationResult]:
        if self.column not in df.columns:
            return [
                ValidationResult(
                    check_name=self.name,
                    success=False,
                    message=f"Column '{self.column}' does not exist",
                    column=self.column,
                )
            ]

        mean_value = df[self.column].mean()

        success = True
        if self.min_value is not None and mean_value < self.min_value:
            success = False
        if self.max_value is not None and mean_value > self.max_value:
            success = False

        return [
            ValidationResult(
                check_name=self.name,
                success=success,
                message=f"Column '{self.column}' mean is {mean_value:.4f} (expected: [{self.min_value}, {self.max_value}])",
                column=self.column,
                details={"mean": float(mean_value), "min_value": self.min_value, "max_value": self.max_value},
            )
        ]


class DataValidator:
    """Data validation orchestrator."""

    def __init__(self) -> None:
        """Initialize DataValidator with configuration."""
        self.config = get_config()
        self.validation_results_path = Path(self.config.data.validation_results_path)
        self.validation_results_path.mkdir(parents=True, exist_ok=True)
        self._expectations: list[DataExpectation] = []

    def add_expectation(self, expectation: DataExpectation) -> "DataValidator":
        """Add an expectation to the validator.

        Args:
            expectation: DataExpectation instance to add.

        Returns:
            Self for method chaining.
        """
        self._expectations.append(expectation)
        return self

    def validate(self, df: pd.DataFrame, dataset_name: str = "dataset") -> ValidationReport:
        """Validate a dataframe against all expectations.

        Args:
            df: DataFrame to validate.
            dataset_name: Name of the dataset for reporting.

        Returns:
            ValidationReport with all results.

        Raises:
            ValueError: If validation fails and fail_on_error is True.
        """
        logger.info("Starting data validation", dataset_name=dataset_name, num_expectations=len(self._expectations))

        all_results: list[ValidationResult] = []
        for expectation in self._expectations:
            results = expectation.validate(df)
            all_results.extend(results)

        passed_checks = sum(1 for r in all_results if r.success)
        failed_checks = len(all_results) - passed_checks
        overall_success = failed_checks == 0

        report = ValidationReport(
            dataset_name=dataset_name,
            validation_time=datetime.now().isoformat(),
            total_checks=len(all_results),
            passed_checks=passed_checks,
            failed_checks=failed_checks,
            results=all_results,
            overall_success=overall_success,
        )

        logger.info(
            "Validation complete",
            dataset_name=dataset_name,
            total_checks=len(all_results),
            passed=passed_checks,
            failed=failed_checks,
            success=overall_success,
        )

        if not overall_success and self.config.validation.fail_on_error:
            failed_messages = [r.message for r in all_results if not r.success]
            raise ValueError(f"Data validation failed: {failed_messages}")

        return report

    def save_report(self, report: ValidationReport) -> Path:
        """Save validation report to file.

        Args:
            report: ValidationReport to save.

        Returns:
            Path to the saved report.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{report.dataset_name}_validation_{timestamp}.json"
        output_path = self.validation_results_path / filename

        with open(output_path, "w") as f:
            json.dump(report.to_dict(), f, indent=2)

        logger.info("Validation report saved", output_path=str(output_path))
        return output_path

    def create_schema_expectations(self, df: pd.DataFrame) -> "DataValidator":
        """Automatically create expectations from dataframe schema.

        Args:
            df: DataFrame to create expectations from.

        Returns:
            Self for method chaining.
        """
        for column in df.columns:
            self.add_expectation(ExpectColumnToExist(column))
            self.add_expectation(ExpectColumnValuesToNotBeNull(column, mostly=0.95))

            if pd.api.types.is_numeric_dtype(df[column]):
                min_val = float(df[column].min())
                max_val = float(df[column].max())
                margin = (max_val - min_val) * 0.1
                self.add_expectation(
                    ExpectColumnValuesToBeBetween(
                        column,
                        min_value=min_val - margin,
                        max_value=max_val + margin,
                        mostly=0.99,
                    )
                )

        return self


def create_default_validator() -> DataValidator:
    """Create a default data validator.

    Returns:
        DataValidator with common expectations.
    """
    validator = DataValidator()
    validator.add_expectation(ExpectTableRowCountToBeBetween(min_value=1))
    return validator
