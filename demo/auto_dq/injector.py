"""
injector — Inject controlled data quality defects into synthetic data.

Used for regression testing and stakeholder demos. Applies a configurable
set of defect patterns to a clean DataFrame and returns the modified version.
"""

from __future__ import annotations

import logging
import random
from typing import Optional

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

logger = logging.getLogger("auto_dq.demo.injector")

# Defect patterns: (name, description, applies_to_types)
DEFECT_CATALOG = [
    ("null_injection", "Set values to null for a historically never-null field", "all"),
    ("blank_injection", "Set string values to blank for a historically blank-free field", "string"),
    ("zero_injection", "Set numeric values to zero for a historically never-zero field", "numeric"),
    ("sign_flip", "Flip sign of numeric values", "numeric"),
    ("extreme_value", "Set values to an extreme outlier", "numeric"),
    ("duplicate_key", "Duplicate a key row", "all"),
    ("drop_key", "Remove a key row from the current quarter", "all"),
    ("new_key", "Add a completely new institution", "all"),
    ("constant_collapse", "Set all values of a field to a single constant", "all"),
    ("value_set_violation", "Introduce an unexpected categorical value", "string"),
]


def inject_nulls(
    df: DataFrame,
    field: str,
    quarter: object,
    qtr_col: str = "quarter",
    fraction: float = 0.05,
    seed: int = 42,
) -> DataFrame:
    """Inject nulls into a field for a specific quarter."""
    return df.withColumn(
        field,
        F.when(
            (F.col(qtr_col) == F.lit(quarter)) & (F.rand(seed) < fraction),
            F.lit(None),
        ).otherwise(F.col(field)),
    )


def inject_blanks(
    df: DataFrame,
    field: str,
    quarter: object,
    qtr_col: str = "quarter",
    fraction: float = 0.05,
    seed: int = 42,
) -> DataFrame:
    """Inject blank strings into a string field for a specific quarter."""
    return df.withColumn(
        field,
        F.when(
            (F.col(qtr_col) == F.lit(quarter)) & (F.rand(seed) < fraction),
            F.lit(""),
        ).otherwise(F.col(field)),
    )


def inject_zeros(
    df: DataFrame,
    field: str,
    quarter: object,
    qtr_col: str = "quarter",
    fraction: float = 0.05,
    seed: int = 42,
) -> DataFrame:
    """Inject zeros into a numeric field for a specific quarter."""
    return df.withColumn(
        field,
        F.when(
            (F.col(qtr_col) == F.lit(quarter)) & (F.rand(seed) < fraction),
            F.lit(0).cast("double"),
        ).otherwise(F.col(field)),
    )


def inject_sign_flips(
    df: DataFrame,
    field: str,
    quarter: object,
    qtr_col: str = "quarter",
    fraction: float = 0.05,
    seed: int = 42,
) -> DataFrame:
    """Flip signs of numeric values for a specific quarter."""
    return df.withColumn(
        field,
        F.when(
            (F.col(qtr_col) == F.lit(quarter)) & (F.rand(seed) < fraction),
            -F.col(field),
        ).otherwise(F.col(field)),
    )


def inject_extreme_values(
    df: DataFrame,
    field: str,
    quarter: object,
    qtr_col: str = "quarter",
    fraction: float = 0.02,
    multiplier: float = 100.0,
    seed: int = 42,
) -> DataFrame:
    """Set a fraction of values to extreme outliers."""
    return df.withColumn(
        field,
        F.when(
            (F.col(qtr_col) == F.lit(quarter)) & (F.rand(seed) < fraction),
            F.col(field) * F.lit(multiplier),
        ).otherwise(F.col(field)),
    )


def inject_duplicate_keys(
    df: DataFrame,
    key_cols: list[str],
    quarter: object,
    qtr_col: str = "quarter",
    n_duplicates: int = 5,
    seed: int = 42,
) -> DataFrame:
    """Duplicate N random key rows within a specific quarter."""
    qtr_slice = df.filter(F.col(qtr_col) == F.lit(quarter))
    sample = qtr_slice.orderBy(F.rand(seed)).limit(n_duplicates)
    return df.unionByName(sample)


def inject_dropped_keys(
    df: DataFrame,
    key_cols: list[str],
    quarter: object,
    qtr_col: str = "quarter",
    n_drops: int = 10,
    seed: int = 42,
) -> DataFrame:
    """Remove N random keys from a specific quarter."""
    rng = random.Random(seed)
    qtr_keys = (
        df.filter(F.col(qtr_col) == F.lit(quarter))
        .select(*key_cols)
        .distinct()
        .collect()
    )
    if len(qtr_keys) <= n_drops:
        return df

    drop_indices = set(rng.sample(range(len(qtr_keys)), n_drops))
    drop_vals = [qtr_keys[i] for i in drop_indices]

    # Build filter for keys to drop.
    for dv in drop_vals:
        conditions = [
            F.col(k) == F.lit(dv[k]) for k in key_cols
        ]
        combined = conditions[0]
        for c in conditions[1:]:
            combined = combined & c
        df = df.filter(
            ~((F.col(qtr_col) == F.lit(quarter)) & combined)
        )
    return df


def inject_constant_collapse(
    df: DataFrame,
    field: str,
    quarter: object,
    qtr_col: str = "quarter",
    constant_value: object = 0,
) -> DataFrame:
    """Collapse all values of a field to a single constant for a quarter."""
    return df.withColumn(
        field,
        F.when(
            F.col(qtr_col) == F.lit(quarter),
            F.lit(constant_value),
        ).otherwise(F.col(field)),
    )


def inject_value_set_violation(
    df: DataFrame,
    field: str,
    quarter: object,
    qtr_col: str = "quarter",
    bad_value: str = "INVALID_TYPE",
    fraction: float = 0.03,
    seed: int = 42,
) -> DataFrame:
    """Introduce an unexpected categorical value into a string field."""
    return df.withColumn(
        field,
        F.when(
            (F.col(qtr_col) == F.lit(quarter)) & (F.rand(seed) < fraction),
            F.lit(bad_value),
        ).otherwise(F.col(field)),
    )


def apply_standard_defects(
    df: DataFrame,
    target_quarter: object,
    qtr_col: str = "quarter",
    key_cols: Optional[list[str]] = None,
    seed: int = 42,
) -> DataFrame:
    """
    Apply a comprehensive set of standard defects to a single quarter.

    Useful for regression testing — injects one defect per type to verify
    that the framework detects each.

    Parameters
    ----------
    df : DataFrame
        Clean synthetic data.
    target_quarter : object
        Quarter to inject defects into.
    qtr_col : str
        Quarter column name.
    key_cols : list[str] | None
        Key columns (for duplicate/drop injection). Defaults to
        ``["institution_id"]``.
    seed : int
        Random seed.

    Returns
    -------
    DataFrame
        Data with injected defects.
    """
    if key_cols is None:
        key_cols = ["institution_id"]

    logger.info("Injecting standard defects into quarter %s", target_quarter)

    # Null injection on a historically complete field.
    df = inject_nulls(df, "total_assets", target_quarter, qtr_col, 0.05, seed)

    # Blank injection on a string field.
    df = inject_blanks(df, "institution_name", target_quarter, qtr_col, 0.03, seed + 1)

    # Zero injection on a historically never-zero field.
    df = inject_zeros(df, "total_deposits", target_quarter, qtr_col, 0.04, seed + 2)

    # Sign flip on a nonnegative field.
    df = inject_sign_flips(df, "total_loans", target_quarter, qtr_col, 0.02, seed + 3)

    # Extreme value.
    df = inject_extreme_values(df, "net_income", target_quarter, qtr_col, 0.01, 1000.0, seed + 4)

    # Duplicate keys.
    df = inject_duplicate_keys(df, key_cols, target_quarter, qtr_col, 3, seed + 5)

    # Drop keys.
    df = inject_dropped_keys(df, key_cols, target_quarter, qtr_col, 5, seed + 6)

    # Constant collapse.
    df = inject_constant_collapse(df, "charge_off_rate", target_quarter, qtr_col, 0.0)

    # Value set violation.
    df = inject_value_set_violation(
        df, "charter_type", target_quarter, qtr_col, "CRYPTO_BANK", 0.02, seed + 7
    )

    logger.info("Standard defects injected")
    return df
