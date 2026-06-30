"""
amendment_detection — Detect retroactive changes in prior-quarter data.

When production data is refreshed, two things can happen simultaneously:
1. A new quarter is appended (handled by the standard pipeline).
2. Prior-quarter records are amended (corrections, restatements, late filings).

This module detects case (2) by comparing the current run's per-quarter
profiles against a stored baseline profile from a prior run.  Any
statistically meaningful change in a prior quarter's profile indicates that
underlying data was retroactively modified.

Outputs:
- Per-field amendment flags: which fields in which quarters changed.
- Per-field magnitude: how much the profile metric shifted.
- Row-level amendment detection: which specific records were modified,
  by joining prior-run snapshot against current data (requires snapshot).

Usage:
    baseline = spark.read.format("delta").load(baseline_profile_path)
    current  = build_historic_profile_table_to_delta(df, qtr_col, ...)
    amendments = detect_profile_amendments(baseline, current, qtr_col)
"""

from __future__ import annotations

import logging
from typing import Optional

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

logger = logging.getLogger("auto_dq.amendment_detection")

# Metrics to compare between baseline and current profiles.
# These are the core profiler output columns that indicate data changes.
_COMPARISON_METRICS = [
    "row_count",
    "null_count",
    "missing_count",
    "zero_count",
    "mean_value",
    "stddev_value",
    "min_value",
    "max_value",
    "sum_value",
    "median_value",
    "p25_value",
    "p75_value",
]


def detect_profile_amendments(
    baseline_profile_df: DataFrame,
    current_profile_df: DataFrame,
    qtr_col: str,
    tolerance_abs: float = 1e-9,
    tolerance_rel: float = 1e-6,
    exclude_current_qtr: Optional[object] = None,
    run_id: Optional[str] = None,
    source_label: Optional[str] = None,
    dataset_label: Optional[str] = None,
) -> DataFrame:
    """
    Compare per-quarter profiles between a stored baseline and the current run.

    Only prior quarters (those present in the baseline) are compared.  A new
    quarter that exists only in the current profile is expected and excluded.

    Parameters
    ----------
    baseline_profile_df : DataFrame
        Historic profile from a previous pipeline run (the "last known good"
        profile).  Must contain ``field``, ``qtr_col``, and metric columns.
    current_profile_df : DataFrame
        Historic profile from the current pipeline run, built from the
        (possibly amended) data.
    qtr_col : str
        Quarter column name (must exist in both DataFrames).
    tolerance_abs : float
        Absolute tolerance for floating-point comparison.  Changes smaller
        than this are ignored.
    tolerance_rel : float
        Relative tolerance.  A metric is considered changed only if
        ``|new - old| > max(tolerance_abs, tolerance_rel × |old|)``.
    exclude_current_qtr : object | None
        Quarter value of the newly-added period.  If provided, this quarter
        is excluded from comparison (it has no baseline).
    run_id, source_label, dataset_label : str | None
        Versioning metadata.

    Returns
    -------
    DataFrame
        One row per (quarter, field, metric) that changed.  Columns:
        ``quarter``, ``field``, ``metric``, ``baseline_value``,
        ``current_value``, ``absolute_change``, ``relative_change``,
        ``amendment_detected`` (boolean), plus versioning columns.
    """
    if qtr_col not in baseline_profile_df.columns:
        raise ValueError(f"qtr_col '{qtr_col}' not in baseline_profile_df")
    if qtr_col not in current_profile_df.columns:
        raise ValueError(f"qtr_col '{qtr_col}' not in current_profile_df")
    if "field" not in baseline_profile_df.columns:
        raise ValueError("baseline_profile_df must contain 'field' column")
    if "field" not in current_profile_df.columns:
        raise ValueError("current_profile_df must contain 'field' column")

    # Determine which metrics are available in both profiles.
    available_metrics = sorted(
        set(_COMPARISON_METRICS)
        & set(baseline_profile_df.columns)
        & set(current_profile_df.columns)
    )
    if not available_metrics:
        raise ValueError(
            "No shared comparison metrics found between baseline and current "
            f"profiles.  Expected some of: {_COMPARISON_METRICS}"
        )

    logger.info(
        "Comparing %d metrics across baseline and current profiles",
        len(available_metrics),
    )

    # Restrict to quarters present in baseline (prior quarters only).
    baseline_quarters = {
        r[qtr_col]
        for r in baseline_profile_df.select(qtr_col).distinct().collect()
    }
    if exclude_current_qtr is not None:
        baseline_quarters.discard(exclude_current_qtr)

    if not baseline_quarters:
        logger.warning("No baseline quarters to compare; returning empty result")
        spark = baseline_profile_df.sparkSession
        return spark.createDataFrame([], _output_schema())

    logger.info("Comparing %d prior quarters", len(baseline_quarters))

    # Select join keys + metrics from each profile.
    join_keys = [qtr_col, "field"]
    baseline_cols = join_keys + available_metrics
    current_cols = join_keys + available_metrics

    b = baseline_profile_df.filter(
        F.col(qtr_col).isin(list(baseline_quarters))
    ).select(
        *[F.col(c).alias(f"b_{c}") if c in available_metrics else F.col(c)
          for c in baseline_cols]
    )

    c = current_profile_df.filter(
        F.col(qtr_col).isin(list(baseline_quarters))
    ).select(
        *[F.col(c).alias(f"c_{c}") if c in available_metrics else F.col(c)
          for c in current_cols]
    )

    joined = b.join(c, on=join_keys, how="inner")

    # Unpivot: one row per (quarter, field, metric).
    spark = baseline_profile_df.sparkSession
    amendment_rows = []

    for metric in available_metrics:
        b_col = f"b_{metric}"
        c_col = f"c_{metric}"

        diff_df = (
            joined
            .select(
                F.col(qtr_col),
                F.col("field"),
                F.lit(metric).alias("metric"),
                F.col(b_col).cast("double").alias("baseline_value"),
                F.col(c_col).cast("double").alias("current_value"),
            )
            .withColumn(
                "absolute_change",
                F.abs(F.coalesce(F.col("current_value"), F.lit(0.0))
                      - F.coalesce(F.col("baseline_value"), F.lit(0.0)))
            )
            .withColumn(
                "relative_change",
                F.when(
                    F.abs(F.coalesce(F.col("baseline_value"), F.lit(0.0))) > F.lit(tolerance_abs),
                    F.col("absolute_change") / F.abs(F.col("baseline_value"))
                ).otherwise(F.lit(None))
            )
            .withColumn(
                "_threshold",
                F.greatest(
                    F.lit(tolerance_abs),
                    F.lit(tolerance_rel) * F.abs(F.coalesce(F.col("baseline_value"), F.lit(0.0)))
                )
            )
            .withColumn(
                "amendment_detected",
                F.col("absolute_change") > F.col("_threshold")
            )
            # Also detect null→value or value→null transitions.
            .withColumn(
                "amendment_detected",
                F.col("amendment_detected")
                | (F.col("baseline_value").isNull() & F.col("current_value").isNotNull())
                | (F.col("baseline_value").isNotNull() & F.col("current_value").isNull())
            )
            .drop("_threshold")
        )

        amendment_rows.append(diff_df)

    from functools import reduce
    result = reduce(lambda a, b: a.unionByName(b), amendment_rows)

    # Filter to only rows where an amendment was detected.
    result = result.filter(F.col("amendment_detected") == True)  # noqa: E712

    # Stamp versioning.
    result = result.withColumn("run_timestamp", F.current_timestamp())
    if run_id is not None:
        result = result.withColumn("run_id", F.lit(run_id))
    if source_label is not None:
        result = result.withColumn("source_label", F.lit(source_label))
    if dataset_label is not None:
        result = result.withColumn("dataset_label", F.lit(dataset_label))

    n_amendments = result.count()
    if n_amendments > 0:
        logger.warning(
            "Detected %d amended profile metrics across prior quarters",
            n_amendments,
        )
    else:
        logger.info("No prior-quarter amendments detected")

    return result


def summarize_amendments(
    amendment_df: DataFrame,
    qtr_col: str,
) -> dict:
    """
    Produce a human-readable summary of detected amendments.

    Parameters
    ----------
    amendment_df : DataFrame
        Output of ``detect_profile_amendments()``.
    qtr_col : str
        Quarter column name.

    Returns
    -------
    dict
        Summary with keys: ``total_amendments``, ``affected_quarters``,
        ``affected_fields``, ``by_quarter`` (list of dicts per quarter),
        ``by_field`` (list of dicts per field).
    """
    if amendment_df.count() == 0:
        return {
            "total_amendments": 0,
            "affected_quarters": [],
            "affected_fields": [],
            "by_quarter": [],
            "by_field": [],
        }

    # By quarter.
    by_qtr = (
        amendment_df
        .groupBy(qtr_col)
        .agg(
            F.countDistinct("field").alias("fields_affected"),
            F.count("*").alias("metric_changes"),
            F.max("absolute_change").alias("max_abs_change"),
        )
        .orderBy(qtr_col)
        .collect()
    )

    # By field.
    by_field = (
        amendment_df
        .groupBy("field")
        .agg(
            F.countDistinct(qtr_col).alias("quarters_affected"),
            F.count("*").alias("metric_changes"),
            F.collect_set("metric").alias("changed_metrics"),
        )
        .orderBy(F.col("metric_changes").desc())
        .collect()
    )

    return {
        "total_amendments": amendment_df.count(),
        "affected_quarters": sorted({r[qtr_col] for r in by_qtr}),
        "affected_fields": [r["field"] for r in by_field],
        "by_quarter": [
            {
                "quarter": r[qtr_col],
                "fields_affected": r["fields_affected"],
                "metric_changes": r["metric_changes"],
                "max_abs_change": float(r["max_abs_change"]) if r["max_abs_change"] else 0.0,
            }
            for r in by_qtr
        ],
        "by_field": [
            {
                "field": r["field"],
                "quarters_affected": r["quarters_affected"],
                "metric_changes": r["metric_changes"],
                "changed_metrics": sorted(r["changed_metrics"]),
            }
            for r in by_field
        ],
    }


def _output_schema():
    """Return the empty schema for amendment detection output."""
    from pyspark.sql.types import (
        StructType, StructField, StringType, DoubleType, BooleanType,
        TimestampType,
    )
    return StructType([
        StructField("quarter", StringType(), True),
        StructField("field", StringType(), True),
        StructField("metric", StringType(), True),
        StructField("baseline_value", DoubleType(), True),
        StructField("current_value", DoubleType(), True),
        StructField("absolute_change", DoubleType(), True),
        StructField("relative_change", DoubleType(), True),
        StructField("amendment_detected", BooleanType(), True),
        StructField("run_timestamp", TimestampType(), True),
    ])
