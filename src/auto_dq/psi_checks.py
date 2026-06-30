"""
psi_checks — Population Stability Index (PSI) per column.

Compares the distribution of numeric columns between a baseline (historical)
and current quarter using percentile-based binning. PSI < 0.10 indicates
stable distributions; 0.10–0.25 is moderate shift; > 0.25 is significant drift.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

logger = logging.getLogger("auto_dq.psi_checks")


def compute_psi_per_column(
    baseline_df: DataFrame,
    current_df: DataFrame,
    numeric_fields: Optional[list[str]] = None,
    n_bins: int = 10,
    psi_warn_threshold: float = 0.10,
    psi_fail_threshold: float = 0.25,
    min_baseline_count: int = 100,
    epsilon: float = 1e-6,
    include_passed: bool = False,
    current_qtr: Optional[object] = None,
    run_id: Optional[str] = None,
    source_label: Optional[str] = None,
    dataset_label: Optional[str] = None,
) -> DataFrame:
    """
    Compute PSI for each numeric column between baseline and current data.

    Uses percentile-based binning derived from the baseline distribution.
    Each column is independently binned and scored.

    Parameters
    ----------
    baseline_df : DataFrame
        Historical / baseline data (e.g., prior quarter or aggregate history).
    current_df : DataFrame
        Current quarter data to evaluate.
    numeric_fields : list[str] | None
        Columns to compute PSI for. If None, all shared numeric columns are used.
    n_bins : int
        Number of quantile bins (default 10 = decile binning).
    psi_warn_threshold : float
        PSI value at or above which a WARN is raised (default 0.10).
    psi_fail_threshold : float
        PSI value at or above which status escalates to WARN with
        higher urgency note (default 0.25). Not gate-blocking by default.
    min_baseline_count : int
        Minimum non-null baseline values required per column to compute PSI.
    epsilon : float
        Small constant added to bin proportions to avoid log(0).
    current_qtr : object | None
        Quarter identifier.
    run_id, source_label, dataset_label : str | None
        Versioning columns.

    Returns
    -------
    DataFrame
        One row per field with columns: field, psi_value, n_bins, severity,
        status, bin_detail, message.
    """
    from pyspark.sql.types import NumericType

    spark = baseline_df.sparkSession
    run_ts = datetime.utcnow()

    # Identify shared numeric columns.
    baseline_schema = {f.name: f.dataType for f in baseline_df.schema.fields}
    current_schema = {f.name: f.dataType for f in current_df.schema.fields}

    shared_numeric = [
        c
        for c in baseline_schema
        if c in current_schema
        and isinstance(baseline_schema[c], NumericType)
        and isinstance(current_schema[c], NumericType)
    ]

    if numeric_fields is not None:
        missing = [c for c in numeric_fields if c not in shared_numeric]
        if missing:
            logger.warning(
                "Requested PSI fields not shared/numeric: %s", missing
            )
        shared_numeric = [c for c in numeric_fields if c in shared_numeric]

    if not shared_numeric:
        logger.info("No shared numeric columns for PSI computation")
        return spark.createDataFrame(
            [],
            "field string, psi_value double, n_bins int, "
            "severity string, status string, bin_detail string, message string",
        )

    logger.info("Computing PSI for %d columns with %d bins", len(shared_numeric), n_bins)

    quantile_fractions = [i / n_bins for i in range(1, n_bins)]
    result_rows: list[tuple] = []

    for col_name in shared_numeric:
        # Get non-null baseline values.
        baseline_col = baseline_df.select(
            F.col(col_name).cast("double").alias("val")
        ).filter(F.col("val").isNotNull())

        baseline_count = baseline_col.count()
        if baseline_count < min_baseline_count:
            result_rows.append((
                col_name,
                None,
                n_bins,
                "SKIP",
                "SKIP",
                None,
                f"Insufficient baseline data ({baseline_count} < {min_baseline_count})",
            ))
            continue

        # Compute quantile boundaries from baseline.
        boundaries = baseline_col.approxQuantile(
            "val", quantile_fractions, 0.01
        )

        # Deduplicate and sort boundaries.
        boundaries = sorted(set(boundaries))
        if not boundaries:
            result_rows.append((
                col_name,
                None,
                n_bins,
                "SKIP",
                "SKIP",
                None,
                "Could not derive meaningful bin boundaries (constant column?)",
            ))
            continue

        # Build bin assignment expression.
        actual_bins = len(boundaries) + 1

        def _assign_bin(value_col, bounds):
            expr = F.when(value_col < bounds[0], F.lit(0))
            for i in range(1, len(bounds)):
                expr = expr.when(value_col < bounds[i], F.lit(i))
            return expr.otherwise(F.lit(len(bounds)))

        # Compute bin proportions for baseline.
        baseline_binned = baseline_col.withColumn(
            "bin_id", _assign_bin(F.col("val"), boundaries)
        )
        baseline_bin_counts = {
            r["bin_id"]: r["cnt"]
            for r in baseline_binned.groupBy("bin_id")
            .agg(F.count("*").alias("cnt"))
            .collect()
        }

        # Compute bin proportions for current.
        current_col = current_df.select(
            F.col(col_name).cast("double").alias("val")
        ).filter(F.col("val").isNotNull())

        current_count = current_col.count()
        if current_count == 0:
            result_rows.append((
                col_name,
                None,
                n_bins,
                "SKIP",
                "SKIP",
                None,
                "No non-null values in current data",
            ))
            continue

        current_binned = current_col.withColumn(
            "bin_id", _assign_bin(F.col("val"), boundaries)
        )
        current_bin_counts = {
            r["bin_id"]: r["cnt"]
            for r in current_binned.groupBy("bin_id")
            .agg(F.count("*").alias("cnt"))
            .collect()
        }

        # Calculate PSI.
        psi = 0.0
        bin_details = []
        all_bins = sorted(
            set(baseline_bin_counts.keys()) | set(current_bin_counts.keys())
        )

        for b in all_bins:
            b_pct = (baseline_bin_counts.get(b, 0) / baseline_count) + epsilon
            c_pct = (current_bin_counts.get(b, 0) / current_count) + epsilon
            import math

            psi_component = (c_pct - b_pct) * math.log(c_pct / b_pct)
            psi += psi_component
            bin_details.append(
                f"bin{b}:base={b_pct:.4f},curr={c_pct:.4f},psi={psi_component:.4f}"
            )

        # Determine severity.
        if psi >= psi_fail_threshold:
            severity = "WARN"
            status = "WARN"
            msg = (
                f"PSI = {psi:.4f} (significant drift, threshold={psi_fail_threshold})"
            )
        elif psi >= psi_warn_threshold:
            severity = "WARN"
            status = "WARN"
            msg = (
                f"PSI = {psi:.4f} (moderate shift, threshold={psi_warn_threshold})"
            )
        else:
            severity = "PASS"
            status = "PASS"
            msg = f"PSI = {psi:.4f} (stable)"

        result_rows.append((
            col_name,
            round(psi, 6),
            actual_bins,
            severity,
            status,
            "; ".join(bin_details),
            msg,
        ))

    result = spark.createDataFrame(
        result_rows,
        "field string, psi_value double, n_bins int, "
        "severity string, status string, bin_detail string, message string",
    )

    # Add rule metadata columns for audit compatibility.
    result = (
        result.withColumn("rule_name", F.lit("psi_drift"))
        .withColumn("rule_class", F.lit("distribution_drift"))
        .withColumn("tier", F.lit("distribution"))
        .withColumn("run_timestamp", F.lit(run_ts).cast("timestamp"))
    )

    if current_qtr is not None:
        result = result.withColumn("qtr", F.lit(current_qtr))
    if run_id is not None:
        result = result.withColumn("run_id", F.lit(run_id))
    if source_label is not None:
        result = result.withColumn("source_label", F.lit(source_label))
    if dataset_label is not None:
        result = result.withColumn("dataset_label", F.lit(dataset_label))

    if not include_passed:
        result = result.filter(F.col("status") != "PASS")

    logger.info("PSI computed for %d columns", len(shared_numeric))
    return result
