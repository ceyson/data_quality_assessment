"""
summary — Scoring summary and key completeness reporting.

Aggregates column-level and row-level audit results into actionable
summary DataFrames. Provides key completeness analysis reporting
quarter coverage, missing/new/sparse institution IDs.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

logger = logging.getLogger("auto_dq.summary")


# ── Current Run Summary ────────────────────────────────────────────────

def build_run_summary(
    column_audit_df: Optional[DataFrame] = None,
    row_audit_df: Optional[DataFrame] = None,
    psi_audit_df: Optional[DataFrame] = None,
    ml_audit_df: Optional[DataFrame] = None,
    current_qtr: Optional[object] = None,
    run_id: Optional[str] = None,
    source_label: Optional[str] = None,
    dataset_label: Optional[str] = None,
) -> DataFrame:
    """
    Build a top-level run summary aggregating counts by status and severity
    across all tiers.

    Parameters
    ----------
    column_audit_df : DataFrame | None
        Output of ``run_aggregate_profile_checks()``.
    row_audit_df : DataFrame | None
        Output of ``run_row_level_checks()``.
    psi_audit_df : DataFrame | None
        Output of ``compute_psi_per_column()``.
    ml_audit_df : DataFrame | None
        Output of ``score_with_isolation_forest()``.
    current_qtr : object | None
        Quarter identifier.
    run_id, source_label, dataset_label : str | None
        Versioning columns.

    Returns
    -------
    DataFrame
        Summary with columns: tier, total_checks, fail_count, warn_count,
        info_count, pass_count, skip_count, disabled_count.
    """
    audit_inputs = []
    if column_audit_df is not None:
        audit_inputs.append(("column", column_audit_df))
    if row_audit_df is not None:
        audit_inputs.append(("row", row_audit_df))
    if psi_audit_df is not None:
        audit_inputs.append(("psi", psi_audit_df))
    if ml_audit_df is not None:
        audit_inputs.append(("ml", ml_audit_df))

    if not audit_inputs:
        raise ValueError("At least one audit DataFrame must be provided.")

    spark = audit_inputs[0][1].sparkSession
    run_ts = datetime.utcnow()

    tier_dfs = []
    for tier_label, adf in audit_inputs:
        # Normalize: ensure status column exists.
        if "status" not in adf.columns:
            continue

        tier_summary = adf.groupBy(F.lit(tier_label).alias("tier")).agg(
            F.count("*").alias("total_checks"),
            F.sum(F.when(F.col("status") == "FAIL", 1).otherwise(0))
            .cast("long")
            .alias("fail_count"),
            F.sum(F.when(F.col("status") == "WARN", 1).otherwise(0))
            .cast("long")
            .alias("warn_count"),
            F.sum(F.when(F.col("status") == "INFO", 1).otherwise(0))
            .cast("long")
            .alias("info_count"),
            F.sum(F.when(F.col("status") == "PASS", 1).otherwise(0))
            .cast("long")
            .alias("pass_count"),
            F.sum(F.when(F.col("status") == "SKIP", 1).otherwise(0))
            .cast("long")
            .alias("skip_count"),
            F.sum(F.when(F.col("status") == "DISABLED", 1).otherwise(0))
            .cast("long")
            .alias("disabled_count"),
        )
        tier_dfs.append(tier_summary)

    if not tier_dfs:
        raise ValueError("No valid audit DataFrames with 'status' column found.")

    result = tier_dfs[0]
    for other in tier_dfs[1:]:
        result = result.unionByName(other)

    # Stamp metadata.
    result = result.withColumn(
        "run_timestamp", F.lit(run_ts).cast("timestamp")
    )
    if current_qtr is not None:
        result = result.withColumn("qtr", F.lit(current_qtr))
    if run_id is not None:
        result = result.withColumn("run_id", F.lit(run_id))
    if source_label is not None:
        result = result.withColumn("source_label", F.lit(source_label))
    if dataset_label is not None:
        result = result.withColumn("dataset_label", F.lit(dataset_label))

    logger.info("Run summary built across %d tiers", len(tier_dfs))
    return result


# ── Column Health Summary ──────────────────────────────────────────────

def build_column_health_summary(
    column_audit_df: DataFrame,
    current_qtr: Optional[object] = None,
) -> DataFrame:
    """
    Summarize column-level check results into a per-field health report.

    Parameters
    ----------
    column_audit_df : DataFrame
        Output of ``run_aggregate_profile_checks()``.
    current_qtr : object | None
        Quarter identifier.

    Returns
    -------
    DataFrame
        One row per field with fail/warn/info counts and worst status.
    """
    if "field" not in column_audit_df.columns or "status" not in column_audit_df.columns:
        raise ValueError("column_audit_df must have 'field' and 'status' columns")

    result = column_audit_df.groupBy("field").agg(
        F.count("*").alias("total_rules"),
        F.sum(F.when(F.col("status") == "FAIL", 1).otherwise(0))
        .cast("long")
        .alias("fail_count"),
        F.sum(F.when(F.col("status") == "WARN", 1).otherwise(0))
        .cast("long")
        .alias("warn_count"),
        F.sum(F.when(F.col("status") == "INFO", 1).otherwise(0))
        .cast("long")
        .alias("info_count"),
        F.sum(F.when(F.col("status") == "PASS", 1).otherwise(0))
        .cast("long")
        .alias("pass_count"),
        F.collect_set(
            F.when(F.col("status").isin("FAIL", "WARN", "INFO"), F.col("rule_name"))
        ).alias("triggered_rules"),
    ).withColumn(
        "worst_status",
        F.when(F.col("fail_count") > 0, F.lit("FAIL"))
        .when(F.col("warn_count") > 0, F.lit("WARN"))
        .when(F.col("info_count") > 0, F.lit("INFO"))
        .otherwise(F.lit("PASS")),
    ).orderBy(
        F.desc("fail_count"), F.desc("warn_count"), "field"
    )

    if current_qtr is not None:
        result = result.withColumn("qtr", F.lit(current_qtr))

    return result


# ── Historical Context Panel ──────────────────────────────────────────

def build_historical_context(
    audit_history_df: DataFrame,
    qtr_col: str = "qtr",
    n_recent_quarters: int = 8,
) -> DataFrame:
    """
    Summarize historical audit results per quarter for trend display.

    Parameters
    ----------
    audit_history_df : DataFrame
        Accumulated audit table (append-mode Delta) with ``qtr`` and ``status``.
    qtr_col : str
        Quarter column name in the audit table.
    n_recent_quarters : int
        Number of most recent quarters to include.

    Returns
    -------
    DataFrame
        One row per quarter with status counts and trend data.
    """
    if qtr_col not in audit_history_df.columns:
        raise ValueError(f"'{qtr_col}' not found in audit_history_df")

    recent_qtrs = [
        r[qtr_col]
        for r in (
            audit_history_df.select(qtr_col)
            .distinct()
            .orderBy(F.col(qtr_col).desc())
            .limit(n_recent_quarters)
            .collect()
        )
    ]

    if not recent_qtrs:
        logger.info("No historical quarters found")
        return audit_history_df.sparkSession.createDataFrame(
            [],
            f"{qtr_col} string, total_checks long, fail_count long, "
            "warn_count long, info_count long",
        )

    result = (
        audit_history_df.filter(F.col(qtr_col).isin(recent_qtrs))
        .groupBy(qtr_col)
        .agg(
            F.count("*").alias("total_checks"),
            F.sum(F.when(F.col("status") == "FAIL", 1).otherwise(0))
            .cast("long")
            .alias("fail_count"),
            F.sum(F.when(F.col("status") == "WARN", 1).otherwise(0))
            .cast("long")
            .alias("warn_count"),
            F.sum(F.when(F.col("status") == "INFO", 1).otherwise(0))
            .cast("long")
            .alias("info_count"),
            F.countDistinct("field").alias("fields_checked"),
            F.countDistinct(
                F.when(F.col("status") == "FAIL", F.col("field"))
            ).alias("fields_with_fails"),
        )
        .orderBy(qtr_col)
    )

    return result


# ── Key Completeness Analysis ─────────────────────────────────────────

def build_key_completeness_report(
    df: DataFrame,
    key_cols: list[str],
    qtr_col: str,
    n_recent_quarters: Optional[int] = None,
    sparse_threshold: float = 0.5,
    current_qtr: Optional[object] = None,
    run_id: Optional[str] = None,
    source_label: Optional[str] = None,
    dataset_label: Optional[str] = None,
) -> dict[str, DataFrame]:
    """
    Analyze key completeness across quarters.

    Reports on quarter coverage, missing/new/sparse institution IDs, and
    overall population stability.

    Parameters
    ----------
    df : DataFrame
        Raw data with multiple quarters.
    key_cols : list[str]
        Composite key columns (e.g. ``["institution_id"]``).
    qtr_col : str
        Quarter column name.
    n_recent_quarters : int | None
        If provided, only analyze the most recent N quarters.
    sparse_threshold : float
        Fraction of quarters below which a key is considered sparse
        (default 0.5 = present in fewer than half the quarters).
    current_qtr : object | None
        Quarter identifier.
    run_id, source_label, dataset_label : str | None
        Versioning columns.

    Returns
    -------
    dict[str, DataFrame]
        Keys:
        - ``quarter_coverage``: one row per quarter with key counts.
        - ``key_presence``: one row per key with quarter presence stats.
        - ``new_keys``: keys appearing for the first time in the latest quarter.
        - ``missing_keys``: keys present in prior quarter but absent in latest.
        - ``sparse_keys``: keys appearing in fewer than ``sparse_threshold``
          fraction of quarters.
    """
    if qtr_col in key_cols:
        raise ValueError(
            f"qtr_col '{qtr_col}' must not be included in key_cols. "
            f"key_cols identifies entities; qtr_col identifies time periods."
        )
    if qtr_col not in df.columns:
        raise ValueError(f"Quarter column '{qtr_col}' not found in DataFrame")
    missing_keys = [k for k in key_cols if k not in df.columns]
    if missing_keys:
        raise ValueError(f"Key columns not found: {missing_keys}")

    run_ts = datetime.utcnow()

    # Discover quarters.
    quarter_values = [
        r[qtr_col]
        for r in (
            df.select(qtr_col)
            .distinct()
            .orderBy(qtr_col)
            .where(F.col(qtr_col).isNotNull())
            .collect()
        )
    ]

    if n_recent_quarters is not None and n_recent_quarters > 0:
        quarter_values = quarter_values[-n_recent_quarters:]

    if not quarter_values:
        raise ValueError("No quarters found in DataFrame")

    total_qtrs = len(quarter_values)
    latest_qtr = quarter_values[-1]
    prior_qtr = quarter_values[-2] if len(quarter_values) >= 2 else None

    logger.info(
        "Key completeness analysis: %d quarters, latest=%s",
        total_qtrs,
        latest_qtr,
    )

    filtered_df = df.filter(F.col(qtr_col).isin(quarter_values))

    # Quarter coverage: one row per quarter with key counts.
    quarter_coverage = (
        filtered_df.groupBy(qtr_col)
        .agg(
            F.countDistinct(*[F.col(k) for k in key_cols]).alias("unique_keys"),
            F.count("*").alias("total_rows"),
        )
        .orderBy(qtr_col)
    )

    # Key presence: one row per key with quarter presence stats.
    key_qtr = (
        filtered_df.select(*key_cols, qtr_col)
        .distinct()
    )

    key_presence = (
        key_qtr.groupBy(*key_cols)
        .agg(
            F.countDistinct(qtr_col).alias("quarters_present"),
            F.min(qtr_col).alias("first_quarter"),
            F.max(qtr_col).alias("last_quarter"),
        )
        .withColumn("total_quarters", F.lit(total_qtrs).cast("long"))
        .withColumn(
            "presence_pct",
            F.col("quarters_present") / F.col("total_quarters"),
        )
        .withColumn(
            "is_sparse",
            F.col("presence_pct") < F.lit(sparse_threshold),
        )
    )

    # New keys: present in latest quarter but not in any prior quarter.
    latest_keys = (
        key_qtr.filter(F.col(qtr_col) == F.lit(latest_qtr))
        .select(*key_cols)
        .distinct()
    )
    if prior_qtr is not None:
        prior_all_keys = (
            key_qtr.filter(F.col(qtr_col) != F.lit(latest_qtr))
            .select(*key_cols)
            .distinct()
        )
        new_keys_df = latest_keys.join(prior_all_keys, on=key_cols, how="left_anti")
    else:
        new_keys_df = latest_keys

    # Missing keys: present in prior quarter but absent in latest.
    if prior_qtr is not None:
        prior_keys = (
            key_qtr.filter(F.col(qtr_col) == F.lit(prior_qtr))
            .select(*key_cols)
            .distinct()
        )
        missing_keys_df = prior_keys.join(
            latest_keys, on=key_cols, how="left_anti"
        )
    else:
        spark = df.sparkSession
        missing_keys_df = spark.createDataFrame(
            [],
            filtered_df.select(*key_cols).schema,
        )

    # Sparse keys.
    sparse_keys_df = key_presence.filter(F.col("is_sparse") == True)  # noqa: E712

    # Stamp metadata on all outputs.
    def _stamp(result_df: DataFrame) -> DataFrame:
        result_df = result_df.withColumn(
            "run_timestamp", F.lit(run_ts).cast("timestamp")
        )
        if current_qtr is not None:
            result_df = result_df.withColumn("qtr", F.lit(current_qtr))
        if run_id is not None:
            result_df = result_df.withColumn("run_id", F.lit(run_id))
        if source_label is not None:
            result_df = result_df.withColumn("source_label", F.lit(source_label))
        if dataset_label is not None:
            result_df = result_df.withColumn("dataset_label", F.lit(dataset_label))
        return result_df

    result = {
        "quarter_coverage": _stamp(quarter_coverage),
        "key_presence": _stamp(key_presence),
        "new_keys": _stamp(new_keys_df),
        "missing_keys": _stamp(missing_keys_df),
        "sparse_keys": _stamp(sparse_keys_df),
    }

    logger.info(
        "Key completeness: %d unique keys in latest quarter, "
        "%d new, %d missing from prior, %d sparse",
        latest_keys.count(),
        new_keys_df.count(),
        missing_keys_df.count(),
        sparse_keys_df.count(),
    )

    return result
