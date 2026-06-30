"""
intuit_rules — Deterministic rule inference from historical profile data.

Aggregates per-field profile statistics across quarters and derives boolean
rule-candidate flags. Also provides allowed-value-set capture for
low-cardinality fields.
"""

from __future__ import annotations

import logging
from typing import Optional

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

logger = logging.getLogger("auto_dq.intuit_rules")


def build_field_rule_candidate_table(
    historic_profile_df: DataFrame,
    qtr_col: str,
    low_cardinality_threshold: int = 10,
    identifier_distinct_pct_threshold: float = 0.98,
    require_full_history_for_strict_rules: bool = True,
    quarter_start: Optional[object] = None,
    quarter_end: Optional[object] = None,
    n_recent_quarters: Optional[int] = None,
    run_id: Optional[str] = None,
    source_label: Optional[str] = None,
    dataset_label: Optional[str] = None,
) -> DataFrame:
    """
    Build a field-level historical summary / rule-candidate table from a quarterly
    historic profile table.

    Expected input grain:
        one row per quarter × field

    Expected input columns:
        qtr_col, field, field_type, row_count, non_missing_count, non_missing_pct,
        missing_count, missing_pct, null_count, null_pct, blank_count, blank_pct,
        distinct_count_final, distinct_pct, zero_count, zero_pct, min_value,
        max_value, mean_value, median, variance, stddev, skewness, kurtosis,
        p01, p05, p10, p25, p50, p75, p90, p95, p99, iqr, min_length,
        max_length, avg_length

    Parameters
    ----------
    historic_profile_df : DataFrame
        Output of ``build_historic_profile_table_to_delta()``.
    qtr_col : str
        Quarter column name in the historic profile table.
    low_cardinality_threshold : int
        Threshold for low-cardinality historical classification.
    identifier_distinct_pct_threshold : float
        Threshold for identifier-like classification based on distinct_pct.
    require_full_history_for_strict_rules : bool
        If True, strict rules are only set when the field is observed in all
        quarters found in the historic profile table.
    quarter_start : object | None
        Inclusive lower bound on quarter values to include.
    quarter_end : object | None
        Inclusive upper bound on quarter values to include.
    n_recent_quarters : int | None
        If provided, only the most recent N quarters are included.
    run_id : str | None
        Pipeline run identifier. Stamped on output if provided.
    source_label : str | None
        Pipeline/job identifier. Stamped on output if provided.
    dataset_label : str | None
        Dataset identifier. Stamped on output if provided.

    Returns
    -------
    DataFrame
        One row per field with historical summary metrics and candidate rule flags.
    """
    required_cols = {
        qtr_col,
        "field",
        "field_type",
        "row_count",
        "non_missing_count",
        "non_missing_pct",
        "missing_count",
        "missing_pct",
        "null_count",
        "null_pct",
        "blank_count",
        "blank_pct",
        "distinct_count_final",
        "distinct_pct",
        "zero_count",
        "zero_pct",
        "min_value",
        "max_value",
        "mean_value",
        "median",
        "stddev",
        "p01",
        "p25",
        "p50",
        "p75",
        "p99",
        "min_length",
        "max_length",
        "avg_length",
    }

    missing_required = required_cols - set(historic_profile_df.columns)
    if missing_required:
        raise ValueError(
            f"historic_profile_df is missing required columns: {sorted(missing_required)}"
        )

    # Apply windowing filters.
    hpdf = historic_profile_df
    if quarter_start is not None:
        hpdf = hpdf.filter(F.col(qtr_col) >= F.lit(quarter_start))
    if quarter_end is not None:
        hpdf = hpdf.filter(F.col(qtr_col) <= F.lit(quarter_end))
    if n_recent_quarters is not None and n_recent_quarters > 0:
        qtrs = [
            row[qtr_col]
            for row in (
                hpdf.select(qtr_col)
                .distinct()
                .orderBy(F.col(qtr_col).desc())
                .limit(n_recent_quarters)
                .collect()
            )
        ]
        if qtrs:
            hpdf = hpdf.filter(F.col(qtr_col).isin(qtrs))

    total_quarters = hpdf.select(qtr_col).distinct().count()
    logger.info(
        "Building rule candidates from %d quarters of profile data", total_quarters
    )

    # Optional columns — use if present, else null.
    has_skewness = "skewness" in hpdf.columns
    has_kurtosis = "kurtosis" in hpdf.columns
    has_variance = "variance" in hpdf.columns
    has_p05 = "p05" in hpdf.columns
    has_p10 = "p10" in hpdf.columns
    has_p90 = "p90" in hpdf.columns
    has_p95 = "p95" in hpdf.columns

    agg_exprs = [
        F.first("field_type", ignorenulls=True).alias("field_type"),
        # coverage
        F.countDistinct(qtr_col).cast("long").alias("quarters_observed"),
        # row count context
        F.min("row_count").cast("long").alias("min_row_count"),
        F.max("row_count").cast("long").alias("max_row_count"),
        F.avg("row_count").cast("double").alias("avg_row_count"),
        # completeness counts
        F.min("null_count").cast("long").alias("min_null_count"),
        F.max("null_count").cast("long").alias("max_null_count"),
        F.min("missing_count").cast("long").alias("min_missing_count"),
        F.max("missing_count").cast("long").alias("max_missing_count"),
        F.min("blank_count").cast("long").alias("min_blank_count"),
        F.max("blank_count").cast("long").alias("max_blank_count"),
        # completeness percentages
        F.min("null_pct").cast("double").alias("min_null_pct"),
        F.max("null_pct").cast("double").alias("max_null_pct"),
        F.avg("null_pct").cast("double").alias("avg_null_pct"),
        F.min("missing_pct").cast("double").alias("min_missing_pct"),
        F.max("missing_pct").cast("double").alias("max_missing_pct"),
        F.avg("missing_pct").cast("double").alias("avg_missing_pct"),
        F.min("blank_pct").cast("double").alias("min_blank_pct"),
        F.max("blank_pct").cast("double").alias("max_blank_pct"),
        F.avg("blank_pct").cast("double").alias("avg_blank_pct"),
        # zero behavior
        F.min("zero_count").cast("long").alias("min_zero_count"),
        F.max("zero_count").cast("long").alias("max_zero_count"),
        F.min("zero_pct").cast("double").alias("min_zero_pct"),
        F.max("zero_pct").cast("double").alias("max_zero_pct"),
        F.avg("zero_pct").cast("double").alias("avg_zero_pct"),
        # cardinality
        F.min("distinct_count_final").cast("long").alias("min_distinct_count"),
        F.max("distinct_count_final").cast("long").alias("max_distinct_count"),
        F.avg("distinct_count_final").cast("double").alias("avg_distinct_count"),
        F.min("distinct_pct").cast("double").alias("min_distinct_pct"),
        F.max("distinct_pct").cast("double").alias("max_distinct_pct"),
        F.avg("distinct_pct").cast("double").alias("avg_distinct_pct"),
        # numeric value behavior — ranges
        F.min("min_value").cast("double").alias("historical_min_value"),
        F.max("max_value").cast("double").alias("historical_max_value"),
        # numeric value behavior — mean stability (Tier 2)
        F.avg("mean_value").cast("double").alias("avg_mean_value"),
        F.min("mean_value").cast("double").alias("min_mean_value"),
        F.max("mean_value").cast("double").alias("max_mean_value"),
        F.expr("percentile_approx(median, 0.5, 10000)")
        .cast("double")
        .alias("median_of_medians"),
        # numeric value behavior — stddev stability (Tier 2)
        F.avg("stddev").cast("double").alias("avg_stddev"),
        F.min("stddev").cast("double").alias("min_stddev"),
        F.max("stddev").cast("double").alias("max_stddev"),
        F.expr("percentile_approx(stddev, 0.5, 10000)")
        .cast("double")
        .alias("median_stddev"),
        # percentile stability helpers
        F.avg("p01").cast("double").alias("avg_p01"),
        F.avg("p25").cast("double").alias("avg_p25"),
        F.avg("p50").cast("double").alias("avg_p50"),
        F.avg("p75").cast("double").alias("avg_p75"),
        F.avg("p99").cast("double").alias("avg_p99"),
        # string length behavior — stability (Tier 2)
        F.min("min_length").cast("double").alias("historical_min_length"),
        F.max("max_length").cast("double").alias("historical_max_length"),
        F.avg("avg_length").cast("double").alias("historical_avg_length"),
        F.min("avg_length").cast("double").alias("min_avg_length"),
        F.max("avg_length").cast("double").alias("max_avg_length"),
        # event counters across quarters
        F.sum(F.when(F.col("null_count") > 0, 1).otherwise(0))
        .cast("long")
        .alias("quarters_with_nulls"),
        F.sum(F.when(F.col("missing_count") > 0, 1).otherwise(0))
        .cast("long")
        .alias("quarters_with_missing"),
        F.sum(F.when(F.col("blank_count") > 0, 1).otherwise(0))
        .cast("long")
        .alias("quarters_with_blanks"),
        F.sum(F.when(F.col("zero_count") > 0, 1).otherwise(0))
        .cast("long")
        .alias("quarters_with_zeros"),
        F.sum(F.when(F.col("distinct_count_final") == 1, 1).otherwise(0))
        .cast("long")
        .alias("quarters_constant"),
        F.sum(F.when(F.col("distinct_count_final") <= 2, 1).otherwise(0))
        .cast("long")
        .alias("quarters_binary_or_less"),
        F.sum(
            F.when(
                F.col("distinct_count_final") <= low_cardinality_threshold, 1
            ).otherwise(0)
        )
        .cast("long")
        .alias("quarters_low_cardinality"),
        F.sum(F.when(F.col("min_value") < 0, 1).otherwise(0))
        .cast("long")
        .alias("quarters_with_negative_values"),
        F.sum(F.when(F.col("max_value") > 0, 1).otherwise(0))
        .cast("long")
        .alias("quarters_with_positive_values"),
    ]

    # Optional aggregations for columns that may not exist in older profiles.
    if has_skewness:
        agg_exprs.append(
            F.avg("skewness").cast("double").alias("avg_skewness")
        )
    if has_kurtosis:
        agg_exprs.append(
            F.avg("kurtosis").cast("double").alias("avg_kurtosis")
        )
    if has_variance:
        agg_exprs.append(
            F.avg("variance").cast("double").alias("avg_variance")
        )
    if has_p05:
        agg_exprs.append(F.avg("p05").cast("double").alias("avg_p05"))
    if has_p10:
        agg_exprs.append(F.avg("p10").cast("double").alias("avg_p10"))
    if has_p90:
        agg_exprs.append(F.avg("p90").cast("double").alias("avg_p90"))
    if has_p95:
        agg_exprs.append(F.avg("p95").cast("double").alias("avg_p95"))

    summary_df = (
        hpdf.groupBy("field")
        .agg(*agg_exprs)
        .withColumn("total_quarters_in_history", F.lit(total_quarters).cast("long"))
        .withColumn(
            "has_full_history",
            F.col("quarters_observed") == F.col("total_quarters_in_history"),
        )
    )

    # Fill optional columns with null if not present.
    for opt_col in (
        "avg_skewness",
        "avg_kurtosis",
        "avg_variance",
        "avg_p05",
        "avg_p10",
        "avg_p90",
        "avg_p95",
    ):
        if opt_col not in summary_df.columns:
            summary_df = summary_df.withColumn(
                opt_col, F.lit(None).cast("double")
            )

    full_history_guard = (
        F.col("has_full_history")
        if require_full_history_for_strict_rules
        else F.lit(True)
    )

    numeric_type_flag = F.col("field_type").isin(
        "tinyint", "smallint", "int", "bigint", "float", "double"
    ) | F.col("field_type").startswith("decimal")

    rule_df = (
        summary_df
        # completeness rule candidates
        .withColumn(
            "is_historically_never_null",
            full_history_guard & (F.col("quarters_with_nulls") == 0),
        )
        .withColumn(
            "is_historically_always_null",
            full_history_guard
            & (F.col("quarters_with_nulls") == F.col("quarters_observed")),
        )
        .withColumn(
            "is_historically_never_missing",
            full_history_guard & (F.col("quarters_with_missing") == 0),
        )
        .withColumn(
            "is_historically_always_missing",
            full_history_guard
            & (F.col("quarters_with_missing") == F.col("quarters_observed")),
        )
        .withColumn(
            "is_historically_blank_free",
            full_history_guard & (F.col("quarters_with_blanks") == 0),
        )
        # zero rule candidates
        .withColumn(
            "is_historically_never_zero",
            full_history_guard
            & numeric_type_flag
            & (F.col("quarters_with_zeros") == 0),
        )
        # cardinality rule candidates
        .withColumn(
            "is_constant_historically",
            full_history_guard
            & (F.col("quarters_constant") == F.col("quarters_observed")),
        )
        .withColumn(
            "is_binary_historically",
            full_history_guard
            & (F.col("quarters_binary_or_less") == F.col("quarters_observed")),
        )
        .withColumn(
            "is_low_cardinality_historically",
            full_history_guard
            & (F.col("quarters_low_cardinality") == F.col("quarters_observed")),
        )
        .withColumn(
            "is_identifier_candidate",
            (F.col("avg_distinct_pct") >= F.lit(identifier_distinct_pct_threshold))
            & (F.col("max_missing_pct") == 0),
        )
        # sign / valence rule candidates
        .withColumn(
            "is_always_nonnegative",
            full_history_guard
            & F.col("historical_min_value").isNotNull()
            & (F.col("historical_min_value") >= 0),
        )
        .withColumn(
            "is_always_nonpositive",
            full_history_guard
            & F.col("historical_max_value").isNotNull()
            & (F.col("historical_max_value") <= 0),
        )
        .withColumn(
            "crosses_zero_historically",
            F.col("historical_min_value").isNotNull()
            & F.col("historical_max_value").isNotNull()
            & (F.col("historical_min_value") < 0)
            & (F.col("historical_max_value") > 0),
        )
        # convenience flags for later warning logic
        .withColumn(
            "has_stable_missingness_candidate",
            F.col("max_missing_pct").isNotNull()
            & (F.col("max_missing_pct") <= 0.05),
        )
        .withColumn(
            "has_stable_zero_rate_candidate",
            F.col("max_zero_pct").isNotNull() & (F.col("max_zero_pct") <= 0.05),
        )
        .withColumn(
            "has_stable_distinct_count_candidate",
            F.col("min_distinct_count").isNotNull()
            & F.col("max_distinct_count").isNotNull()
            & (F.col("min_distinct_count") == F.col("max_distinct_count")),
        )
    )

    # Stamp versioning columns.
    if run_id is not None:
        rule_df = rule_df.withColumn("run_id", F.lit(run_id))
    if source_label is not None:
        rule_df = rule_df.withColumn("source_label", F.lit(source_label))
    if dataset_label is not None:
        rule_df = rule_df.withColumn("dataset_label", F.lit(dataset_label))

    # Assemble final column order.
    version_cols = [
        c
        for c in ("run_id", "source_label", "dataset_label")
        if c in rule_df.columns
    ]

    ordered_cols = version_cols + [
        "field",
        "field_type",
        "quarters_observed",
        "total_quarters_in_history",
        "has_full_history",
        # row count context
        "min_row_count",
        "max_row_count",
        "avg_row_count",
        # completeness
        "min_null_count",
        "max_null_count",
        "min_null_pct",
        "max_null_pct",
        "avg_null_pct",
        "min_missing_count",
        "max_missing_count",
        "min_missing_pct",
        "max_missing_pct",
        "avg_missing_pct",
        "min_blank_count",
        "max_blank_count",
        "min_blank_pct",
        "max_blank_pct",
        "avg_blank_pct",
        # zero behavior
        "min_zero_count",
        "max_zero_count",
        "min_zero_pct",
        "max_zero_pct",
        "avg_zero_pct",
        # cardinality
        "min_distinct_count",
        "max_distinct_count",
        "avg_distinct_count",
        "min_distinct_pct",
        "max_distinct_pct",
        "avg_distinct_pct",
        # numeric value behavior
        "historical_min_value",
        "historical_max_value",
        "avg_mean_value",
        "min_mean_value",
        "max_mean_value",
        "median_of_medians",
        "avg_stddev",
        "min_stddev",
        "max_stddev",
        "median_stddev",
        "avg_variance",
        "avg_skewness",
        "avg_kurtosis",
        # percentiles
        "avg_p01",
        "avg_p05",
        "avg_p10",
        "avg_p25",
        "avg_p50",
        "avg_p75",
        "avg_p90",
        "avg_p95",
        "avg_p99",
        # string length
        "historical_min_length",
        "historical_max_length",
        "historical_avg_length",
        "min_avg_length",
        "max_avg_length",
        # event counters
        "quarters_with_nulls",
        "quarters_with_missing",
        "quarters_with_blanks",
        "quarters_with_zeros",
        "quarters_constant",
        "quarters_binary_or_less",
        "quarters_low_cardinality",
        "quarters_with_negative_values",
        "quarters_with_positive_values",
        # rule flags
        "is_historically_never_null",
        "is_historically_always_null",
        "is_historically_never_missing",
        "is_historically_always_missing",
        "is_historically_blank_free",
        "is_historically_never_zero",
        "is_constant_historically",
        "is_binary_historically",
        "is_low_cardinality_historically",
        "is_identifier_candidate",
        "is_always_nonnegative",
        "is_always_nonpositive",
        "crosses_zero_historically",
        "has_stable_missingness_candidate",
        "has_stable_zero_rate_candidate",
        "has_stable_distinct_count_candidate",
    ]

    rule_df = rule_df.select(*ordered_cols).orderBy("field")

    logger.info("Rule candidates built for %d fields", rule_df.count())
    return rule_df


def collect_allowed_value_sets(
    df: DataFrame,
    field_rule_candidate_df: DataFrame,
    qtr_col: str,
    max_values_per_field: int = 100,
    quarter_start: Optional[object] = None,
    quarter_end: Optional[object] = None,
    run_id: Optional[str] = None,
    source_label: Optional[str] = None,
    dataset_label: Optional[str] = None,
) -> DataFrame:
    """
    Collect allowed value sets for low-cardinality fields from raw data.

    For each field flagged as ``is_low_cardinality_historically`` in the rule
    candidate table, collects the union of all distinct non-null values across
    the specified quarter range.

    Parameters
    ----------
    df : DataFrame
        Raw production data containing the fields to analyze.
    field_rule_candidate_df : DataFrame
        Output of ``build_field_rule_candidate_table()``.
    qtr_col : str
        Quarter column name in the raw data.
    max_values_per_field : int
        Safety limit on collected values per field.
    quarter_start : object | None
        Inclusive lower bound on quarters to include.
    quarter_end : object | None
        Inclusive upper bound on quarters to include.
    run_id : str | None
        Pipeline run identifier.
    source_label : str | None
        Pipeline/job identifier.
    dataset_label : str | None
        Dataset identifier.

    Returns
    -------
    DataFrame
        One row per field with columns: ``field``, ``allowed_values`` (array of
        strings), ``value_count`` (number of distinct values).
    """
    # Identify low-cardinality fields.
    lc_fields = [
        row["field"]
        for row in (
            field_rule_candidate_df.filter(
                F.col("is_low_cardinality_historically") == True  # noqa: E712
            )
            .select("field")
            .collect()
        )
    ]

    if not lc_fields:
        logger.info("No low-cardinality fields found; skipping value set collection")
        spark = df.sparkSession
        return spark.createDataFrame(
            [], "field string, allowed_values array<string>, value_count long"
        )

    # Filter data fields to those that exist in the DataFrame.
    available = set(df.columns)
    lc_fields = [f for f in lc_fields if f in available]

    if not lc_fields:
        logger.info("No low-cardinality fields present in DataFrame")
        spark = df.sparkSession
        return spark.createDataFrame(
            [], "field string, allowed_values array<string>, value_count long"
        )

    logger.info("Collecting allowed value sets for %d fields", len(lc_fields))

    # Apply quarter filters.
    filtered_df = df
    if quarter_start is not None:
        filtered_df = filtered_df.filter(F.col(qtr_col) >= F.lit(quarter_start))
    if quarter_end is not None:
        filtered_df = filtered_df.filter(F.col(qtr_col) <= F.lit(quarter_end))

    spark = df.sparkSession

    # Vectorized: unpivot all low-cardinality fields in a single pass,
    # then groupBy + collect_set to get allowed values per field.
    # This replaces N separate .collect() calls with 1 Spark job.
    stack_exprs = ", ".join(
        f"'{f}', CAST(`{f}` AS STRING)" for f in lc_fields
    )
    unpivoted = filtered_df.selectExpr(
        f"stack({len(lc_fields)}, {stack_exprs}) as (field_name, field_value)"
    ).filter(F.col("field_value").isNotNull())

    result = (
        unpivoted.groupBy("field_name")
        .agg(
            F.slice(
                F.sort_array(F.collect_set("field_value")),
                1, max_values_per_field,
            ).alias("allowed_values")
        )
        .withColumn("value_count", F.size("allowed_values"))
        .withColumnRenamed("field_name", "field")
    )

    # Stamp versioning columns.
    if run_id is not None:
        result = result.withColumn("run_id", F.lit(run_id))
    if source_label is not None:
        result = result.withColumn("source_label", F.lit(source_label))
    if dataset_label is not None:
        result = result.withColumn("dataset_label", F.lit(dataset_label))

    logger.info("Allowed value sets collected for %d fields", len(lc_fields))
    return result
