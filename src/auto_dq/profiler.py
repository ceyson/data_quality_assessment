"""
profiler — Column-level statistical profiling for Spark DataFrames.

Produces one row per field with completeness, cardinality, numeric distribution,
string length, and derived ratio metrics. Batched aggregation for wide tables.
"""

from __future__ import annotations

import logging
from typing import Optional

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, NumericType

logger = logging.getLogger("auto_dq.profiler")


def profile_spark_df(
    df: DataFrame,
    columns: Optional[list[str]] = None,
    treat_blank_strings_as_missing: bool = True,
    include_exact_distinct: bool = True,
    include_approx_distinct: bool = False,
    include_string_length_stats: bool = True,
    percentile_accuracy: int = 10000,
    batch_size: int = 100,
    persist_input: bool = False,
    run_id: Optional[str] = None,
    source_label: Optional[str] = None,
    dataset_label: Optional[str] = None,
) -> DataFrame:
    """
    Profile a Spark DataFrame and return one row per field.

    Designed as a general-purpose Spark profiling workhorse for Databricks.
    Uses batched aggregation to remain stable on wide tables.

    Parameters
    ----------
    df : DataFrame
        Input Spark DataFrame.
    columns : list[str] | None
        Optional subset of columns to profile. If None, all columns are profiled.
    treat_blank_strings_as_missing : bool
        If True, blank/whitespace-only strings count as missing for string fields.
    include_exact_distinct : bool
        If True, compute exact countDistinct over non-missing values.
    include_approx_distinct : bool
        If True, compute approx_count_distinct over non-missing values.
    include_string_length_stats : bool
        If True, compute min/max/avg string length for non-missing string values.
    percentile_accuracy : int
        Accuracy parameter for percentile_approx.
    batch_size : int
        Number of columns to profile per Spark aggregation batch.
        Lower values are safer for very wide tables; higher values reduce scans.
    persist_input : bool
        If True, persist the projected input DataFrame during profiling.
    run_id : str | None
        Pipeline run identifier (format YYYYMMDD_HHMMSS). Stamped on output if provided.
    source_label : str | None
        Pipeline/job identifier. Stamped on output if provided.
    dataset_label : str | None
        Dataset identifier. Stamped on output if provided.

    Returns
    -------
    DataFrame
        One row per field with profiling metrics.

    Notes
    -----
    - Population variance/stddev are used: var_pop / stddev_pop.
    - Exact distinct counts are expensive but retained when requested.
    - For very wide tables, batching is intentionally used to avoid oversized plans.
    - Percentage metrics return 0.0 when denominator exists and numerator is zero.
    - String length metrics remain NULL for:
        * non-string columns
        * string columns with no non-missing values
    """
    if percentile_accuracy <= 0:
        raise ValueError("percentile_accuracy must be > 0")
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")

    all_columns = df.columns
    cols_to_profile = list(columns) if columns is not None else list(all_columns)

    if not cols_to_profile:
        raise ValueError("No columns supplied for profiling.")

    missing_cols = [c for c in cols_to_profile if c not in all_columns]
    if missing_cols:
        raise ValueError(f"Columns not found in DataFrame: {missing_cols}")

    schema_map = {field.name: field.dataType for field in df.schema.fields}

    logger.info(
        "Profiling %d columns in %d batches (batch_size=%d)",
        len(cols_to_profile),
        (len(cols_to_profile) + batch_size - 1) // batch_size,
        batch_size,
    )

    # Project only needed columns to reduce scan width.
    base_df = df.select(*[F.col(c) for c in cols_to_profile])

    if persist_input:
        base_df = base_df.persist()

    try:
        # One row count for the whole dataset.
        row_count = base_df.count()
        logger.info("Row count: %d", row_count)

        batch_results: list[DataFrame] = []

        for start in range(0, len(cols_to_profile), batch_size):
            batch_cols = cols_to_profile[start : start + batch_size]
            batch_num = start // batch_size + 1
            logger.info(
                "Processing batch %d: columns %d–%d",
                batch_num,
                start + 1,
                start + len(batch_cols),
            )

            agg_exprs = []
            field_structs = []

            for i, c in enumerate(batch_cols):
                dtype = schema_map[c]
                dtype_str = dtype.simpleString()
                is_string = isinstance(dtype, StringType)
                is_numeric = isinstance(dtype, NumericType)

                col = F.col(c)

                is_null = col.isNull()
                is_blank = (F.trim(col) == "") if is_string else F.lit(False)

                if treat_blank_strings_as_missing and is_string:
                    is_missing = is_null | is_blank
                else:
                    is_missing = is_null

                is_present = ~is_missing
                pfx = f"b{start}_c{i}"

                # Core counts
                agg_exprs.extend(
                    [
                        F.sum(F.when(is_present, 1).otherwise(0))
                        .cast("long")
                        .alias(f"{pfx}__non_missing_count"),
                        F.sum(F.when(is_missing, 1).otherwise(0))
                        .cast("long")
                        .alias(f"{pfx}__missing_count"),
                        F.sum(F.when(is_null, 1).otherwise(0))
                        .cast("long")
                        .alias(f"{pfx}__null_count"),
                        F.sum(F.when(is_blank, 1).otherwise(0))
                        .cast("long")
                        .alias(f"{pfx}__blank_count"),
                    ]
                )

                # Distinct counts
                if include_exact_distinct:
                    agg_exprs.append(
                        F.countDistinct(F.when(is_present, col))
                        .cast("long")
                        .alias(f"{pfx}__distinct_count")
                    )
                else:
                    agg_exprs.append(
                        F.lit(None).cast("long").alias(f"{pfx}__distinct_count")
                    )

                if include_approx_distinct:
                    agg_exprs.append(
                        F.approx_count_distinct(F.when(is_present, col))
                        .cast("long")
                        .alias(f"{pfx}__approx_distinct_count")
                    )
                else:
                    agg_exprs.append(
                        F.lit(None).cast("long").alias(f"{pfx}__approx_distinct_count")
                    )

                # Numeric metrics
                if is_numeric:
                    numeric_present = F.when(is_present, col.cast("double"))

                    agg_exprs.extend(
                        [
                            F.sum(F.when(is_present & (col == 0), 1).otherwise(0))
                            .cast("long")
                            .alias(f"{pfx}__zero_count"),
                            F.min(numeric_present)
                            .cast("double")
                            .alias(f"{pfx}__min_value"),
                            F.max(numeric_present)
                            .cast("double")
                            .alias(f"{pfx}__max_value"),
                            F.avg(numeric_present)
                            .cast("double")
                            .alias(f"{pfx}__mean_value"),
                            F.var_pop(numeric_present)
                            .cast("double")
                            .alias(f"{pfx}__variance"),
                            F.stddev_pop(numeric_present)
                            .cast("double")
                            .alias(f"{pfx}__stddev"),
                            F.skewness(numeric_present)
                            .cast("double")
                            .alias(f"{pfx}__skewness"),
                            F.kurtosis(numeric_present)
                            .cast("double")
                            .alias(f"{pfx}__kurtosis"),
                            F.percentile_approx(
                                numeric_present,
                                [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99],
                                percentile_accuracy,
                            ).alias(f"{pfx}__pct_array"),
                        ]
                    )
                else:
                    agg_exprs.extend(
                        [
                            F.lit(None).cast("long").alias(f"{pfx}__zero_count"),
                            F.lit(None).cast("double").alias(f"{pfx}__min_value"),
                            F.lit(None).cast("double").alias(f"{pfx}__max_value"),
                            F.lit(None).cast("double").alias(f"{pfx}__mean_value"),
                            F.lit(None).cast("double").alias(f"{pfx}__variance"),
                            F.lit(None).cast("double").alias(f"{pfx}__stddev"),
                            F.lit(None).cast("double").alias(f"{pfx}__skewness"),
                            F.lit(None).cast("double").alias(f"{pfx}__kurtosis"),
                            F.array(
                                *[F.lit(None).cast("double") for _ in range(9)]
                            ).alias(f"{pfx}__pct_array"),
                        ]
                    )

                # String length metrics
                if is_string and include_string_length_stats:
                    str_len_present = F.when(is_present, F.length(col))

                    agg_exprs.extend(
                        [
                            F.min(str_len_present)
                            .cast("double")
                            .alias(f"{pfx}__min_length"),
                            F.max(str_len_present)
                            .cast("double")
                            .alias(f"{pfx}__max_length"),
                            F.avg(str_len_present)
                            .cast("double")
                            .alias(f"{pfx}__avg_length"),
                        ]
                    )
                else:
                    agg_exprs.extend(
                        [
                            F.lit(None).cast("double").alias(f"{pfx}__min_length"),
                            F.lit(None).cast("double").alias(f"{pfx}__max_length"),
                            F.lit(None).cast("double").alias(f"{pfx}__avg_length"),
                        ]
                    )

                field_structs.append(
                    F.struct(
                        F.lit(c).alias("field"),
                        F.lit(dtype_str).alias("field_type"),
                        F.lit(row_count).cast("long").alias("row_count"),
                        F.coalesce(F.col(f"{pfx}__non_missing_count"), F.lit(0))
                        .cast("long")
                        .alias("non_missing_count"),
                        F.coalesce(F.col(f"{pfx}__missing_count"), F.lit(0))
                        .cast("long")
                        .alias("missing_count"),
                        F.coalesce(F.col(f"{pfx}__null_count"), F.lit(0))
                        .cast("long")
                        .alias("null_count"),
                        F.coalesce(F.col(f"{pfx}__blank_count"), F.lit(0))
                        .cast("long")
                        .alias("blank_count"),
                        F.col(f"{pfx}__distinct_count")
                        .cast("long")
                        .alias("distinct_count"),
                        F.col(f"{pfx}__approx_distinct_count")
                        .cast("long")
                        .alias("approx_distinct_count"),
                        F.col(f"{pfx}__zero_count").cast("long").alias("zero_count"),
                        F.col(f"{pfx}__min_value").cast("double").alias("min_value"),
                        F.col(f"{pfx}__max_value").cast("double").alias("max_value"),
                        F.col(f"{pfx}__mean_value").cast("double").alias("mean_value"),
                        F.col(f"{pfx}__variance").cast("double").alias("variance"),
                        F.col(f"{pfx}__stddev").cast("double").alias("stddev"),
                        F.col(f"{pfx}__skewness").cast("double").alias("skewness"),
                        F.col(f"{pfx}__kurtosis").cast("double").alias("kurtosis"),
                        F.col(f"{pfx}__pct_array").alias("pct_array"),
                        F.col(f"{pfx}__min_length").cast("double").alias("min_length"),
                        F.col(f"{pfx}__max_length").cast("double").alias("max_length"),
                        F.col(f"{pfx}__avg_length").cast("double").alias("avg_length"),
                    )
                )

            batch_df = (
                base_df.agg(*agg_exprs)
                .select(F.explode(F.array(*field_structs)).alias("x"))
                .select("x.*")
            )

            batch_results.append(batch_df)

        if not batch_results:
            raise ValueError("No profiling results were produced.")

        profile_df = batch_results[0]
        for other in batch_results[1:]:
            profile_df = profile_df.unionByName(other)

        profile_df = (
            profile_df.withColumn(
                "distinct_count_final",
                F.coalesce(F.col("distinct_count"), F.col("approx_distinct_count")),
            )
            .withColumn(
                "non_missing_pct",
                F.when(
                    F.col("row_count") > 0,
                    F.col("non_missing_count") / F.col("row_count"),
                ).otherwise(F.lit(0.0)),
            )
            .withColumn(
                "missing_pct",
                F.when(
                    F.col("row_count") > 0, F.col("missing_count") / F.col("row_count")
                ).otherwise(F.lit(0.0)),
            )
            .withColumn(
                "null_pct",
                F.when(
                    F.col("row_count") > 0, F.col("null_count") / F.col("row_count")
                ).otherwise(F.lit(0.0)),
            )
            .withColumn(
                "blank_pct",
                F.when(
                    F.col("row_count") > 0, F.col("blank_count") / F.col("row_count")
                ).otherwise(F.lit(0.0)),
            )
            .withColumn(
                "distinct_pct",
                F.when(
                    F.col("non_missing_count") > 0,
                    F.col("distinct_count_final") / F.col("non_missing_count"),
                ).otherwise(F.lit(0.0)),
            )
            .withColumn(
                "zero_pct",
                F.when(
                    F.col("non_missing_count") > 0,
                    F.coalesce(F.col("zero_count"), F.lit(0))
                    / F.col("non_missing_count"),
                ).otherwise(F.lit(0.0)),
            )
            .withColumn(
                "range_value",
                F.when(
                    F.col("min_value").isNotNull() & F.col("max_value").isNotNull(),
                    F.col("max_value") - F.col("min_value"),
                ).otherwise(F.lit(None).cast("double")),
            )
            .withColumn("p01", F.col("pct_array")[0].cast("double"))
            .withColumn("p05", F.col("pct_array")[1].cast("double"))
            .withColumn("p10", F.col("pct_array")[2].cast("double"))
            .withColumn("p25", F.col("pct_array")[3].cast("double"))
            .withColumn("p50", F.col("pct_array")[4].cast("double"))
            .withColumn("p75", F.col("pct_array")[5].cast("double"))
            .withColumn("p90", F.col("pct_array")[6].cast("double"))
            .withColumn("p95", F.col("pct_array")[7].cast("double"))
            .withColumn("p99", F.col("pct_array")[8].cast("double"))
            .withColumn("median", F.col("p50"))
            .withColumn(
                "iqr",
                F.when(
                    F.col("p25").isNotNull() & F.col("p75").isNotNull(),
                    F.col("p75") - F.col("p25"),
                ).otherwise(F.lit(None).cast("double")),
            )
            .withColumn(
                "cv",
                F.when(
                    F.col("mean_value").isNotNull()
                    & (F.abs(F.col("mean_value")) > F.lit(1e-12)),
                    F.col("stddev") / F.abs(F.col("mean_value")),
                ).otherwise(F.lit(None).cast("double")),
            )
            .withColumn(
                "stddev_to_range_ratio",
                F.when(
                    F.col("range_value").isNotNull()
                    & (F.abs(F.col("range_value")) > F.lit(1e-12)),
                    F.col("stddev") / F.col("range_value"),
                ).otherwise(F.lit(None).cast("double")),
            )
            .withColumn(
                "p99_to_p50_ratio",
                F.when(
                    F.col("p99").isNotNull()
                    & F.col("p50").isNotNull()
                    & (F.abs(F.col("p50")) > F.lit(1e-12)),
                    F.col("p99") / F.col("p50"),
                ).otherwise(F.lit(None).cast("double")),
            )
            .drop("pct_array")
        )

        # Stamp versioning columns if provided.
        if run_id is not None:
            profile_df = profile_df.withColumn("run_id", F.lit(run_id))
        if source_label is not None:
            profile_df = profile_df.withColumn("source_label", F.lit(source_label))
        if dataset_label is not None:
            profile_df = profile_df.withColumn("dataset_label", F.lit(dataset_label))

        # Final column ordering.
        version_cols = [
            c
            for c in ("run_id", "source_label", "dataset_label")
            if c in profile_df.columns
        ]

        ordered_cols = version_cols + [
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
            "distinct_count",
            "approx_distinct_count",
            "distinct_count_final",
            "distinct_pct",
            "zero_count",
            "zero_pct",
            "min_value",
            "max_value",
            "range_value",
            "mean_value",
            "median",
            "variance",
            "stddev",
            "cv",
            "skewness",
            "kurtosis",
            "p01",
            "p05",
            "p10",
            "p25",
            "p50",
            "p75",
            "p90",
            "p95",
            "p99",
            "iqr",
            "stddev_to_range_ratio",
            "p99_to_p50_ratio",
            "min_length",
            "max_length",
            "avg_length",
        ]

        profile_df = profile_df.select(*ordered_cols).orderBy(
            F.desc("missing_count"), F.asc("field")
        )

        logger.info("Profiling complete: %d fields profiled", len(cols_to_profile))
        return profile_df

    finally:
        if persist_input:
            base_df.unpersist()
