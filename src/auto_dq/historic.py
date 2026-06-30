"""
historic — Longitudinal profile persistence across quarters.

Iterates over quarters in a DataFrame, profiles each via ``profiler.profile_spark_df``,
and accumulates results. Optionally writes to a Delta table incrementally.
"""

from __future__ import annotations

import logging
from typing import Optional

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from auto_dq.profiler import profile_spark_df

logger = logging.getLogger("auto_dq.historic")


def build_historic_profile_table_to_delta(
    df: DataFrame,
    qtr_col: str,
    columns: Optional[list[str]] = None,
    treat_blank_strings_as_missing: bool = True,
    include_exact_distinct: bool = True,
    include_approx_distinct: bool = False,
    include_string_length_stats: bool = True,
    percentile_accuracy: int = 10000,
    batch_size: int = 50,
    quarter_start: Optional[object] = None,
    quarter_end: Optional[object] = None,
    n_recent_quarters: Optional[int] = None,
    output_table: Optional[str] = None,
    write_mode: str = "append",
    run_id: Optional[str] = None,
    source_label: Optional[str] = None,
    dataset_label: Optional[str] = None,
) -> DataFrame:
    """
    Build historic profile table by profiling each quarter independently.

    Designed for wide tables where profiling the entire dataset at once would
    produce an oversized Spark execution plan. Each quarter is profiled
    separately and results are accumulated.

    Parameters
    ----------
    df : DataFrame
        Input Spark DataFrame containing multiple quarters of data.
    qtr_col : str
        Column name identifying the reporting quarter.
    columns : list[str] | None
        Optional subset of columns to profile. If None, all columns except
        ``qtr_col`` are profiled.
    treat_blank_strings_as_missing : bool
        If True, blank/whitespace-only strings count as missing.
    include_exact_distinct : bool
        If True, compute exact countDistinct.
    include_approx_distinct : bool
        If True, compute approx_count_distinct.
    include_string_length_stats : bool
        If True, compute min/max/avg string length for string fields.
    percentile_accuracy : int
        Accuracy parameter for percentile_approx.
    batch_size : int
        Number of columns per Spark aggregation batch.
    quarter_start : object | None
        Inclusive lower bound on quarter values to process. If None, no lower
        bound is applied.
    quarter_end : object | None
        Inclusive upper bound on quarter values to process. If None, no upper
        bound is applied.
    n_recent_quarters : int | None
        If provided, only the most recent N quarters (by sort order) are
        processed. Applied after ``quarter_start`` / ``quarter_end``.
    output_table : str | None
        Fully qualified Delta table name for persistence. If None, no write
        is performed and results are returned as a DataFrame only.
    write_mode : str
        Delta write mode: ``"append"`` (default) or ``"overwrite"``.
    run_id : str | None
        Pipeline run identifier. Stamped on output if provided.
    source_label : str | None
        Pipeline/job identifier. Stamped on output if provided.
    dataset_label : str | None
        Dataset identifier. Stamped on output if provided.

    Returns
    -------
    DataFrame
        Combined profile DataFrame with one row per (quarter, field).
    """
    if qtr_col not in df.columns:
        raise ValueError(f"Quarter column '{qtr_col}' not found in DataFrame")

    all_cols = df.columns

    if columns is None:
        cols_to_profile = [c for c in all_cols if c != qtr_col]
    else:
        missing_cols = [c for c in columns if c not in all_cols]
        if missing_cols:
            raise ValueError(f"Columns not found in DataFrame: {missing_cols}")
        cols_to_profile = list(columns)

    # Discover and filter quarters.
    quarter_values = [
        row[qtr_col]
        for row in (
            df.select(qtr_col)
            .where(F.col(qtr_col).isNotNull())
            .distinct()
            .orderBy(qtr_col)
            .collect()
        )
    ]

    if not quarter_values:
        raise ValueError("No quarters found in DataFrame")

    # Apply windowing filters.
    if quarter_start is not None:
        quarter_values = [q for q in quarter_values if q >= quarter_start]
    if quarter_end is not None:
        quarter_values = [q for q in quarter_values if q <= quarter_end]
    if n_recent_quarters is not None and n_recent_quarters > 0:
        quarter_values = quarter_values[-n_recent_quarters:]

    if not quarter_values:
        raise ValueError(
            "No quarters remain after applying windowing filters "
            f"(quarter_start={quarter_start}, quarter_end={quarter_end}, "
            f"n_recent_quarters={n_recent_quarters})"
        )

    logger.info(
        "Profiling %d quarters (%s to %s), %d columns",
        len(quarter_values),
        quarter_values[0],
        quarter_values[-1],
        len(cols_to_profile),
    )

    spark = df.sparkSession
    accumulated_dfs: list[DataFrame] = []
    first_write = True if write_mode == "overwrite" else False

    for idx, qtr_value in enumerate(quarter_values, 1):
        logger.info(
            "Processing quarter %d/%d: %s", idx, len(quarter_values), qtr_value
        )

        qtr_slice = (
            df.filter(F.col(qtr_col) == F.lit(qtr_value))
            .select(*cols_to_profile)
            .persist()
        )

        try:
            # Materialize slice once.
            _ = qtr_slice.count()

            qtr_profile = profile_spark_df(
                df=qtr_slice,
                columns=cols_to_profile,
                treat_blank_strings_as_missing=treat_blank_strings_as_missing,
                include_exact_distinct=include_exact_distinct,
                include_approx_distinct=include_approx_distinct,
                include_string_length_stats=include_string_length_stats,
                percentile_accuracy=percentile_accuracy,
                batch_size=batch_size,
                persist_input=False,
            )

            # Attach quarter and metadata columns.
            qtr_profile = qtr_profile.withColumn(
                qtr_col, F.lit(qtr_value)
            ).withColumn("profile_run_ts", F.current_timestamp())

            # Stamp versioning columns.
            if run_id is not None:
                qtr_profile = qtr_profile.withColumn("run_id", F.lit(run_id))
            if source_label is not None:
                qtr_profile = qtr_profile.withColumn(
                    "source_label", F.lit(source_label)
                )
            if dataset_label is not None:
                qtr_profile = qtr_profile.withColumn(
                    "dataset_label", F.lit(dataset_label)
                )

            # Optionally write to Delta.
            if output_table is not None:
                delta_mode = "overwrite" if first_write else "append"
                (
                    qtr_profile.write.format("delta")
                    .mode(delta_mode)
                    .option("overwriteSchema", "true")
                    .saveAsTable(output_table)
                )
                first_write = False
                logger.info("Wrote quarter %s to %s (mode=%s)", qtr_value, output_table, delta_mode)

            # localCheckpoint breaks lineage — each profile is tiny
            # (~N_fields rows) so checkpoint cost is negligible.
            accumulated_dfs.append(qtr_profile.localCheckpoint(eager=True))

        finally:
            qtr_slice.unpersist()

    # Combine all quarter profiles.
    result_df = accumulated_dfs[0]
    for other in accumulated_dfs[1:]:
        result_df = result_df.unionByName(other, allowMissingColumns=True)

    logger.info(
        "Historic profiling complete: %d quarters, %d fields",
        len(quarter_values),
        len(cols_to_profile),
    )
    return result_df
