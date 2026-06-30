from __future__ import annotations

from typing import Optional

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def build_historic_profile_table_to_delta(
    df: DataFrame,
    qtr_col: str,
    output_table: str,
    columns: Optional[list[str]] = None,
    treat_blank_strings_as_missing: bool = True,
    include_exact_distinct: bool = True,
    include_approx_distinct: bool = False,
    include_string_length_stats: bool = True,
    percentile_accuracy: int = 10000,
    batch_size: int = 50,
    mode: str = "overwrite",  # "overwrite" or "append"
):
    """
    Build historic profile table and write incrementally to a Delta table.

    This avoids large Spark lineage and is stable for wide tables.
    """

    if qtr_col not in df.columns:
        raise ValueError(f"{qtr_col} not found in DataFrame")

    all_cols = df.columns

    if columns is None:
        cols_to_profile = [c for c in all_cols if c != qtr_col]
    else:
        cols_to_profile = columns

    # Get quarters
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
        raise ValueError("No quarters found")

    first_write = True if mode == "overwrite" else False

    for qtr_value in quarter_values:
        print(f"Processing quarter: {qtr_value}")

        qtr_slice = (
            df.filter(F.col(qtr_col) == F.lit(qtr_value))
            .select(*cols_to_profile)
            .persist()
        )

        try:
            # materialize slice once
            _ = qtr_slice.count()

            qtr_profile = (
                profile_spark_df(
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
                .withColumn(qtr_col, F.lit(qtr_value))
                .withColumn("profile_run_ts", F.current_timestamp())
            )

            write_mode = "overwrite" if first_write else "append"

            (
                qtr_profile.write.format("delta")
                .mode(write_mode)
                .option("overwriteSchema", "true")
                .saveAsTable(output_table)
            )

            first_write = False

        finally:
            qtr_slice.unpersist()

    print(f"Finished building historic profile table: {output_table}")
