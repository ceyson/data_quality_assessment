from __future__ import annotations

from typing import Optional
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import NumericType


def build_row_level_threshold_table(
    df: DataFrame,
    key_cols: list[str],
    qtr_col: str,
    field_rule_candidate_df: DataFrame,
    fields_abs_delta: Optional[list[str]] = None,
    fields_rel_delta: Optional[list[str]] = None,
    rel_delta_prior_floor: float = 1e-12,
    min_pairs_required: int = 100,
    abs_delta_multiplier: float = 1.25,
    rel_delta_multiplier: float = 1.25,
    percentile_accuracy: int = 10000,
) -> DataFrame:
    """
    Build automated row-level delta thresholds from historical adjacent-quarter matched rows.

    Output grain:
        one row per field

    Thresholds are derived from empirical historical matched-key transitions.
    """
    if not key_cols:
        raise ValueError("key_cols must be non-empty.")
    if qtr_col not in df.columns:
        raise ValueError(f"Quarter column '{qtr_col}' not found in df.")

    required_rule_cols = {"field", "is_identifier_candidate"}
    missing_rule_cols = required_rule_cols - set(field_rule_candidate_df.columns)
    if missing_rule_cols:
        raise ValueError(
            f"field_rule_candidate_df is missing required columns: {sorted(missing_rule_cols)}"
        )

    schema_map = {f.name: f.dataType for f in df.schema.fields}
    numeric_fields = [
        c
        for c, dtype in schema_map.items()
        if isinstance(dtype, NumericType) and c not in set(key_cols + [qtr_col])
    ]

    id_like_fields = {
        r["field"]
        for r in field_rule_candidate_df.select(
            "field", "is_identifier_candidate"
        ).collect()
        if bool(r["is_identifier_candidate"])
    }

    default_numeric_fields = [c for c in numeric_fields if c not in id_like_fields]

    abs_fields = (
        fields_abs_delta if fields_abs_delta is not None else default_numeric_fields
    )
    rel_fields = (
        fields_rel_delta if fields_rel_delta is not None else default_numeric_fields
    )

    abs_fields = [c for c in abs_fields if c in numeric_fields]
    rel_fields = [c for c in rel_fields if c in numeric_fields]

    threshold_fields = sorted(set(abs_fields) | set(rel_fields))
    if not threshold_fields:
        raise ValueError(
            "No numeric fields available for row-level threshold derivation."
        )

    quarter_values = [
        r[qtr_col]
        for r in (
            df.select(qtr_col)
            .where(F.col(qtr_col).isNotNull())
            .distinct()
            .orderBy(qtr_col)
            .collect()
        )
    ]
    if len(quarter_values) < 2:
        raise ValueError("Need at least two quarters to build row-level thresholds.")

    pair_results = []

    for i in range(1, len(quarter_values)):
        prior_qtr = quarter_values[i - 1]
        current_qtr = quarter_values[i]

        prior_df = df.filter(F.col(qtr_col) == F.lit(prior_qtr)).select(
            *key_cols, *threshold_fields
        )
        current_df = df.filter(F.col(qtr_col) == F.lit(current_qtr)).select(
            *key_cols, *threshold_fields
        )

        prior_alias_cols = [F.col(k) for k in key_cols] + [
            F.col(c).cast("double").alias(f"{c}__prior") for c in threshold_fields
        ]
        current_alias_cols = [F.col(k) for k in key_cols] + [
            F.col(c).cast("double").alias(f"{c}__current") for c in threshold_fields
        ]

        matched_df = prior_df.select(*prior_alias_cols).join(
            current_df.select(*current_alias_cols),
            on=key_cols,
            how="inner",
        )

        struct_exprs = []
        for c in threshold_fields:
            prior_col = F.col(f"{c}__prior")
            current_col = F.col(f"{c}__current")
            abs_delta = F.abs(current_col - prior_col)
            rel_delta = F.when(
                prior_col.isNotNull()
                & current_col.isNotNull()
                & (F.abs(prior_col) > F.lit(rel_delta_prior_floor)),
                abs_delta / F.abs(prior_col),
            )

            struct_exprs.append(
                F.struct(
                    F.lit(c).alias("field"),
                    abs_delta.alias("abs_delta"),
                    rel_delta.alias("rel_delta"),
                )
            )

        pair_long = matched_df.select(
            F.explode(F.array(*struct_exprs)).alias("x")
        ).select("x.*")

        pair_summary = pair_long.groupBy("field").agg(
            F.count(F.col("abs_delta")).cast("long").alias("pair_count"),
            F.expr(f"percentile_approx(abs_delta, 0.95, {percentile_accuracy})")
            .cast("double")
            .alias("abs_delta_p95"),
            F.expr(f"percentile_approx(abs_delta, 0.99, {percentile_accuracy})")
            .cast("double")
            .alias("abs_delta_p99"),
            F.count(F.col("rel_delta")).cast("long").alias("rel_pair_count"),
            F.expr(f"percentile_approx(rel_delta, 0.95, {percentile_accuracy})")
            .cast("double")
            .alias("rel_delta_p95"),
            F.expr(f"percentile_approx(rel_delta, 0.99, {percentile_accuracy})")
            .cast("double")
            .alias("rel_delta_p99"),
        )

        pair_results.append(pair_summary)

    hist_thresholds = pair_results[0]
    for other in pair_results[1:]:
        hist_thresholds = hist_thresholds.unionByName(other)

    return (
        hist_thresholds.groupBy("field")
        .agg(
            F.sum("pair_count").cast("long").alias("pair_count"),
            F.sum("rel_pair_count").cast("long").alias("rel_pair_count"),
            F.expr(f"percentile_approx(abs_delta_p95, 0.5, {percentile_accuracy})")
            .cast("double")
            .alias("hist_abs_delta_p95"),
            F.expr(f"percentile_approx(abs_delta_p99, 0.5, {percentile_accuracy})")
            .cast("double")
            .alias("hist_abs_delta_p99"),
            F.expr(f"percentile_approx(rel_delta_p95, 0.5, {percentile_accuracy})")
            .cast("double")
            .alias("hist_rel_delta_p95"),
            F.expr(f"percentile_approx(rel_delta_p99, 0.5, {percentile_accuracy})")
            .cast("double")
            .alias("hist_rel_delta_p99"),
        )
        .withColumn(
            "apply_abs_delta_check", F.col("pair_count") >= F.lit(min_pairs_required)
        )
        .withColumn(
            "apply_rel_delta_check",
            F.col("rel_pair_count") >= F.lit(min_pairs_required),
        )
        .withColumn(
            "abs_delta_warn_threshold",
            F.greatest(
                F.col("hist_abs_delta_p99"),
                F.col("hist_abs_delta_p95") * F.lit(abs_delta_multiplier),
            ),
        )
        .withColumn(
            "rel_delta_warn_threshold",
            F.greatest(
                F.col("hist_rel_delta_p99"),
                F.col("hist_rel_delta_p95") * F.lit(rel_delta_multiplier),
            ),
        )
        .select(
            "field",
            "pair_count",
            "rel_pair_count",
            "hist_abs_delta_p95",
            "hist_abs_delta_p99",
            "hist_rel_delta_p95",
            "hist_rel_delta_p99",
            "apply_abs_delta_check",
            "apply_rel_delta_check",
            "abs_delta_warn_threshold",
            "rel_delta_warn_threshold",
        )
        .orderBy("field")
    )
