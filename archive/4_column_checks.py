from __future__ import annotations

from functools import reduce
from typing import Optional

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def run_aggregate_profile_checks(
    qa_profile_df: DataFrame,
    field_rule_candidate_df: DataFrame,
    current_qtr: Optional[object] = None,
    include_passed: bool = False,
    include_skipped: bool = False,
) -> DataFrame:
    """
    Compare the current QA profile to historical field rule candidates and emit
    aggregate field-level DQ test results.

    Parameters
    ----------
    qa_profile_df : DataFrame
        Current-quarter profile table with one row per field.
    field_rule_candidate_df : DataFrame
        Historical field-level summary / rule-candidate table.
    current_qtr : optional
        Optional quarter value to stamp onto the result rows.
    include_passed : bool
        If True, include PASS rows in the output.
    include_skipped : bool
        If True, include SKIP rows for non-applicable rules.

    Returns
    -------
    DataFrame
        Long-form DQ results table with one row per field x rule_name.
    """
    qa_required = {
        "field",
        "field_type",
        "null_count",
        "missing_count",
        "blank_count",
        "zero_count",
        "null_pct",
        "missing_pct",
        "blank_pct",
        "zero_pct",
        "distinct_count_final",
        "min_value",
        "max_value",
    }
    rule_required = {
        "field",
        "field_type",
        "is_historically_never_null",
        "is_historically_never_missing",
        "is_historically_blank_free",
        "is_historically_never_zero",
        "is_always_nonnegative",
        "is_always_nonpositive",
        "is_constant_historically",
        "max_missing_pct",
        "max_zero_pct",
        "min_distinct_count",
        "max_distinct_count",
        "historical_min_value",
        "historical_max_value",
    }

    qa_missing = qa_required - set(qa_profile_df.columns)
    rule_missing = rule_required - set(field_rule_candidate_df.columns)

    if qa_missing:
        raise ValueError(
            f"qa_profile_df is missing required columns: {sorted(qa_missing)}"
        )
    if rule_missing:
        raise ValueError(
            f"field_rule_candidate_df is missing required columns: {sorted(rule_missing)}"
        )

    joined = (
        qa_profile_df.alias("qa")
        .join(field_rule_candidate_df.alias("hist"), on="field", how="left")
        .select(
            F.col("field"),
            F.col("qa.field_type").alias("qa_field_type"),
            F.col("hist.field_type").alias("hist_field_type"),
            F.col("qa.null_count"),
            F.col("qa.missing_count"),
            F.col("qa.blank_count"),
            F.col("qa.zero_count"),
            F.col("qa.null_pct"),
            F.col("qa.missing_pct"),
            F.col("qa.blank_pct"),
            F.col("qa.zero_pct"),
            F.col("qa.distinct_count_final"),
            F.col("qa.min_value"),
            F.col("qa.max_value"),
            F.col("hist.is_historically_never_null"),
            F.col("hist.is_historically_never_missing"),
            F.col("hist.is_historically_blank_free"),
            F.col("hist.is_historically_never_zero"),
            F.col("hist.is_always_nonnegative"),
            F.col("hist.is_always_nonpositive"),
            F.col("hist.is_constant_historically"),
            F.col("hist.max_missing_pct"),
            F.col("hist.max_zero_pct"),
            F.col("hist.min_distinct_count"),
            F.col("hist.max_distinct_count"),
            F.col("hist.historical_min_value"),
            F.col("hist.historical_max_value"),
        )
    )

    def _make_rule_result(
        df: DataFrame,
        rule_name: str,
        rule_class: str,
        severity: str,
        applicable_condition,
        fail_condition,
        historical_value_expr,
        current_value_expr,
        message_expr,
    ) -> DataFrame:
        select_exprs = [
            F.col("field"),
            F.coalesce(F.col("hist_field_type"), F.col("qa_field_type")).alias(
                "field_type"
            ),
            F.lit(rule_name).alias("rule_name"),
            F.lit(rule_class).alias("rule_class"),
            F.lit(severity).alias("severity"),
            applicable_condition.alias("is_applicable"),
            fail_condition.alias("is_triggered"),
            historical_value_expr.cast("string").alias("historical_value"),
            current_value_expr.cast("string").alias("current_value"),
            message_expr.alias("message"),
        ]

        if current_qtr is not None:
            select_exprs.insert(0, F.lit(current_qtr).alias("qtr"))

        result = df.select(*select_exprs).withColumn(
            "status",
            F.when(~F.col("is_applicable"), F.lit("SKIP"))
            .when(
                F.col("is_triggered"), F.lit("FAIL" if severity == "FAIL" else "WARN")
            )
            .otherwise(F.lit("PASS")),
        )

        if include_skipped and include_passed:
            return result
        if include_skipped and not include_passed:
            return result.filter(F.col("status").isin("SKIP", "WARN", "FAIL"))
        if include_passed and not include_skipped:
            return result.filter(F.col("status") != "SKIP")
        return result.filter(F.col("status").isin("WARN", "FAIL"))

    rule_results = []

    rule_results.append(
        _make_rule_result(
            joined,
            "historically_never_null",
            "completeness",
            "FAIL",
            F.coalesce(F.col("is_historically_never_null"), F.lit(False)),
            F.col("null_count") > 0,
            F.lit("historical null_count always 0"),
            F.col("null_count"),
            F.concat(
                F.lit("Historically never null, but current null_count="),
                F.col("null_count").cast("string"),
            ),
        )
    )

    rule_results.append(
        _make_rule_result(
            joined,
            "historically_never_missing",
            "completeness",
            "FAIL",
            F.coalesce(F.col("is_historically_never_missing"), F.lit(False)),
            F.col("missing_count") > 0,
            F.lit("historical missing_count always 0"),
            F.col("missing_count"),
            F.concat(
                F.lit("Historically never missing, but current missing_count="),
                F.col("missing_count").cast("string"),
            ),
        )
    )

    rule_results.append(
        _make_rule_result(
            joined,
            "historically_blank_free",
            "completeness",
            "FAIL",
            F.coalesce(F.col("is_historically_blank_free"), F.lit(False)),
            F.col("blank_count") > 0,
            F.lit("historical blank_count always 0"),
            F.col("blank_count"),
            F.concat(
                F.lit("Historically blank-free, but current blank_count="),
                F.col("blank_count").cast("string"),
            ),
        )
    )

    rule_results.append(
        _make_rule_result(
            joined,
            "historically_never_zero",
            "zero_behavior",
            "FAIL",
            F.coalesce(F.col("is_historically_never_zero"), F.lit(False)),
            F.coalesce(F.col("zero_count"), F.lit(0)) > 0,
            F.lit("historical zero_count always 0"),
            F.col("zero_count"),
            F.concat(
                F.lit("Historically never zero, but current zero_count="),
                F.coalesce(F.col("zero_count"), F.lit(0)).cast("string"),
            ),
        )
    )

    rule_results.append(
        _make_rule_result(
            joined,
            "always_nonnegative",
            "range_sign",
            "FAIL",
            F.coalesce(F.col("is_always_nonnegative"), F.lit(False)),
            F.col("min_value").isNotNull() & (F.col("min_value") < 0),
            F.lit("historical min_value >= 0"),
            F.col("min_value"),
            F.concat(
                F.lit("Historically nonnegative, but current min_value="),
                F.col("min_value").cast("string"),
            ),
        )
    )

    rule_results.append(
        _make_rule_result(
            joined,
            "always_nonpositive",
            "range_sign",
            "FAIL",
            F.coalesce(F.col("is_always_nonpositive"), F.lit(False)),
            F.col("max_value").isNotNull() & (F.col("max_value") > 0),
            F.lit("historical max_value <= 0"),
            F.col("max_value"),
            F.concat(
                F.lit("Historically nonpositive, but current max_value="),
                F.col("max_value").cast("string"),
            ),
        )
    )

    rule_results.append(
        _make_rule_result(
            joined,
            "missing_pct_drift",
            "drift",
            "WARN",
            F.col("max_missing_pct").isNotNull(),
            F.col("missing_pct") > F.col("max_missing_pct"),
            F.col("max_missing_pct"),
            F.col("missing_pct"),
            F.concat(
                F.lit("Current missing_pct exceeds historical max. historical_max="),
                F.col("max_missing_pct").cast("string"),
                F.lit(", current="),
                F.col("missing_pct").cast("string"),
            ),
        )
    )

    rule_results.append(
        _make_rule_result(
            joined,
            "zero_pct_drift",
            "drift",
            "WARN",
            F.col("max_zero_pct").isNotNull(),
            F.col("zero_pct").isNotNull() & (F.col("zero_pct") > F.col("max_zero_pct")),
            F.col("max_zero_pct"),
            F.col("zero_pct"),
            F.concat(
                F.lit("Current zero_pct exceeds historical max. historical_max="),
                F.col("max_zero_pct").cast("string"),
                F.lit(", current="),
                F.col("zero_pct").cast("string"),
            ),
        )
    )

    rule_results.append(
        _make_rule_result(
            joined,
            "distinct_count_drift",
            "cardinality",
            "WARN",
            F.col("min_distinct_count").isNotNull()
            & F.col("max_distinct_count").isNotNull(),
            F.col("distinct_count_final").isNotNull()
            & (
                (F.col("distinct_count_final") < F.col("min_distinct_count"))
                | (F.col("distinct_count_final") > F.col("max_distinct_count"))
            ),
            F.concat(
                F.lit("["),
                F.col("min_distinct_count").cast("string"),
                F.lit(", "),
                F.col("max_distinct_count").cast("string"),
                F.lit("]"),
            ),
            F.col("distinct_count_final"),
            F.concat(
                F.lit(
                    "Current distinct_count_final outside historical range. historical_range=["
                ),
                F.col("min_distinct_count").cast("string"),
                F.lit(", "),
                F.col("max_distinct_count").cast("string"),
                F.lit("], current="),
                F.col("distinct_count_final").cast("string"),
            ),
        )
    )

    rule_results.append(
        _make_rule_result(
            joined,
            "min_value_below_history",
            "range_drift",
            "WARN",
            F.col("historical_min_value").isNotNull() & F.col("min_value").isNotNull(),
            F.col("min_value") < F.col("historical_min_value"),
            F.col("historical_min_value"),
            F.col("min_value"),
            F.concat(
                F.lit("Current min_value is below historical minimum. historical_min="),
                F.col("historical_min_value").cast("string"),
                F.lit(", current="),
                F.col("min_value").cast("string"),
            ),
        )
    )

    rule_results.append(
        _make_rule_result(
            joined,
            "max_value_above_history",
            "range_drift",
            "WARN",
            F.col("historical_max_value").isNotNull() & F.col("max_value").isNotNull(),
            F.col("max_value") > F.col("historical_max_value"),
            F.col("historical_max_value"),
            F.col("max_value"),
            F.concat(
                F.lit("Current max_value is above historical maximum. historical_max="),
                F.col("historical_max_value").cast("string"),
                F.lit(", current="),
                F.col("max_value").cast("string"),
            ),
        )
    )

    rule_results.append(
        _make_rule_result(
            joined,
            "unexpected_degeneracy",
            "cardinality",
            "WARN",
            F.coalesce(~F.col("is_constant_historically"), F.lit(False)),
            F.col("distinct_count_final") == 1,
            F.lit("historically non-constant"),
            F.col("distinct_count_final"),
            F.concat(
                F.lit(
                    "Historically non-constant field became degenerate with current distinct_count_final="
                ),
                F.col("distinct_count_final").cast("string"),
            ),
        )
    )

    results_df = reduce(lambda a, b: a.unionByName(b), rule_results)

    severity_rank = (
        F.when(F.col("status") == "FAIL", F.lit(1))
        .when(F.col("status") == "WARN", F.lit(2))
        .when(F.col("status") == "PASS", F.lit(3))
        .otherwise(F.lit(4))
    )

    return (
        results_df.withColumn("status_rank", severity_rank)
        .orderBy("status_rank", "rule_name", "field")
        .drop("status_rank")
    )
