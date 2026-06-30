"""
column_checks — Column-level aggregate scoring against historical rules.

Compares the current quarter's profile to the historical rule candidates,
evaluates structural and statistical rules, applies overrides, and emits
a long-form audit DataFrame.
"""

from __future__ import annotations

import logging
from datetime import datetime
from functools import reduce
from typing import Optional

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

logger = logging.getLogger("auto_dq.column_checks")


# ── Override helpers ────────────────────────────────────────────────────

def _apply_overrides(
    results_df: DataFrame,
    overrides_df: Optional[DataFrame],
) -> DataFrame:
    """Apply overrides to modify severity or disable rules in the results."""
    if overrides_df is None:
        return results_df

    required = {"field", "rule_name", "override_type", "override_value"}
    if not required.issubset(set(overrides_df.columns)):
        logger.warning(
            "overrides_df missing required columns %s; skipping overrides",
            sorted(required - set(overrides_df.columns)),
        )
        return results_df

    # Expand wildcard overrides into specific matches.
    # Priority: specific (field+rule) > field wildcard > rule wildcard
    # 1. Disable overrides
    disable_df = overrides_df.filter(F.col("override_type") == "disable")
    if disable_df.count() > 0:
        # Build condition for disabling
        disable_specific = disable_df.filter(
            (F.col("field") != "*") & (F.col("rule_name") != "*")
        )
        disable_field_wild = disable_df.filter(
            (F.col("field") != "*") & (F.col("rule_name") == "*")
        )
        disable_rule_wild = disable_df.filter(
            (F.col("field") == "*") & (F.col("rule_name") != "*")
        )

        # Mark disabled rows
        results_df = results_df.withColumn("_disabled", F.lit(False))

        if disable_specific.count() > 0:
            disable_keys = disable_specific.select(
                F.col("field").alias("_d_field"),
                F.col("rule_name").alias("_d_rule"),
            )
            results_df = (
                results_df.join(
                    disable_keys,
                    (F.col("field") == F.col("_d_field"))
                    & (F.col("rule_name") == F.col("_d_rule")),
                    "left",
                )
                .withColumn(
                    "_disabled",
                    F.col("_disabled") | F.col("_d_field").isNotNull(),
                )
                .drop("_d_field", "_d_rule")
            )

        if disable_field_wild.count() > 0:
            disable_fields = [
                r["field"] for r in disable_field_wild.select("field").collect()
            ]
            results_df = results_df.withColumn(
                "_disabled",
                F.col("_disabled") | F.col("field").isin(disable_fields),
            )

        if disable_rule_wild.count() > 0:
            disable_rules = [
                r["rule_name"]
                for r in disable_rule_wild.select("rule_name").collect()
            ]
            results_df = results_df.withColumn(
                "_disabled",
                F.col("_disabled") | F.col("rule_name").isin(disable_rules),
            )

        results_df = results_df.withColumn(
            "status",
            F.when(F.col("_disabled"), F.lit("DISABLED")).otherwise(F.col("status")),
        ).withColumn(
            "severity",
            F.when(F.col("_disabled"), F.lit("DISABLED")).otherwise(
                F.col("severity")
            ),
        ).drop("_disabled")

    # 2. Severity overrides
    sev_df = overrides_df.filter(F.col("override_type") == "severity")
    if sev_df.count() > 0:
        sev_specific = sev_df.filter(
            (F.col("field") != "*") & (F.col("rule_name") != "*")
        )
        sev_rule_wild = sev_df.filter(
            (F.col("field") == "*") & (F.col("rule_name") != "*")
        )

        # Apply rule-wide severity first (lower priority)
        if sev_rule_wild.count() > 0:
            sev_map = {
                r["rule_name"]: r["override_value"]
                for r in sev_rule_wild.select("rule_name", "override_value").collect()
            }
            for rn, new_sev in sev_map.items():
                results_df = results_df.withColumn(
                    "severity",
                    F.when(
                        (F.col("rule_name") == rn)
                        & (F.col("status") != "DISABLED")
                        & (F.col("status") != "SKIP")
                        & (F.col("status") != "PASS"),
                        F.lit(new_sev),
                    ).otherwise(F.col("severity")),
                ).withColumn(
                    "status",
                    F.when(
                        (F.col("rule_name") == rn)
                        & F.col("status").isin("FAIL", "WARN", "INFO"),
                        F.lit(new_sev),
                    ).otherwise(F.col("status")),
                )

        # Apply specific severity (higher priority, overwrites rule-wide)
        if sev_specific.count() > 0:
            for r in sev_specific.select(
                "field", "rule_name", "override_value"
            ).collect():
                results_df = results_df.withColumn(
                    "severity",
                    F.when(
                        (F.col("field") == r["field"])
                        & (F.col("rule_name") == r["rule_name"])
                        & (F.col("status") != "DISABLED")
                        & (F.col("status") != "SKIP")
                        & (F.col("status") != "PASS"),
                        F.lit(r["override_value"]),
                    ).otherwise(F.col("severity")),
                ).withColumn(
                    "status",
                    F.when(
                        (F.col("field") == r["field"])
                        & (F.col("rule_name") == r["rule_name"])
                        & F.col("status").isin("FAIL", "WARN", "INFO"),
                        F.lit(r["override_value"]),
                    ).otherwise(F.col("status")),
                )

    return results_df


# ── Main check function ────────────────────────────────────────────────

def run_aggregate_profile_checks(
    qa_profile_df: DataFrame,
    field_rule_candidate_df: DataFrame,
    current_qtr: Optional[object] = None,
    include_passed: bool = False,
    include_skipped: bool = False,
    overrides_df: Optional[DataFrame] = None,
    mean_drift_k: float = 3.0,
    run_id: Optional[str] = None,
    source_label: Optional[str] = None,
    dataset_label: Optional[str] = None,
) -> DataFrame:
    """
    Compare the current QA profile to historical field rule candidates and
    emit aggregate field-level DQ test results.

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
    overrides_df : DataFrame | None
        Optional overrides table with columns: field, rule_name,
        override_type, override_value.
    mean_drift_k : float
        Number of historical standard deviations for mean drift threshold.
    run_id : str | None
        Pipeline run identifier.
    source_label : str | None
        Pipeline/job identifier.
    dataset_label : str | None
        Dataset identifier.

    Returns
    -------
    DataFrame
        Long-form DQ results table with one row per field × rule_name.
    """
    qa_required = {
        "field",
        "field_type",
        "row_count",
        "null_count",
        "missing_count",
        "blank_count",
        "zero_count",
        "null_pct",
        "missing_pct",
        "blank_pct",
        "zero_pct",
        "distinct_count_final",
        "distinct_pct",
        "min_value",
        "max_value",
        "mean_value",
        "stddev",
        "min_length",
        "max_length",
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
        "is_identifier_candidate",
        "max_missing_pct",
        "max_zero_pct",
        "min_distinct_count",
        "max_distinct_count",
        "min_distinct_pct",
        "historical_min_value",
        "historical_max_value",
        "avg_mean_value",
        "avg_stddev",
        "min_stddev",
        "max_stddev",
        "historical_min_length",
        "historical_max_length",
        "min_row_count",
        "max_row_count",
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

    logger.info("Running aggregate profile checks")

    # ── Detect schema-level changes (new/dropped fields) ────────────
    qa_fields = set(
        r["field"] for r in qa_profile_df.select("field").distinct().collect()
    )
    hist_fields = set(
        r["field"]
        for r in field_rule_candidate_df.select("field").distinct().collect()
    )

    spark = qa_profile_df.sparkSession
    schema_results: list[DataFrame] = []
    run_ts = datetime.utcnow()

    # New fields (in current data but not in historical rules).
    new_fields = qa_fields - hist_fields
    if new_fields:
        new_rows = [
            (
                f,
                "new_field_detected",
                "schema",
                "structural",
                "INFO",
                "INFO",
                True,
                True,
                None,
                "present in current data",
                f"Field '{f}' exists in current data but has no historical rules.",
            )
            for f in sorted(new_fields)
        ]
        new_df = spark.createDataFrame(
            new_rows,
            "field string, rule_name string, rule_class string, tier string, "
            "severity string, status string, is_applicable boolean, "
            "is_triggered boolean, historical_value string, "
            "current_value string, message string",
        )
        schema_results.append(new_df)

    # Dropped fields (in historical rules but not in current data).
    dropped_fields = hist_fields - qa_fields
    if dropped_fields:
        dropped_rows = [
            (
                f,
                "field_missing_from_data",
                "schema",
                "structural",
                "WARN",
                "WARN",
                True,
                True,
                "present in historical rules",
                "absent from current data",
                f"Field '{f}' has historical rules but is absent from current data.",
            )
            for f in sorted(dropped_fields)
        ]
        dropped_df = spark.createDataFrame(
            dropped_rows,
            "field string, rule_name string, rule_class string, tier string, "
            "severity string, status string, is_applicable boolean, "
            "is_triggered boolean, historical_value string, "
            "current_value string, message string",
        )
        schema_results.append(dropped_df)

    # ── Join current profile with historical rules ──────────────────
    joined = (
        qa_profile_df.alias("qa")
        .join(field_rule_candidate_df.alias("hist"), on="field", how="left")
        .select(
            F.col("field"),
            F.col("qa.field_type").alias("qa_field_type"),
            F.col("hist.field_type").alias("hist_field_type"),
            F.col("qa.row_count"),
            F.col("qa.null_count"),
            F.col("qa.missing_count"),
            F.col("qa.blank_count"),
            F.col("qa.zero_count"),
            F.col("qa.null_pct"),
            F.col("qa.missing_pct"),
            F.col("qa.blank_pct"),
            F.col("qa.zero_pct"),
            F.col("qa.distinct_count_final"),
            F.col("qa.distinct_pct"),
            F.col("qa.min_value"),
            F.col("qa.max_value"),
            F.col("qa.mean_value"),
            F.col("qa.stddev"),
            F.col("qa.min_length"),
            F.col("qa.max_length"),
            F.col("hist.is_historically_never_null"),
            F.col("hist.is_historically_never_missing"),
            F.col("hist.is_historically_blank_free"),
            F.col("hist.is_historically_never_zero"),
            F.col("hist.is_always_nonnegative"),
            F.col("hist.is_always_nonpositive"),
            F.col("hist.is_constant_historically"),
            F.col("hist.is_identifier_candidate"),
            F.col("hist.max_missing_pct"),
            F.col("hist.max_zero_pct"),
            F.col("hist.min_distinct_count"),
            F.col("hist.max_distinct_count"),
            F.col("hist.min_distinct_pct"),
            F.col("hist.historical_min_value"),
            F.col("hist.historical_max_value"),
            F.col("hist.avg_mean_value"),
            F.col("hist.avg_stddev"),
            F.col("hist.min_stddev"),
            F.col("hist.max_stddev"),
            F.col("hist.historical_min_length"),
            F.col("hist.historical_max_length"),
            F.col("hist.min_row_count"),
            F.col("hist.max_row_count"),
        )
    )

    # Persist joined — it's tiny (one row per field) but read by every rule.
    joined = joined.persist()

    # ── Rule evaluation helper ──────────────────────────────────────

    def _make_rule_result(
        df: DataFrame,
        rule_name: str,
        rule_class: str,
        tier: str,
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
            F.lit(tier).alias("tier"),
            F.lit(severity).alias("severity"),
            applicable_condition.alias("is_applicable"),
            fail_condition.alias("is_triggered"),
            historical_value_expr.cast("string").alias("historical_value"),
            current_value_expr.cast("string").alias("current_value"),
            message_expr.alias("message"),
        ]

        result = df.select(*select_exprs).withColumn(
            "status",
            F.when(~F.col("is_applicable"), F.lit("SKIP"))
            .when(F.col("is_triggered"), F.lit(severity))
            .otherwise(F.lit("PASS")),
        )

        if include_skipped and include_passed:
            return result
        if include_skipped and not include_passed:
            return result.filter(F.col("status") != "PASS")
        if include_passed and not include_skipped:
            return result.filter(F.col("status") != "SKIP")
        return result.filter(F.col("status").isin("FAIL", "WARN", "INFO"))

    rule_results: list[DataFrame] = []

    # ── Tier 1: Structural ──────────────────────────────────────────

    rule_results.append(
        _make_rule_result(
            joined,
            "historically_never_null",
            "completeness",
            "structural",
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
            "structural",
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
            "structural",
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
            "structural",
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
            "structural",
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
            "structural",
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

    # Schema type drift.
    rule_results.append(
        _make_rule_result(
            joined,
            "schema_type_drift",
            "schema",
            "structural",
            "WARN",
            F.col("hist_field_type").isNotNull(),
            F.col("qa_field_type") != F.col("hist_field_type"),
            F.col("hist_field_type"),
            F.col("qa_field_type"),
            F.concat(
                F.lit("Field type changed from "),
                F.col("hist_field_type"),
                F.lit(" to "),
                F.col("qa_field_type"),
            ),
        )
    )

    # ── Tier 2: Statistical ─────────────────────────────────────────

    rule_results.append(
        _make_rule_result(
            joined,
            "missing_pct_drift",
            "drift",
            "statistical",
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
            "statistical",
            "WARN",
            F.col("max_zero_pct").isNotNull(),
            F.col("zero_pct").isNotNull()
            & (F.col("zero_pct") > F.col("max_zero_pct")),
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
            "statistical",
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
                F.lit("Distinct count outside historical range. range=["),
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
            "unexpected_degeneracy",
            "cardinality",
            "statistical",
            "WARN",
            F.coalesce(~F.col("is_constant_historically"), F.lit(False)),
            F.col("distinct_count_final") == 1,
            F.lit("historically non-constant"),
            F.col("distinct_count_final"),
            F.concat(
                F.lit("Historically non-constant field collapsed. distinct_count_final="),
                F.col("distinct_count_final").cast("string"),
            ),
        )
    )

    rule_results.append(
        _make_rule_result(
            joined,
            "min_value_below_history",
            "range_drift",
            "statistical",
            "WARN",
            F.col("historical_min_value").isNotNull()
            & F.col("min_value").isNotNull(),
            F.col("min_value") < F.col("historical_min_value"),
            F.col("historical_min_value"),
            F.col("min_value"),
            F.concat(
                F.lit("Current min below historical. historical_min="),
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
            "statistical",
            "WARN",
            F.col("historical_max_value").isNotNull()
            & F.col("max_value").isNotNull(),
            F.col("max_value") > F.col("historical_max_value"),
            F.col("historical_max_value"),
            F.col("max_value"),
            F.concat(
                F.lit("Current max above historical. historical_max="),
                F.col("historical_max_value").cast("string"),
                F.lit(", current="),
                F.col("max_value").cast("string"),
            ),
        )
    )

    # Mean drift: current mean outside historical mean ± k × historical stddev.
    rule_results.append(
        _make_rule_result(
            joined,
            "mean_drift",
            "distribution",
            "statistical",
            "WARN",
            F.col("avg_mean_value").isNotNull()
            & F.col("avg_stddev").isNotNull()
            & (F.col("avg_stddev") > 0)
            & F.col("mean_value").isNotNull(),
            F.abs(F.col("mean_value") - F.col("avg_mean_value"))
            > (F.lit(mean_drift_k) * F.col("avg_stddev")),
            F.concat(
                F.lit("mean="),
                F.col("avg_mean_value").cast("string"),
                F.lit(" ± "),
                F.lit(mean_drift_k).cast("string"),
                F.lit("×stddev="),
                F.col("avg_stddev").cast("string"),
            ),
            F.col("mean_value"),
            F.concat(
                F.lit("Mean drift detected. historical_mean="),
                F.col("avg_mean_value").cast("string"),
                F.lit(", k="),
                F.lit(mean_drift_k).cast("string"),
                F.lit(", historical_stddev="),
                F.col("avg_stddev").cast("string"),
                F.lit(", current_mean="),
                F.col("mean_value").cast("string"),
            ),
        )
    )

    # Stddev instability: current stddev outside historical [min, max] stddev range.
    rule_results.append(
        _make_rule_result(
            joined,
            "stddev_instability",
            "distribution",
            "statistical",
            "WARN",
            F.col("min_stddev").isNotNull()
            & F.col("max_stddev").isNotNull()
            & F.col("stddev").isNotNull(),
            (F.col("stddev") < F.col("min_stddev"))
            | (F.col("stddev") > F.col("max_stddev")),
            F.concat(
                F.lit("["),
                F.col("min_stddev").cast("string"),
                F.lit(", "),
                F.col("max_stddev").cast("string"),
                F.lit("]"),
            ),
            F.col("stddev"),
            F.concat(
                F.lit("Stddev outside historical range. range=["),
                F.col("min_stddev").cast("string"),
                F.lit(", "),
                F.col("max_stddev").cast("string"),
                F.lit("], current="),
                F.col("stddev").cast("string"),
            ),
        )
    )

    # String length bounds: current min/max length outside historical bounds.
    rule_results.append(
        _make_rule_result(
            joined,
            "string_length_bounds",
            "format",
            "statistical",
            "WARN",
            F.col("historical_min_length").isNotNull()
            & F.col("historical_max_length").isNotNull()
            & F.col("min_length").isNotNull(),
            (F.col("min_length") < F.col("historical_min_length"))
            | (F.col("max_length") > F.col("historical_max_length")),
            F.concat(
                F.lit("length range ["),
                F.col("historical_min_length").cast("string"),
                F.lit(", "),
                F.col("historical_max_length").cast("string"),
                F.lit("]"),
            ),
            F.concat(
                F.lit("["),
                F.col("min_length").cast("string"),
                F.lit(", "),
                F.col("max_length").cast("string"),
                F.lit("]"),
            ),
            F.concat(
                F.lit("String length outside historical bounds. historical=["),
                F.col("historical_min_length").cast("string"),
                F.lit(", "),
                F.col("historical_max_length").cast("string"),
                F.lit("], current=["),
                F.col("min_length").cast("string"),
                F.lit(", "),
                F.col("max_length").cast("string"),
                F.lit("]"),
            ),
        )
    )

    # Row count outside history (evaluated once per table, emitted on first field row).
    rule_results.append(
        _make_rule_result(
            joined,
            "row_count_outside_history",
            "population",
            "statistical",
            "WARN",
            F.col("min_row_count").isNotNull()
            & F.col("max_row_count").isNotNull(),
            (F.col("row_count") < F.col("min_row_count"))
            | (F.col("row_count") > F.col("max_row_count")),
            F.concat(
                F.lit("["),
                F.col("min_row_count").cast("string"),
                F.lit(", "),
                F.col("max_row_count").cast("string"),
                F.lit("]"),
            ),
            F.col("row_count"),
            F.concat(
                F.lit("Row count outside historical range. range=["),
                F.col("min_row_count").cast("string"),
                F.lit(", "),
                F.col("max_row_count").cast("string"),
                F.lit("], current="),
                F.col("row_count").cast("string"),
            ),
        )
    )

    # Identifier uniqueness drop.
    rule_results.append(
        _make_rule_result(
            joined,
            "identifier_uniqueness_drop",
            "cardinality",
            "statistical",
            "WARN",
            F.coalesce(F.col("is_identifier_candidate"), F.lit(False)),
            F.col("distinct_pct").isNotNull()
            & F.col("min_distinct_pct").isNotNull()
            & (F.col("distinct_pct") < F.col("min_distinct_pct")),
            F.col("min_distinct_pct"),
            F.col("distinct_pct"),
            F.concat(
                F.lit("Identifier field distinct_pct dropped. historical_min="),
                F.col("min_distinct_pct").cast("string"),
                F.lit(", current="),
                F.col("distinct_pct").cast("string"),
            ),
        )
    )

    # ── Combine all profile-based results ───────────────────────────
    joined.unpersist()
    results_df = reduce(lambda a, b: a.unionByName(b), rule_results)

    # Add schema-level results (new/dropped fields) if any.
    if schema_results:
        # Schema results have a slightly different column set — align.
        for sr in schema_results:
            sr_aligned = sr.select(
                F.col("field"),
                F.lit(None).cast("string").alias("field_type"),
                F.col("rule_name"),
                F.col("rule_class"),
                F.col("tier"),
                F.col("severity"),
                F.col("is_applicable"),
                F.col("is_triggered"),
                F.col("historical_value"),
                F.col("current_value"),
                F.col("message"),
                F.col("status"),
            )
            results_df = results_df.unionByName(sr_aligned, allowMissingColumns=True)

    # Break lineage — the 15-rule union creates a massive plan (~30 MiB)
    # that is expensive to serialize and re-derive downstream.
    results_df = results_df.localCheckpoint(eager=True)

    # Ensure tier column exists for profile-based rules.
    if "tier" not in results_df.columns:
        results_df = results_df.withColumn("tier", F.lit(None).cast("string"))

    # ── Apply overrides ─────────────────────────────────────────────
    results_df = _apply_overrides(results_df, overrides_df)

    # ── Stamp versioning and metadata ───────────────────────────────
    if current_qtr is not None:
        results_df = results_df.withColumn("qtr", F.lit(current_qtr))
    results_df = results_df.withColumn(
        "run_timestamp", F.lit(run_ts).cast("timestamp")
    )
    if run_id is not None:
        results_df = results_df.withColumn("run_id", F.lit(run_id))
    if source_label is not None:
        results_df = results_df.withColumn("source_label", F.lit(source_label))
    if dataset_label is not None:
        results_df = results_df.withColumn("dataset_label", F.lit(dataset_label))

    # ── Final ordering ──────────────────────────────────────────────
    severity_rank = (
        F.when(F.col("status") == "FAIL", F.lit(1))
        .when(F.col("status") == "WARN", F.lit(2))
        .when(F.col("status") == "INFO", F.lit(3))
        .when(F.col("status") == "PASS", F.lit(4))
        .when(F.col("status") == "DISABLED", F.lit(5))
        .otherwise(F.lit(6))
    )

    results_df = (
        results_df.withColumn("_rank", severity_rank)
        .orderBy("_rank", "rule_name", "field")
        .drop("_rank")
    )

    logger.info("Aggregate profile checks complete")
    return results_df


# ── Allowed-value-set check (requires raw data) ────────────────────────

def check_allowed_values(
    current_data_df: DataFrame,
    allowed_value_sets_df: DataFrame,
    current_qtr: Optional[object] = None,
    run_id: Optional[str] = None,
    source_label: Optional[str] = None,
    dataset_label: Optional[str] = None,
) -> DataFrame:
    """
    Check low-cardinality fields for values outside the historical allowed set.

    Parameters
    ----------
    current_data_df : DataFrame
        Raw current quarter data.
    allowed_value_sets_df : DataFrame
        Output of ``collect_allowed_value_sets()`` with columns:
        field, allowed_values (array<string>).
    current_qtr : optional
        Quarter identifier.
    run_id, source_label, dataset_label : str | None
        Versioning columns.

    Returns
    -------
    DataFrame
        Audit rows for fields with disallowed values.
    """
    spark = current_data_df.sparkSession
    run_ts = datetime.utcnow()

    avs_rows = allowed_value_sets_df.select("field", "allowed_values").collect()
    available_cols = set(current_data_df.columns)

    # Filter to fields that exist in current data and have allowed values.
    valid_fields = [
        (row["field"], set(row["allowed_values"]))
        for row in avs_rows
        if row["field"] in available_cols and row["allowed_values"]
    ]

    if not valid_fields:
        result = spark.createDataFrame(
            [],
            "field string, rule_name string, rule_class string, tier string, "
            "severity string, status string, is_applicable boolean, "
            "is_triggered boolean, historical_value string, "
            "current_value string, message string",
        )
    else:
        # Vectorized: unpivot all AVS fields in a single pass, then compare.
        field_names = [f for f, _ in valid_fields]
        stack_exprs = ", ".join(
            f"'{f}', CAST(`{f}` AS STRING)" for f in field_names
        )
        current_distinct = (
            current_data_df.selectExpr(
                f"stack({len(field_names)}, {stack_exprs}) as (field_name, field_value)"
            )
            .filter(F.col("field_value").isNotNull())
            .groupBy("field_name")
            .agg(F.collect_set("field_value").alias("current_values"))
        )

        # Build allowed values lookup as a DataFrame for the join.
        allowed_lookup = spark.createDataFrame(
            [(f, sorted(vals)[:100]) for f, vals in valid_fields],
            "field_name string, allowed_values array<string>",
        )

        # Join and compute disallowed values using array_except.
        violations_df = (
            current_distinct.join(allowed_lookup, on="field_name", how="inner")
            .withColumn(
                "disallowed",
                F.array_except(F.col("current_values"), F.col("allowed_values")),
            )
            .filter(F.size("disallowed") > 0)
            .select(
                F.col("field_name").alias("field"),
                F.lit("allowed_value_violation").alias("rule_name"),
                F.lit("cardinality").alias("rule_class"),
                F.lit("statistical").alias("tier"),
                F.lit("WARN").alias("severity"),
                F.lit("WARN").alias("status"),
                F.lit(True).alias("is_applicable"),
                F.lit(True).alias("is_triggered"),
                F.slice(
                    F.sort_array(F.col("allowed_values")), 1, 20
                ).cast("string").alias("historical_value"),
                F.slice(
                    F.sort_array(F.col("disallowed")), 1, 10
                ).cast("string").alias("current_value"),
                F.concat(
                    F.lit("Field '"),
                    F.col("field_name"),
                    F.lit("' contains "),
                    F.size("disallowed").cast("string"),
                    F.lit(" disallowed value(s): "),
                    F.slice(
                        F.sort_array(F.col("disallowed")), 1, 10
                    ).cast("string"),
                ).alias("message"),
            )
        )
        result = violations_df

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

    logger.info("Allowed value checks complete")
    return result
