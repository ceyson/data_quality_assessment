"""
rule_manifest — Explode boolean rule flags into a human-readable long-form table.

Transforms the wide-format rule candidate table (one row per field with boolean
flags) into a long-form manifest (one row per field × rule) showing which rules
are active for each field, with severity and derivation details.
"""

from __future__ import annotations

import logging
from typing import Optional

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

logger = logging.getLogger("auto_dq.rule_manifest")

# Mapping from boolean flag column → (rule_name, rule_class, tier, default_severity, threshold_description)
_FLAG_TO_RULE: list[tuple[str, str, str, str, str, str]] = [
    # (flag_col, rule_name, rule_class, tier, default_severity, threshold_desc)
    ("is_historically_never_null", "historically_never_null", "completeness", "structural", "FAIL", "null_count = 0 across all quarters"),
    ("is_historically_never_missing", "historically_never_missing", "completeness", "structural", "FAIL", "missing_count = 0 across all quarters"),
    ("is_historically_blank_free", "historically_blank_free", "completeness", "structural", "FAIL", "blank_count = 0 across all quarters"),
    ("is_historically_never_zero", "historically_never_zero", "zero_behavior", "structural", "FAIL", "zero_count = 0 across all quarters"),
    ("is_always_nonnegative", "always_nonnegative", "range_sign", "structural", "FAIL", "historical_min_value >= 0"),
    ("is_always_nonpositive", "always_nonpositive", "range_sign", "structural", "FAIL", "historical_max_value <= 0"),
    ("is_identifier_candidate", "identifier_uniqueness_drop", "cardinality", "statistical", "WARN", "avg_distinct_pct >= threshold"),
    ("is_low_cardinality_historically", "allowed_value_violation", "cardinality", "statistical", "WARN", "distinct_count <= low_cardinality_threshold across all quarters"),
    ("is_constant_historically", "unexpected_degeneracy", "cardinality", "statistical", "WARN", "distinct_count = 1 across all quarters (inverted: flags non-constant fields)"),
]


def build_field_rules_manifest(
    field_rule_candidate_df: DataFrame,
    run_id: Optional[str] = None,
    source_label: Optional[str] = None,
    dataset_label: Optional[str] = None,
) -> DataFrame:
    """
    Explode the wide-format rule candidate table into a long-form manifest.

    Produces one row per (field, rule_name) for every rule that is applicable
    to that field. Includes both rules derived from boolean flags and
    statistical rules that apply universally to numeric/string fields.

    Parameters
    ----------
    field_rule_candidate_df : DataFrame
        Output of ``build_field_rule_candidate_table()``.
    run_id : str | None
        Pipeline run identifier.
    source_label : str | None
        Pipeline/job identifier.
    dataset_label : str | None
        Dataset identifier.

    Returns
    -------
    DataFrame
        Long-form manifest with columns: field, field_type, rule_name,
        rule_class, tier, severity, is_active, derived_from.
    """
    spark = field_rule_candidate_df.sparkSession
    available_cols = set(field_rule_candidate_df.columns)

    manifest_dfs: list[DataFrame] = []

    # Boolean-flag-based rules.
    for flag_col, rule_name, rule_class, tier, severity, threshold_desc in _FLAG_TO_RULE:
        if flag_col not in available_cols:
            continue

        rule_df = (
            field_rule_candidate_df.select(
                F.col("field"),
                F.col("field_type"),
                F.lit(rule_name).alias("rule_name"),
                F.lit(rule_class).alias("rule_class"),
                F.lit(tier).alias("tier"),
                F.lit(severity).alias("severity"),
                F.col(flag_col).cast("boolean").alias("is_active"),
                F.lit(threshold_desc).alias("derived_from"),
            )
        )
        manifest_dfs.append(rule_df)

    # Statistical rules that apply universally to numeric fields.
    numeric_type_flag = F.col("field_type").isin(
        "tinyint", "smallint", "int", "bigint", "float", "double"
    ) | F.col("field_type").startswith("decimal")

    universal_numeric_rules = [
        ("missing_pct_drift", "drift", "statistical", "WARN", "missing_pct > historical max_missing_pct"),
        ("zero_pct_drift", "drift", "statistical", "WARN", "zero_pct > historical max_zero_pct"),
        ("distinct_count_drift", "cardinality", "statistical", "WARN", "distinct_count outside historical [min, max]"),
        ("min_value_below_history", "range_drift", "statistical", "WARN", "current min < historical_min_value"),
        ("max_value_above_history", "range_drift", "statistical", "WARN", "current max > historical_max_value"),
        ("mean_drift", "distribution", "statistical", "WARN", "current mean outside historical mean ± k × stddev"),
        ("stddev_instability", "distribution", "statistical", "WARN", "current stddev outside historical [min, max] stddev"),
        ("row_count_outside_history", "population", "statistical", "WARN", "row_count outside historical [min, max]"),
        ("psi_drift", "distribution_drift", "distribution", "WARN", "PSI > threshold"),
    ]

    for rule_name, rule_class, tier, severity, threshold_desc in universal_numeric_rules:
        rule_df = (
            field_rule_candidate_df.select(
                F.col("field"),
                F.col("field_type"),
                F.lit(rule_name).alias("rule_name"),
                F.lit(rule_class).alias("rule_class"),
                F.lit(tier).alias("tier"),
                F.lit(severity).alias("severity"),
                numeric_type_flag.alias("is_active"),
                F.lit(threshold_desc).alias("derived_from"),
            )
        )
        manifest_dfs.append(rule_df)

    # Statistical rules for string fields.
    string_type_flag = F.col("field_type") == "string"

    string_rules = [
        ("string_length_bounds", "format", "statistical", "WARN", "current min/max length outside historical bounds"),
    ]

    for rule_name, rule_class, tier, severity, threshold_desc in string_rules:
        rule_df = (
            field_rule_candidate_df.select(
                F.col("field"),
                F.col("field_type"),
                F.lit(rule_name).alias("rule_name"),
                F.lit(rule_class).alias("rule_class"),
                F.lit(tier).alias("tier"),
                F.lit(severity).alias("severity"),
                string_type_flag.alias("is_active"),
                F.lit(threshold_desc).alias("derived_from"),
            )
        )
        manifest_dfs.append(rule_df)

    # Universal rules (all types).
    universal_all_rules = [
        ("schema_type_drift", "schema", "structural", "WARN", "field_type != historical field_type"),
    ]

    for rule_name, rule_class, tier, severity, threshold_desc in universal_all_rules:
        rule_df = (
            field_rule_candidate_df.select(
                F.col("field"),
                F.col("field_type"),
                F.lit(rule_name).alias("rule_name"),
                F.lit(rule_class).alias("rule_class"),
                F.lit(tier).alias("tier"),
                F.lit(severity).alias("severity"),
                F.lit(True).alias("is_active"),
                F.lit(threshold_desc).alias("derived_from"),
            )
        )
        manifest_dfs.append(rule_df)

    if not manifest_dfs:
        raise ValueError("No rules could be generated from the rule candidate table")

    result = manifest_dfs[0]
    for other in manifest_dfs[1:]:
        result = result.unionByName(other)

    # Stamp versioning columns.
    if run_id is not None:
        result = result.withColumn("run_id", F.lit(run_id))
    if source_label is not None:
        result = result.withColumn("source_label", F.lit(source_label))
    if dataset_label is not None:
        result = result.withColumn("dataset_label", F.lit(dataset_label))

    result = result.orderBy("field", "tier", "rule_name")

    logger.info("Field rules manifest built")
    return result
