"""
rule_catalog — Static catalog of all auto_dq rules.

Provides a human-readable reference DataFrame documenting every rule the
framework can produce, including name, class, tier, default severity,
applicability, and description.
"""

from __future__ import annotations

import logging
from typing import Optional

from pyspark.sql import DataFrame, SparkSession

logger = logging.getLogger("auto_dq.rule_catalog")

# Canonical rule definitions. Each tuple:
#   (rule_name, rule_class, tier, default_severity, applies_to, applies_to_types, description, example)
_RULE_DEFINITIONS: list[tuple[str, str, str, str, str, str, str, str]] = [
    # ── Tier 1: Structural (Deterministic) ──────────────────────────────
    (
        "historically_never_null",
        "completeness",
        "structural",
        "FAIL",
        "column",
        "all",
        "Field has never had null values across all profiled quarters.",
        "null_count = 5 when historically always 0",
    ),
    (
        "historically_never_missing",
        "completeness",
        "structural",
        "FAIL",
        "column",
        "all",
        "Field has never had missing values (null or blank) across all profiled quarters.",
        "missing_count = 12 when historically always 0",
    ),
    (
        "historically_blank_free",
        "completeness",
        "structural",
        "FAIL",
        "column",
        "string",
        "String field has never had blank/whitespace-only values.",
        "blank_count = 3 when historically always 0",
    ),
    (
        "historically_never_zero",
        "zero_behavior",
        "structural",
        "FAIL",
        "column",
        "numeric",
        "Numeric field has never had zero values across all profiled quarters.",
        "zero_count = 42 when historically always 0",
    ),
    (
        "always_nonnegative",
        "range_sign",
        "structural",
        "FAIL",
        "column",
        "numeric",
        "Numeric field has never had negative values (min >= 0 historically).",
        "min_value = -1500.0 when historically >= 0",
    ),
    (
        "always_nonpositive",
        "range_sign",
        "structural",
        "FAIL",
        "column",
        "numeric",
        "Numeric field has never had positive values (max <= 0 historically).",
        "max_value = 200.0 when historically <= 0",
    ),
    (
        "schema_type_drift",
        "schema",
        "structural",
        "WARN",
        "column",
        "all",
        "Field data type changed compared to historical type.",
        "field_type = 'string' but historically was 'bigint'",
    ),
    (
        "new_field_detected",
        "schema",
        "structural",
        "INFO",
        "column",
        "all",
        "Field exists in current data but has no historical rules.",
        "Field 'new_metric' present in data but absent from rule candidate table",
    ),
    (
        "field_missing_from_data",
        "schema",
        "structural",
        "WARN",
        "column",
        "all",
        "Field has historical rules but is absent from current data.",
        "Field 'legacy_code' in rule table but not in current quarter data",
    ),
    (
        "duplicate_key",
        "key_integrity",
        "structural",
        "FAIL",
        "row",
        "all",
        "Duplicate composite key in current quarter data.",
        "Key (institution_id=12345, quarter=2025Q1) appears 2 times",
    ),
    (
        "missing_key_from_current_qtr",
        "population_integrity",
        "structural",
        "WARN",
        "row",
        "all",
        "Key present in prior quarter but absent from current quarter.",
        "Institution 12345 reported in 2024Q4 but absent in 2025Q1",
    ),
    (
        "new_key_in_current_qtr",
        "population_integrity",
        "structural",
        "WARN",
        "row",
        "all",
        "Key present in current quarter but absent from prior quarter.",
        "Institution 99999 in 2025Q1 but not in 2024Q4",
    ),
    (
        "present_to_null",
        "field_regression",
        "structural",
        "FAIL",
        "row",
        "all",
        "Non-null value in prior quarter became null in current quarter for matched key.",
        "total_assets was 5000000 in Q4, now null in Q1",
    ),
    (
        "present_to_blank",
        "field_regression",
        "structural",
        "FAIL",
        "row",
        "string",
        "Non-blank string in prior quarter became blank in current quarter.",
        "institution_name was 'First Bank' in Q4, now '' in Q1",
    ),
    (
        "positive_to_zero",
        "field_regression",
        "structural",
        "FAIL",
        "row",
        "numeric",
        "Positive value in prior quarter became zero in current quarter.",
        "total_deposits was 1200000 in Q4, now 0 in Q1",
    ),
    (
        "nonzero_to_zero",
        "field_regression",
        "structural",
        "WARN",
        "row",
        "numeric",
        "Non-zero value in prior quarter became zero in current quarter.",
        "net_income was -50000 in Q4, now 0 in Q1",
    ),
    # ── Tier 2: Statistical (Empirical Bounds) ──────────────────────────
    (
        "missing_pct_drift",
        "drift",
        "statistical",
        "WARN",
        "column",
        "all",
        "Current missing percentage exceeds the historical maximum.",
        "missing_pct = 0.08 but historical max was 0.02",
    ),
    (
        "zero_pct_drift",
        "drift",
        "statistical",
        "WARN",
        "column",
        "numeric",
        "Current zero percentage exceeds the historical maximum.",
        "zero_pct = 0.15 but historical max was 0.05",
    ),
    (
        "distinct_count_drift",
        "cardinality",
        "statistical",
        "WARN",
        "column",
        "all",
        "Distinct count outside historical [min, max] range.",
        "distinct_count = 250 but historical range is [180, 220]",
    ),
    (
        "unexpected_degeneracy",
        "cardinality",
        "statistical",
        "WARN",
        "column",
        "all",
        "Non-constant field collapsed to a single distinct value this quarter.",
        "distinct_count = 1 for a field that historically has 15+ values",
    ),
    (
        "min_value_below_history",
        "range_drift",
        "statistical",
        "WARN",
        "column",
        "numeric",
        "Current minimum value is below the historical minimum.",
        "min_value = -500 but historical min was 0",
    ),
    (
        "max_value_above_history",
        "range_drift",
        "statistical",
        "WARN",
        "column",
        "numeric",
        "Current maximum value is above the historical maximum.",
        "max_value = 999999999 but historical max was 50000000",
    ),
    (
        "mean_drift",
        "distribution",
        "statistical",
        "WARN",
        "column",
        "numeric",
        "Current mean is outside historical mean ± k × historical stddev.",
        "mean = 1200 but historical range [800, 1100] (mean=950, stddev=50)",
    ),
    (
        "stddev_instability",
        "distribution",
        "statistical",
        "WARN",
        "column",
        "numeric",
        "Current stddev is outside the historical stddev range.",
        "stddev = 500 but historical range [100, 250]",
    ),
    (
        "string_length_bounds",
        "format",
        "statistical",
        "WARN",
        "column",
        "string",
        "Current min or max string length is outside historical bounds.",
        "max_length = 200 but historical max_length was 50",
    ),
    (
        "row_count_outside_history",
        "population",
        "statistical",
        "WARN",
        "column",
        "all",
        "Current quarter row count is outside the historical [min, max] range.",
        "row_count = 50000 but historical range is [70000, 80000]",
    ),
    (
        "identifier_uniqueness_drop",
        "cardinality",
        "statistical",
        "WARN",
        "column",
        "all",
        "Identifier candidate field's distinct percentage dropped below historical threshold.",
        "distinct_pct = 0.92 but historically always >= 0.98",
    ),
    (
        "allowed_value_violation",
        "cardinality",
        "statistical",
        "WARN",
        "column",
        "all",
        "Low-cardinality field contains values not in the historical allowed value set.",
        "charter_type contains 'NEW_TYPE' not in historical set {A, B, C, D}",
    ),
    (
        "sign_flip",
        "value_transition",
        "statistical",
        "WARN",
        "row",
        "numeric",
        "Value changed sign between quarters for a matched key.",
        "net_income went from 50000 to -30000",
    ),
    (
        "absolute_delta_exceeds_threshold",
        "value_transition",
        "statistical",
        "INFO",
        "row",
        "numeric",
        "Absolute value change exceeds empirical p99 threshold. INFO by default due to institution size variation.",
        "|total_assets change| = 500M exceeds p99 threshold of 200M",
    ),
    (
        "relative_delta_exceeds_threshold",
        "value_transition",
        "statistical",
        "WARN",
        "row",
        "numeric",
        "Relative value change exceeds empirical p99 threshold.",
        "|total_deposits change| / prior = 0.45 exceeds p99 threshold of 0.15",
    ),
    (
        "all_rows_changed_for_field",
        "field_transition",
        "statistical",
        "WARN",
        "row",
        "all",
        "All or nearly all matched rows changed value for a single field.",
        "100% of matched rows have different values for field 'status_code'",
    ),
    (
        "degenerate_current_field",
        "field_transition",
        "statistical",
        "WARN",
        "row",
        "all",
        "Field collapsed to a single value across all current matched rows.",
        "All 75000 current rows have total_loans = 0",
    ),
    (
        "row_count_mismatch",
        "population_integrity",
        "statistical",
        "WARN",
        "row",
        "all",
        "Prior and current quarter have different total row counts.",
        "Prior quarter: 75000 rows, current quarter: 74500 rows",
    ),
    # ── Tier 2.5: Distribution (PSI) ────────────────────────────────────
    (
        "psi_drift",
        "distribution_drift",
        "distribution",
        "WARN",
        "column",
        "numeric",
        "Population Stability Index exceeds threshold. PSI < 0.10 = stable, 0.10-0.25 = moderate shift, > 0.25 = significant drift.",
        "PSI = 0.31 for field tier1_capital_ratio (threshold: 0.25)",
    ),
    # ── Tier 3: ML (Anomaly Detection) ──────────────────────────────────
    (
        "ml_isolation_forest",
        "ml_anomaly",
        "ml",
        "INFO",
        "row",
        "numeric",
        "Row's multivariate feature vector is anomalous vs. historical patterns. Review queue — not gate-relevant by default.",
        "Institution 12345 anomaly_score = -0.42; top deviations: total_assets (+3.1σ), net_income (-2.8σ)",
    ),
]


def get_rule_catalog(spark: SparkSession) -> DataFrame:
    """
    Return a static DataFrame cataloging all auto_dq rules.

    Parameters
    ----------
    spark : SparkSession
        Active Spark session.

    Returns
    -------
    DataFrame
        One row per rule with columns: rule_name, rule_class, tier,
        default_severity, applies_to, applies_to_types, description, example.
    """
    schema = (
        "rule_name string, rule_class string, tier string, "
        "default_severity string, applies_to string, applies_to_types string, "
        "description string, example string"
    )

    catalog_df = spark.createDataFrame(_RULE_DEFINITIONS, schema=schema)

    logger.info("Rule catalog returned: %d rules", len(_RULE_DEFINITIONS))
    return catalog_df
