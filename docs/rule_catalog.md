# Auto DQ — Rule Catalog

Complete reference for all 36 rules across 4 tiers.

---

## Tier 1: Structural (Deterministic)

Default severity: **FAIL**

These rules enforce deterministic invariants derived from historical data. If a field has never had nulls across all profiled time periods, any null in the current period is a structural violation.

| # | Rule Name | Class | Applies To | Description |
|---|-----------|-------|-----------|-------------|
| 1 | `historically_never_null` | completeness | column/all | Field has never had null values across all profiled time periods |
| 2 | `historically_never_missing` | completeness | column/all | Field has never had missing values (null or blank) |
| 3 | `historically_blank_free` | completeness | column/string | String field has never had blank/whitespace-only values |
| 4 | `historically_never_zero` | zero_behavior | column/numeric | Numeric field has never had zero values |
| 5 | `always_nonnegative` | range_sign | column/numeric | Numeric field has never had negative values (min >= 0) |
| 6 | `always_nonpositive` | range_sign | column/numeric | Numeric field has never had positive values (max <= 0) |
| 7 | `schema_type_drift` | schema | column/all | Field data type changed compared to historical type |
| 8 | `new_field_detected` | schema | column/all | Field exists in current data but has no historical rules (INFO) |
| 9 | `field_missing_from_data` | schema | column/all | Field has historical rules but is absent from current data (WARN) |
| 10 | `duplicate_key` | key_integrity | row/all | Duplicate composite key in current data |
| 11 | `missing_key_from_current_qtr` | population_integrity | row/all | Key present in prior period but absent from current |
| 12 | `new_key_in_current_qtr` | population_integrity | row/all | Key present in current period but absent from prior |
| 13 | `present_to_null` | field_regression | row/all | Non-null value in prior became null in current for matched key |
| 14 | `present_to_blank` | field_regression | row/string | Non-blank string in prior became blank in current |
| 15 | `positive_to_zero` | field_regression | row/numeric | Positive value in prior became zero in current |
| 16 | `nonzero_to_zero` | field_regression | row/numeric | Non-zero value in prior became zero in current (WARN) |

---

## Tier 2: Statistical (Empirical Bounds)

Default severity: **WARN**

These rules compare current values against historical ranges. Violations indicate drift outside expected bounds but are not deterministic — they may reflect legitimate shifts.

| # | Rule Name | Class | Applies To | Description |
|---|-----------|-------|-----------|-------------|
| 17 | `missing_pct_drift` | drift | column/all | Current missing percentage exceeds historical maximum |
| 18 | `zero_pct_drift` | drift | column/numeric | Current zero percentage exceeds historical maximum |
| 19 | `distinct_count_drift` | cardinality | column/all | Distinct count outside historical [min, max] range |
| 20 | `unexpected_degeneracy` | cardinality | column/all | Non-constant field collapsed to a single distinct value |
| 21 | `min_value_below_history` | range_drift | column/numeric | Current minimum is below historical minimum |
| 22 | `max_value_above_history` | range_drift | column/numeric | Current maximum is above historical maximum |
| 23 | `mean_drift` | distribution | column/numeric | Current mean outside historical mean ± k × historical stddev |
| 24 | `stddev_instability` | distribution | column/numeric | Current stddev outside historical [min, max] stddev range |
| 25 | `string_length_bounds` | format | column/string | Current min/max string length outside historical bounds |
| 26 | `row_count_outside_history` | population | column/all | Current row count outside historical range |
| 27 | `identifier_uniqueness_drop` | cardinality | column/all | Identifier candidate's distinct percentage dropped below threshold |
| 28 | `allowed_value_violation` | cardinality | column/all | Low-cardinality field contains values not in historical allowed set |
| 29 | `sign_flip` | value_transition | row/numeric | Value changed sign between periods for a matched key |
| 30 | `absolute_delta_exceeds_threshold` | value_transition | row/numeric | Absolute value change exceeds empirical p99 threshold (**INFO default**) |
| 31 | `relative_delta_exceeds_threshold` | value_transition | row/numeric | Relative value change exceeds empirical p99 threshold |
| 32 | `all_rows_changed_for_field` | field_transition | row/all | All or nearly all matched rows changed value for a single field |
| 33 | `degenerate_current_field` | field_transition | row/all | Field collapsed to a single value across all current matched rows |
| 34 | `row_count_mismatch` | population_integrity | row/all | Prior and current period have different total row counts |

---

## Tier 2.5: Distribution (PSI)

Default severity: **WARN**

| # | Rule Name | Class | Applies To | Description |
|---|-----------|-------|-----------|-------------|
| 35 | `psi_drift` | distribution_drift | column/numeric | PSI exceeds threshold (< 0.10 stable, 0.10–0.25 moderate, > 0.25 significant) |

---

## Tier 3: ML (Anomaly Detection)

Default severity: **INFO**

| # | Rule Name | Class | Applies To | Description |
|---|-----------|-------|-----------|-------------|
| 36 | `ml_isolation_forest` | ml_anomaly | row/numeric | Row's multivariate feature vector is anomalous vs. historical patterns. SHAP local interpretation provides per-feature attribution for each flagged outlier. |

---

## Override Examples

```python
# Disable a rule for a specific field
overrides = spark.createDataFrame([
    ("field_a", "historically_never_zero", "disable", None),
], "field string, rule_name string, override_type string, override_value string")

# Change severity of a rule globally
overrides = spark.createDataFrame([
    ("*", "missing_pct_drift", "severity", "INFO"),
], "field string, rule_name string, override_type string, override_value string")

# Disable all rules for a field
overrides = spark.createDataFrame([
    ("legacy_field", "*", "disable", None),
], "field string, rule_name string, override_type string, override_value string")
```

---

## Threshold Derivation

Row-level delta thresholds are derived empirically from historical data:

1. Match keys across adjacent time-period pairs.
2. Compute absolute and relative deltas per field per matched row.
3. Aggregate p95 and p99 percentiles across all period pairs.
4. Final threshold = `max(p99, p95 × multiplier)`.
5. Require minimum `min_pairs_required` observations to activate.

The `absolute_delta_exceeds_threshold` rule defaults to **INFO** severity because absolute deltas vary with entity size. Relative deltas default to **WARN**.
