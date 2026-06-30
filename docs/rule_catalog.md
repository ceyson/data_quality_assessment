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

## Overrides

The framework provides an override mechanism that allows users to customize how rules behave — either by disabling rules that are not applicable or by changing the severity of rules that fire too aggressively or too leniently for a given field or use case.

Overrides are passed as a Spark DataFrame with four columns:

| Column | Type | Description |
|--------|------|-------------|
| `field` | string | Target field name, or `*` for all fields |
| `rule_name` | string | Target rule name, or `*` for all rules on a field |
| `override_type` | string | `disable` or `severity` |
| `override_value` | string | For `severity`: new severity (`FAIL`, `WARN`, `INFO`). For `disable`: `None` |

Overrides apply to both `run_aggregate_profile_checks()` (column-level) and `run_row_level_checks()` (row-level).

### Override Types

#### 1. Disable Override

Suppresses a rule entirely. The check still runs internally, but its status is set to `DISABLED` in the output — it will not appear as FAIL, WARN, or INFO.

**When to use:**
- A business rule changed (e.g., a field that was mandatory is now optional)
- A field is deprecated or in the process of being retired
- A rule is not meaningful for a specific field (e.g., `historically_never_zero` on a field where zeros are expected going forward)
- A legacy field has known data quality issues that are accepted and do not need repeated flagging

**Risks:**
- **Silent quality degradation**: If a genuine data quality issue arises on a disabled rule, the pipeline will not detect it. Use disable overrides sparingly and document why each override exists.
- **Drift from intent**: Over time, teams may accumulate many disables without reviewing whether they are still appropriate. Periodically audit your override table.

```python
# Example: Disable a specific rule for a specific field
overrides = spark.createDataFrame([
    ("field_a", "historically_never_zero", "disable", None),
], "field string, rule_name string, override_type string, override_value string")

# Example: Disable ALL rules for a deprecated field
overrides = spark.createDataFrame([
    ("legacy_field", "*", "disable", None),
], "field string, rule_name string, override_type string, override_value string")

# Example: Disable a rule globally (all fields)
overrides = spark.createDataFrame([
    ("*", "new_field_detected", "disable", None),
], "field string, rule_name string, override_type string, override_value string")
```

#### 2. Severity Override

Changes the severity of a rule from its default to a different level. This does NOT disable the rule — it still fires, but with the new severity.

**When to use:**
- A Tier 1 FAIL rule is too strict for a particular field (e.g., a field that is *almost* always non-null but occasionally has legitimate nulls → downgrade from FAIL to WARN)
- A WARN rule is critical for your use case and should block the pipeline (e.g., promote `mean_drift` from WARN to FAIL for a regulatory field)
- An INFO rule is important enough to warrant analyst attention (e.g., promote `absolute_delta_exceeds_threshold` from INFO to WARN)

**Risks:**
- **Downgrading FAIL to WARN/INFO**: Removes the pipeline gate for that rule. If the rule fires due to a genuine defect, the pipeline will proceed and load bad data. Only downgrade if you are confident the rule is too conservative for that field.
- **Upgrading WARN/INFO to FAIL**: Makes the pipeline more sensitive. This increases detection quality but also increases the risk of false-positive pipeline blocks. Ensure the rule is reliable enough to justify blocking.
- **Over-customization**: Many field-specific severity overrides make the rule set hard to reason about. Prefer global severity changes where possible, and document field-specific overrides.

```python
# Example: Downgrade a FAIL rule to WARN for one field
# (This field legitimately has occasional nulls after a business rule change)
overrides = spark.createDataFrame([
    ("field_a", "historically_never_null", "severity", "WARN"),
], "field string, rule_name string, override_type string, override_value string")

# Example: Upgrade a WARN rule to FAIL globally
# (mean_drift on regulatory fields must block the pipeline)
overrides = spark.createDataFrame([
    ("*", "mean_drift", "severity", "FAIL"),
], "field string, rule_name string, override_type string, override_value string")

# Example: Promote INFO to WARN for a specific field
overrides = spark.createDataFrame([
    ("total_assets", "absolute_delta_exceeds_threshold", "severity", "WARN"),
], "field string, rule_name string, override_type string, override_value string")
```

### Priority Resolution

When multiple overrides could apply to the same (field, rule_name), the most specific override wins:

1. **Specific (field + rule_name)** — highest priority
2. **Field wildcard (`field` + `rule_name="*"`)** — disables all rules for a field
3. **Rule wildcard (`field="*"` + `rule_name`)** — applies a rule-wide default

For severity overrides, specific overrides are applied *after* rule-wide overrides, so they take precedence.

### Combining Multiple Overrides

Multiple overrides can be combined in a single DataFrame:

```python
overrides = spark.createDataFrame([
    # Disable a deprecated field entirely
    ("legacy_field", "*", "disable", None),

    # Downgrade never-null on a field that changed business rules
    ("field_b", "historically_never_null", "severity", "WARN"),

    # Promote mean_drift to FAIL for all fields (stricter pipeline)
    ("*", "mean_drift", "severity", "FAIL"),

    # But keep mean_drift as WARN for a volatile field (override the global)
    ("volatile_field", "mean_drift", "severity", "WARN"),
], "field string, rule_name string, override_type string, override_value string")

# Pass to column checks
column_audit = run_aggregate_profile_checks(
    ...,
    overrides_df=overrides,
)

# Pass to row checks (same overrides table works for both)
row_audit = run_row_level_checks(
    ...,
    overrides_df=overrides,
)
```

### Row-Level Severity Parameters

`run_row_level_checks()` also accepts global severity parameters for specific row-level rules. These are applied *before* overrides, so overrides take precedence:

| Parameter | Default | Controls |
|-----------|---------|----------|
| `all_rows_changed_severity` | `"WARN"` | `all_rows_changed_for_field` |
| `degeneracy_severity` | `"WARN"` | `degenerate_current_field` |
| `missing_keys_severity` | `"WARN"` | `missing_key_from_current_qtr` |
| `new_keys_severity` | `"WARN"` | `new_key_in_current_qtr` |
| `row_count_severity` | `"WARN"` | `row_count_mismatch` |
| `abs_delta_severity` | `"INFO"` | `absolute_delta_exceeds_threshold` |
| `rel_delta_severity` | `"WARN"` | `relative_delta_exceeds_threshold` |

### Best Practices

1. **Store overrides in a Delta table**: Persist your overrides DataFrame so it is versioned and auditable. Include a `reason` column (not consumed by the framework, but invaluable for documentation).

```python
overrides = spark.createDataFrame([
    ("field_a", "historically_never_null", "severity", "WARN",
     "Field became optional per policy change 2024-03-15"),
    ("legacy_field", "*", "disable", None,
     "Field deprecated Q1 2024; removal planned Q3 2024"),
], "field string, rule_name string, override_type string, override_value string, reason string")

# Save for auditability
overrides.write.format("delta").mode("overwrite").save("config/dq_overrides")

# The framework only reads the first 4 columns; 'reason' is for humans
```

2. **Review overrides quarterly**: Ensure disables are still justified and severity changes haven't masked new issues.

3. **Prefer severity over disable**: Downgrading a FAIL to WARN still surfaces the issue for review; disabling it hides the issue entirely.

4. **Document every disable**: Every disable override should have a documented justification, ideally with a ticket or policy reference.

---

## Threshold Derivation

Row-level delta thresholds are derived empirically from historical data:

1. Match keys across adjacent time-period pairs.
2. Compute absolute and relative deltas per field per matched row.
3. Aggregate p95 and p99 percentiles across all period pairs.
4. Final threshold = `max(p99, p95 × multiplier)`.
5. Require minimum `min_pairs_required` observations to activate.

The `absolute_delta_exceeds_threshold` rule defaults to **INFO** severity because absolute deltas vary with entity size. Relative deltas default to **WARN**.

---

## Necessary Enhancement: Value-Stratified Row-Level Thresholds

> **Status**: Required for production. Not yet implemented.

### Problem

The current row-level threshold derivation computes **one threshold per field** across all entities. This ignores the well-known relationship between value magnitude and volatility: small-value records exhibit higher percentage volatility than large-value records for the same field.

### Concrete Example

Consider `total_assets` across institutions of different sizes:

| Institution | Prior Quarter | Current Quarter | Abs Delta | Rel Delta |
|-------------|--------------|-----------------|-----------|-----------|
| Small Credit Union | $1,000 | $2,000 | $1,000 | **100%** |
| Mid-size Bank | $500,000,000 | $525,000,000 | $25,000,000 | **5%** |
| Large Bank | $2,000,000,000 | $2,100,000,000 | $100,000,000 | **5%** |

If the field's p95 relative delta threshold (derived from all institutions combined) is 15%, the small credit union's 100% change triggers a flag — even though a swing of that magnitude is **normal behavior for institutions at that scale**. The $1,000 absolute change is trivial, yet the relative check treats it as suspicious.

This problem is systematic: fields with wide value ranges (common in financial data where institution sizes span orders of magnitude) will generate false positives on small-value records and potentially miss genuine anomalies in large-value records.

### Current Mitigations

- `relative_delta_exceeds_threshold` defaults to **WARN**, not FAIL — it does not block the pipeline
- The p99 threshold absorbs some small-value noise since historical swings from small institutions are included in the percentile calculation
- Users can downgrade the rule's severity via overrides

### Proposed Solution: Magnitude-Band Thresholds

Derive separate relative delta thresholds for different value bands within each field:

```
┌────────────────────┬────────────────────┬──────────────────┐
│ Prior Value Band   │ Rel Delta p95      │ Rel Delta p99    │
├────────────────────┼────────────────────┼──────────────────┤
│ < 10,000           │ 0.80               │ 1.50             │
│ 10,000 – 1,000,000 │ 0.15               │ 0.35             │
│ > 1,000,000        │ 0.05               │ 0.10             │
└────────────────────┴────────────────────┴──────────────────┘
```

**Threshold derivation** changes:
1. After computing per-row deltas across adjacent quarter pairs (as today), additionally assign each row to a magnitude band based on its prior-quarter value.
2. Compute p95/p99 thresholds **within each band** rather than across the full field.
3. Output grain changes from one row per field to one row per (field, magnitude_band).

**Row-level check** changes:
1. For each row being scored, determine its magnitude band from the prior-quarter value.
2. Look up the band-specific threshold rather than the field-level threshold.

**Band derivation** options:
- **Quantile-based**: Split into equal-population bands (e.g., quartiles of prior-value distribution). Adapts automatically to each field's value distribution.
- **Log-scale**: Use order-of-magnitude bands (e.g., 10^3–10^4, 10^4–10^5). Natural for financial data spanning multiple orders of magnitude.
- **Configurable**: Allow users to specify band boundaries per field. Most flexible but requires configuration.

### Design Considerations

- **Minimum observations per band**: Each band needs enough historical observations to derive stable percentile thresholds. Fields with few small-value institutions may not have enough data for reliable band-level thresholds. The framework should fall back to the global field-level threshold when a band has fewer than `min_pairs_required` observations.
- **Band boundary stability**: If bands are derived from data quantiles, the boundaries shift each time the baseline is rebuilt. This is acceptable (they should track the current population) but must be documented.
- **Interaction with absolute delta check**: The absolute delta check does not need stratification — it already defaults to INFO and its threshold naturally scales with the field's overall magnitude. Stratification applies primarily to relative deltas.

---

## Planned Enhancement: Threshold Overrides

> **Status**: Planned for future implementation. Not yet available.

The current override mechanism lets users disable rules or change severity, but does not allow customization of *decision boundaries* (thresholds). The following capabilities are under consideration:

### Use Cases

| Scenario | Current Workaround | Planned Capability |
|----------|-------------------|--------------------|
| `mean_drift_k` is too tight for a volatile field | Downgrade severity to INFO | Per-field `mean_drift_k` override (e.g., k=5.0 for volatile fields) |
| PSI threshold is too sensitive for a seasonal field | Downgrade severity to INFO | Per-field PSI threshold override (e.g., 0.40 instead of 0.25) |
| Row delta threshold is too aggressive for a large-entity field | Use global `abs_delta_severity="INFO"` | Per-field delta threshold multiplier |
| Historical min/max range needs expansion for a field | No workaround (rule always fires) | Per-field min/max range override |
| `distinct_count_drift` is noisy for a growing lookup table | Disable the rule | Per-field distinct count tolerance band |

### Proposed Override Schema

```python
# Future: threshold override type
overrides = spark.createDataFrame([
    # Widen mean drift tolerance for a volatile field
    ("volatile_field", "mean_drift", "threshold", "k=5.0"),

    # Increase PSI threshold for a seasonal field
    ("seasonal_revenue", "psi_drift", "threshold", "psi_max=0.40"),

    # Custom delta threshold for a specific field
    ("total_assets", "absolute_delta_exceeds_threshold", "threshold", "multiplier=2.0"),
], "field string, rule_name string, override_type string, override_value string")
```

### Design Considerations

- **Per-field thresholds add complexity**: Each rule's evaluation logic must check for field-specific overrides, adding conditional branches. This increases testing surface and makes rule behavior harder to reason about globally.
- **Auditability**: Threshold overrides must be logged alongside results so reviewers know which fields had custom boundaries.
- **Interaction with severity overrides**: A user might both override the threshold AND the severity. The framework must define a clear evaluation order.
- **Validation**: The framework should validate that override values are within reasonable bounds (e.g., `k` must be positive, `psi_max` must be in [0, 1]).
