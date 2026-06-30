# auto_dq Framework Specification

> Contractual record of requirements, assumptions, and design decisions.
> Feature-locked: 2026-06-17

---

## 1. Purpose & Philosophy

**auto_dq** is a modular data quality framework that:

1. **Profiles** production data to build statistical baselines
2. **Infers** data quality rules automatically from historical patterns
3. **Derives** empirical thresholds from observed behavior
4. **Scores** incoming data at both column and row levels against those rules
5. **Surfaces** ML-based anomaly signals for human review

### Core Philosophy: Inductive, Not Declarative

The framework learns what "normal" looks like from the data's own history. Rules and
thresholds are **automatically derived**, not manually configured. This serves use cases
where no inventory of valid behavior exists and institutional knowledge of data
constraints is incomplete.

Manual rule overrides may be layered on top as operational experience accumulates, but
the auto-inference engine is the primary mechanism.

---

## 2. Operating Model

### Data Pattern

- **Grain**: One row per `(institution_id, quarter)`
- **Population**: ~3M rows across ~60 years of quarterly data
- **Critical columns**: ~200 fields that must always be assessed
- **Non-critical columns**: ~4,800 additional fields — profiled optionally
- **Key variation**: Institutions range from small credit unions to trillion-dollar banks
- **Updates**: Each quarter brings a full new quarter of data. Historical quarters may
  receive sparse amendments (amended financial reports).
- **New fields**: Occasionally added as part of quarterly updates; historical values
  will be null since the field did not previously exist.

### Two Operational Cadences

| Operation | Frequency | Duration | Purpose |
|-----------|-----------|----------|---------|
| **Profile baseline** | Ad hoc / periodic | 15–40 min | Profile 10-year history, infer rules, derive thresholds, train IForest |
| **Score data** | Every data update | 3–8 min | Score incoming data against persisted rules/thresholds, write audit tables |

The profiling baseline produces artifacts (profile table, rule candidates, thresholds,
IForest model) that are persisted and reused across many scoring runs. Scoring is the
fast path — it reads pre-computed artifacts and evaluates.

### Separation of Concerns

- **Framework responsibility**: Stateless functions — DataFrame in, DataFrame out.
  No side effects, no scheduling, no persistence decisions (except optional Delta write
  convenience in `historic.py`).
- **Pipeline responsibility**: Decide when to profile, where to persist artifacts,
  wire outputs as inputs, execute gate logic based on audit table contents, manage
  retention of audit tables, handle alerting/notification.

---

## 3. Data Assumptions

| Assumption | Detail |
|------------|--------|
| Key columns | Composite key: `(institution_id, quarter)` — configurable via `key_cols` parameter |
| Quarter column | Single column identifying the reporting quarter — configurable via `qtr_col` parameter |
| Lookback window | 10 years (~40 quarters) for baseline profiling — configurable |
| Column subset | ~200 critical columns — passed via `columns` parameter |
| Spark types supported | `NumericType` (int, long, float, double, decimal) and `StringType` with full profiling; other types receive null/missing/distinct counts only |
| Null semantics | Configurable `blank_is_missing` flag treats whitespace-only strings as missing |
| Size variation | Institution sizes span orders of magnitude; row-level absolute delta thresholds default to INFO severity; relative deltas are the primary row-level statistical signal |
| Amendments | Sparse, random updates to individual `(institution_id, quarter)` records in prior quarters; pipeline is responsible for identifying amended records |
| New fields | Introduced with quarterly updates; historical values are null; framework handles gracefully — no false positives from `historically_never_null` |

---

## 4. Module Inventory

All modules reside under `src/dq_checks/auto_dq/`.

### 4.1 Profiling & Baseline

| Module | Function | Responsibility |
|--------|----------|---------------|
| `profiler.py` | `profile_spark_df()` | Profile a Spark DataFrame — completeness, cardinality, numeric distribution, string lengths, percentiles. Batched for wide tables. |
| `historic.py` | `build_historic_profile_table_to_delta()` | Iterate over quarters, profile each, accumulate results. Optional Delta write. Windowed by `quarter_start`/`quarter_end`/`n_recent_quarters`. |

### 4.2 Rule Inference

| Module | Function | Responsibility |
|--------|----------|---------------|
| `intuit_rules.py` | `build_field_rule_candidate_table()` | Aggregate historical profiles per field. Infer boolean rule candidate flags. Capture allowed-value-sets for low-cardinality fields. Aggregate Tier 2 statistics (mean, stddev, string length, skewness, kurtosis). Windowed. |
| `rule_catalog.py` | `get_rule_catalog()` | Return a static DataFrame cataloging all 32 rules with name, class, tier, default severity, description, example. No data dependency. |
| `rule_manifest.py` | `build_field_rules_manifest()` | Explode boolean rule flags from `intuit_rules` output into long-form `(field, rule_name)` table with severity, threshold, derivation info. Human-readable; future override hook. |

### 4.3 Threshold Derivation

| Module | Function | Responsibility |
|--------|----------|---------------|
| `row_thresholds.py` | `build_row_level_threshold_table()` | Derive empirical absolute and relative delta thresholds from historical adjacent-quarter matched rows. Percentile-based (p95, p99). Windowed. |

### 4.4 Scoring

| Module | Function | Responsibility |
|--------|----------|---------------|
| `column_checks.py` | `run_aggregate_profile_checks()` | Compare current quarter profile against historical rules. Emit per-(field, rule) audit rows. Supports overrides. |
| `row_checks.py` | `run_row_level_checks()` | Compare T-1 vs T0 for matched keys. Key integrity, population integrity, field regression, value transition checks. Supports overrides. |
| `psi_checks.py` | `compute_psi_per_column()` | Compute Population Stability Index per numeric column. Bins current quarter raw data using historical percentile boundaries. |
| `ml_anomaly.py` | `train_isolation_forest()`, `score_rows_isolation_forest()` | Train sklearn IsolationForest on historical data. Score current quarter rows via `pandas_udf`. Z-score normalization, impute + null flag preprocessing. MLflow for model persistence. |

### 4.5 Reporting

| Module | Function | Responsibility |
|--------|----------|---------------|
| `summary.py` | `build_scoring_summary()`, `analyze_key_completeness()` | Produce summary DataFrames for notebook display: severity counts, failures, warnings, column health (invariant columns), key completeness (missing/new/sparse IDs), ML signals, historical context panel. |

---

## 5. Rule Catalog

### 5.1 Tier 1 — Structural (Deterministic)

| # | Rule Name | Class | Default Severity | Applies To | Description |
|---|-----------|-------|-----------------|------------|-------------|
| 1 | `historically_never_null` | completeness | FAIL | column | Field has never had null values across all profiled quarters |
| 2 | `historically_never_missing` | completeness | FAIL | column | Field has never had missing values (null or blank) |
| 3 | `historically_blank_free` | completeness | FAIL | column | String field has never had blank/whitespace-only values |
| 4 | `historically_never_zero` | zero_behavior | FAIL | column | Numeric field has never had zero values |
| 5 | `always_nonnegative` | range_sign | FAIL | column | Numeric field has never had negative values |
| 6 | `always_nonpositive` | range_sign | FAIL | column | Numeric field has never had positive values |
| 7 | `schema_type_drift` | schema | WARN | column | Field data type changed vs. historical type |
| 8 | `new_field_detected` | schema | INFO | column | Field exists in current data but has no historical rules |
| 9 | `field_missing_from_data` | schema | WARN | column | Field has historical rules but is absent from current data |
| 10 | `duplicate_key` | key_integrity | FAIL | row | Duplicate `(institution_id, quarter)` key in current data |
| 11 | `missing_key_from_current_qtr` | population_integrity | WARN | row | Key present in prior quarter but absent in current |
| 12 | `new_key_in_current_qtr` | population_integrity | WARN | row | Key present in current quarter but absent in prior |
| 13 | `present_to_null` | field_regression | FAIL | row | Non-null value in prior quarter became null in current |
| 14 | `present_to_blank` | field_regression | FAIL | row | Non-blank string in prior quarter became blank in current |
| 15 | `positive_to_zero` | field_regression | FAIL | row | Positive value in prior quarter became zero in current |
| 16 | `nonzero_to_zero` | field_regression | WARN | row | Non-zero value in prior quarter became zero in current |

### 5.2 Tier 2 — Statistical (Empirical Bounds)

| # | Rule Name | Class | Default Severity | Applies To | Description |
|---|-----------|-------|-----------------|------------|-------------|
| 17 | `missing_pct_drift` | drift | WARN | column | Current missing percentage exceeds historical maximum |
| 18 | `zero_pct_drift` | drift | WARN | column | Current zero percentage exceeds historical maximum |
| 19 | `distinct_count_drift` | cardinality | WARN | column | Distinct count outside historical `[min, max]` range |
| 20 | `unexpected_degeneracy` | cardinality | WARN | column | Non-constant field collapsed to a single distinct value |
| 21 | `min_value_below_history` | range_drift | WARN | column | Current min below historical minimum |
| 22 | `max_value_above_history` | range_drift | WARN | column | Current max above historical maximum |
| 23 | `mean_drift` | distribution | WARN | column | Current mean outside historical mean ± k × historical stddev |
| 24 | `stddev_instability` | distribution | WARN | column | Current stddev outside historical stddev range |
| 25 | `string_length_bounds` | format | WARN | column | Current min/max string length outside historical bounds |
| 26 | `row_count_outside_history` | population | WARN | column | Current quarter row count outside historical `[min, max]` range |
| 27 | `identifier_uniqueness_drop` | cardinality | WARN | column | Identifier candidate field's distinct percentage dropped below historical threshold |
| 28 | `allowed_value_violation` | cardinality | WARN | column | Low-cardinality field contains values not in the historical value set |
| 29 | `sign_flip` | value_transition | WARN | row | Value changed sign between quarters for matched key |
| 30 | `absolute_delta_exceeds_threshold` | value_transition | INFO | row | Absolute value change exceeds empirical p99 threshold (INFO default due to institution size variation) |
| 31 | `relative_delta_exceeds_threshold` | value_transition | WARN | row | Relative value change exceeds empirical p99 threshold |
| 32 | `all_rows_changed_for_field` | field_transition | WARN | row | All (or nearly all) matched rows changed for a single field |
| 33 | `degenerate_current_field` | field_transition | WARN | row | Field collapsed to a single value across all current matched rows |
| 34 | `row_count_mismatch` | population_integrity | WARN | row | Prior and current quarter have different total row counts |

### 5.3 Tier 2.5 — Distribution (PSI)

| # | Rule Name | Class | Default Severity | Applies To | Description |
|---|-----------|-------|-----------------|------------|-------------|
| 35 | `psi_drift` | distribution_drift | WARN | column | PSI exceeds threshold (0.1 = WARN, 0.25 = FAIL) |

### 5.4 Tier 3 — ML (Anomaly Detection)

| # | Rule Name | Class | Default Severity | Applies To | Description |
|---|-----------|-------|-----------------|------------|-------------|
| 36 | `ml_isolation_forest` | ml_anomaly | INFO | row | Row's multivariate feature vector is anomalous vs. historical patterns. Review queue — not gate-relevant by default. |

**Total: 36 rules** across 4 tiers.

---

## 6. Artifact Inventory

All artifacts are versioned with `run_id`, `source_label`, and `dataset_label`.
All audit artifacts use **append** write mode for historical accumulation.

| # | Artifact | Grain | Write Mode | Gate-Relevant | Produced By |
|---|----------|-------|------------|---------------|-------------|
| 1 | Historic profile table | (quarter, field) | Append | No — reference | `historic.py` |
| 2 | Rule candidate table | (field) | Append | No — reference | `intuit_rules.py` |
| 3 | Field rules manifest | (field, rule_name) | Append | No — human review | `rule_manifest.py` |
| 4 | Row-level thresholds | (field) | Append | No — reference | `row_thresholds.py` |
| 5 | Overrides table | (field, rule_name) | Managed by pipeline owners | No — configuration | Manual / pipeline |
| 6 | Audit — column checks | (field, rule_name) | Append | **Yes** | `column_checks.py` |
| 7 | Audit — row checks | (key, field, rule_name) | Append | **Yes** | `row_checks.py` |
| 8 | Audit — PSI | (field) | Append | **Yes** (if WARN/FAIL) | `psi_checks.py` |
| 9 | Audit — IForest | (key) | Append | **No** (INFO default) | `ml_anomaly.py` |
| 10 | Audit — key completeness | (institution_id or summary) | Append | Informational | `summary.py` |

### Audit Table Common Schema

All audit tables include these columns:

| Column | Type | Description |
|--------|------|-------------|
| `run_id` | string | Pipeline run identifier, format `YYYYMMDD_HHMMSS` |
| `source_label` | string | Pipeline/job identifier from Databricks job parameter |
| `dataset_label` | string | Dataset identifier |
| `run_timestamp` | timestamp | When the check was executed |
| `tier` | string | `structural`, `statistical`, `distribution`, `ml` |
| `field` | string | Column name being checked |
| `rule_name` | string | Rule identifier |
| `rule_class` | string | Rule category |
| `severity` | string | Configured severity: `FAIL`, `WARN`, `INFO` |
| `status` | string | Evaluation outcome: `FAIL`, `WARN`, `INFO`, `PASS`, `SKIP`, `DISABLED` |
| `threshold` | string | Structured threshold value applied (queryable) |
| `message` | string | Human-readable description of the finding |

### Table Naming Convention

Fully qualified: `` `catalog`.`schema`.table_name ``
Backticks required for catalog/schema names containing hyphens.
Table paths are parameterized in notebooks — no hardcoded paths in framework code.

---

## 7. Overrides Mechanism

Pipeline owners maintain an overrides Delta table to customize rule behavior per field.

### Overrides Schema

| Column | Type | Description |
|--------|------|-------------|
| `field` | string | Target field name, or `*` for all fields |
| `rule_name` | string | Target rule name, or `*` for all rules on the field |
| `override_type` | string | `disable`, `severity`, `threshold` |
| `override_value` | string | New severity (`FAIL`/`WARN`/`INFO`), new threshold, or null for disable |

### Override Examples

| field | rule_name | override_type | override_value |
|-------|-----------|---------------|----------------|
| `legacy_code` | `historically_never_null` | `severity` | `INFO` |
| `adjustment_amount` | `historically_never_zero` | `disable` | null |
| `*` | `absolute_delta_exceeds_threshold` | `severity` | `WARN` |
| `total_assets` | `relative_delta_exceeds_threshold` | `threshold` | `0.50` |

### Processing Order

1. Load overrides table (optional — if not provided, all rules apply at defaults)
2. Before evaluation, apply overrides: disable matching rules, adjust severity/thresholds
3. Evaluate remaining rules with adjusted parameters
4. Emit results with the overridden severity/threshold values

---

## 8. Severity & Status Model

### Severity Levels

| Level | Meaning | Gate Impact |
|-------|---------|-------------|
| `FAIL` | Hard violation — blocks pipeline promotion | Counted by gate logic |
| `WARN` | Soft violation — review recommended | Logged, not blocking by default |
| `INFO` | Informational signal — awareness only | Logged, no action expected |

### Status Values

| Status | Meaning |
|--------|---------|
| `FAIL` | Rule triggered, severity = FAIL |
| `WARN` | Rule triggered, severity = WARN |
| `INFO` | Rule triggered, severity = INFO |
| `PASS` | Rule evaluated, not triggered |
| `SKIP` | Rule not applicable to this field/row |
| `DISABLED` | Rule disabled via override |

### Relationship

When a rule is **triggered**, `status` = `severity`.
When a rule is **not triggered**, `status` = `PASS`.
When a rule is **not applicable**, `status` = `SKIP`.
When a rule is **disabled via override**, `status` = `DISABLED`.

---

## 9. Notebooks

### 9.1 `nb_profile_baseline.py`

**When run**: Ad hoc or periodic (re-baseline)

**Steps**:
1. Read production data
2. Profile data across configured quarter window (`profile_spark_df`, `build_historic_profile_table_to_delta`)
3. Infer rules (`build_field_rule_candidate_table`)
4. Build field rules manifest (`build_field_rules_manifest`)
5. Derive row-level thresholds (`build_row_level_threshold_table`)
6. Train Isolation Forest (`train_isolation_forest`)
7. Persist all artifacts to Delta tables
8. Display summary of inferred rules, invariant columns, key completeness

### 9.2 `nb_score_data.py`

**When run**: Every data update (Databricks pipeline task)

**Steps**:
1. Receive `run_id`, `source_label`, `dataset_label` from job parameters
2. Read current quarter data
3. Read persisted rules, thresholds, IForest model
4. Profile current quarter (fast — seconds)
5. Optionally append current quarter profile to historic profile table
6. Run column checks (`run_aggregate_profile_checks`)
7. Run row checks (`run_row_level_checks`)
8. Run PSI checks (`compute_psi_per_column`)
9. Run IForest scoring (`score_rows_isolation_forest`)
10. Write all audit results to Delta tables (append)
11. Display scoring summary:
    - Severity counts (FAIL / WARN / INFO)
    - Failures (gating)
    - Warnings
    - Column health (invariant columns)
    - Key completeness (missing/new/sparse IDs)
    - ML anomaly signals (review queue)
    - Historical context panel (new/recurring/resolved vs. prior runs)

### Notebook Parameters

| Parameter | Source | Description |
|-----------|--------|-------------|
| `run_id` | `dbutils.widgets.get("run_id")` | Format `YYYYMMDD_HHMMSS` |
| `source_label` | `dbutils.widgets.get("source_label")` | From Databricks Asset Bundle YAML |
| `dataset_label` | `dbutils.widgets.get("dataset_label")` | Dataset identifier |

---

## 10. Scoring Summary Display

The scoring notebook renders a structured summary visible in the Databricks job UI
when operators inspect the task node.

### Current Run Section

| Display | Content |
|---------|---------|
| Severity summary | Count of FAIL / WARN / INFO / PASS |
| Failed fields | `field`, `rule_name`, `severity`, `message` — filtered to FAIL |
| Warning fields | Same, filtered to WARN |
| Column health | Invariant columns: all-null, all-constant, near-constant |
| Key completeness | Quarter coverage, missing IDs, new IDs, sparse reporters, summary stats |
| ML anomaly signals | Count of flagged institutions, top signals with scores and contributing features |

### Historical Context Panel

Requires access to prior audit table entries. Gracefully absent on first run.

| Display | Content |
|---------|---------|
| New failures | Fields/rules that failed this run but not in the prior N runs |
| Recurring failures | Fields/rules that have failed in M of the last N runs |
| Escalated | Fields that were WARN previously but are now FAIL |
| Resolved | Fields that failed previously but pass now |
| Trend | Overall failure count trajectory across recent runs |

---

## 11. IForest ML Methodology

### Input Vectors

Raw reporting feature values per institution-quarter row (NOT profile statistics).
Each observation is one institution's reported values for one quarter.

### Preprocessing Pipeline

1. **Feature selection**: All numeric, non-key, non-quarter columns. Exclude
   `is_identifier_candidate` and `is_constant_historically` fields.
2. **Z-score normalization**: `z = (value - historical_mean) / historical_stddev`
   using statistics from the profile. Critical for handling institution size variation.
3. **Null handling**: Impute nulls with historical median + add binary `_is_null`
   indicator column per feature. Model can learn null patterns as anomaly signals.
4. **Result**: ~150 z-scored values + ~150 null indicators = ~300 features.

### Training

- **Data**: Historical institution-quarter rows, sampled (e.g., 200K rows) to Pandas
  on driver.
- **Algorithm**: `sklearn.ensemble.IsolationForest`
- **Hyperparameters**: `n_estimators=200`, `contamination=0.01`, `max_features=1.0`,
  `random_state=42`
- **Persistence**: Logged to MLflow. Model artifact includes feature list, normalization
  parameters (means, stddevs, medians), training metadata.

### Scoring

- **Input**: Current quarter rows (all institutions, or amended rows)
- **Preprocessing**: Identical pipeline using the SAME normalization parameters from
  training (not current quarter stats).
- **Execution**: Broadcast fitted model to executors, apply via `pandas_udf`.
- **Output**: Per-row `anomaly_score` (float) + `is_anomaly` (bool).

### Interpretation

IForest anomaly scores indicate **pattern deviation, not data quality defects**.
Anomalous rows could be genuine DQ issues, legitimate business departures, or
rare-but-valid institutions. Human review is required.

**Default severity: INFO.** Not gate-relevant. Surfaced in a separate "ML Anomaly
Signals" section of the scoring summary as a review queue.

---

## 12. PSI Methodology

### Computation

1. Define bin boundaries from historical percentile values (`p10`, `p25`, `p50`,
   `p75`, `p90` from rule candidate table) — 6 bins.
2. For the reference distribution: each bin holds the historically expected proportion
   (approximately uniform across decile bins).
3. Bin the current quarter's raw numeric values into these buckets, compute actual
   proportions per bin.
4. `PSI = Σ (actual_pct − expected_pct) × ln(actual_pct / expected_pct)` per column.

### Thresholds

| PSI Value | Status | Interpretation |
|-----------|--------|----------------|
| < 0.10 | PASS | Stable distribution |
| 0.10 – 0.25 | WARN | Moderate distribution shift |
| > 0.25 | FAIL | Significant distribution drift |

### Applicability

- Only meaningful for numeric columns with sufficient cardinality.
- Only meaningful for bulk quarter scoring (not sparse amendments).
- Requires raw current quarter data (not just profile).

---

## 13. Key Completeness Analysis

### Metrics

| Metric | Description |
|--------|-------------|
| Quarter coverage | Which quarters exist in the data; any expected quarters missing |
| Institutions per quarter | Count trend across quarters |
| Missing IDs | Institutions present in prior quarter but absent in current, with last-seen quarter |
| New IDs | Institutions appearing for the first time, with first-seen quarter |
| Sparse reporters | Institutions with gaps — present in some quarters but missing others |
| Disappeared IDs | Institutions absent for N+ consecutive quarters |
| Coverage summary | Total institutions, full reporters count/pct, sparse reporter count/pct |

---

## 14. Performance Expectations

### Scoring Path (per data update)

| Operation | Estimated Duration |
|-----------|-------------------|
| Profile current quarter | Seconds |
| Column checks | Seconds |
| Row checks | 1–5 minutes |
| PSI | Under 1 minute |
| IForest score | Under 1 minute |
| **Total scoring** | **3–8 minutes** |

### Baseline Path (ad hoc)

| Operation | Estimated Duration |
|-----------|-------------------|
| Profile 40 quarters | 5–20 minutes |
| Infer rules | Seconds |
| Derive thresholds | 3–15 minutes |
| Train IForest | Under 2 minutes |
| **Total baseline** | **15–40 minutes** |

### Performance Practices

- Photon-friendly: native Spark SQL expressions throughout (no Python UDFs except
  IForest scoring via `pandas_udf`)
- Batched aggregation for wide tables (`batch_size` parameter)
- Persist/unpersist discipline for intermediate DataFrames
- Early column projection to minimize shuffled data
- `pandas_udf` with Arrow for IForest scoring only

---

## 15. Operational Considerations

### Audit Table Retention

Append-mode audit tables grow indefinitely. Pipeline owners are responsible for
implementing retention policies (e.g., `DELETE WHERE run_timestamp < date_sub(current_date(), 365)` followed by `VACUUM`).

### Concurrent Runs

Delta Lake handles concurrent appends natively. `run_id` + `source_label` ensure
traceability when multiple scoring runs execute simultaneously.

### Logging

All framework modules use `logging.getLogger('auto_dq')` with INFO-level progress
messages. No `print()` statements in production code.

### Input Validation

Functions validate that required columns exist in input DataFrames before proceeding.
Defensive checks prevent cryptic Spark errors downstream.

---

## 16. Known Limitations

| Limitation | Detail |
|------------|--------|
| Type coverage | Full profiling for `NumericType` and `StringType` only. Date, timestamp, boolean, array, map, struct types receive only null/missing/distinct counts. |
| Cross-column rules | Not supported. Conditional nullability, column-pair ordering (e.g., start_date ≤ end_date) require manual rule configuration not yet implemented. |
| Regex/format validation | Not supported. Auto-detection of string format patterns (dates, codes) deferred to future enhancement. |
| Correlation monitoring | Not supported. Cross-column correlation stability deferred. |
| Temporal seasonality | No detection of seasonal patterns or trends in column statistics. |
| IForest interpretability | Anomaly scores indicate deviation, not root cause. Contributing feature identification is approximate (based on z-score magnitude). |
| Single-snapshot IForest | Model trained on historical data without temporal awareness. Cannot detect "anomalous for this time of year" patterns. |

---

## 17. Out of Scope

| Item | Rationale |
|------|-----------|
| Pipeline gate logic | Pipeline orchestration concern — Databricks job node queries audit tables |
| Alerting / notification | Pipeline concern — Slack, email, PagerDuty integration |
| Quarantine routing | Pipeline concern — routing failed data to quarantine tables |
| Dashboards | Databricks dashboard built on audit tables — separate deliverable |
| pip-installable package | Future consideration — currently folder-based modular project |
| Manual rule authoring UI | Future consideration |

---

## 18. Future Considerations

| Enhancement | Priority | Effort |
|-------------|----------|--------|
| Manual rule overlay | Medium | Medium — thin extension accepting `manual_rules_df` |
| String format auto-detection | Medium | Medium — regex pattern inference from consistent string columns |
| Allowed-value-set enforcement for high-cardinality fields | Low | High — requires value-set storage at scale |
| Cross-column correlation monitoring | Low | Medium — auto-detect and monitor field pair correlations |
| Temporal/seasonal pattern detection | Low | High — time-series analysis on profile statistics |
| pip-installable packaging | Low | Low — `setup.py` / `pyproject.toml` |
| Databricks dashboard | Medium | Medium — built on audit table artifacts |

---

## 19. Project Structure

```
data_profiling/                              ← project root (repo)
├── _archive/                                ← original numbered files (not committed)
├── src/
│   └── dq_checks/
│       ├── __init__.py
│       ├── reconciliation/                  ← existing (separate capability)
│       │   └── __init__.py
│       └── auto_dq/                         ← this framework
│           ├── __init__.py
│           ├── profiler.py
│           ├── historic.py
│           ├── intuit_rules.py
│           ├── rule_catalog.py
│           ├── rule_manifest.py
│           ├── column_checks.py
│           ├── row_thresholds.py
│           ├── row_checks.py
│           ├── psi_checks.py
│           ├── ml_anomaly.py
│           ├── amendment_detection.py
│           └── summary.py
├── notebooks/
│   ├── nb_profile_baseline.py
│   └── nb_score_data.py
├── tests/
│   └── unit/
│       └── auto_dq/
│           ├── __init__.py
│           ├── conftest.py
│           ├── test_profiler.py
│           ├── test_historic.py
│           ├── test_intuit_rules.py
│           ├── test_column_checks.py
│           ├── test_row_thresholds.py
│           ├── test_row_checks.py
│           ├── test_psi_checks.py
│           ├── test_pure_logic.py
│           ├── test_rule_catalog.py
│           ├── test_rule_manifest.py
│           ├── test_summary.py
│           ├── test_amendment_detection.py
│           └── test_demo.py
├── demo/
│   └── auto_dq/
│       ├── __init__.py
│       ├── synthetic_data.py
│       ├── injector.py
│       ├── runner.py
│       └── scaling_test.py
└── docs/
    ├── spec.md                              ← this document
    ├── architecture.md
    ├── demo_guide.md
    ├── interpretation_guide.md
    ├── pipeline_gating_guide.md
    ├── rule_catalog.md
    ├── ml_methodology.md
    └── decision_log.md
```

---

## Unit Tests

### Running Tests

```bash
python -m pytest tests/ -q
```

All tests require PySpark. A session-scoped local SparkSession is shared across tests via `conftest.py`.

### Test Fixtures (`conftest.py`)

The shared fixtures build a realistic test dataset:

- **`sample_data`** — 4 quarters × 20 institutions = 80 rows, 10 fields. Numeric values use bucketed groups (5 distinct per 20 rows = 25% distinct_pct) to ensure they are not mis-flagged as identifiers. Quarter-dependent factors create non-zero deltas for transition checks.
- **`sample_profile`** — Full profiling of sample_data (all quarters combined).
- **`sample_historic_profile`** — Quarter-by-quarter profiling.
- **`sample_rule_candidates`** — Rule candidates derived from historic profile.
- **`qa_profile_current_qtr`** — Profile of only the current quarter (2024Q4).
- **`defected_data`** — Sample data with injected nulls, zeros, and blanks in 2024Q4.

### Coverage by Module

| Test File | Module Under Test | Tests | What Is Covered |
|-----------|------------------|-------|-----------------|
| `test_profiler.py` | `profiler.py` | Output schema, row counts, completeness metrics, numeric distribution, string length stats, batch consistency, versioning columns |
| `test_historic.py` | `historic.py` | Row-per-field-per-quarter count, quarter column presence, versioning columns, quarter windowing, n_recent_quarters |
| `test_intuit_rules.py` | `intuit_rules.py` | One row per field, required flag columns (never_null, never_zero, nonneg, etc.), versioning, identifier detection |
| `test_column_checks.py` | `column_checks.py` | Output schema, status values (FAIL/WARN/PASS/SKIP), defect detection (null injection, zero injection, blank injection), versioning |
| `test_row_thresholds.py` | `row_thresholds.py` | Output schema, required columns (p95/p99, warn/fail thresholds), versioning, identifier exclusion, quarter windowing, empty key_cols error |
| `test_row_checks.py` | `row_checks.py` | Output schema, injected null detection, versioning, tier column, auto quarter detection |
| `test_psi_checks.py` | `psi_checks.py` | Output schema, PSI metric computation, drift detection |
| `test_rule_catalog.py` | `rule_catalog.py` | Catalog completeness, rule metadata structure |
| `test_rule_manifest.py` | `rule_manifest.py` | Manifest explosion from rule candidates, per-field rule rows |
| `test_pure_logic.py` | `rule_catalog.py` | Valid severities (FAIL/WARN/INFO), valid tiers (structural/statistical/distribution/ml), valid applies_to (column/row/table), unique rule names |
| `test_summary.py` | `summary.py` | Run summary output, required columns, key completeness report structure, quarter coverage, clean-data baseline |
| `test_amendment_detection.py` | `amendment_detection.py` | No-change detection, mean change detection, current-quarter exclusion, output columns, empty summary, summary structure |
| `test_demo.py` | `runner.py` | End-to-end demo execution, artifact keys, gate output |

### Current Status

**111 tests passing**, 0 failures. 29 deprecation warnings (`datetime.utcnow()` in `row_checks.py` and `summary.py` — cosmetic, no functional impact).
