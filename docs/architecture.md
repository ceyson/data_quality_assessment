# Auto DQ — Architecture

## Overview

The `auto_dq` framework is a modular, stateless data quality engine for periodic tabular data. It profiles, scores, and audits incoming data against historically derived baselines using a tiered rule system. The framework is domain-agnostic — it works with any dataset that has a composite key and a time-period column.

## Design Principles

- **Stateless functions**: All modules follow `DataFrame in → DataFrame out`. No global mutable state.
- **Append-mode audit**: Audit results accumulate across runs for historical trending.
- **Configurable severity**: Every rule has a default severity that can be overridden per field via Delta table.
- **Critical column support**: Profiling and ML can be restricted to a curated list of critical columns via the `columns` / `features` parameter.
- **Versioning**: All artifacts carry `run_id`, `source_label`, and `dataset_label`.
- **Logging**: Python `logging` module with namespace `auto_dq.<module>`.

## Module Dependency Graph

```
generate_synthetic_data (demo)
        │
        ▼
┌──────────────────────┐
│   profiler.py        │  Profile a DataFrame → one row per field
└──────┬───────────────┘
       │
       ▼
┌──────────────────────┐
│   historic.py        │  Profile each time period → combined profile table
└──────┬───────────────┘
       │
       ▼
┌──────────────────────────────┐
│   intuit_rules.py            │  Aggregate per-field → rule candidates + allowed value sets
└──────┬──────────┬────────────┘
       │          │
       ▼          ▼
┌──────────┐  ┌──────────────────┐
│ manifest │  │ row_thresholds   │  Empirical delta thresholds from historical transitions
└──────────┘  └────────┬─────────┘
                       │
       ┌───────────────┼───────────────┐
       ▼               ▼               ▼
┌──────────────┐ ┌──────────────┐ ┌──────────────┐
│ column_checks│ │  row_checks  │ │  psi_checks  │
│  (Tier 1+2)  │ │  (Tier 1+2)  │ │  (Tier 2.5)  │
└──────┬───────┘ └──────┬───────┘ └──────┬───────┘
       │                │                │
       └────────────────┼────────────────┘
                        ▼
              ┌──────────────────┐
              │   ml_anomaly.py  │  Isolation Forest (Tier 3) + SHAP
              └────────┬─────────┘
                       │
                       ▼
              ┌──────────────────┐
              │   summary.py     │  Run summary + column health + key completeness
              └──────────────────┘
```

## Module Responsibilities

| Module | Purpose | Key Function(s) |
|--------|---------|-----------------|
| `profiler.py` | Column-level profiling (completeness, cardinality, distribution, string length). Accepts optional `columns` list to restrict to critical fields. Uses batched aggregation (`batch_size`) for wide tables and supports both exact and approximate distinct counts. | `profile_spark_df()` |
| `historic.py` | Profile data period-by-period, optional Delta write | `build_historic_profile_table_to_delta()` |
| `intuit_rules.py` | Aggregate historic profiles to derive boolean rule flags and statistical bounds | `build_field_rule_candidate_table()`, `collect_allowed_value_sets()` |
| `rule_catalog.py` | Static catalog of all 36 rules with metadata | `get_rule_catalog()` |
| `rule_manifest.py` | Explode rule candidate flags to a long-form per-field manifest | `build_field_rules_manifest()` |
| `column_checks.py` | Evaluate column-level checks against historical baselines | `run_aggregate_profile_checks()`, `check_allowed_values()` |
| `row_thresholds.py` | Derive empirical p95/p99 delta thresholds from matched-key transitions | `build_row_level_threshold_table()` |
| `row_checks.py` | Evaluate row-level T-1→T0 regression and transition checks | `run_row_level_checks()` |
| `psi_checks.py` | Population Stability Index per column | `compute_psi_per_column()` |
| `ml_anomaly.py` | Train and score with Isolation Forest (z-score normalization, null imputation+flags, SHAP local interpretation). Accepts optional `features` list to restrict to critical columns. Enforces max feature count (default 500). | `train_isolation_forest()`, `score_with_isolation_forest()` |
| `amendment_detection.py` | Detect retroactive changes in prior-quarter data by comparing current-run historic profiles against a stored baseline profile. Reports per-field, per-quarter metric changes. | `detect_profile_amendments()`, `summarize_amendments()` |
| `summary.py` | Aggregate summaries, column health, historical context, key completeness | `build_run_summary()`, `build_column_health_summary()`, `build_historical_context()`, `build_key_completeness_report()` |

## Severity & Status

| Status | Meaning | Gate Impact |
|--------|---------|-------------|
| `FAIL` | Gate-blocking violation | Blocks pipeline |
| `WARN` | Requires review | Does not block |
| `INFO` | Awareness signal (ML/advisory) | Does not block |
| `PASS` | Check passed | — |
| `SKIP` | Rule not applicable to field | — |
| `DISABLED` | Rule suppressed via override | — |

## Tiers

| Tier | Name | Default Severity | Examples |
|------|------|-----------------|----------|
| 1 | Structural | FAIL | `historically_never_null`, `always_nonnegative`, `duplicate_key` |
| 2 | Statistical | WARN | `missing_pct_drift`, `mean_drift`, `distinct_count_drift` |
| 2.5 | Distribution (PSI) | WARN | `psi_drift` |
| 3 | ML Anomaly | INFO | `ml_isolation_forest` |

## Overrides

Overrides are stored in a Delta table with schema:

| Column | Type | Description |
|--------|------|-------------|
| `field` | string | Field name or `*` for wildcard |
| `rule_name` | string | Rule name or `*` for wildcard |
| `override_type` | string | `disable` or `severity` |
| `override_value` | string | New severity level (for `severity` type) |

Priority: specific (field+rule) > field wildcard > rule wildcard.

## Audit Table Schema

Column-level audit results include:

```
field, field_type, rule_name, rule_class, tier, severity, status,
is_applicable, is_triggered, historical_value, current_value, message,
qtr, run_timestamp, run_id, source_label, dataset_label
```

Row-level audit results include:

```
prior_qtr, current_qtr, <key_cols>, field, rule_name, rule_class,
tier, severity, status, prior_value, current_value, threshold, message,
run_timestamp, run_id, source_label, dataset_label
```

## Notebooks

| Notebook | Purpose | Mode |
|----------|---------|------|
| `nb_profile_baseline.py` | Build/refresh baseline (profile → rules → thresholds → AVS) | Ad hoc |
| `nb_score_data.py` | Score incoming data (column → row → PSI → ML → summary → gate) | Scheduled pipeline |

## Demo Modules

| Module | Purpose |
|--------|---------|
| `synthetic_data.py` | Generate realistic multi-period synthetic data for testing. Supports a Spark-native path (rand + Box-Muller) for wide tables (>100 cols) to avoid py4j serialization overhead. |
| `injector.py` | Inject controlled defects for regression testing |
| `runner.py` | End-to-end orchestration of demo pipeline. Uses `approx_count_distinct` and `batch_size=50` profiling for wide tables. |
| `scaling_test.py` | Benchmark: measures per-step timings as history quarter count grows. Outputs `scaling_results.json`. |
