# Auto DQ — Demo Guide

## Overview

The demo provides a **self-contained, end-to-end exercise** of the entire auto_dq framework without requiring external tables, parameters, or infrastructure beyond a Spark session. It is designed for:

- **Stakeholder demos**: Show the framework in action with realistic data and visible defect detection.
- **Regression testing**: Verify all modules work together after code changes.
- **Onboarding**: Let new team members see the full pipeline flow in one notebook.

The demo generates synthetic data, injects controlled defects, runs the full DQ pipeline (all 4 tiers), and displays every audit artifact inline.

---

## Components

| File | Purpose |
|------|---------|
| `demo/auto_dq/synthetic_data.py` | Generates a multi-period synthetic dataset with ~32 base fields per entity (extensible via `n_extra_numeric_fields`) |
| `demo/auto_dq/injector.py` | Injects 10 types of controlled defects into the current period |
| `demo/auto_dq/runner.py` | Orchestrates the full 14-step pipeline and returns all artifacts |
| `demo/auto_dq/scaling_test.py` | Scaling benchmark: measures step timings as history quarter count grows |
| `notebooks/nb_demo.py` | Databricks notebook that runs the demo and displays all outputs |

---

## How to Run

### In Databricks

1. Import `notebooks/nb_demo.py` into your Databricks workspace.
2. Attach to any cluster with Python 3.11+ and `scikit-learn`, `shap` installed.
3. (Optional) Adjust the configuration cell at the top:
   - `N_ENTITIES` — number of synthetic entities (default 200)
   - `N_HISTORY_PERIODS` — number of historical time periods (default 8)
   - `INJECT_DEFECTS` — inject known defects (default True)
   - `RUN_ML` — run Isolation Forest + SHAP (default True)
   - `SEED` — reproducibility seed (default 42)
4. Click **Run All**.

All outputs are displayed inline via `.display()`. Nothing is persisted unless you uncomment the Delta write cells at the end.

### Programmatically

```python
from demo.auto_dq.runner import run_demo

results = run_demo(
    spark=spark,
    n_institutions=200,
    n_history_quarters=8,
    n_extra_numeric_fields=0,  # add extra numeric columns (0 = base 32 fields)
    inject_defects=True,
    run_ml=True,
)

# Explore any artifact:
results["column_audit"].filter(F.col("status") == "FAIL").show()
results["ml_audit"].filter(F.col("is_anomaly")).show()
```

---

## Pipeline Steps

The demo executes 14 steps in sequence:

| Step | Action | Output Key |
|------|--------|------------|
| 1 | Generate synthetic data | `raw_data` |
| 2 | Inject defects into current period | `defected_data` |
| 3 | Build historic profile (all prior periods) | `historic_profile` |
| 4 | Derive rule candidates from history | `rule_candidates` |
| 5 | Build row-level delta thresholds | `thresholds` |
| 6 | Collect allowed value sets | `allowed_value_sets` |
| 7 | Profile current period | `qa_profile` |
| 8 | Run column-level checks | `column_audit` |
| 9 | Run allowed-value checks | `avs_audit` |
| 10 | Run row-level checks | `row_audit` |
| 11 | Run PSI checks | `psi_audit` |
| 12 | Train + score Isolation Forest (optional) | `ml_audit`, `model_artifact` |
| 13 | Build key completeness report | `key_report` |
| 14 | Build run summary | `run_summary`, `column_health` |

---

## Injected Defects

The injector applies these defect patterns to the current period:

| Defect | Triggers Rule(s) |
|--------|-----------------|
| Null injection (historically never-null field) | `historically_never_null`, `missing_pct_drift` |
| Blank injection (historically blank-free field) | `historically_blank_free` |
| Zero injection (historically never-zero field) | `historically_never_zero`, `zero_pct_drift` |
| Sign flip | `sign_flip`, `always_nonnegative` |
| Extreme value | `max_value_above_history`, `mean_drift`, `ml_isolation_forest` |
| Duplicate key | `duplicate_key` |
| Dropped key | `missing_key_from_current_qtr` |
| New key | `new_key_in_current_qtr` |
| Constant collapse | `unexpected_degeneracy` |
| Value set violation | `allowed_value_violation` |

---

## Artifacts Returned

`run_demo()` returns a `dict` with all intermediate and final DataFrames:

```python
results.keys()
# dict_keys([
#   'raw_data', 'defected_data', 'historic_profile', 'rule_candidates',
#   'thresholds', 'allowed_value_sets', 'qa_profile', 'column_audit',
#   'avs_audit', 'row_audit', 'psi_audit', 'ml_audit', 'model_artifact',
#   'key_report', 'run_summary', 'column_health'
# ])
```

Each value is a Spark DataFrame (except `model_artifact` which is a dict containing the trained model, features, and z-score params, and `key_report` which is a dict of DataFrames).

---

## Persisting Results

The demo notebook includes commented-out cells at the bottom for writing audit artifacts to Delta tables. Uncomment and configure your catalog/schema:

```python
catalog = "your_catalog"
schema = "your_schema"

results["column_audit"].write.format("delta").mode("append").saveAsTable(
    f"{catalog}.{schema}.auto_dq_column_audit"
)
```

---

## Performance Notes

- **Without ML** (~200 entities × 9 periods, 32 fields): ~30–60 seconds on a small cluster.
- **With ML + SHAP**: adds ~30 seconds for training, scoring, and SHAP computation.
- Data is generated in-memory — no disk I/O until optional Delta persistence.

### Local PySpark (scaling benchmark, 3000 entities, 32 fields)

| Step | 3q | 5q | 7q | 9q | Scaling |
|------|----|----|----|----|--------|
| `historic_profile` | 24s | 29s | 44s | 57s | ~linear |
| `row_thresholds` | 4s | 7s | 10s | 12s | ~linear |
| `profile_current` | 9s | 9s | 9s | 8s | constant |
| `column_checks` | 41s | 40s | 41s | 35s | constant |
| `psi_checks` | 80s | 84s | 86s | 77s | constant |
| **Wall time** | **190s** | **194s** | **217s** | **214s** | **~constant** |

Only `historic_profile` and `row_thresholds` scale with quarter count (sub-linearly). All check steps are constant-time since they operate only on the current quarter vs. pre-computed summaries.

### Wide table support

- For datasets with >100 columns and >1M total cells, synthetic data generation automatically switches to a **Spark-native path** using `rand()` + Box-Muller transform (avoids py4j serialization overhead).
- Profiling uses `approx_count_distinct` (not exact) and a `batch_size=50` to keep Catalyst plans manageable on wide tables.
- Driver memory defaults to **8g** for local mode.

### Running the scaling test

```bash
python -u demo/auto_dq/scaling_test.py
```

Results are saved to `scaling_results.json` at the project root.
