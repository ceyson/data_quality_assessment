# Auto DQ — Pipeline Gating & ETL Integration Guide

How to use DQ check results (FAIL / WARN / INFO) to implement quality gates in ETL pipelines, scheduled jobs, and orchestration frameworks.

---

## Severity Model

Every DQ check produces a `status` value. These map directly to pipeline actions:

| Status | Severity | Meaning | Recommended Pipeline Action |
|--------|----------|---------|----------------------------|
| `FAIL` | Critical | Deterministic invariant violated | **Block pipeline**. Do not load downstream. |
| `WARN` | Elevated | Statistical drift or unusual pattern | **Log and alert**. Proceed with caution; queue for analyst review. |
| `INFO` | Advisory | ML anomaly or informational signal | **Log only**. Continue pipeline. Review if time permits. |
| `PASS` | Normal | Check passed | Continue pipeline. |
| `SKIP` | N/A | Rule not applicable to this field | Ignore. |
| `DISABLED` | N/A | Rule suppressed via override | Ignore. |

### Why only FAIL blocks the pipeline

- **FAIL** rules (Tier 1 structural) fire only when a 100%-historical invariant is broken — e.g., a field that has *never* been null across all profiled quarters now has nulls. These are near-certain data quality defects.
- **WARN** rules (Tier 2 statistical, Tier 2.5 PSI) flag deviations from historical ranges. These *may* be legitimate (seasonal changes, organic growth, business changes). Blocking on WARNs would cause frequent false-positive pipeline halts.
- **INFO** rules (Tier 3 ML) detect statistical unusualness, not errors. Blocking on INFOs would make the pipeline unreliable.

---

## Accessing Gating Signals from Artifacts

The DQ pipeline produces several audit DataFrames. Here is how to extract gating signals from each.

### Column-level audit (`column_audit_df`)

Output of `run_aggregate_profile_checks()`. One row per (field, rule_name).

```python
# Get all column-level FAILs
column_fails = column_audit_df.filter(col("status") == "FAIL")

# Count by severity
column_fail_count = column_audit_df.filter(col("status") == "FAIL").count()
column_warn_count = column_audit_df.filter(col("status") == "WARN").count()
```

Key columns: `field`, `rule_name`, `rule_class`, `tier`, `severity`, `status`, `message`

### Row-level audit (`row_audit_df`)

Output of `run_row_level_checks()`. One row per (key, field, rule_name).

```python
# Get all row-level FAILs
row_fails = row_audit_df.filter(col("status") == "FAIL")

# Count by severity
row_fail_count = row_audit_df.filter(col("status") == "FAIL").count()
row_warn_count = row_audit_df.filter(col("status") == "WARN").count()

# Get the specific entities that failed
failed_entities = (
    row_audit_df
    .filter(col("status") == "FAIL")
    .select("institution_id", "field", "rule_name", "message")
    .distinct()
)
```

Key columns: `prior_qtr`, `current_qtr`, key columns (e.g., `institution_id`), `field`, `rule_name`, `rule_class`, `tier`, `severity`, `status`, `prior_value`, `current_value`, `message`

### PSI audit (`psi_audit_df`)

Output of `compute_psi_per_column()`. One row per field.

```python
# PSI checks produce WARN (not FAIL)
psi_warns = psi_audit_df.filter(col("status") == "WARN")
```

Key columns: `field`, `psi_value`, `status`, `severity`

### ML audit (`ml_audit_df`)

Output of `score_with_isolation_forest()`. One row per entity.

```python
# ML checks produce INFO (not FAIL or WARN)
ml_anomalies = ml_audit_df.filter(col("status") == "INFO")
```

Key columns: key columns, `anomaly_score`, `is_anomaly`, `status`, `top_deviations`, `shap_top_deviations`

### Run summary (`run_summary_df`)

Output of `build_run_summary()`. One row per tier with aggregated counts. This is the simplest artifact for gating.

```python
# The run summary has pre-aggregated counts
# Columns: tier, total_checks, fail_count, warn_count, info_count, pass_count, ...
total_fails = run_summary_df.agg(sum("fail_count")).collect()[0][0]
```

---

## Implementing a Quality Gate

### Basic gate: Block on any FAIL

The simplest and recommended starting point:

```python
from pyspark.sql import functions as F

def quality_gate(column_audit_df, row_audit_df):
    """
    Returns True if the pipeline should proceed, False if it should block.
    """
    col_fails = column_audit_df.filter(F.col("status") == "FAIL").count()
    row_fails = row_audit_df.filter(F.col("status") == "FAIL").count()

    total_fails = col_fails + row_fails

    if total_fails > 0:
        print(f"GATE: BLOCKED — {total_fails} FAIL(s) detected")
        return False

    print("GATE: PASSED — no FAILs detected")
    return True
```

### Using the run summary for gating

```python
def quality_gate_from_summary(run_summary_df):
    """
    Gate using the pre-aggregated run summary.
    """
    total_fails = (
        run_summary_df
        .agg(F.sum("fail_count").alias("total_fails"))
        .collect()[0]["total_fails"]
    ) or 0

    return total_fails == 0
```

### Tiered gate: Different actions per severity

```python
def tiered_quality_gate(column_audit_df, row_audit_df, psi_audit_df=None):
    """
    Returns a gate decision with severity-specific actions.

    Returns
    -------
    dict
        gate_status: 'BLOCK', 'REVIEW', or 'PASS'
        fail_count: number of FAILs
        warn_count: number of WARNs
        details: list of dicts with fail/warn details
    """
    col_fails = column_audit_df.filter(F.col("status") == "FAIL")
    col_warns = column_audit_df.filter(F.col("status") == "WARN")
    row_fails = row_audit_df.filter(F.col("status") == "FAIL")
    row_warns = row_audit_df.filter(F.col("status") == "WARN")

    fail_count = col_fails.count() + row_fails.count()
    warn_count = col_warns.count() + row_warns.count()

    psi_warn_count = 0
    if psi_audit_df is not None:
        psi_warn_count = psi_audit_df.filter(F.col("status") == "WARN").count()

    if fail_count > 0:
        gate_status = "BLOCK"
    elif warn_count + psi_warn_count > 0:
        gate_status = "REVIEW"
    else:
        gate_status = "PASS"

    return {
        "gate_status": gate_status,
        "fail_count": fail_count,
        "warn_count": warn_count + psi_warn_count,
        "action": {
            "BLOCK": "Pipeline halted. Investigate FAILs before proceeding.",
            "REVIEW": "Pipeline may proceed. WARNs queued for analyst review.",
            "PASS": "No issues detected. Pipeline proceeds normally.",
        }[gate_status],
    }
```

---

## ETL Integration Patterns

### Pattern 1: Inline gate (PySpark job)

Run DQ checks inline within your Spark job. Gate before writing to the target table.

```python
from auto_dq.column_checks import run_aggregate_profile_checks
from auto_dq.row_checks import run_row_level_checks

# ... (build historic profile, rules, thresholds) ...

# Run checks
column_audit = run_aggregate_profile_checks(qa_profile, rule_candidates, ...)
row_audit = run_row_level_checks(df, key_cols, qtr_col, rule_candidates, ...)

# Gate
col_fails = column_audit.filter(F.col("status") == "FAIL").count()
row_fails = row_audit.filter(F.col("status") == "FAIL").count()

if col_fails + row_fails > 0:
    # Write audit results for investigation
    column_audit.write.format("delta").mode("append").save("audit/column_audit")
    row_audit.write.format("delta").mode("append").save("audit/row_audit")
    raise RuntimeError(
        f"DQ gate BLOCKED: {col_fails} column FAILs, {row_fails} row FAILs. "
        f"See audit tables for details."
    )

# No FAILs — safe to write to production
df.write.format("delta").mode("append").save("production/target_table")
```

### Pattern 2: Orchestrator gate (Airflow / Databricks Workflows)

Run DQ as a separate task. Use the exit code or a persisted gate status to control downstream tasks.

```python
# Task: run_dq_checks
def run_dq_checks(**context):
    """Airflow task that runs DQ checks and persists gate status."""
    # ... run DQ pipeline ...
    gate_result = tiered_quality_gate(column_audit, row_audit, psi_audit)

    # Write gate status to Delta for downstream consumption
    gate_df = spark.createDataFrame([gate_result])
    gate_df.write.format("delta").mode("overwrite").save("dq/gate_status")

    # Fail the task if BLOCK
    if gate_result["gate_status"] == "BLOCK":
        raise AirflowFailException(
            f"DQ gate BLOCKED: {gate_result['fail_count']} FAILs"
        )

# Task: load_to_production (depends on run_dq_checks)
# This task only runs if run_dq_checks succeeds (no BLOCK).
```

**Airflow DAG structure:**

```
ingest_data >> run_dq_checks >> load_to_production
                             >> send_warn_report  (trigger_rule=all_done)
```

### Pattern 3: Delta Live Tables (Databricks)

Use expectations to enforce DQ gates declaratively.

```python
import dlt

@dlt.table
@dlt.expect_all_or_fail({
    "no_column_fails": "column_fail_count = 0",
    "no_row_fails": "row_fail_count = 0",
})
def validated_data():
    """Load data only if no DQ FAILs."""
    # Read the gate status written by the DQ pipeline
    gate = spark.read.format("delta").load("dq/gate_status")
    return (
        spark.read.format("delta").load("staging/incoming_data")
        .crossJoin(gate.select(
            F.col("fail_count").alias("column_fail_count"),
            # ... additional gate columns
        ))
    )
```

### Pattern 4: Post-load audit (lenient pipeline)

For pipelines that cannot be blocked (e.g., regulatory deadlines), load the data but flag issues for retroactive review.

```python
# Always write to production
df.write.format("delta").mode("append").save("production/target_table")

# Write audit results alongside
column_audit.write.format("delta").mode("append").save("audit/column_audit")
row_audit.write.format("delta").mode("append").save("audit/row_audit")

# Send alerts based on severity
gate = tiered_quality_gate(column_audit, row_audit, psi_audit)
if gate["gate_status"] == "BLOCK":
    send_alert(
        channel="critical",
        message=f"DQ FAILs detected in {current_qtr}: {gate['fail_count']} failures. "
                f"Data loaded but requires immediate review.",
    )
elif gate["gate_status"] == "REVIEW":
    send_alert(
        channel="warnings",
        message=f"DQ WARNs in {current_qtr}: {gate['warn_count']} warnings.",
    )
```

---

## Querying Historical Gate Decisions

If audit DataFrames are written with `mode("append")` and stamped with `run_id`, you can query gate history across runs:

```python
# All FAILs across all runs
all_fails = (
    spark.read.format("delta").load("audit/column_audit")
    .filter(F.col("status") == "FAIL")
    .groupBy("run_id", "field", "rule_name")
    .count()
    .orderBy("run_id")
)

# Gate trend: did FAILs increase or decrease over time?
gate_trend = (
    spark.read.format("delta").load("audit/column_audit")
    .groupBy("run_id")
    .agg(
        F.sum(F.when(F.col("status") == "FAIL", 1).otherwise(0)).alias("fails"),
        F.sum(F.when(F.col("status") == "WARN", 1).otherwise(0)).alias("warns"),
    )
    .orderBy("run_id")
)
```

---

## Customizing Gate Behavior

### Override severity for specific rules

Use the overrides mechanism to change a rule's severity (e.g., downgrade a FAIL to WARN if a business rule changed):

```python
overrides = spark.createDataFrame([
    # This field is now intentionally nullable — don't block on it
    ("field_a", "historically_never_null", "severity", "WARN"),
    # Disable all checks for a deprecated field
    ("legacy_field", "*", "disable", None),
], "field string, rule_name string, override_type string, override_value string")

column_audit = run_aggregate_profile_checks(
    ...,
    overrides_df=overrides,
)
```

### Conditional gating thresholds

For large datasets, you may want to gate on *rate* rather than *count*:

```python
def rate_based_gate(row_audit_df, fail_rate_threshold=0.01):
    """
    Block only if the FAIL rate exceeds a threshold.

    Parameters
    ----------
    row_audit_df : DataFrame
        Row-level audit output.
    fail_rate_threshold : float
        Maximum acceptable FAIL rate (default 1%).
    """
    total = row_audit_df.count()
    fails = row_audit_df.filter(F.col("status") == "FAIL").count()

    if total == 0:
        return True  # No checks = pass

    fail_rate = fails / total
    if fail_rate > fail_rate_threshold:
        print(f"GATE: BLOCKED — FAIL rate {fail_rate:.2%} exceeds {fail_rate_threshold:.2%}")
        return False

    print(f"GATE: PASSED — FAIL rate {fail_rate:.2%}")
    return True
```

### Amendment-aware gating

When prior-quarter amendments are detected, you may want to treat the run differently:

```python
def amendment_aware_gate(artifacts):
    """
    If amendments were detected, flag for review even if no FAILs.
    """
    gate = tiered_quality_gate(
        artifacts["column_audit"],
        artifacts["row_audit"],
        artifacts.get("psi_audit"),
    )

    if "amendment_summary" in artifacts:
        a_sum = artifacts["amendment_summary"]
        if a_sum["total_amendments"] > 0:
            gate["amendment_warning"] = (
                f"{a_sum['total_amendments']} prior-quarter amendments detected "
                f"across {len(a_sum['affected_quarters'])} quarter(s). "
                f"DQ rules may have shifted — verify results against prior run."
            )
            if gate["gate_status"] == "PASS":
                gate["gate_status"] = "REVIEW"

    return gate
```

---

## Reference: Audit DataFrame Schemas

### Column audit (`column_audit_df`)

| Column | Type | Description |
|--------|------|-------------|
| `field` | string | Column name |
| `rule_name` | string | Rule identifier (e.g., `historically_never_null`) |
| `rule_class` | string | Rule category (e.g., `completeness`) |
| `tier` | string | `structural`, `statistical`, `distribution` |
| `severity` | string | Default severity: `FAIL`, `WARN`, or `INFO` |
| `status` | string | Outcome: `FAIL`, `WARN`, `INFO`, `PASS`, `SKIP`, `DISABLED` |
| `message` | string | Human-readable finding description |
| `current_value` | string | Current quarter's metric value |
| `threshold_value` | string | Historical bound that was exceeded |
| `run_id` | string | Pipeline run identifier |

### Row audit (`row_audit_df`)

| Column | Type | Description |
|--------|------|-------------|
| `prior_qtr` | string | Comparison quarter |
| `current_qtr` | string | Evaluated quarter |
| *key_cols* | varies | Entity key (e.g., `institution_id`) |
| `field` | string | Column name |
| `rule_name` | string | Rule identifier |
| `rule_class` | string | Rule category |
| `tier` | string | `structural` or `statistical` |
| `severity` | string | Default severity |
| `status` | string | Outcome |
| `prior_value` | string | Value in prior quarter |
| `current_value` | string | Value in current quarter |
| `message` | string | Finding description |
| `run_id` | string | Pipeline run identifier |

### Run summary (`run_summary_df`)

| Column | Type | Description |
|--------|------|-------------|
| `tier` | string | `column`, `row`, `psi`, `ml` |
| `total_checks` | long | Total checks executed |
| `fail_count` | long | Number of FAILs |
| `warn_count` | long | Number of WARNs |
| `info_count` | long | Number of INFOs |
| `pass_count` | long | Number of PASSes |
| `skip_count` | long | Number of SKIPs |
| `disabled_count` | long | Number of disabled rules |
| `run_id` | string | Pipeline run identifier |
| `qtr` | string | Current quarter |
