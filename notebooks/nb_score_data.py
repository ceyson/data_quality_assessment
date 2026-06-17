# Databricks notebook source
# MAGIC %md
# MAGIC # Auto DQ — Score Current Quarter Data
# MAGIC
# MAGIC Pipeline notebook for scoring incoming data against the established baseline.
# MAGIC Runs column-level checks, row-level checks, PSI, allowed-value checks,
# MAGIC and (optionally) ML anomaly detection. Produces audit tables and a rendered
# MAGIC summary display.
# MAGIC
# MAGIC **Usage:** Scheduled in Databricks workflows. Parameters passed via job config.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Parameters

# COMMAND ----------

dbutils.widgets.text("source_table", "", "Fully qualified source table")
dbutils.widgets.text("profile_table", "", "Historic profile table")
dbutils.widgets.text("rule_candidate_table", "", "Rule candidate table")
dbutils.widgets.text("threshold_table", "", "Row threshold table (optional)")
dbutils.widgets.text("allowed_values_table", "", "Allowed value sets table (optional)")
dbutils.widgets.text("overrides_table", "", "Overrides table (optional)")
dbutils.widgets.text("column_audit_table", "", "Column audit output table")
dbutils.widgets.text("row_audit_table", "", "Row audit output table")
dbutils.widgets.text("psi_audit_table", "", "PSI audit output table (optional)")
dbutils.widgets.text("ml_audit_table", "", "ML audit output table (optional)")
dbutils.widgets.text("summary_table", "", "Run summary output table (optional)")
dbutils.widgets.text("qtr_col", "quarter", "Quarter column name")
dbutils.widgets.text("key_cols", "institution_id", "Key columns (comma-separated)")
dbutils.widgets.text("current_qtr", "", "Current quarter (auto-detected if empty)")
dbutils.widgets.text("prior_qtr", "", "Prior quarter (auto-detected if empty)")
dbutils.widgets.text("source_label", "", "Pipeline/job identifier")
dbutils.widgets.text("dataset_label", "", "Dataset identifier")
dbutils.widgets.text("run_ml", "false", "Run ML anomaly detection (true/false)")
dbutils.widgets.text("mlflow_experiment", "", "MLflow experiment name (optional)")

# COMMAND ----------

import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("auto_dq")
logger.setLevel(logging.INFO)

# COMMAND ----------

# Parse parameters.
source_table = dbutils.widgets.get("source_table").strip()
profile_table = dbutils.widgets.get("profile_table").strip()
rule_candidate_table = dbutils.widgets.get("rule_candidate_table").strip()
threshold_table = dbutils.widgets.get("threshold_table").strip() or None
allowed_values_table = dbutils.widgets.get("allowed_values_table").strip() or None
overrides_table = dbutils.widgets.get("overrides_table").strip() or None
column_audit_table = dbutils.widgets.get("column_audit_table").strip()
row_audit_table = dbutils.widgets.get("row_audit_table").strip()
psi_audit_table = dbutils.widgets.get("psi_audit_table").strip() or None
ml_audit_table = dbutils.widgets.get("ml_audit_table").strip() or None
summary_table = dbutils.widgets.get("summary_table").strip() or None
qtr_col = dbutils.widgets.get("qtr_col").strip()
key_cols = [c.strip() for c in dbutils.widgets.get("key_cols").split(",") if c.strip()]
current_qtr_raw = dbutils.widgets.get("current_qtr").strip() or None
prior_qtr_raw = dbutils.widgets.get("prior_qtr").strip() or None
source_label = dbutils.widgets.get("source_label").strip() or None
dataset_label = dbutils.widgets.get("dataset_label").strip() or None
run_ml = dbutils.widgets.get("run_ml").strip().lower() == "true"
mlflow_experiment = dbutils.widgets.get("mlflow_experiment").strip() or None

run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

assert source_table, "source_table is required"
assert profile_table, "profile_table is required"
assert rule_candidate_table, "rule_candidate_table is required"
assert column_audit_table, "column_audit_table is required"
assert row_audit_table, "row_audit_table is required"

print(f"run_id:            {run_id}")
print(f"source_table:      {source_table}")
print(f"column_audit:      {column_audit_table}")
print(f"row_audit:         {row_audit_table}")
print(f"run_ml:            {run_ml}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Load Inputs

# COMMAND ----------

def _fq(table_name):
    """Wrap table name with backticks if it contains hyphens."""
    return f"`{table_name}`" if "-" in table_name else table_name

df = spark.table(_fq(source_table))
rule_candidate_df = spark.table(_fq(rule_candidate_table))

overrides_df = None
if overrides_table:
    try:
        overrides_df = spark.table(_fq(overrides_table))
        print(f"Overrides loaded: {overrides_df.count()} rows")
    except Exception as e:
        print(f"Overrides table not found or error: {e}")

# Auto-detect current/prior quarter.
from pyspark.sql import functions as F

quarter_values = [
    r[qtr_col]
    for r in df.select(qtr_col).distinct().orderBy(qtr_col).collect()
]

current_qtr = current_qtr_raw or quarter_values[-1]
if prior_qtr_raw:
    prior_qtr = prior_qtr_raw
else:
    prior_candidates = [q for q in quarter_values if q < current_qtr]
    prior_qtr = prior_candidates[-1] if prior_candidates else None

print(f"Current quarter:   {current_qtr}")
print(f"Prior quarter:     {prior_qtr}")
print(f"Total rows:        {df.count()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Profile Current Quarter

# COMMAND ----------

from dq_checks.auto_dq.profiler import profile_spark_df

current_slice = df.filter(F.col(qtr_col) == F.lit(current_qtr))

qa_profile_df = profile_spark_df(
    df=current_slice,
    run_id=run_id,
    source_label=source_label,
    dataset_label=dataset_label,
)

print(f"Current quarter profiled: {qa_profile_df.count()} fields")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Column-Level Checks

# COMMAND ----------

from dq_checks.auto_dq.column_checks import run_aggregate_profile_checks

column_audit_df = run_aggregate_profile_checks(
    qa_profile_df=qa_profile_df,
    field_rule_candidate_df=rule_candidate_df,
    current_qtr=current_qtr,
    include_passed=True,
    overrides_df=overrides_df,
    run_id=run_id,
    source_label=source_label,
    dataset_label=dataset_label,
)

# Write to audit table (append mode).
(
    column_audit_df.write.format("delta")
    .mode("append")
    .option("mergeSchema", "true")
    .saveAsTable(_fq(column_audit_table))
)

print(f"Column audit written to {column_audit_table}")

# Display triggered checks.
triggered = column_audit_df.filter(F.col("status").isin("FAIL", "WARN", "INFO"))
print(f"\nTriggered column checks: {triggered.count()}")
display(triggered.orderBy("status", "field", "rule_name"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Allowed Value Checks (Optional)

# COMMAND ----------

avs_audit_df = None
if allowed_values_table:
    from dq_checks.auto_dq.column_checks import check_allowed_values

    try:
        avs_df = spark.table(_fq(allowed_values_table))
        avs_audit_df = check_allowed_values(
            current_data_df=current_slice,
            allowed_value_sets_df=avs_df,
            current_qtr=current_qtr,
            run_id=run_id,
            source_label=source_label,
            dataset_label=dataset_label,
        )

        if avs_audit_df.count() > 0:
            # Append to column audit table.
            (
                avs_audit_df.write.format("delta")
                .mode("append")
                .option("mergeSchema", "true")
                .saveAsTable(_fq(column_audit_table))
            )
            print(f"Allowed value violations: {avs_audit_df.count()}")
            display(avs_audit_df)
        else:
            print("No allowed value violations found.")
    except Exception as e:
        print(f"Allowed value check skipped: {e}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Row-Level Checks

# COMMAND ----------

from dq_checks.auto_dq.row_checks import run_row_level_checks

field_threshold_df = None
if threshold_table:
    try:
        field_threshold_df = spark.table(_fq(threshold_table))
    except Exception:
        print(f"Threshold table {threshold_table} not found — skipping delta checks.")

row_audit_df = run_row_level_checks(
    df=df,
    key_cols=key_cols,
    qtr_col=qtr_col,
    field_rule_candidate_df=rule_candidate_df,
    field_threshold_df=field_threshold_df,
    current_qtr=current_qtr,
    prior_qtr=prior_qtr,
    overrides_df=overrides_df,
    run_id=run_id,
    source_label=source_label,
    dataset_label=dataset_label,
)

# Write to audit table (append mode).
(
    row_audit_df.write.format("delta")
    .mode("append")
    .option("mergeSchema", "true")
    .saveAsTable(_fq(row_audit_table))
)

print(f"Row audit written to {row_audit_table}")

# Display row-level summary.
row_summary = (
    row_audit_df.groupBy("rule_name", "status")
    .count()
    .orderBy("status", "rule_name")
)
print(f"\nRow-level check summary:")
display(row_summary)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. PSI Checks (Optional)

# COMMAND ----------

psi_audit_df = None
if psi_audit_table and prior_qtr:
    from dq_checks.auto_dq.psi_checks import compute_psi_per_column

    baseline_slice = df.filter(F.col(qtr_col) == F.lit(prior_qtr))

    psi_audit_df = compute_psi_per_column(
        baseline_df=baseline_slice,
        current_df=current_slice,
        current_qtr=current_qtr,
        run_id=run_id,
        source_label=source_label,
        dataset_label=dataset_label,
    )

    (
        psi_audit_df.write.format("delta")
        .mode("append")
        .option("mergeSchema", "true")
        .saveAsTable(_fq(psi_audit_table))
    )

    psi_triggered = psi_audit_df.filter(F.col("status") != "PASS")
    print(f"PSI checks: {psi_triggered.count()} drifted columns")
    display(psi_triggered)
else:
    print("PSI checks skipped (no psi_audit_table or no prior quarter).")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. ML Anomaly Detection (Optional)

# COMMAND ----------

ml_audit_df = None
if run_ml and ml_audit_table:
    from dq_checks.auto_dq.ml_anomaly import (
        train_isolation_forest,
        score_with_isolation_forest,
    )

    # Train on historical data (all quarters except current).
    train_data = df.filter(F.col(qtr_col) != F.lit(current_qtr))

    model_artifact = train_isolation_forest(
        df=train_data,
        key_cols=key_cols,
        qtr_col=qtr_col,
        field_rule_candidate_df=rule_candidate_df,
        mlflow_experiment_name=mlflow_experiment,
        run_id=run_id,
        source_label=source_label,
        dataset_label=dataset_label,
    )

    ml_audit_df = score_with_isolation_forest(
        df=df,
        key_cols=key_cols,
        qtr_col=qtr_col,
        model_artifact=model_artifact,
        current_qtr=current_qtr,
        run_id=run_id,
        source_label=source_label,
        dataset_label=dataset_label,
    )

    (
        ml_audit_df.write.format("delta")
        .mode("append")
        .option("mergeSchema", "true")
        .saveAsTable(_fq(ml_audit_table))
    )

    anomalies = ml_audit_df.filter(F.col("is_anomaly") == True)  # noqa: E712
    print(f"ML anomalies detected: {anomalies.count()}")
    display(anomalies.limit(50))
else:
    print("ML anomaly detection skipped.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Key Completeness

# COMMAND ----------

from dq_checks.auto_dq.summary import build_key_completeness_report

key_report = build_key_completeness_report(
    df=df,
    key_cols=key_cols,
    qtr_col=qtr_col,
    current_qtr=current_qtr,
    run_id=run_id,
    source_label=source_label,
    dataset_label=dataset_label,
)

print("=== Quarter Coverage ===")
display(key_report["quarter_coverage"])

print(f"\n=== New Keys in {current_qtr} ===")
new_keys_count = key_report["new_keys"].count()
print(f"New keys: {new_keys_count}")
if new_keys_count > 0 and new_keys_count <= 100:
    display(key_report["new_keys"])

print(f"\n=== Missing Keys from {current_qtr} ===")
missing_keys_count = key_report["missing_keys"].count()
print(f"Missing keys: {missing_keys_count}")
if missing_keys_count > 0 and missing_keys_count <= 100:
    display(key_report["missing_keys"])

print(f"\n=== Sparse Keys ===")
sparse_count = key_report["sparse_keys"].count()
print(f"Sparse keys: {sparse_count}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. Run Summary

# COMMAND ----------

from dq_checks.auto_dq.summary import build_run_summary, build_column_health_summary

# Run summary.
run_summary_df = build_run_summary(
    column_audit_df=column_audit_df,
    row_audit_df=row_audit_df,
    psi_audit_df=psi_audit_df,
    ml_audit_df=ml_audit_df,
    current_qtr=current_qtr,
    run_id=run_id,
    source_label=source_label,
    dataset_label=dataset_label,
)

print("=== Run Summary ===")
display(run_summary_df)

if summary_table:
    (
        run_summary_df.write.format("delta")
        .mode("append")
        .option("mergeSchema", "true")
        .saveAsTable(_fq(summary_table))
    )
    print(f"Summary written to {summary_table}")

# Column health.
col_health_df = build_column_health_summary(
    column_audit_df=column_audit_df,
    current_qtr=current_qtr,
)

print("\n=== Column Health (top issues) ===")
display(col_health_df.filter(F.col("worst_status") != "PASS").limit(50))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 11. Historical Context (if audit history available)

# COMMAND ----------

try:
    from dq_checks.auto_dq.summary import build_historical_context

    col_audit_history = spark.table(_fq(column_audit_table))
    hist_context = build_historical_context(
        audit_history_df=col_audit_history,
        qtr_col="qtr",
        n_recent_quarters=8,
    )

    print("=== Historical Context (last 8 quarters) ===")
    display(hist_context)
except Exception as e:
    print(f"Historical context unavailable: {e}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 12. Gate Summary

# COMMAND ----------

# Gate decision: any FAIL-status checks?
fail_count = column_audit_df.filter(F.col("status") == "FAIL").count()
row_fail_count = row_audit_df.filter(F.col("status") == "FAIL").count()
total_fails = fail_count + row_fail_count

print("=" * 60)
print("GATE SUMMARY")
print("=" * 60)
print(f"Run ID:              {run_id}")
print(f"Quarter:             {current_qtr}")
print(f"Column FAILs:        {fail_count}")
print(f"Row FAILs:           {row_fail_count}")
print(f"Total FAILs:         {total_fails}")
print(f"Gate recommendation: {'BLOCK' if total_fails > 0 else 'PASS'}")
print("=" * 60)

# Pipeline owners: implement gate logic downstream based on this summary.
# Example: dbutils.notebook.exit(json.dumps({"gate": "BLOCK" if total_fails > 0 else "PASS", "run_id": run_id}))
