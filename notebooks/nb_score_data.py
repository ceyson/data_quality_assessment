# Databricks notebook source
# MAGIC %md
# MAGIC # Auto DQ — Score Incoming Data
# MAGIC
# MAGIC Pipeline notebook for scoring **incoming data** against the established baseline.
# MAGIC Incoming data is a long-format ledger containing only the quarters that changed:
# MAGIC one new quarter plus zero or more amended prior quarters.
# MAGIC
# MAGIC Each incoming quarter is profiled and scored independently against the
# MAGIC production rules/thresholds. Row-level and PSI checks use the adjacent
# MAGIC quarter from the **production table** as the comparison baseline.
# MAGIC
# MAGIC All audit results are tagged with `quarter_type` (`new` or `amended`)
# MAGIC so downstream reviewers can distinguish between new-quarter findings and
# MAGIC amendment-validation findings.
# MAGIC
# MAGIC **Usage:** Scheduled in Databricks workflows. Parameters passed via job config.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Parameters

# COMMAND ----------

# Unity Catalog location & artifact naming.
dbutils.widgets.text("catalog", "", "Unity Catalog catalog name")
dbutils.widgets.text("schema", "", "Unity Catalog schema name")
dbutils.widgets.text("artifact_prefix", "auto_dq_", "Prefix for DQ artifact tables")
dbutils.widgets.text("warehouse", "", "Warehouse identifier (stamped on all artifacts)")

# Primary inputs (fully qualified).
dbutils.widgets.text("incoming_table", "", "Incoming data table (affected quarters only)")
dbutils.widgets.text("production_table", "", "Full production ledger table")

# Optional: overrides table (fully qualified, user-managed).
dbutils.widgets.text("overrides_table", "", "Overrides table (optional, fully qualified)")

# Schema / key configuration.
dbutils.widgets.text("qtr_col", "quarter", "Quarter column name")
dbutils.widgets.text("key_cols", "institution_id", "Key columns (comma-separated)")
dbutils.widgets.text("source_label", "", "Pipeline/job identifier")
dbutils.widgets.text("dataset_label", "", "Dataset identifier")

# Optional tier toggles.
dbutils.widgets.text("run_psi", "true", "Run PSI checks (true/false)")
dbutils.widgets.text("run_row_checks", "true", "Run row-level checks (true/false)")
dbutils.widgets.text("run_ml", "false", "Run ML anomaly detection (true/false)")
dbutils.widgets.text("mlflow_experiment", "", "MLflow experiment name (optional)")

# COMMAND ----------

import logging
import json
from datetime import datetime, timezone

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("auto_dq")
logger.setLevel(logging.INFO)

# COMMAND ----------

# Parse parameters.
catalog = dbutils.widgets.get("catalog").strip()
schema = dbutils.widgets.get("schema").strip()
artifact_prefix = dbutils.widgets.get("artifact_prefix").strip()
warehouse = dbutils.widgets.get("warehouse").strip()

incoming_table = dbutils.widgets.get("incoming_table").strip()
production_table = dbutils.widgets.get("production_table").strip()
overrides_table = dbutils.widgets.get("overrides_table").strip() or None

qtr_col = dbutils.widgets.get("qtr_col").strip()
key_cols = [c.strip() for c in dbutils.widgets.get("key_cols").split(",") if c.strip()]
source_label = dbutils.widgets.get("source_label").strip() or None
dataset_label = dbutils.widgets.get("dataset_label").strip() or None
run_psi = dbutils.widgets.get("run_psi").strip().lower() == "true"
run_row = dbutils.widgets.get("run_row_checks").strip().lower() == "true"
run_ml = dbutils.widgets.get("run_ml").strip().lower() == "true"
mlflow_experiment = dbutils.widgets.get("mlflow_experiment").strip() or None

run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

assert catalog, "catalog is required"
assert schema, "schema is required"
assert warehouse, "warehouse is required"
assert incoming_table, "incoming_table is required"
assert production_table, "production_table is required"

# ── Naming helpers ──────────────────────────────────────────────────

def _fq_part(identifier):
    """Backtick-wrap a single identifier if it contains special characters."""
    if any(ch in identifier for ch in ("-", " ", "/")):
        return f"`{identifier}`"
    return identifier

def _artifact_fqn(base_name):
    """Build catalog.schema.{prefix}{base_name} with proper quoting."""
    return f"{_fq_part(catalog)}.{_fq_part(schema)}.{_fq_part(f'{artifact_prefix}{base_name}')}"

def _fq(table_name):
    """Backtick-wrap each dot-separated part of a fully qualified table name."""
    return ".".join(_fq_part(p) for p in table_name.split("."))

# ── Construct fully qualified artifact table names ──────────────────

# Baseline artifacts (read — produced by nb_profile_baseline).
profile_table = _artifact_fqn("historic_profile")
rule_candidate_table = _artifact_fqn("rule_candidates")
threshold_table = _artifact_fqn("row_thresholds")
allowed_values_table = _artifact_fqn("allowed_value_sets")

# Scoring artifacts (write).
column_audit_table = _artifact_fqn("column_audit")
row_audit_table = _artifact_fqn("row_audit")
psi_audit_table = _artifact_fqn("psi_audit")
ml_audit_table = _artifact_fqn("ml_audit")
summary_table = _artifact_fqn("run_summary")

print(f"run_id:             {run_id}")
print(f"catalog:            {catalog}")
print(f"schema:             {schema}")
print(f"artifact_prefix:    {artifact_prefix}")
print(f"warehouse:          {warehouse}")
print(f"incoming_table:     {incoming_table}")
print(f"production_table:   {production_table}")
print(f"profile_table:      {profile_table}")
print(f"rule_candidates:    {rule_candidate_table}")
print(f"column_audit:       {column_audit_table}")
print(f"row_audit:          {row_audit_table}")
print(f"run_psi:            {run_psi}")
print(f"run_row_checks:     {run_row}")
print(f"run_ml:             {run_ml}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Load Inputs & Classify Incoming Quarters

# COMMAND ----------

from pyspark.sql import functions as F

def _stamp(df):
    """Add the warehouse column to a DataFrame before persisting."""
    return df.withColumn("warehouse", F.lit(warehouse))

incoming_df = spark.table(_fq(incoming_table))
production_df = spark.table(_fq(production_table))
rule_candidate_df = spark.table(rule_candidate_table)

overrides_df = None
if overrides_table:
    try:
        overrides_df = spark.table(_fq(overrides_table))
        print(f"Overrides loaded: {overrides_df.count()} rows")
    except Exception as e:
        print(f"Overrides table not found or error: {e}")

# Discover quarters in incoming data.
incoming_quarters = sorted([
    r[qtr_col]
    for r in incoming_df.select(qtr_col).distinct().orderBy(qtr_col).collect()
])

# Discover quarters already in production data.
production_quarters = sorted([
    r[qtr_col]
    for r in production_df.select(qtr_col).distinct().orderBy(qtr_col).collect()
])

# Classify each incoming quarter as "new" or "amended".
production_qtr_set = set(production_quarters)
new_quarter = None
amended_quarters = []
for q in incoming_quarters:
    if q in production_qtr_set:
        amended_quarters.append(q)
    else:
        if new_quarter is not None:
            print(f"WARNING: Multiple new quarters detected ({new_quarter}, {q}). Using {q} as the new quarter.")
        new_quarter = q

# Build a mapping: incoming_quarter → quarter_type.
quarter_type_map = {}
if new_quarter:
    quarter_type_map[new_quarter] = "new"
for q in amended_quarters:
    quarter_type_map[q] = "amended"

# Build the full ordered list of all known quarters (production + new).
all_known_quarters = sorted(set(production_quarters) | set(incoming_quarters))

print(f"Incoming quarters:  {incoming_quarters}")
print(f"New quarter:        {new_quarter or '(none)'}")
print(f"Amended quarters:   {amended_quarters or '(none)'}")
print(f"Incoming rows:      {incoming_df.count()}")
print(f"Production rows:    {production_df.count()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Score Each Incoming Quarter
# MAGIC
# MAGIC For each quarter in the incoming data:
# MAGIC 1. Profile the quarter
# MAGIC 2. Run column-level checks against production rules
# MAGIC 3. Run allowed-value checks
# MAGIC 4. Run row-level checks (compared against the adjacent prior quarter from production)
# MAGIC 5. Run PSI checks (compared against the adjacent prior quarter from production)
# MAGIC
# MAGIC All results are tagged with `quarter_type` = `new` or `amended`.

# COMMAND ----------

from dq_checks.auto_dq.profiler import profile_spark_df
from dq_checks.auto_dq.column_checks import run_aggregate_profile_checks
from dq_checks.auto_dq.row_checks import run_row_level_checks

avs_df = None
try:
    from dq_checks.auto_dq.column_checks import check_allowed_values
    avs_df = spark.table(allowed_values_table)
except Exception as e:
    print(f"Allowed value sets not available: {e}")

field_threshold_df = None
if run_row:
    try:
        field_threshold_df = spark.table(threshold_table)
    except Exception:
        print(f"Threshold table {threshold_table} not found — skipping delta checks.")

if run_psi:
    from dq_checks.auto_dq.psi_checks import compute_psi_per_column

# Accumulators for all quarter results.
all_column_audits = []
all_row_audits = []
all_psi_audits = []
all_avs_audits = []

for target_qtr in incoming_quarters:
    qtype = quarter_type_map[target_qtr]
    print("=" * 60)
    print(f"SCORING: {target_qtr} (quarter_type={qtype})")
    print("=" * 60)

    # ── 3a. Resolve comparison quarter ───────────────────────────
    # The adjacent prior quarter comes from the production ledger.
    prior_candidates = [q for q in all_known_quarters if q < target_qtr]
    comparison_qtr = prior_candidates[-1] if prior_candidates else None
    print(f"  Comparison quarter: {comparison_qtr or '(none)'}")

    # ── 3b. Profile the incoming quarter ────────────────────────
    incoming_slice = incoming_df.filter(F.col(qtr_col) == F.lit(target_qtr))
    print(f"  Incoming rows: {incoming_slice.count()}")

    qa_profile = profile_spark_df(
        df=incoming_slice,
        run_id=run_id,
        source_label=source_label,
        dataset_label=dataset_label,
    )

    # ── 3c. Column-level checks ─────────────────────────────────
    col_audit = run_aggregate_profile_checks(
        qa_profile_df=qa_profile,
        field_rule_candidate_df=rule_candidate_df,
        current_qtr=target_qtr,
        include_passed=True,
        overrides_df=overrides_df,
        run_id=run_id,
        source_label=source_label,
        dataset_label=dataset_label,
    )
    col_audit = col_audit.withColumn("quarter_type", F.lit(qtype))
    all_column_audits.append(col_audit)

    triggered = col_audit.filter(F.col("status").isin("FAIL", "WARN", "INFO"))
    print(f"  Column checks triggered: {triggered.count()}")

    # ── 3d. Allowed value checks ────────────────────────────────
    if avs_df is not None:
        try:
            avs_audit = check_allowed_values(
                current_data_df=incoming_slice,
                allowed_value_sets_df=avs_df,
                current_qtr=target_qtr,
                run_id=run_id,
                source_label=source_label,
                dataset_label=dataset_label,
            )
            if avs_audit.count() > 0:
                avs_audit = avs_audit.withColumn("quarter_type", F.lit(qtype))
                all_avs_audits.append(avs_audit)
                print(f"  AVS violations: {avs_audit.count()}")
            else:
                print(f"  AVS violations: 0")
        except Exception as e:
            print(f"  AVS check error: {e}")

    # ── 3e. Row-level checks ────────────────────────────────────
    # Build a two-quarter slice: incoming quarter + comparison quarter
    # from production data. This gives run_row_level_checks the data
    # it needs for pairwise row comparisons.
    if run_row and comparison_qtr is not None:
        comparison_slice = production_df.filter(
            F.col(qtr_col) == F.lit(comparison_qtr)
        )
        two_qtr_df = incoming_slice.unionByName(comparison_slice)

        row_audit = run_row_level_checks(
            df=two_qtr_df,
            key_cols=key_cols,
            qtr_col=qtr_col,
            field_rule_candidate_df=rule_candidate_df,
            field_threshold_df=field_threshold_df,
            current_qtr=target_qtr,
            prior_qtr=comparison_qtr,
            overrides_df=overrides_df,
            run_id=run_id,
            source_label=source_label,
            dataset_label=dataset_label,
        )
        row_audit = row_audit.withColumn("quarter_type", F.lit(qtype))
        all_row_audits.append(row_audit)

        row_triggered = row_audit.filter(F.col("status").isin("FAIL", "WARN", "INFO"))
        print(f"  Row checks triggered: {row_triggered.count()}")
    elif run_row:
        print(f"  Row checks skipped (no comparison quarter for {target_qtr})")
    else:
        print(f"  Row checks skipped (disabled)")

    # ── 3f. PSI checks ──────────────────────────────────────────
    if run_psi and comparison_qtr is not None:
        baseline_slice = production_df.filter(
            F.col(qtr_col) == F.lit(comparison_qtr)
        )
        psi_audit = compute_psi_per_column(
            baseline_df=baseline_slice,
            current_df=incoming_slice,
            current_qtr=target_qtr,
            run_id=run_id,
            source_label=source_label,
            dataset_label=dataset_label,
        )
        psi_audit = psi_audit.withColumn("quarter_type", F.lit(qtype))
        all_psi_audits.append(psi_audit)

        psi_triggered = psi_audit.filter(F.col("status") != "PASS")
        print(f"  PSI drifted columns: {psi_triggered.count()}")
    elif run_psi:
        print(f"  PSI skipped (no comparison quarter for {target_qtr})")
    else:
        print(f"  PSI skipped (disabled)")

    print()

print(f"Scored {len(incoming_quarters)} incoming quarters.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Combine & Persist Audit Results

# COMMAND ----------

from functools import reduce

# Column audit: combine all quarters + AVS results.
column_audit_df = reduce(lambda a, b: a.unionByName(b, allowMissingColumns=True), all_column_audits)
if all_avs_audits:
    avs_combined = reduce(lambda a, b: a.unionByName(b, allowMissingColumns=True), all_avs_audits)
    column_audit_df = column_audit_df.unionByName(avs_combined, allowMissingColumns=True)

(
    _stamp(column_audit_df).write.format("delta")
    .mode("append")
    .option("mergeSchema", "true")
    .saveAsTable(column_audit_table)
)
print(f"Column audit written to {column_audit_table} ({column_audit_df.count()} rows)")

# Row audit.
row_audit_df = None
if all_row_audits:
    row_audit_df = reduce(lambda a, b: a.unionByName(b, allowMissingColumns=True), all_row_audits)
    (
        _stamp(row_audit_df).write.format("delta")
        .mode("append")
        .option("mergeSchema", "true")
        .saveAsTable(row_audit_table)
    )
    print(f"Row audit written to {row_audit_table} ({row_audit_df.count()} rows)")
else:
    print("No row audit results produced.")

# PSI audit.
psi_audit_df = None
if all_psi_audits:
    psi_audit_df = reduce(lambda a, b: a.unionByName(b, allowMissingColumns=True), all_psi_audits)
    (
        _stamp(psi_audit_df).write.format("delta")
        .mode("append")
        .option("mergeSchema", "true")
        .saveAsTable(psi_audit_table)
    )
    print(f"PSI audit written to {psi_audit_table} ({psi_audit_df.count()} rows)")
else:
    print("No PSI audit results produced.")

# COMMAND ----------

# Display triggered checks by quarter.
print("\n=== Triggered Column Checks by Quarter ===")
display(
    column_audit_df
    .filter(F.col("status").isin("FAIL", "WARN", "INFO"))
    .groupBy("qtr", "quarter_type", "status")
    .count()
    .orderBy("qtr", "status")
)

if row_audit_df is not None:
    print("\n=== Triggered Row Checks by Quarter ===")
    display(
        row_audit_df
        .filter(F.col("status").isin("FAIL", "WARN", "INFO"))
        .groupBy("qtr", "quarter_type", "rule_name", "status")
        .count()
        .orderBy("qtr", "status", "rule_name")
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. ML Anomaly Detection (Optional)
# MAGIC
# MAGIC ML is trained on the full production ledger (excluding incoming quarters)
# MAGIC and scores each incoming quarter.

# COMMAND ----------

ml_audit_df = None
if run_ml:
    from dq_checks.auto_dq.ml_anomaly import (
        train_isolation_forest,
        score_with_isolation_forest,
    )

    # Train on production data only (excludes incoming quarters).
    incoming_qtr_set = set(incoming_quarters)
    train_data = production_df.filter(
        ~F.col(qtr_col).isin(list(incoming_qtr_set))
    )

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

    # Score each incoming quarter.
    ml_audit_parts = []
    for target_qtr in incoming_quarters:
        qtype = quarter_type_map[target_qtr]
        score_df = incoming_df.filter(F.col(qtr_col) == F.lit(target_qtr))

        ml_result = score_with_isolation_forest(
            df=score_df.unionByName(train_data),
            key_cols=key_cols,
            qtr_col=qtr_col,
            model_artifact=model_artifact,
            current_qtr=target_qtr,
            run_id=run_id,
            source_label=source_label,
            dataset_label=dataset_label,
        )
        ml_result = ml_result.withColumn("quarter_type", F.lit(qtype))
        ml_audit_parts.append(ml_result)

    ml_audit_df = reduce(lambda a, b: a.unionByName(b, allowMissingColumns=True), ml_audit_parts)

    (
        _stamp(ml_audit_df).write.format("delta")
        .mode("append")
        .option("mergeSchema", "true")
        .saveAsTable(ml_audit_table)
    )

    anomalies = ml_audit_df.filter(F.col("is_anomaly") == True)  # noqa: E712
    print(f"ML anomalies detected: {anomalies.count()}")
    display(anomalies.limit(50))
else:
    print("ML anomaly detection skipped.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Key Completeness (New Quarter Only)

# COMMAND ----------

if new_quarter:
    from dq_checks.auto_dq.summary import build_key_completeness_report

    # Build a combined df for key completeness: production + incoming new quarter.
    new_qtr_slice = incoming_df.filter(F.col(qtr_col) == F.lit(new_quarter))
    key_completeness_df = production_df.unionByName(new_qtr_slice)

    key_report = build_key_completeness_report(
        df=key_completeness_df,
        key_cols=key_cols,
        qtr_col=qtr_col,
        current_qtr=new_quarter,
        run_id=run_id,
        source_label=source_label,
        dataset_label=dataset_label,
    )

    print("=== Quarter Coverage ===")
    display(key_report["quarter_coverage"])

    print(f"\n=== New Keys in {new_quarter} ===")
    new_keys_count = key_report["new_keys"].count()
    print(f"New keys: {new_keys_count}")
    if 0 < new_keys_count <= 100:
        display(key_report["new_keys"])

    print(f"\n=== Missing Keys from {new_quarter} ===")
    missing_keys_count = key_report["missing_keys"].count()
    print(f"Missing keys: {missing_keys_count}")
    if 0 < missing_keys_count <= 100:
        display(key_report["missing_keys"])

    print(f"\n=== Sparse Keys ===")
    sparse_count = key_report["sparse_keys"].count()
    print(f"Sparse keys: {sparse_count}")
else:
    print("No new quarter — key completeness check skipped.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Run Summary

# COMMAND ----------

from dq_checks.auto_dq.summary import build_run_summary, build_column_health_summary

run_summary_df = build_run_summary(
    column_audit_df=column_audit_df,
    row_audit_df=row_audit_df,
    psi_audit_df=psi_audit_df,
    ml_audit_df=ml_audit_df,
    current_qtr=new_quarter or incoming_quarters[-1],
    run_id=run_id,
    source_label=source_label,
    dataset_label=dataset_label,
)

print("=== Run Summary ===")
display(run_summary_df)

(
    _stamp(run_summary_df).write.format("delta")
    .mode("append")
    .option("mergeSchema", "true")
    .saveAsTable(summary_table)
)
print(f"Summary written to {summary_table}")

# Column health per quarter.
for target_qtr in incoming_quarters:
    qtype = quarter_type_map[target_qtr]
    qtr_col_audit = column_audit_df.filter(F.col("qtr") == F.lit(target_qtr))
    col_health = build_column_health_summary(
        column_audit_df=qtr_col_audit,
        current_qtr=target_qtr,
    )
    issues = col_health.filter(F.col("worst_status") != "PASS")
    if issues.count() > 0:
        print(f"\n=== Column Health: {target_qtr} ({qtype}) ===")
        display(issues.limit(50))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Historical Context (if audit history available)

# COMMAND ----------

try:
    from dq_checks.auto_dq.summary import build_historical_context

    col_audit_history = spark.table(column_audit_table)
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
# MAGIC ## 9. Gate Summary
# MAGIC
# MAGIC Gate decision considers ALL incoming quarters. Results are broken down
# MAGIC by quarter and quarter type so reviewers can distinguish between
# MAGIC new-quarter issues and amendment-validation issues.

# COMMAND ----------

# Per-quarter gate breakdown.
print("=" * 60)
print("GATE SUMMARY")
print("=" * 60)
print(f"Run ID:             {run_id}")
print(f"Incoming quarters:  {incoming_quarters}")
print()

total_fails = 0
total_warns = 0
gate_details = []

for target_qtr in incoming_quarters:
    qtype = quarter_type_map[target_qtr]

    col_fails = column_audit_df.filter(
        (F.col("qtr") == F.lit(target_qtr)) & (F.col("status") == "FAIL")
    ).count()
    col_warns = column_audit_df.filter(
        (F.col("qtr") == F.lit(target_qtr)) & (F.col("status") == "WARN")
    ).count()

    row_fails = 0
    row_warns = 0
    if row_audit_df is not None:
        row_fails = row_audit_df.filter(
            (F.col("qtr") == F.lit(target_qtr)) & (F.col("status") == "FAIL")
        ).count()
        row_warns = row_audit_df.filter(
            (F.col("qtr") == F.lit(target_qtr)) & (F.col("status") == "WARN")
        ).count()

    qtr_fails = col_fails + row_fails
    qtr_warns = col_warns + row_warns
    total_fails += qtr_fails
    total_warns += qtr_warns

    qtr_gate = "BLOCK" if qtr_fails > 0 else ("REVIEW" if qtr_warns > 0 else "PASS")
    gate_details.append({
        "quarter": target_qtr,
        "quarter_type": qtype,
        "col_fails": col_fails,
        "row_fails": row_fails,
        "col_warns": col_warns,
        "row_warns": row_warns,
        "gate": qtr_gate,
    })
    print(f"  {target_qtr} ({qtype}): FAILs={qtr_fails}, WARNs={qtr_warns} → {qtr_gate}")

overall_gate = "BLOCK" if total_fails > 0 else ("REVIEW" if total_warns > 0 else "PASS")
print()
print(f"Total FAILs:        {total_fails}")
print(f"Total WARNs:        {total_warns}")
print(f"Overall gate:       {overall_gate}")
print("=" * 60)

# Return structured gate result for downstream orchestration.
gate_result = json.dumps({
    "gate": overall_gate,
    "run_id": run_id,
    "warehouse": warehouse,
    "total_fails": total_fails,
    "total_warns": total_warns,
    "quarters": gate_details,
})

# Uncomment to exit with gate result for Databricks workflow orchestration:
# dbutils.notebook.exit(gate_result)
