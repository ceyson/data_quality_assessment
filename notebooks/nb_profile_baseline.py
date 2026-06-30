# Databricks notebook source
# MAGIC %md
# MAGIC # Auto DQ — Profile & Baseline Builder
# MAGIC
# MAGIC Ad-hoc notebook for building or refreshing the historical profile baseline,
# MAGIC rule candidates, row-level thresholds, and allowed value sets.
# MAGIC
# MAGIC **Usage:** Run this when onboarding a new dataset or refreshing the baseline
# MAGIC after structural data changes.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Parameters

# COMMAND ----------

# Unity Catalog location & artifact naming.
dbutils.widgets.text("catalog", "", "Unity Catalog catalog name")
dbutils.widgets.text("schema", "", "Unity Catalog schema name")
dbutils.widgets.text("artifact_prefix", "auto_dq_", "Prefix for DQ artifact tables")
dbutils.widgets.text("warehouse", "", "Warehouse identifier (stamped on all artifacts)")

# Primary input (fully qualified).
dbutils.widgets.text("source_table", "", "Fully qualified source table")

# Schema / key configuration.
dbutils.widgets.text("qtr_col", "quarter", "Quarter column name")
dbutils.widgets.text("key_cols", "institution_id", "Key columns (comma-separated)")
dbutils.widgets.text("source_label", "", "Pipeline/job identifier")
dbutils.widgets.text("dataset_label", "", "Dataset identifier")
dbutils.widgets.text("quarter_start", "", "Optional start quarter filter")
dbutils.widgets.text("quarter_end", "", "Optional end quarter filter")
dbutils.widgets.text("n_recent_quarters", "", "Optional: limit to N most recent quarters")
dbutils.widgets.text("batch_size", "50", "Profiler batch size")

# COMMAND ----------

import logging
from datetime import datetime, timezone

from pyspark.sql import functions as F

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("auto_dq")
logger.setLevel(logging.INFO)

# COMMAND ----------

# Parse parameters.
catalog = dbutils.widgets.get("catalog").strip()
schema = dbutils.widgets.get("schema").strip()
artifact_prefix = dbutils.widgets.get("artifact_prefix").strip()
warehouse = dbutils.widgets.get("warehouse").strip()

source_table = dbutils.widgets.get("source_table").strip()
qtr_col = dbutils.widgets.get("qtr_col").strip()
key_cols = [c.strip() for c in dbutils.widgets.get("key_cols").split(",") if c.strip()]
source_label = dbutils.widgets.get("source_label").strip() or None
dataset_label = dbutils.widgets.get("dataset_label").strip() or None

quarter_start_raw = dbutils.widgets.get("quarter_start").strip()
quarter_end_raw = dbutils.widgets.get("quarter_end").strip()
n_recent_raw = dbutils.widgets.get("n_recent_quarters").strip()
batch_size = int(dbutils.widgets.get("batch_size").strip() or "50")

quarter_start = quarter_start_raw if quarter_start_raw else None
quarter_end = quarter_end_raw if quarter_end_raw else None
n_recent_quarters = int(n_recent_raw) if n_recent_raw else None

run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

assert catalog, "catalog is required"
assert schema, "schema is required"
assert warehouse, "warehouse is required"
assert source_table, "source_table is required"
assert qtr_col, "qtr_col is required"
assert key_cols, "key_cols is required"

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

def _stamp(df):
    """Add the warehouse column to a DataFrame before persisting."""
    return df.withColumn("warehouse", F.lit(warehouse))

# ── Construct fully qualified artifact table names ──────────────────

profile_table = _artifact_fqn("historic_profile")
rule_candidate_table = _artifact_fqn("rule_candidates")
threshold_table = _artifact_fqn("row_thresholds")
allowed_values_table = _artifact_fqn("allowed_value_sets")

print(f"run_id:             {run_id}")
print(f"catalog:            {catalog}")
print(f"schema:             {schema}")
print(f"artifact_prefix:    {artifact_prefix}")
print(f"warehouse:          {warehouse}")
print(f"source_table:       {source_table}")
print(f"profile_table:      {profile_table}")
print(f"rule_candidate:     {rule_candidate_table}")
print(f"threshold_table:    {threshold_table}")
print(f"allowed_values:     {allowed_values_table}")
print(f"qtr_col:            {qtr_col}")
print(f"key_cols:           {key_cols}")
print(f"quarter_start:      {quarter_start}")
print(f"quarter_end:        {quarter_end}")
print(f"n_recent_quarters:  {n_recent_quarters}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Load Source Data

# COMMAND ----------

df = spark.table(_fq(source_table))
print(f"Source table loaded: {df.count()} rows × {len(df.columns)} columns")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Build Historic Profile

# COMMAND ----------

from dq_checks.auto_dq.historic import build_historic_profile_table_to_delta

historic_profile_df = build_historic_profile_table_to_delta(
    df=df,
    qtr_col=qtr_col,
    batch_size=batch_size,
    quarter_start=quarter_start,
    quarter_end=quarter_end,
    n_recent_quarters=n_recent_quarters,
    output_table=None,
    run_id=run_id,
    source_label=source_label,
    dataset_label=dataset_label,
)

(
    _stamp(historic_profile_df).write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(profile_table)
)

print(f"Historic profile written to {profile_table}")
display(historic_profile_df.limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Build Rule Candidates

# COMMAND ----------

from dq_checks.auto_dq.intuit_rules import build_field_rule_candidate_table

# Read profile from Delta for consistency.
profile_df = spark.table(profile_table)

rule_candidate_df = build_field_rule_candidate_table(
    historic_profile_df=profile_df,
    qtr_col=qtr_col,
    quarter_start=quarter_start,
    quarter_end=quarter_end,
    n_recent_quarters=n_recent_quarters,
    run_id=run_id,
    source_label=source_label,
    dataset_label=dataset_label,
)

(
    _stamp(rule_candidate_df).write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(rule_candidate_table)
)

print(f"Rule candidates written to {rule_candidate_table}")
display(rule_candidate_df.limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Build Row-Level Thresholds (Optional)

# COMMAND ----------

from dq_checks.auto_dq.row_thresholds import build_row_level_threshold_table

threshold_df = build_row_level_threshold_table(
    df=df,
    key_cols=key_cols,
    qtr_col=qtr_col,
    field_rule_candidate_df=rule_candidate_df,
    quarter_start=quarter_start,
    quarter_end=quarter_end,
    n_recent_quarters=n_recent_quarters,
    run_id=run_id,
    source_label=source_label,
    dataset_label=dataset_label,
)

(
    _stamp(threshold_df).write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(threshold_table)
)

print(f"Row-level thresholds written to {threshold_table}")
display(threshold_df.limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Collect Allowed Value Sets (Optional)

# COMMAND ----------

from dq_checks.auto_dq.intuit_rules import collect_allowed_value_sets

avs_df = collect_allowed_value_sets(
    df=df,
    field_rule_candidate_df=rule_candidate_df,
    qtr_col=qtr_col,
    quarter_start=quarter_start,
    quarter_end=quarter_end,
    run_id=run_id,
    source_label=source_label,
    dataset_label=dataset_label,
)

(
    _stamp(avs_df).write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(allowed_values_table)
)

print(f"Allowed value sets written to {allowed_values_table}")
display(avs_df.limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Summary

# COMMAND ----------

print("=" * 60)
print("BASELINE BUILD COMPLETE")
print("=" * 60)
print(f"Run ID:             {run_id}")
print(f"Warehouse:          {warehouse}")
print(f"Profile table:      {profile_table}")
print(f"Rule candidate:     {rule_candidate_table}")
print(f"Threshold table:    {threshold_table}")
print(f"Allowed values:     {allowed_values_table}")
print("=" * 60)
