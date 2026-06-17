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

# Widget defaults — override via Databricks job parameters.
dbutils.widgets.text("source_table", "", "Fully qualified source table")
dbutils.widgets.text("profile_table", "", "Profile output table")
dbutils.widgets.text("rule_candidate_table", "", "Rule candidate output table")
dbutils.widgets.text("threshold_table", "", "Row threshold output table")
dbutils.widgets.text("allowed_values_table", "", "Allowed value sets output table")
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
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("auto_dq")
logger.setLevel(logging.INFO)

# COMMAND ----------

# Parse parameters.
source_table = dbutils.widgets.get("source_table").strip()
profile_table = dbutils.widgets.get("profile_table").strip()
rule_candidate_table = dbutils.widgets.get("rule_candidate_table").strip()
threshold_table = dbutils.widgets.get("threshold_table").strip()
allowed_values_table = dbutils.widgets.get("allowed_values_table").strip()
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

run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

assert source_table, "source_table is required"
assert profile_table, "profile_table is required"
assert rule_candidate_table, "rule_candidate_table is required"
assert qtr_col, "qtr_col is required"
assert key_cols, "key_cols is required"

print(f"run_id:            {run_id}")
print(f"source_table:      {source_table}")
print(f"profile_table:     {profile_table}")
print(f"rule_candidate:    {rule_candidate_table}")
print(f"threshold_table:   {threshold_table or '(skipped)'}")
print(f"allowed_values:    {allowed_values_table or '(skipped)'}")
print(f"qtr_col:           {qtr_col}")
print(f"key_cols:          {key_cols}")
print(f"quarter_start:     {quarter_start}")
print(f"quarter_end:       {quarter_end}")
print(f"n_recent_quarters: {n_recent_quarters}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Load Source Data

# COMMAND ----------

df = spark.table(f"`{source_table}`" if "-" in source_table else source_table)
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
    output_table=profile_table,
    write_mode="overwrite",
    run_id=run_id,
    source_label=source_label,
    dataset_label=dataset_label,
)

print(f"Historic profile written to {profile_table}")
display(historic_profile_df.limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Build Rule Candidates

# COMMAND ----------

from dq_checks.auto_dq.intuit_rules import build_field_rule_candidate_table

# Read profile from Delta for consistency.
profile_df = spark.table(
    f"`{profile_table}`" if "-" in profile_table else profile_table
)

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
    rule_candidate_df.write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(
        f"`{rule_candidate_table}`"
        if "-" in rule_candidate_table
        else rule_candidate_table
    )
)

print(f"Rule candidates written to {rule_candidate_table}")
display(rule_candidate_df.limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Build Row-Level Thresholds (Optional)

# COMMAND ----------

if threshold_table:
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
        threshold_df.write.format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .saveAsTable(
            f"`{threshold_table}`"
            if "-" in threshold_table
            else threshold_table
        )
    )

    print(f"Row-level thresholds written to {threshold_table}")
    display(threshold_df.limit(20))
else:
    print("Threshold table not specified — skipping row-level threshold derivation.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Collect Allowed Value Sets (Optional)

# COMMAND ----------

if allowed_values_table:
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
        avs_df.write.format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .saveAsTable(
            f"`{allowed_values_table}`"
            if "-" in allowed_values_table
            else allowed_values_table
        )
    )

    print(f"Allowed value sets written to {allowed_values_table}")
    display(avs_df.limit(20))
else:
    print("Allowed values table not specified — skipping.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Summary

# COMMAND ----------

print("=" * 60)
print("BASELINE BUILD COMPLETE")
print("=" * 60)
print(f"Run ID:             {run_id}")
print(f"Profile table:      {profile_table}")
print(f"Rule candidate:     {rule_candidate_table}")
print(f"Threshold table:    {threshold_table or '(not built)'}")
print(f"Allowed values:     {allowed_values_table or '(not built)'}")
print("=" * 60)
