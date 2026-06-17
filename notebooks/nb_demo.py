# Databricks notebook source
# MAGIC %md
# MAGIC # Auto DQ — Demo Runner
# MAGIC
# MAGIC Self-contained demo that generates synthetic data, injects defects, and runs
# MAGIC the full DQ pipeline. No external tables or parameters required.
# MAGIC
# MAGIC **Outputs:** All audit artifacts are displayed inline. Nothing is persisted
# MAGIC unless you uncomment the optional Delta write cells at the end.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configuration

# COMMAND ----------

# Number of entities and historical periods to generate.
N_ENTITIES = 200
N_HISTORY_PERIODS = 8

# Inject known defects into the current period (set False for a clean run).
INJECT_DEFECTS = True

# Run Isolation Forest + SHAP (adds ~30s on small data).
RUN_ML = True

# Reproducibility seed.
SEED = 42

# COMMAND ----------

# MAGIC %md
# MAGIC ## Run Pipeline

# COMMAND ----------

import logging

logging.basicConfig(level=logging.INFO)
logging.getLogger("auto_dq").setLevel(logging.INFO)

# COMMAND ----------

from demo.auto_dq.runner import run_demo

results = run_demo(
    spark=spark,
    n_institutions=N_ENTITIES,
    n_history_quarters=N_HISTORY_PERIODS,
    inject_defects=INJECT_DEFECTS,
    run_ml=RUN_ML,
    seed=SEED,
    verbose=True,
)

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Artifact Explorer
# MAGIC
# MAGIC Each cell below displays a key output table from the pipeline.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Raw Data (sample)

# COMMAND ----------

results["raw_data"].limit(20).display()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Historic Profile (sample)
# MAGIC
# MAGIC One row per field per time period — completeness, cardinality, distribution stats.

# COMMAND ----------

results["historic_profile"].orderBy("field", "qtr").limit(40).display()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Rule Candidates
# MAGIC
# MAGIC Aggregated per-field boolean flags and statistical bounds derived from history.

# COMMAND ----------

results["rule_candidates"].orderBy("field").display()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Row-Level Thresholds
# MAGIC
# MAGIC Empirical p95/p99 absolute and relative delta thresholds per field.

# COMMAND ----------

results["thresholds"].orderBy("field").display()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Allowed Value Sets

# COMMAND ----------

results["allowed_value_sets"].display()

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Audit Results

# COMMAND ----------

# MAGIC %md
# MAGIC ### Column-Level Audit — FAILs

# COMMAND ----------

from pyspark.sql import functions as F

col_fails = results["column_audit"].filter(F.col("status") == "FAIL")
print(f"Column FAILs: {col_fails.count()}")
col_fails.orderBy("field", "rule_name").display()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Column-Level Audit — WARNs

# COMMAND ----------

col_warns = results["column_audit"].filter(F.col("status") == "WARN")
print(f"Column WARNs: {col_warns.count()}")
col_warns.orderBy("field", "rule_name").display()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Allowed Value Violations

# COMMAND ----------

if results.get("avs_audit") is not None:
    print(f"AVS violations: {results['avs_audit'].count()}")
    results["avs_audit"].display()
else:
    print("No allowed value checks ran.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Row-Level Audit — FAILs (sample)

# COMMAND ----------

row_fails = results["row_audit"].filter(F.col("status") == "FAIL")
print(f"Row FAILs: {row_fails.count()}")
row_fails.limit(50).display()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Row-Level Audit — WARNs (sample)

# COMMAND ----------

row_warns = results["row_audit"].filter(F.col("status") == "WARN")
print(f"Row WARNs: {row_warns.count()}")
row_warns.limit(50).display()

# COMMAND ----------

# MAGIC %md
# MAGIC ### PSI Drift

# COMMAND ----------

if results.get("psi_audit") is not None:
    psi_triggered = results["psi_audit"].filter(F.col("status") == "WARN")
    print(f"PSI drifts: {psi_triggered.count()}")
    results["psi_audit"].orderBy("psi_value", ascending=False).display()
else:
    print("No PSI checks ran.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### ML Anomaly Detection (Isolation Forest + SHAP)

# COMMAND ----------

if results.get("ml_audit") is not None:
    ml_flagged = results["ml_audit"].filter(F.col("is_anomaly") == True)
    print(f"ML anomalies: {ml_flagged.count()} / {results['ml_audit'].count()} rows")
    ml_flagged.orderBy("anomaly_score").display()
else:
    print("ML not enabled. Set RUN_ML = True to run Isolation Forest.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Key Completeness

# COMMAND ----------

key_report = results["key_report"]
print(f"New keys:     {key_report['new_keys'].count()}")
print(f"Missing keys: {key_report['missing_keys'].count()}")

# COMMAND ----------

key_report["new_keys"].limit(20).display()

# COMMAND ----------

key_report["missing_keys"].limit(20).display()

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Summary

# COMMAND ----------

# MAGIC %md
# MAGIC ### Run Summary

# COMMAND ----------

results["run_summary"].display()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Column Health

# COMMAND ----------

results["column_health"].orderBy("fail_count", ascending=False).display()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Gate Verdict

# COMMAND ----------

total_fails = (
    results["column_audit"].filter(F.col("status") == "FAIL").count()
    + results["row_audit"].filter(F.col("status") == "FAIL").count()
)

if total_fails > 0:
    print(f"\u274c GATE: BLOCK \u2014 {total_fails} FAIL(s) detected")
else:
    print("\u2705 GATE: PASS \u2014 No blocking failures")

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## (Optional) Persist Artifacts to Delta
# MAGIC
# MAGIC Uncomment and configure table names to write audit results to Delta.

# COMMAND ----------

# catalog = "your_catalog"
# schema = "your_schema"
#
# results["column_audit"].write.format("delta").mode("append").saveAsTable(
#     f"{catalog}.{schema}.auto_dq_column_audit"
# )
# results["row_audit"].write.format("delta").mode("append").saveAsTable(
#     f"{catalog}.{schema}.auto_dq_row_audit"
# )
# if results.get("psi_audit") is not None:
#     results["psi_audit"].write.format("delta").mode("append").saveAsTable(
#         f"{catalog}.{schema}.auto_dq_psi_audit"
#     )
# if results.get("ml_audit") is not None:
#     results["ml_audit"].write.format("delta").mode("append").saveAsTable(
#         f"{catalog}.{schema}.auto_dq_ml_audit"
#     )
