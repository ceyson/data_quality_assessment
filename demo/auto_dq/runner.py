"""
runner — End-to-end demo runner for the auto_dq framework.

Orchestrates synthetic data generation, defect injection, baseline building,
scoring, and summary display. Designed for local Spark sessions and
stakeholder demos.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from pyspark.sql import SparkSession

logger = logging.getLogger("auto_dq.demo.runner")


def _create_local_spark_session(
    warehouse_dir: str,
    app_name: str = "auto_dq_demo",
    shuffle_partitions: int = 8,
    driver_memory: str = "8g",
) -> SparkSession:
    """Create a local SparkSession with Delta Lake support."""
    from delta import configure_spark_with_delta_pip

    builder = (
        SparkSession.builder.master("local[*]")
        .appName(app_name)
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.warehouse.dir", warehouse_dir)
        .config(
            "spark.sql.extensions",
            "io.delta.sql.DeltaSparkSessionExtension",
        )
        .config(
            "spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog",
        )
    )
    return configure_spark_with_delta_pip(builder).getOrCreate()


def run_demo(
    spark: Optional[SparkSession] = None,
    n_institutions: int = 200,
    n_history_quarters: int = 8,
    n_extra_numeric_fields: int = 0,
    inject_defects: bool = True,
    run_ml: bool = False,
    include_passed: bool = False,
    warehouse_dir: Optional[str] = None,
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    """
    Run a complete end-to-end demo of the auto_dq framework.

    Steps:
        1. Generate synthetic multi-quarter data.
        2. Optionally inject defects into the latest quarter.
        3. Build historic profile (all quarters except latest).
        4. Build rule candidates.
        5. Build row-level thresholds.
        6. Collect allowed value sets.
        7. Profile current quarter.
        8. Run column-level checks.
        9. Run allowed-value checks.
        10. Run row-level checks.
        11. Run PSI checks.
        12. Optionally run ML anomaly detection.
        13. Build key completeness report.
        14. Build run summary.

    Parameters
    ----------
    spark : SparkSession | None
        Active Spark session. If None, creates a Delta-enabled local session.
    n_institutions : int
        Number of synthetic institutions.
    n_history_quarters : int
        Number of historical quarters (the next quarter is the "current").
    inject_defects : bool
        If True, inject standard defects into the current quarter.
    run_ml : bool
        If True, train and score with Isolation Forest.
    include_passed : bool
        If True, include PASS rows in audit outputs.
    warehouse_dir : str | None
        Local directory for Delta table artifacts. Defaults to ./spark-warehouse.
    seed : int
        Random seed for reproducibility.
    verbose : bool
        If True, print progress and step timings.

    Returns
    -------
    dict
        All intermediate and final DataFrames keyed by artifact name.
    """
    from demo.auto_dq.synthetic_data import generate_synthetic_data
    from demo.auto_dq.injector import apply_standard_defects
    from auto_dq.profiler import profile_spark_df
    from auto_dq.intuit_rules import (
        build_field_rule_candidate_table,
        collect_allowed_value_sets,
    )
    from auto_dq.row_thresholds import build_row_level_threshold_table
    from auto_dq.column_checks import (
        run_aggregate_profile_checks,
        check_allowed_values,
    )
    from auto_dq.row_checks import run_row_level_checks
    from auto_dq.psi_checks import compute_psi_per_column
    from auto_dq.amendment_detection import (
        detect_profile_amendments,
        summarize_amendments,
    )
    from auto_dq.summary import (
        build_run_summary,
        build_column_health_summary,
        build_key_completeness_report,
    )
    from pyspark.sql import functions as F

    if warehouse_dir is None:
        warehouse_dir = str(Path.cwd() / "spark-warehouse")
    Path(warehouse_dir).mkdir(parents=True, exist_ok=True)

    if spark is None:
        spark = _create_local_spark_session(warehouse_dir=warehouse_dir)

    run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    qtr_col = "quarter"
    key_cols = ["institution_id"]

    # Generate quarter labels.
    all_quarters = [
        f"{year}Q{q}"
        for year in range(2022, 2022 + (n_history_quarters + 1) // 4 + 1)
        for q in range(1, 5)
    ][: n_history_quarters + 1]

    history_quarters = all_quarters[:-1]
    current_qtr = all_quarters[-1]
    prior_qtr = history_quarters[-1] if history_quarters else None

    artifacts = {}
    timings = {}

    def _log(msg: str):
        if verbose:
            print(msg)
        logger.info(msg)

    def _timed(step_name: str):
        """Context-manager-like tracker; returns a start/stop helper."""
        class _Timer:
            """Context manager that records elapsed time for a pipeline step."""
            def __enter__(self):
                self.t0 = time.perf_counter()
                return self
            def __exit__(self, *_):
                elapsed = time.perf_counter() - self.t0
                timings[step_name] = elapsed
                _log(f"  └─ {step_name}: {elapsed:.2f}s")
        return _Timer()

    def _write_delta(df, table_name: str):
        """Persist a DataFrame as a Delta table in the warehouse."""
        path = str(Path(warehouse_dir) / table_name)
        df.write.format("delta").mode("overwrite").option(
            "overwriteSchema", "true"
        ).save(path)
        _log(f"  └─ Delta artifact: {path}")
        return path

    # ── Step 1: Generate synthetic data ─────────────────────────────
    _log(f"[1/15] Generating synthetic data: {n_institutions} institutions × {len(all_quarters)} quarters")
    with _timed("generate_data"):
        df = generate_synthetic_data(
            spark=spark,
            n_institutions=n_institutions,
            quarters=all_quarters,
            seed=seed,
            n_extra_numeric_fields=n_extra_numeric_fields,
        )
        artifacts["raw_data"] = df

    # ── Step 2: Inject defects ──────────────────────────────────────
    if inject_defects:
        _log(f"[2/15] Injecting defects into {current_qtr}")
        with _timed("inject_defects"):
            df = apply_standard_defects(
                df=df,
                target_quarter=current_qtr,
                qtr_col=qtr_col,
                key_cols=key_cols,
                seed=seed,
            )
            artifacts["defected_data"] = df
    else:
        _log("[2/15] Skipping defect injection")

    # ── Step 3: Build historic profile ──────────────────────────────
    _log("[3/15] Building historic profile")
    history_df = df.filter(F.col(qtr_col).isin(history_quarters))

    from auto_dq.historic import build_historic_profile_table_to_delta

    with _timed("historic_profile"):
        historic_profile_df = build_historic_profile_table_to_delta(
            df=history_df,
            qtr_col=qtr_col,
            run_id=run_id,
            include_exact_distinct=False,
            include_approx_distinct=True,
        )
        artifacts["historic_profile"] = historic_profile_df
        _write_delta(historic_profile_df, "historic_profile")

    # ── Step 3b: Amendment detection ─────────────────────────────────
    baseline_path = str(Path(warehouse_dir) / "historic_profile_baseline")
    amendment_df = None
    try:
        baseline_profile_df = spark.read.format("delta").load(baseline_path)
        _log("[3b/15] Checking for prior-quarter amendments")
        with _timed("amendment_detection"):
            amendment_df = detect_profile_amendments(
                baseline_profile_df=baseline_profile_df,
                current_profile_df=historic_profile_df,
                qtr_col=qtr_col,
                exclude_current_qtr=current_qtr,
                run_id=run_id,
            )
            n_amendments = amendment_df.count()
            if n_amendments > 0:
                artifacts["amendments"] = amendment_df
                artifacts["amendment_summary"] = summarize_amendments(
                    amendment_df, qtr_col
                )
                _write_delta(amendment_df, "amendments")
                _log(f"  ⚠ {n_amendments} prior-quarter amendments detected")
            else:
                _log("  No prior-quarter amendments detected")
    except Exception:
        _log("[3b/15] No baseline profile found — skipping amendment detection")
        _log("         (Baseline will be saved at end of this run)")

    # Save current historic profile as the new baseline for next run.
    historic_profile_df.write.format("delta").mode("overwrite").option(
        "overwriteSchema", "true"
    ).save(baseline_path)
    _log(f"  └─ Baseline saved: {baseline_path}")

    # ── Step 4: Build rule candidates ───────────────────────────────
    _log("[4/15] Building rule candidates")
    with _timed("rule_candidates"):
        rule_candidate_df = build_field_rule_candidate_table(
            historic_profile_df=historic_profile_df,
            qtr_col=qtr_col,
            run_id=run_id,
        )
        artifacts["rule_candidates"] = rule_candidate_df
        _write_delta(rule_candidate_df, "rule_candidates")

    # ── Step 5: Build row-level thresholds ──────────────────────────
    _log("[5/15] Building row-level thresholds")
    with _timed("row_thresholds"):
        threshold_df = build_row_level_threshold_table(
            df=history_df,
            key_cols=key_cols,
            qtr_col=qtr_col,
            field_rule_candidate_df=rule_candidate_df,
            run_id=run_id,
        )
        artifacts["thresholds"] = threshold_df
        _write_delta(threshold_df, "row_thresholds")

    # ── Step 6: Collect allowed value sets ──────────────────────────
    _log("[6/15] Collecting allowed value sets")
    with _timed("allowed_value_sets"):
        avs_df = collect_allowed_value_sets(
            df=history_df,
            field_rule_candidate_df=rule_candidate_df,
            qtr_col=qtr_col,
            run_id=run_id,
        )
        artifacts["allowed_value_sets"] = avs_df
        _write_delta(avs_df, "allowed_value_sets")

    # ── Step 7: Profile current quarter ─────────────────────────────
    _log(f"[7/15] Profiling current quarter {current_qtr}")
    current_slice = df.filter(F.col(qtr_col) == F.lit(current_qtr))
    with _timed("profile_current"):
        qa_profile_df = profile_spark_df(
            df=current_slice,
            run_id=run_id,
            include_exact_distinct=False,
            include_approx_distinct=True,
            batch_size=50,
        )
        artifacts["qa_profile"] = qa_profile_df
        _write_delta(qa_profile_df, "qa_profile")

    # ── Step 8: Column-level checks ─────────────────────────────────
    _log("[8/15] Running column-level checks")
    with _timed("column_checks"):
        column_audit_df = run_aggregate_profile_checks(
            qa_profile_df=qa_profile_df,
            field_rule_candidate_df=rule_candidate_df,
            current_qtr=current_qtr,
            include_passed=include_passed,
            run_id=run_id,
        )
        artifacts["column_audit"] = column_audit_df
        _write_delta(column_audit_df, "column_audit")

    # ── Step 9: Allowed value checks ────────────────────────────────
    _log("[9/15] Checking allowed values")
    with _timed("avs_checks"):
        avs_audit_df = check_allowed_values(
            current_data_df=current_slice,
            allowed_value_sets_df=avs_df,
            current_qtr=current_qtr,
            run_id=run_id,
        )
        artifacts["avs_audit"] = avs_audit_df
        _write_delta(avs_audit_df, "avs_audit")

    # ── Step 10: Row-level checks ───────────────────────────────────
    _log("[10/15] Running row-level checks")
    with _timed("row_checks"):
        row_audit_df = run_row_level_checks(
            df=df,
            key_cols=key_cols,
            qtr_col=qtr_col,
            field_rule_candidate_df=rule_candidate_df,
            field_threshold_df=threshold_df,
            current_qtr=current_qtr,
            prior_qtr=prior_qtr,
            include_passed=include_passed,
            run_id=run_id,
        )
        artifacts["row_audit"] = row_audit_df
        _write_delta(row_audit_df, "row_audit")

    # ── Step 11: PSI checks ─────────────────────────────────────────
    _log("[11/15] Running PSI checks")
    if prior_qtr:
        baseline_slice = df.filter(F.col(qtr_col) == F.lit(prior_qtr))
        with _timed("psi_checks"):
            psi_audit_df = compute_psi_per_column(
                baseline_df=baseline_slice,
                current_df=current_slice,
                include_passed=include_passed,
                current_qtr=current_qtr,
                run_id=run_id,
            )
            artifacts["psi_audit"] = psi_audit_df
            _write_delta(psi_audit_df, "psi_audit")
    else:
        _log("  Skipped (no prior quarter)")
        psi_audit_df = None

    # ── Step 12: ML anomaly detection ───────────────────────────────
    ml_audit_df = None
    if run_ml:
        _log("[12/15] Training and scoring Isolation Forest")
        from auto_dq.ml_anomaly import (
            train_isolation_forest,
            score_with_isolation_forest,
        )

        with _timed("ml_anomaly"):
            train_data = df.filter(F.col(qtr_col).isin(history_quarters))
            model_artifact = train_isolation_forest(
                df=train_data,
                key_cols=key_cols,
                qtr_col=qtr_col,
                field_rule_candidate_df=rule_candidate_df,
                run_id=run_id,
            )
            artifacts["model_artifact"] = model_artifact

            ml_audit_df = score_with_isolation_forest(
                df=df,
                key_cols=key_cols,
                qtr_col=qtr_col,
                model_artifact=model_artifact,
                current_qtr=current_qtr,
                run_id=run_id,
            )
            artifacts["ml_audit"] = ml_audit_df
            _write_delta(ml_audit_df, "ml_audit")
    else:
        _log("[12/15] ML anomaly detection skipped")

    # ── Step 13: Key completeness ───────────────────────────────────
    _log("[13/15] Building key completeness report")
    with _timed("key_completeness"):
        key_report = build_key_completeness_report(
            df=df,
            key_cols=key_cols,
            qtr_col=qtr_col,
            current_qtr=current_qtr,
            run_id=run_id,
        )
        artifacts["key_report"] = key_report

    # ── Step 14: Run summary ────────────────────────────────────────
    _log("[14/15] Building run summary")
    # Persist audit DFs — they've been written to Delta but not cached.
    # Summary + verbose output both need to scan them.
    column_audit_df = column_audit_df.persist()
    row_audit_df = row_audit_df.persist()

    with _timed("run_summary"):
        run_summary_df = build_run_summary(
            column_audit_df=column_audit_df,
            row_audit_df=row_audit_df,
            psi_audit_df=psi_audit_df,
            ml_audit_df=ml_audit_df,
            current_qtr=current_qtr,
            run_id=run_id,
        )
        artifacts["run_summary"] = run_summary_df

        col_health_df = build_column_health_summary(
            column_audit_df=column_audit_df,
            current_qtr=current_qtr,
        )
        artifacts["column_health"] = col_health_df
        _write_delta(run_summary_df, "run_summary")

    # ── Print summary ───────────────────────────────────────────────
    artifacts["timings"] = timings

    if verbose:
        total_time = sum(timings.values())
        print("\n" + "=" * 60)
        print("DEMO COMPLETE")
        print("=" * 60)
        print(f"Run ID:        {run_id}")
        print(f"Quarter:       {current_qtr}")
        print(f"Institutions:  {n_institutions}")
        print(f"History:       {len(history_quarters)} quarters")
        print(f"Defects:       {'injected' if inject_defects else 'none'}")
        print(f"ML:            {'yes' if run_ml else 'no'}")
        print(f"Warehouse:     {warehouse_dir}")

        # Counts.
        col_fails = column_audit_df.filter(F.col("status") == "FAIL").count()
        col_warns = column_audit_df.filter(F.col("status") == "WARN").count()
        row_fails = row_audit_df.filter(F.col("status") == "FAIL").count()
        row_warns = row_audit_df.filter(F.col("status") == "WARN").count()

        print(f"\nColumn checks: {col_fails} FAIL, {col_warns} WARN")
        print(f"Row checks:    {row_fails} FAIL, {row_warns} WARN")

        if avs_audit_df is not None:
            avs_count = avs_audit_df.count()
            print(f"AVS violations: {avs_count}")

        if psi_audit_df is not None:
            psi_warns = psi_audit_df.filter(F.col("status") == "WARN").count()
            print(f"PSI drifts:    {psi_warns}")

        if ml_audit_df is not None:
            ml_anomalies = ml_audit_df.filter(F.col("status") == "INFO").count()
            print(f"ML anomalies:  {ml_anomalies}")

        if "amendment_summary" in artifacts:
            a_sum = artifacts["amendment_summary"]
            print(f"\nAmendments:    {a_sum['total_amendments']} metric changes "
                  f"in {len(a_sum['affected_quarters'])} prior quarter(s)")
            for qinfo in a_sum["by_quarter"]:
                print(f"  {qinfo['quarter']}: {qinfo['fields_affected']} fields, "
                      f"{qinfo['metric_changes']} metrics changed")
        else:
            print(f"\nAmendments:    none detected (or first run)")

        new_keys = key_report["new_keys"].count()
        missing_keys = key_report["missing_keys"].count()
        print(f"New keys:      {new_keys}")
        print(f"Missing keys:  {missing_keys}")

        total_fails = col_fails + row_fails
        print(f"\nGate: {'BLOCK' if total_fails > 0 else 'PASS'}")

        print(f"\n── Step Timings ────────────────────────────────────────────")
        for step_name, elapsed in timings.items():
            pct = (elapsed / total_time * 100) if total_time > 0 else 0
            print(f"  {step_name:<25} {elapsed:7.2f}s  ({pct:4.1f}%)")
        print(f"  {'TOTAL':<25} {total_time:7.2f}s")
        print("=" * 60)

    column_audit_df.unpersist()
    row_audit_df.unpersist()

    return artifacts
