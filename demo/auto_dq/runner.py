"""
runner — End-to-end demo runner for the auto_dq framework.

Orchestrates synthetic data generation, defect injection, baseline building,
scoring, and summary display. Designed for local Spark sessions and
stakeholder demos.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

from pyspark.sql import SparkSession

logger = logging.getLogger("auto_dq.demo.runner")


def run_demo(
    spark: Optional[SparkSession] = None,
    n_institutions: int = 200,
    n_history_quarters: int = 8,
    inject_defects: bool = True,
    run_ml: bool = False,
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
        Active Spark session. If None, creates a local session.
    n_institutions : int
        Number of synthetic institutions.
    n_history_quarters : int
        Number of historical quarters (the next quarter is the "current").
    inject_defects : bool
        If True, inject standard defects into the current quarter.
    run_ml : bool
        If True, train and score with Isolation Forest.
    seed : int
        Random seed for reproducibility.
    verbose : bool
        If True, print progress and summary statistics.

    Returns
    -------
    dict
        All intermediate and final DataFrames keyed by artifact name.
    """
    from demo.auto_dq.synthetic_data import generate_synthetic_data
    from demo.auto_dq.injector import apply_standard_defects
    from dq_checks.auto_dq.profiler import profile_spark_df
    from dq_checks.auto_dq.intuit_rules import (
        build_field_rule_candidate_table,
        collect_allowed_value_sets,
    )
    from dq_checks.auto_dq.row_thresholds import build_row_level_threshold_table
    from dq_checks.auto_dq.column_checks import (
        run_aggregate_profile_checks,
        check_allowed_values,
    )
    from dq_checks.auto_dq.row_checks import run_row_level_checks
    from dq_checks.auto_dq.psi_checks import compute_psi_per_column
    from dq_checks.auto_dq.summary import (
        build_run_summary,
        build_column_health_summary,
        build_key_completeness_report,
    )
    from pyspark.sql import functions as F

    if spark is None:
        spark = (
            SparkSession.builder.master("local[*]")
            .appName("auto_dq_demo")
            .config("spark.sql.shuffle.partitions", "8")
            .getOrCreate()
        )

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

    def _log(msg: str):
        if verbose:
            print(msg)
        logger.info(msg)

    # ── Step 1: Generate synthetic data ─────────────────────────────
    _log(f"[1/14] Generating synthetic data: {n_institutions} institutions × {len(all_quarters)} quarters")
    df = generate_synthetic_data(
        spark=spark,
        n_institutions=n_institutions,
        quarters=all_quarters,
        seed=seed,
    )
    artifacts["raw_data"] = df

    # ── Step 2: Inject defects ──────────────────────────────────────
    if inject_defects:
        _log(f"[2/14] Injecting defects into {current_qtr}")
        df = apply_standard_defects(
            df=df,
            target_quarter=current_qtr,
            qtr_col=qtr_col,
            key_cols=key_cols,
            seed=seed,
        )
        artifacts["defected_data"] = df
    else:
        _log("[2/14] Skipping defect injection")

    # ── Step 3: Build historic profile ──────────────────────────────
    _log("[3/14] Building historic profile")
    history_df = df.filter(F.col(qtr_col).isin(history_quarters))

    from dq_checks.auto_dq.historic import build_historic_profile_table_to_delta

    historic_profile_df = build_historic_profile_table_to_delta(
        df=history_df,
        qtr_col=qtr_col,
        run_id=run_id,
    )
    artifacts["historic_profile"] = historic_profile_df

    # ── Step 4: Build rule candidates ───────────────────────────────
    _log("[4/14] Building rule candidates")
    rule_candidate_df = build_field_rule_candidate_table(
        historic_profile_df=historic_profile_df,
        qtr_col=qtr_col,
        run_id=run_id,
    )
    artifacts["rule_candidates"] = rule_candidate_df

    # ── Step 5: Build row-level thresholds ──────────────────────────
    _log("[5/14] Building row-level thresholds")
    threshold_df = build_row_level_threshold_table(
        df=history_df,
        key_cols=key_cols,
        qtr_col=qtr_col,
        field_rule_candidate_df=rule_candidate_df,
        run_id=run_id,
    )
    artifacts["thresholds"] = threshold_df

    # ── Step 6: Collect allowed value sets ──────────────────────────
    _log("[6/14] Collecting allowed value sets")
    avs_df = collect_allowed_value_sets(
        df=history_df,
        field_rule_candidate_df=rule_candidate_df,
        qtr_col=qtr_col,
        run_id=run_id,
    )
    artifacts["allowed_value_sets"] = avs_df

    # ── Step 7: Profile current quarter ─────────────────────────────
    _log(f"[7/14] Profiling current quarter {current_qtr}")
    current_slice = df.filter(F.col(qtr_col) == F.lit(current_qtr))
    qa_profile_df = profile_spark_df(
        df=current_slice,
        run_id=run_id,
    )
    artifacts["qa_profile"] = qa_profile_df

    # ── Step 8: Column-level checks ─────────────────────────────────
    _log("[8/14] Running column-level checks")
    column_audit_df = run_aggregate_profile_checks(
        qa_profile_df=qa_profile_df,
        field_rule_candidate_df=rule_candidate_df,
        current_qtr=current_qtr,
        include_passed=True,
        run_id=run_id,
    )
    artifacts["column_audit"] = column_audit_df

    # ── Step 9: Allowed value checks ────────────────────────────────
    _log("[9/14] Checking allowed values")
    avs_audit_df = check_allowed_values(
        current_data_df=current_slice,
        allowed_value_sets_df=avs_df,
        current_qtr=current_qtr,
        run_id=run_id,
    )
    artifacts["avs_audit"] = avs_audit_df

    # ── Step 10: Row-level checks ───────────────────────────────────
    _log("[10/14] Running row-level checks")
    row_audit_df = run_row_level_checks(
        df=df,
        key_cols=key_cols,
        qtr_col=qtr_col,
        field_rule_candidate_df=rule_candidate_df,
        field_threshold_df=threshold_df,
        current_qtr=current_qtr,
        prior_qtr=prior_qtr,
        run_id=run_id,
    )
    artifacts["row_audit"] = row_audit_df

    # ── Step 11: PSI checks ─────────────────────────────────────────
    _log("[11/14] Running PSI checks")
    if prior_qtr:
        baseline_slice = df.filter(F.col(qtr_col) == F.lit(prior_qtr))
        psi_audit_df = compute_psi_per_column(
            baseline_df=baseline_slice,
            current_df=current_slice,
            current_qtr=current_qtr,
            run_id=run_id,
        )
        artifacts["psi_audit"] = psi_audit_df
    else:
        _log("  Skipped (no prior quarter)")
        psi_audit_df = None

    # ── Step 12: ML anomaly detection ───────────────────────────────
    ml_audit_df = None
    if run_ml:
        _log("[12/14] Training and scoring Isolation Forest")
        from dq_checks.auto_dq.ml_anomaly import (
            train_isolation_forest,
            score_with_isolation_forest,
        )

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
    else:
        _log("[12/14] ML anomaly detection skipped")

    # ── Step 13: Key completeness ───────────────────────────────────
    _log("[13/14] Building key completeness report")
    key_report = build_key_completeness_report(
        df=df,
        key_cols=key_cols,
        qtr_col=qtr_col,
        current_qtr=current_qtr,
        run_id=run_id,
    )
    artifacts["key_report"] = key_report

    # ── Step 14: Run summary ────────────────────────────────────────
    _log("[14/14] Building run summary")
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

    # ── Print summary ───────────────────────────────────────────────
    if verbose:
        print("\n" + "=" * 60)
        print("DEMO COMPLETE")
        print("=" * 60)
        print(f"Run ID:        {run_id}")
        print(f"Quarter:       {current_qtr}")
        print(f"Institutions:  {n_institutions}")
        print(f"History:       {len(history_quarters)} quarters")
        print(f"Defects:       {'injected' if inject_defects else 'none'}")
        print(f"ML:            {'yes' if run_ml else 'no'}")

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

        new_keys = key_report["new_keys"].count()
        missing_keys = key_report["missing_keys"].count()
        print(f"New keys:      {new_keys}")
        print(f"Missing keys:  {missing_keys}")

        total_fails = col_fails + row_fails
        print(f"\nGate: {'BLOCK' if total_fails > 0 else 'PASS'}")
        print("=" * 60)

    return artifacts
