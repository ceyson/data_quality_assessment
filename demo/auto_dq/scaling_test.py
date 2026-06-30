"""
Scaling test: measure how profiling + rule checks + artifact creation
scale as history quarter count increases.

Strategy: keep field count at base (32 fields) to eliminate plan-size
overhead. Vary quarter count from 3 to 9. This isolates the scaling
dimension that matters in production (growing history).

Synthetic data generation time is excluded from analysis — in production
data already exists.
"""
import sys
import os
import logging
import time
import shutil
import json

os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

logging.basicConfig(level=logging.ERROR)


def _log(msg):
    print(msg, flush=True)


def main() -> None:
    """Run scaling benchmark: vary history quarters, measure per-step timings."""
    from demo.auto_dq.runner import run_demo, _create_local_spark_session
    from pathlib import Path

    warehouse = str(Path(__file__).resolve().parent.parent.parent / "spark-warehouse")

    spark = _create_local_spark_session(
        warehouse_dir=warehouse, driver_memory="8g"
    )

    # Grid: vary history quarters (the production-relevant dimension).
    # 32 base fields, 3000 records per quarter.
    quarter_counts = [2, 4, 6, 8]  # history quarters; total = history + 1
    results = {}

    for nq in quarter_counts:
        total_q = nq + 1
        _log(f"\n{'='*60}")
        _log(f" {total_q} quarters (history={nq}, current=1) | 3000 rows/qtr | 32 fields")
        _log(f"{'='*60}")

        # Clean warehouse between runs to avoid Delta merge issues.
        if os.path.isdir(warehouse):
            shutil.rmtree(warehouse)

        t0 = time.time()
        artifacts = run_demo(
            spark=spark,
            n_institutions=3000,
            n_history_quarters=nq,
            n_extra_numeric_fields=0,
            inject_defects=True,
            include_passed=False,
            run_ml=False,
            verbose=True,
        )
        wall = time.time() - t0
        timings = artifacts["timings"]
        timings["WALL"] = wall
        results[total_q] = timings

        _log(f"\n  --- Iteration timings ---")
        for step, elapsed in timings.items():
            _log(f"  {step:<25} {elapsed:7.2f}s")

    spark.stop()

    # ── Summary table ──
    _log(f"\n\n{'='*70}")
    _log(" SCALING SUMMARY — time in seconds per step vs. quarter count")
    _log(f"{'='*70}")

    steps_of_interest = [
        "generate_data",
        "historic_profile",
        "rule_candidates",
        "row_thresholds",
        "allowed_value_sets",
        "profile_current",
        "column_checks",
        "avs_checks",
        "row_checks",
        "psi_checks",
        "run_summary",
        "WALL",
    ]

    qs = sorted(results.keys())
    header = f"{'step':<25}" + "".join(f"{q:>8}q" for q in qs) + "  scaling"
    _log(header)
    _log("-" * len(header))

    for step in steps_of_interest:
        vals = [results[q].get(step, 0) for q in qs]
        row = f"{step:<25}" + "".join(f"{v:>8.1f} " for v in vals)

        # Compute approximate scaling factor (last / first).
        if vals[0] > 0.5:
            ratio = vals[-1] / vals[0]
            q_ratio = qs[-1] / qs[0]
            # If ratio ~ q_ratio → linear. If ratio ~ q_ratio^2 → quadratic.
            row += f"  {ratio:.1f}x over {q_ratio:.1f}x quarters"
        else:
            row += "  (too small)"
        _log(row)

    # Save raw results as JSON for further analysis.
    out_path = str(Path(__file__).resolve().parent.parent.parent / "scaling_results.json")
    with open(out_path, "w") as f:
        json.dump({"quarter_counts": qs, "results": results}, f, indent=2)
    _log(f"\nRaw results saved to: {out_path}")


if __name__ == "__main__":
    main()
