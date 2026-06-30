"""
Shared pytest fixtures for auto_dq unit tests.

Provides a session-scoped SparkSession and reusable synthetic DataFrames
for testing all framework modules.

Note: All Spark-dependent fixtures are guarded behind a try/except so that
pure-logic tests can run in environments without PySpark installed.
"""

from __future__ import annotations

import pytest

try:
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F
    from pyspark.sql.types import (
        StructType,
        StructField,
        LongType,
        DoubleType,
        StringType,
    )

    _HAS_PYSPARK = True
except ImportError:
    _HAS_PYSPARK = False

_spark_required = pytest.mark.skipif(
    not _HAS_PYSPARK, reason="PySpark not installed"
)

if _HAS_PYSPARK:

    @pytest.fixture(scope="session")
    def spark():
        """Session-scoped local SparkSession for testing."""
        session = (
            SparkSession.builder.master("local[1]")
            .appName("auto_dq_tests")
            .config("spark.sql.shuffle.partitions", "4")
            .config("spark.ui.enabled", "false")
            .config("spark.driver.bindAddress", "127.0.0.1")
            .config("spark.driver.host", "127.0.0.1")
            .getOrCreate()
        )
        yield session
        session.stop()

    @pytest.fixture(scope="session")
    def sample_schema():
        """Schema for the minimal synthetic test data."""
        return StructType([
            StructField("institution_id", LongType(), False),
            StructField("quarter", StringType(), False),
            StructField("institution_name", StringType(), True),
            StructField("charter_type", StringType(), True),
            StructField("total_assets", DoubleType(), True),
            StructField("total_deposits", DoubleType(), True),
            StructField("total_loans", DoubleType(), True),
            StructField("net_income", DoubleType(), True),
            StructField("tier1_capital_ratio", DoubleType(), True),
            StructField("num_branches", LongType(), True),
        ])

    @pytest.fixture(scope="session")
    def sample_data(spark, sample_schema):
        """
        Minimal multi-quarter DataFrame for testing.

        4 quarters × 20 institutions = 80 rows.
        Numeric values are bucketed (groups of 4 institutions share a base
        value) so that distinct_pct ≈ 25%, well below the 95% identifier
        threshold.  A small quarter-dependent factor creates non-zero
        deltas for row_thresholds testing.
        All fields non-null, no zeros in total_assets, no negatives in
        total_deposits.
        """
        rows = []
        quarters = ["2024Q1", "2024Q2", "2024Q3", "2024Q4"]
        qtr_factor = {"2024Q1": 1.00, "2024Q2": 1.02,
                       "2024Q3": 1.05, "2024Q4": 1.03}
        for qtr in quarters:
            qf = qtr_factor[qtr]
            for inst_id in range(1, 21):
                bucket = (inst_id - 1) // 4 + 1  # 5 buckets for 20 insts
                rows.append((
                    inst_id,
                    qtr,
                    f"Bank_{inst_id}",
                    "National" if inst_id <= 12 else "State Member",
                    1_000_000.0 * bucket * qf + 100.0,
                    800_000.0 * bucket * qf + 50.0,
                    600_000.0 * bucket * qf + 25.0,
                    50_000.0 * bucket * qf,
                    0.12 + bucket * 0.01,
                    10 * bucket,
                ))
        return spark.createDataFrame(rows, schema=sample_schema)

    @pytest.fixture(scope="session")
    def sample_profile(spark, sample_data):
        """Profile of the full sample data (all quarters combined)."""
        from auto_dq.profiler import profile_spark_df

        return profile_spark_df(
            df=sample_data,
            run_id="test_run_001",
            source_label="unit_test",
            dataset_label="sample",
        )

    @pytest.fixture(scope="session")
    def sample_historic_profile(spark, sample_data):
        """Historic profile built quarter-by-quarter."""
        from auto_dq.historic import build_historic_profile_table_to_delta

        return build_historic_profile_table_to_delta(
            df=sample_data,
            qtr_col="quarter",
            run_id="test_run_001",
            source_label="unit_test",
            dataset_label="sample",
        )

    @pytest.fixture(scope="session")
    def sample_rule_candidates(spark, sample_historic_profile):
        """Rule candidates derived from the historic profile."""
        from auto_dq.intuit_rules import build_field_rule_candidate_table

        return build_field_rule_candidate_table(
            historic_profile_df=sample_historic_profile,
            qtr_col="quarter",
            run_id="test_run_001",
            source_label="unit_test",
            dataset_label="sample",
        )

    @pytest.fixture(scope="session")
    def qa_profile_current_qtr(spark, sample_data):
        """Profile of only the current quarter (2024Q4)."""
        from auto_dq.profiler import profile_spark_df

        current_slice = sample_data.filter(F.col("quarter") == "2024Q4")
        return profile_spark_df(
            df=current_slice,
            run_id="test_run_001",
            source_label="unit_test",
            dataset_label="sample",
        )

    @pytest.fixture(scope="session")
    def defected_data(spark, sample_data):
        """Sample data with injected defects in 2024Q4."""
        from demo.auto_dq.injector import (
            inject_nulls,
            inject_zeros,
            inject_blanks,
        )

        df = sample_data
        df = inject_nulls(df, "total_assets", "2024Q4", "quarter", 0.5, seed=99)
        df = inject_zeros(df, "total_deposits", "2024Q4", "quarter", 0.5, seed=100)
        df = inject_blanks(df, "institution_name", "2024Q4", "quarter", 0.5, seed=101)
        return df
