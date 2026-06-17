"""Tests for dq_checks.auto_dq.profiler."""

import pytest
from pyspark.sql import functions as F


class TestProfileSparkDf:
    """Tests for profile_spark_df."""

    def test_returns_one_row_per_field(self, sample_profile, sample_data):
        n_fields = len(sample_data.columns)
        assert sample_profile.count() == n_fields

    def test_required_columns_present(self, sample_profile):
        expected = {
            "field",
            "field_type",
            "row_count",
            "null_count",
            "missing_count",
            "null_pct",
            "missing_pct",
            "distinct_count",
            "distinct_count_final",
            "distinct_pct",
            "min_value",
            "max_value",
            "mean_value",
            "stddev",
        }
        assert expected.issubset(set(sample_profile.columns))

    def test_versioning_columns_present(self, sample_profile):
        for col_name in ("run_id", "source_label", "dataset_label"):
            assert col_name in sample_profile.columns

    def test_run_id_value(self, sample_profile):
        run_ids = [
            r["run_id"] for r in sample_profile.select("run_id").distinct().collect()
        ]
        assert run_ids == ["test_run_001"]

    def test_no_negative_counts(self, sample_profile):
        neg = sample_profile.filter(
            (F.col("null_count") < 0)
            | (F.col("missing_count") < 0)
            | (F.col("row_count") < 0)
        ).count()
        assert neg == 0

    def test_row_count_consistent(self, sample_profile, sample_data):
        expected_count = sample_data.count()
        row_counts = [
            r["row_count"]
            for r in sample_profile.select("row_count").distinct().collect()
        ]
        assert all(rc == expected_count for rc in row_counts)

    def test_null_pct_bounded(self, sample_profile):
        out_of_range = sample_profile.filter(
            (F.col("null_pct") < 0) | (F.col("null_pct") > 1)
        ).count()
        assert out_of_range == 0

    def test_subset_columns(self, spark, sample_data):
        from dq_checks.auto_dq.profiler import profile_spark_df

        result = profile_spark_df(
            df=sample_data,
            columns=["total_assets", "net_income"],
        )
        assert result.count() == 2
        fields = {r["field"] for r in result.select("field").collect()}
        assert fields == {"total_assets", "net_income"}

    def test_clean_data_zero_nulls(self, sample_profile):
        """Clean sample data should have zero nulls for all fields."""
        null_rows = sample_profile.filter(F.col("null_count") > 0).count()
        assert null_rows == 0
