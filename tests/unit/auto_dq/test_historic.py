"""Tests for dq_checks.auto_dq.historic."""

import pytest
from pyspark.sql import functions as F


class TestBuildHistoricProfile:
    """Tests for build_historic_profile_table_to_delta."""

    def test_returns_dataframe(self, sample_historic_profile):
        assert sample_historic_profile is not None
        assert sample_historic_profile.count() > 0

    def test_one_row_per_field_per_quarter(self, sample_historic_profile, sample_data):
        # quarter column is excluded from profiling (it's the qtr_col)
        n_fields = len(sample_data.columns) - 1
        n_quarters = sample_data.select("quarter").distinct().count()
        assert sample_historic_profile.count() == n_fields * n_quarters

    def test_quarter_column_present(self, sample_historic_profile):
        assert "quarter" in sample_historic_profile.columns

    def test_versioning_columns(self, sample_historic_profile):
        for col_name in ("run_id", "source_label", "dataset_label"):
            assert col_name in sample_historic_profile.columns

    def test_quarter_windowing(self, spark, sample_data):
        from auto_dq.historic import build_historic_profile_table_to_delta

        result = build_historic_profile_table_to_delta(
            df=sample_data,
            qtr_col="quarter",
            quarter_start="2024Q2",
            quarter_end="2024Q3",
        )
        quarters = {
            r["quarter"]
            for r in result.select("quarter").distinct().collect()
        }
        assert quarters == {"2024Q2", "2024Q3"}

    def test_n_recent_quarters(self, spark, sample_data):
        from auto_dq.historic import build_historic_profile_table_to_delta

        result = build_historic_profile_table_to_delta(
            df=sample_data,
            qtr_col="quarter",
            n_recent_quarters=2,
        )
        quarters = {
            r["quarter"]
            for r in result.select("quarter").distinct().collect()
        }
        assert len(quarters) == 2
        assert "2024Q4" in quarters
        assert "2024Q3" in quarters
