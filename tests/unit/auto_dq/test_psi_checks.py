"""Tests for dq_checks.auto_dq.psi_checks."""

import pytest
from pyspark.sql import functions as F


class TestComputePsiPerColumn:
    """Tests for compute_psi_per_column."""

    def test_returns_dataframe(self, sample_data):
        from dq_checks.auto_dq.psi_checks import compute_psi_per_column

        baseline = sample_data.filter(F.col("quarter") == "2024Q3")
        current = sample_data.filter(F.col("quarter") == "2024Q4")

        result = compute_psi_per_column(
            baseline_df=baseline,
            current_df=current,
        )
        assert result.count() > 0

    def test_required_columns(self, sample_data):
        from dq_checks.auto_dq.psi_checks import compute_psi_per_column

        baseline = sample_data.filter(F.col("quarter") == "2024Q3")
        current = sample_data.filter(F.col("quarter") == "2024Q4")

        result = compute_psi_per_column(
            baseline_df=baseline,
            current_df=current,
        )
        expected = {"field", "psi_value", "n_bins", "severity", "status", "message"}
        assert expected.issubset(set(result.columns))

    def test_stable_data_low_psi(self, sample_data):
        """Identical distributions should produce low PSI values."""
        from dq_checks.auto_dq.psi_checks import compute_psi_per_column

        baseline = sample_data.filter(F.col("quarter") == "2024Q3")
        current = sample_data.filter(F.col("quarter") == "2024Q4")

        result = compute_psi_per_column(
            baseline_df=baseline,
            current_df=current,
        )
        # With very similar data, most PSI values should be < 0.10.
        high_psi = result.filter(
            (F.col("psi_value").isNotNull()) & (F.col("psi_value") >= 0.25)
        ).count()
        total = result.filter(F.col("psi_value").isNotNull()).count()
        # Allow some variation but most should be stable.
        if total > 0:
            assert high_psi / total < 0.5

    def test_versioning_columns(self, sample_data):
        from dq_checks.auto_dq.psi_checks import compute_psi_per_column

        baseline = sample_data.filter(F.col("quarter") == "2024Q3")
        current = sample_data.filter(F.col("quarter") == "2024Q4")

        result = compute_psi_per_column(
            baseline_df=baseline,
            current_df=current,
            run_id="test_001",
            current_qtr="2024Q4",
        )
        assert "run_id" in result.columns
        assert "qtr" in result.columns

    def test_specific_fields(self, sample_data):
        from dq_checks.auto_dq.psi_checks import compute_psi_per_column

        baseline = sample_data.filter(F.col("quarter") == "2024Q3")
        current = sample_data.filter(F.col("quarter") == "2024Q4")

        result = compute_psi_per_column(
            baseline_df=baseline,
            current_df=current,
            numeric_fields=["total_assets", "net_income"],
        )
        fields = {r["field"] for r in result.select("field").collect()}
        assert fields == {"total_assets", "net_income"}
