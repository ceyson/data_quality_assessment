"""Tests for auto_dq.amendment_detection."""

import pytest
from pyspark.sql import functions as F


class TestDetectProfileAmendments:
    """Tests for detect_profile_amendments."""

    def test_no_amendments_when_identical(self, spark, sample_historic_profile):
        """Identical baseline and current should produce zero amendments."""
        from auto_dq.amendment_detection import detect_profile_amendments

        result = detect_profile_amendments(
            baseline_profile_df=sample_historic_profile,
            current_profile_df=sample_historic_profile,
            qtr_col="quarter",
        )
        assert result.count() == 0

    def test_detects_mean_change(self, spark, sample_historic_profile):
        """Changing a metric in one quarter should be detected."""
        from auto_dq.amendment_detection import detect_profile_amendments

        # Simulate amendment: shift mean_value for one field in one quarter.
        amended = sample_historic_profile.withColumn(
            "mean_value",
            F.when(
                (F.col("field") == "total_assets") & (F.col("quarter") == "2024Q1"),
                F.col("mean_value") + 999999.0,
            ).otherwise(F.col("mean_value")),
        )

        result = detect_profile_amendments(
            baseline_profile_df=sample_historic_profile,
            current_profile_df=amended,
            qtr_col="quarter",
        )
        assert result.count() >= 1
        fields = {r["field"] for r in result.select("field").collect()}
        assert "total_assets" in fields

    def test_excludes_current_quarter(self, spark, sample_historic_profile):
        """When exclude_current_qtr is set, that quarter is not compared."""
        from auto_dq.amendment_detection import detect_profile_amendments

        # Amend a field in Q4 and exclude Q4 — should find nothing.
        amended = sample_historic_profile.withColumn(
            "mean_value",
            F.when(
                (F.col("field") == "total_assets") & (F.col("quarter") == "2024Q4"),
                F.col("mean_value") + 999999.0,
            ).otherwise(F.col("mean_value")),
        )

        result = detect_profile_amendments(
            baseline_profile_df=sample_historic_profile,
            current_profile_df=amended,
            qtr_col="quarter",
            exclude_current_qtr="2024Q4",
        )
        assert result.count() == 0

    def test_output_columns(self, spark, sample_historic_profile):
        """Amendment output should contain required columns."""
        from auto_dq.amendment_detection import detect_profile_amendments

        amended = sample_historic_profile.withColumn(
            "null_count",
            F.when(
                (F.col("field") == "net_income") & (F.col("quarter") == "2024Q2"),
                F.col("null_count") + 5,
            ).otherwise(F.col("null_count")),
        )

        result = detect_profile_amendments(
            baseline_profile_df=sample_historic_profile,
            current_profile_df=amended,
            qtr_col="quarter",
        )
        required = {"quarter", "field", "metric", "baseline_value",
                     "current_value", "absolute_change", "amendment_detected"}
        assert required.issubset(set(result.columns))


class TestSummarizeAmendments:
    """Tests for summarize_amendments."""

    def test_empty_amendments(self, spark, sample_historic_profile):
        """Empty amendment DataFrame should return zero-count summary."""
        from auto_dq.amendment_detection import (
            detect_profile_amendments,
            summarize_amendments,
        )

        result = detect_profile_amendments(
            baseline_profile_df=sample_historic_profile,
            current_profile_df=sample_historic_profile,
            qtr_col="quarter",
        )
        summary = summarize_amendments(result, "quarter")
        assert summary["total_amendments"] == 0
        assert summary["affected_quarters"] == []

    def test_summary_structure(self, spark, sample_historic_profile):
        """Summary should contain expected keys with correct types."""
        from auto_dq.amendment_detection import (
            detect_profile_amendments,
            summarize_amendments,
        )

        amended = sample_historic_profile.withColumn(
            "row_count",
            F.when(
                (F.col("field") == "total_assets") & (F.col("quarter") == "2024Q1"),
                F.col("row_count") + 100,
            ).otherwise(F.col("row_count")),
        )

        result = detect_profile_amendments(
            baseline_profile_df=sample_historic_profile,
            current_profile_df=amended,
            qtr_col="quarter",
        )
        summary = summarize_amendments(result, "quarter")

        assert summary["total_amendments"] >= 1
        assert "2024Q1" in summary["affected_quarters"]
        assert "total_assets" in summary["affected_fields"]
        assert len(summary["by_quarter"]) >= 1
        assert len(summary["by_field"]) >= 1
