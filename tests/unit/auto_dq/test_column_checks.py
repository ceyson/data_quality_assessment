"""Tests for dq_checks.auto_dq.column_checks."""

import pytest
from pyspark.sql import functions as F


class TestRunAggregateProfileChecks:
    """Tests for run_aggregate_profile_checks."""

    def test_returns_dataframe(self, qa_profile_current_qtr, sample_rule_candidates):
        from dq_checks.auto_dq.column_checks import run_aggregate_profile_checks

        result = run_aggregate_profile_checks(
            qa_profile_df=qa_profile_current_qtr,
            field_rule_candidate_df=sample_rule_candidates,
            current_qtr="2024Q4",
            include_passed=True,
            include_skipped=True,
        )
        assert result.count() > 0

    def test_required_columns(self, qa_profile_current_qtr, sample_rule_candidates):
        from dq_checks.auto_dq.column_checks import run_aggregate_profile_checks

        result = run_aggregate_profile_checks(
            qa_profile_df=qa_profile_current_qtr,
            field_rule_candidate_df=sample_rule_candidates,
            include_passed=True,
        )
        expected = {
            "field",
            "rule_name",
            "rule_class",
            "severity",
            "status",
            "message",
        }
        assert expected.issubset(set(result.columns))

    def test_clean_data_no_fails(self, qa_profile_current_qtr, sample_rule_candidates):
        """Clean data should not produce FAIL results."""
        from dq_checks.auto_dq.column_checks import run_aggregate_profile_checks

        result = run_aggregate_profile_checks(
            qa_profile_df=qa_profile_current_qtr,
            field_rule_candidate_df=sample_rule_candidates,
            include_passed=True,
        )
        fails = result.filter(F.col("status") == "FAIL").count()
        assert fails == 0

    def test_versioning_columns(self, qa_profile_current_qtr, sample_rule_candidates):
        from dq_checks.auto_dq.column_checks import run_aggregate_profile_checks

        result = run_aggregate_profile_checks(
            qa_profile_df=qa_profile_current_qtr,
            field_rule_candidate_df=sample_rule_candidates,
            include_passed=True,
            run_id="test_001",
            source_label="unit_test",
            dataset_label="sample",
        )
        assert "run_id" in result.columns
        assert "run_timestamp" in result.columns

    def test_tier_column_present(self, qa_profile_current_qtr, sample_rule_candidates):
        from dq_checks.auto_dq.column_checks import run_aggregate_profile_checks

        result = run_aggregate_profile_checks(
            qa_profile_df=qa_profile_current_qtr,
            field_rule_candidate_df=sample_rule_candidates,
            include_passed=True,
        )
        assert "tier" in result.columns

    def test_status_values(self, qa_profile_current_qtr, sample_rule_candidates):
        from dq_checks.auto_dq.column_checks import run_aggregate_profile_checks

        result = run_aggregate_profile_checks(
            qa_profile_df=qa_profile_current_qtr,
            field_rule_candidate_df=sample_rule_candidates,
            include_passed=True,
            include_skipped=True,
        )
        statuses = {
            r["status"] for r in result.select("status").distinct().collect()
        }
        # All statuses should be valid.
        assert statuses.issubset({"FAIL", "WARN", "INFO", "PASS", "SKIP", "DISABLED"})

    def test_missing_qa_columns_raises(self, spark, sample_rule_candidates):
        from dq_checks.auto_dq.column_checks import run_aggregate_profile_checks

        bad_df = spark.createDataFrame(
            [("field_a", "string")], "field string, field_type string"
        )
        with pytest.raises(ValueError, match="missing required columns"):
            run_aggregate_profile_checks(
                qa_profile_df=bad_df,
                field_rule_candidate_df=sample_rule_candidates,
            )


class TestCheckAllowedValues:
    """Tests for check_allowed_values."""

    def test_no_violations_on_clean_data(
        self, spark, sample_data, sample_rule_candidates
    ):
        from dq_checks.auto_dq.intuit_rules import collect_allowed_value_sets
        from dq_checks.auto_dq.column_checks import check_allowed_values

        avs = collect_allowed_value_sets(
            df=sample_data,
            field_rule_candidate_df=sample_rule_candidates,
            qtr_col="quarter",
        )
        current_slice = sample_data.filter(F.col("quarter") == "2024Q4")

        result = check_allowed_values(
            current_data_df=current_slice,
            allowed_value_sets_df=avs,
        )
        assert result.count() == 0
