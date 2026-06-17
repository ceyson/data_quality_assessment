"""Tests for dq_checks.auto_dq.summary."""

import pytest
from pyspark.sql import functions as F


class TestBuildRunSummary:
    """Tests for build_run_summary."""

    def test_returns_dataframe(
        self, qa_profile_current_qtr, sample_data, sample_rule_candidates
    ):
        from dq_checks.auto_dq.column_checks import run_aggregate_profile_checks
        from dq_checks.auto_dq.row_checks import run_row_level_checks
        from dq_checks.auto_dq.summary import build_run_summary

        col_audit = run_aggregate_profile_checks(
            qa_profile_df=qa_profile_current_qtr,
            field_rule_candidate_df=sample_rule_candidates,
            include_passed=True,
        )
        row_audit = run_row_level_checks(
            df=sample_data,
            key_cols=["institution_id"],
            qtr_col="quarter",
            field_rule_candidate_df=sample_rule_candidates,
            include_passed=True,
        )

        result = build_run_summary(
            column_audit_df=col_audit,
            row_audit_df=row_audit,
            run_id="test_001",
        )
        assert result.count() > 0

    def test_required_columns(
        self, qa_profile_current_qtr, sample_data, sample_rule_candidates
    ):
        from dq_checks.auto_dq.column_checks import run_aggregate_profile_checks
        from dq_checks.auto_dq.summary import build_run_summary

        col_audit = run_aggregate_profile_checks(
            qa_profile_df=qa_profile_current_qtr,
            field_rule_candidate_df=sample_rule_candidates,
            include_passed=True,
        )
        result = build_run_summary(column_audit_df=col_audit)
        expected = {
            "tier",
            "total_checks",
            "fail_count",
            "warn_count",
            "info_count",
            "pass_count",
        }
        assert expected.issubset(set(result.columns))


class TestBuildColumnHealthSummary:
    """Tests for build_column_health_summary."""

    def test_returns_one_row_per_field(
        self, qa_profile_current_qtr, sample_rule_candidates
    ):
        from dq_checks.auto_dq.column_checks import run_aggregate_profile_checks
        from dq_checks.auto_dq.summary import build_column_health_summary

        col_audit = run_aggregate_profile_checks(
            qa_profile_df=qa_profile_current_qtr,
            field_rule_candidate_df=sample_rule_candidates,
            include_passed=True,
        )
        result = build_column_health_summary(col_audit)
        assert result.count() > 0

    def test_worst_status_column(
        self, qa_profile_current_qtr, sample_rule_candidates
    ):
        from dq_checks.auto_dq.column_checks import run_aggregate_profile_checks
        from dq_checks.auto_dq.summary import build_column_health_summary

        col_audit = run_aggregate_profile_checks(
            qa_profile_df=qa_profile_current_qtr,
            field_rule_candidate_df=sample_rule_candidates,
            include_passed=True,
        )
        result = build_column_health_summary(col_audit)
        assert "worst_status" in result.columns
        statuses = {
            r["worst_status"]
            for r in result.select("worst_status").distinct().collect()
        }
        assert statuses.issubset({"FAIL", "WARN", "INFO", "PASS"})


class TestBuildKeyCompletenessReport:
    """Tests for build_key_completeness_report."""

    def test_returns_dict(self, sample_data):
        from dq_checks.auto_dq.summary import build_key_completeness_report

        result = build_key_completeness_report(
            df=sample_data,
            key_cols=["institution_id"],
            qtr_col="quarter",
        )
        assert isinstance(result, dict)
        expected_keys = {
            "quarter_coverage",
            "key_presence",
            "new_keys",
            "missing_keys",
            "sparse_keys",
        }
        assert expected_keys == set(result.keys())

    def test_quarter_coverage(self, sample_data):
        from dq_checks.auto_dq.summary import build_key_completeness_report

        result = build_key_completeness_report(
            df=sample_data,
            key_cols=["institution_id"],
            qtr_col="quarter",
        )
        coverage = result["quarter_coverage"]
        assert coverage.count() == 4  # 4 quarters in sample data

    def test_no_missing_keys_in_clean_data(self, sample_data):
        """Clean sample data has same keys every quarter."""
        from dq_checks.auto_dq.summary import build_key_completeness_report

        result = build_key_completeness_report(
            df=sample_data,
            key_cols=["institution_id"],
            qtr_col="quarter",
        )
        assert result["missing_keys"].count() == 0
        assert result["new_keys"].count() == 0
