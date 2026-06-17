"""Tests for dq_checks.auto_dq.row_checks."""

import pytest
from pyspark.sql import functions as F


class TestRunRowLevelChecks:
    """Tests for run_row_level_checks."""

    def test_returns_dataframe(self, sample_data, sample_rule_candidates):
        from dq_checks.auto_dq.row_checks import run_row_level_checks

        result = run_row_level_checks(
            df=sample_data,
            key_cols=["institution_id"],
            qtr_col="quarter",
            field_rule_candidate_df=sample_rule_candidates,
            include_passed=True,
        )
        assert result.count() > 0

    def test_required_columns(self, sample_data, sample_rule_candidates):
        from dq_checks.auto_dq.row_checks import run_row_level_checks

        result = run_row_level_checks(
            df=sample_data,
            key_cols=["institution_id"],
            qtr_col="quarter",
            field_rule_candidate_df=sample_rule_candidates,
            include_passed=True,
        )
        expected = {
            "prior_qtr",
            "current_qtr",
            "field",
            "rule_name",
            "rule_class",
            "severity",
            "status",
            "message",
        }
        assert expected.issubset(set(result.columns))

    def test_clean_data_no_fails(self, sample_data, sample_rule_candidates):
        """Clean data with stable keys should not produce FAIL results."""
        from dq_checks.auto_dq.row_checks import run_row_level_checks

        result = run_row_level_checks(
            df=sample_data,
            key_cols=["institution_id"],
            qtr_col="quarter",
            field_rule_candidate_df=sample_rule_candidates,
        )
        fails = result.filter(F.col("status") == "FAIL").count()
        assert fails == 0

    def test_detects_injected_nulls(self, defected_data, sample_rule_candidates):
        """Defected data should produce present_to_null failures."""
        from dq_checks.auto_dq.row_checks import run_row_level_checks

        result = run_row_level_checks(
            df=defected_data,
            key_cols=["institution_id"],
            qtr_col="quarter",
            field_rule_candidate_df=sample_rule_candidates,
        )
        ptn = result.filter(
            (F.col("rule_name") == "present_to_null")
            & (F.col("status") == "FAIL")
        ).count()
        assert ptn > 0

    def test_versioning_columns(self, sample_data, sample_rule_candidates):
        from dq_checks.auto_dq.row_checks import run_row_level_checks

        result = run_row_level_checks(
            df=sample_data,
            key_cols=["institution_id"],
            qtr_col="quarter",
            field_rule_candidate_df=sample_rule_candidates,
            include_passed=True,
            run_id="test_001",
            source_label="unit_test",
        )
        assert "run_id" in result.columns
        assert "run_timestamp" in result.columns

    def test_tier_column(self, sample_data, sample_rule_candidates):
        from dq_checks.auto_dq.row_checks import run_row_level_checks

        result = run_row_level_checks(
            df=sample_data,
            key_cols=["institution_id"],
            qtr_col="quarter",
            field_rule_candidate_df=sample_rule_candidates,
            include_passed=True,
        )
        assert "tier" in result.columns

    def test_auto_detect_quarters(self, sample_data, sample_rule_candidates):
        """Should auto-detect current_qtr=2024Q4 and prior_qtr=2024Q3."""
        from dq_checks.auto_dq.row_checks import run_row_level_checks

        result = run_row_level_checks(
            df=sample_data,
            key_cols=["institution_id"],
            qtr_col="quarter",
            field_rule_candidate_df=sample_rule_candidates,
            include_passed=True,
        )
        qtrs = {
            r["current_qtr"]
            for r in result.select("current_qtr").distinct().collect()
        }
        assert "2024Q4" in qtrs

    def test_empty_key_cols_raises(self, sample_data, sample_rule_candidates):
        from dq_checks.auto_dq.row_checks import run_row_level_checks

        with pytest.raises(ValueError, match="key_cols must be non-empty"):
            run_row_level_checks(
                df=sample_data,
                key_cols=[],
                qtr_col="quarter",
                field_rule_candidate_df=sample_rule_candidates,
            )
