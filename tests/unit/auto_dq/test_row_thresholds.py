"""Tests for dq_checks.auto_dq.row_thresholds."""

import pytest
from pyspark.sql import functions as F


class TestBuildRowLevelThresholdTable:
    """Tests for build_row_level_threshold_table."""

    def test_returns_dataframe(self, sample_data, sample_rule_candidates):
        from dq_checks.auto_dq.row_thresholds import build_row_level_threshold_table

        result = build_row_level_threshold_table(
            df=sample_data,
            key_cols=["institution_id"],
            qtr_col="quarter",
            field_rule_candidate_df=sample_rule_candidates,
        )
        assert result.count() > 0

    def test_required_columns(self, sample_data, sample_rule_candidates):
        from dq_checks.auto_dq.row_thresholds import build_row_level_threshold_table

        result = build_row_level_threshold_table(
            df=sample_data,
            key_cols=["institution_id"],
            qtr_col="quarter",
            field_rule_candidate_df=sample_rule_candidates,
        )
        expected = {
            "field",
            "pair_count",
            "hist_abs_delta_p95",
            "hist_abs_delta_p99",
            "apply_abs_delta_check",
            "apply_rel_delta_check",
            "abs_delta_warn_threshold",
            "rel_delta_warn_threshold",
        }
        assert expected.issubset(set(result.columns))

    def test_versioning_columns(self, sample_data, sample_rule_candidates):
        from dq_checks.auto_dq.row_thresholds import build_row_level_threshold_table

        result = build_row_level_threshold_table(
            df=sample_data,
            key_cols=["institution_id"],
            qtr_col="quarter",
            field_rule_candidate_df=sample_rule_candidates,
            run_id="test_001",
        )
        assert "run_id" in result.columns

    def test_excludes_identifiers(self, sample_data, sample_rule_candidates):
        from dq_checks.auto_dq.row_thresholds import build_row_level_threshold_table

        result = build_row_level_threshold_table(
            df=sample_data,
            key_cols=["institution_id"],
            qtr_col="quarter",
            field_rule_candidate_df=sample_rule_candidates,
        )
        fields = {r["field"] for r in result.select("field").collect()}
        assert "institution_id" not in fields
        assert "quarter" not in fields

    def test_empty_key_cols_raises(self, sample_data, sample_rule_candidates):
        from dq_checks.auto_dq.row_thresholds import build_row_level_threshold_table

        with pytest.raises(ValueError, match="key_cols must be non-empty"):
            build_row_level_threshold_table(
                df=sample_data,
                key_cols=[],
                qtr_col="quarter",
                field_rule_candidate_df=sample_rule_candidates,
            )

    def test_quarter_windowing(self, sample_data, sample_rule_candidates):
        from dq_checks.auto_dq.row_thresholds import build_row_level_threshold_table

        result = build_row_level_threshold_table(
            df=sample_data,
            key_cols=["institution_id"],
            qtr_col="quarter",
            field_rule_candidate_df=sample_rule_candidates,
            n_recent_quarters=3,
        )
        assert result.count() > 0
