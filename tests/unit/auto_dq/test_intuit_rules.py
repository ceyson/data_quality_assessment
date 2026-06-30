"""Tests for dq_checks.auto_dq.intuit_rules."""

import pytest
from pyspark.sql import functions as F


class TestBuildFieldRuleCandidateTable:
    """Tests for build_field_rule_candidate_table."""

    def test_returns_one_row_per_field(self, sample_rule_candidates, sample_data):
        # quarter column is excluded (it's the qtr_col, not profiled)
        n_fields = len(sample_data.columns) - 1
        assert sample_rule_candidates.count() == n_fields

    def test_required_flag_columns(self, sample_rule_candidates):
        expected_flags = {
            "is_historically_never_null",
            "is_historically_never_missing",
            "is_historically_blank_free",
            "is_historically_never_zero",
            "is_always_nonnegative",
            "is_always_nonpositive",
            "is_constant_historically",
            "is_identifier_candidate",
            "is_low_cardinality_historically",
        }
        assert expected_flags.issubset(set(sample_rule_candidates.columns))

    def test_statistical_columns(self, sample_rule_candidates):
        expected_stats = {
            "max_missing_pct",
            "max_zero_pct",
            "min_distinct_count",
            "max_distinct_count",
            "historical_min_value",
            "historical_max_value",
            "avg_mean_value",
            "avg_stddev",
            "min_stddev",
            "max_stddev",
        }
        assert expected_stats.issubset(set(sample_rule_candidates.columns))

    def test_versioning_columns(self, sample_rule_candidates):
        for col_name in ("run_id", "source_label", "dataset_label"):
            assert col_name in sample_rule_candidates.columns

    def test_clean_data_never_null_flag(self, sample_rule_candidates):
        """In clean sample data, all fields should be historically_never_null."""
        all_never_null = sample_rule_candidates.filter(
            F.col("is_historically_never_null") == True  # noqa: E712
        ).count()
        total = sample_rule_candidates.count()
        assert all_never_null == total

    def test_clean_data_nonnegative_flag(self, sample_rule_candidates):
        """Fields with all positive values should be flagged as nonnegative."""
        nonneg = sample_rule_candidates.filter(
            (F.col("field") == "total_assets")
            & (F.col("is_always_nonnegative") == True)  # noqa: E712
        ).count()
        assert nonneg == 1

    def test_quarter_windowing(self, spark, sample_historic_profile):
        from auto_dq.intuit_rules import build_field_rule_candidate_table

        result = build_field_rule_candidate_table(
            historic_profile_df=sample_historic_profile,
            qtr_col="quarter",
            n_recent_quarters=2,
        )
        assert result.count() > 0


class TestCollectAllowedValueSets:
    """Tests for collect_allowed_value_sets."""

    def test_returns_low_cardinality_fields(self, spark, sample_data, sample_rule_candidates):
        from auto_dq.intuit_rules import collect_allowed_value_sets

        avs = collect_allowed_value_sets(
            df=sample_data,
            field_rule_candidate_df=sample_rule_candidates,
            qtr_col="quarter",
        )
        fields = {r["field"] for r in avs.select("field").collect()}
        # charter_type should be low cardinality.
        assert "charter_type" in fields

    def test_allowed_values_column_exists(self, spark, sample_data, sample_rule_candidates):
        from auto_dq.intuit_rules import collect_allowed_value_sets

        avs = collect_allowed_value_sets(
            df=sample_data,
            field_rule_candidate_df=sample_rule_candidates,
            qtr_col="quarter",
        )
        assert "allowed_values" in avs.columns
