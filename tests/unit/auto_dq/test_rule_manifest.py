"""Tests for dq_checks.auto_dq.rule_manifest."""

import pytest
from pyspark.sql import functions as F


class TestBuildFieldRulesManifest:
    """Tests for build_field_rules_manifest."""

    def test_returns_dataframe(self, sample_rule_candidates):
        from dq_checks.auto_dq.rule_manifest import build_field_rules_manifest

        manifest = build_field_rules_manifest(sample_rule_candidates)
        assert manifest.count() > 0

    def test_required_columns(self, sample_rule_candidates):
        from dq_checks.auto_dq.rule_manifest import build_field_rules_manifest

        manifest = build_field_rules_manifest(sample_rule_candidates)
        expected = {
            "field",
            "field_type",
            "rule_name",
            "rule_class",
            "tier",
            "severity",
            "is_active",
            "derived_from",
        }
        assert expected.issubset(set(manifest.columns))

    def test_versioning_columns(self, sample_rule_candidates):
        from dq_checks.auto_dq.rule_manifest import build_field_rules_manifest

        manifest = build_field_rules_manifest(
            sample_rule_candidates,
            run_id="test_001",
            source_label="unit_test",
        )
        assert "run_id" in manifest.columns
        assert "source_label" in manifest.columns

    def test_multiple_rules_per_field(self, sample_rule_candidates):
        from dq_checks.auto_dq.rule_manifest import build_field_rules_manifest

        manifest = build_field_rules_manifest(sample_rule_candidates)
        field_rule_count = (
            manifest.groupBy("field")
            .agg(F.count("*").alias("n_rules"))
            .filter(F.col("n_rules") > 1)
            .count()
        )
        assert field_rule_count > 0
