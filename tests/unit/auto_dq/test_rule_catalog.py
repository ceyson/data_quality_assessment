"""Tests for dq_checks.auto_dq.rule_catalog."""

import pytest


class TestGetRuleCatalog:
    """Tests for get_rule_catalog."""

    def test_returns_dataframe(self, spark):
        from dq_checks.auto_dq.rule_catalog import get_rule_catalog

        catalog = get_rule_catalog(spark)
        assert catalog.count() > 0

    def test_expected_columns(self, spark):
        from dq_checks.auto_dq.rule_catalog import get_rule_catalog

        catalog = get_rule_catalog(spark)
        expected = {
            "rule_name",
            "rule_class",
            "tier",
            "default_severity",
            "applies_to",
            "applies_to_types",
            "description",
            "example",
        }
        assert expected == set(catalog.columns)

    def test_rule_count(self, spark):
        from dq_checks.auto_dq.rule_catalog import get_rule_catalog

        catalog = get_rule_catalog(spark)
        # Should have 36 rules.
        assert catalog.count() == 36

    def test_unique_rule_names(self, spark):
        from dq_checks.auto_dq.rule_catalog import get_rule_catalog

        catalog = get_rule_catalog(spark)
        total = catalog.count()
        distinct = catalog.select("rule_name").distinct().count()
        assert total == distinct

    def test_tiers_present(self, spark):
        from dq_checks.auto_dq.rule_catalog import get_rule_catalog

        catalog = get_rule_catalog(spark)
        tiers = {r["tier"] for r in catalog.select("tier").distinct().collect()}
        assert "structural" in tiers
        assert "statistical" in tiers
        assert "distribution" in tiers
        assert "ml" in tiers

    def test_severities_present(self, spark):
        from dq_checks.auto_dq.rule_catalog import get_rule_catalog

        catalog = get_rule_catalog(spark)
        sevs = {
            r["default_severity"]
            for r in catalog.select("default_severity").distinct().collect()
        }
        assert {"FAIL", "WARN", "INFO"} == sevs
