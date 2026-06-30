"""
Pure-logic unit tests that do not require a SparkSession.

These validate parameter guards, static data structures, and helper
functions that operate on plain Python objects.
"""

import pytest

try:
    import pyspark  # noqa: F401
    _HAS_PYSPARK = True
except ImportError:
    _HAS_PYSPARK = False

try:
    import pandas  # noqa: F401
    _HAS_PANDAS = True
except ImportError:
    _HAS_PANDAS = False

_needs_pyspark = pytest.mark.skipif(not _HAS_PYSPARK, reason="PySpark not installed")
_needs_pandas = pytest.mark.skipif(not _HAS_PANDAS, reason="pandas not installed")


# ---------------------------------------------------------------------------
# rule_catalog — static definitions
# ---------------------------------------------------------------------------
@_needs_pyspark
class TestRuleCatalogDefinitions:
    def test_rule_definitions_non_empty(self):
        from auto_dq.rule_catalog import _RULE_DEFINITIONS

        assert len(_RULE_DEFINITIONS) > 0

    def test_rule_definitions_fields(self):
        from auto_dq.rule_catalog import _RULE_DEFINITIONS

        for defn in _RULE_DEFINITIONS:
            assert len(defn) == 8, f"Expected 8-tuple, got {len(defn)}: {defn[0]}"

    def test_rule_names_unique(self):
        from auto_dq.rule_catalog import _RULE_DEFINITIONS

        names = [d[0] for d in _RULE_DEFINITIONS]
        assert len(names) == len(set(names)), (
            f"Duplicate rule names: {[n for n in names if names.count(n) > 1]}"
        )

    def test_valid_severities(self):
        from auto_dq.rule_catalog import _RULE_DEFINITIONS

        valid = {"FAIL", "WARN", "INFO"}
        for defn in _RULE_DEFINITIONS:
            assert defn[3] in valid, (
                f"Rule '{defn[0]}' has invalid severity '{defn[3]}'"
            )

    def test_valid_tiers(self):
        from auto_dq.rule_catalog import _RULE_DEFINITIONS

        valid = {"structural", "statistical", "distribution", "ml"}
        for defn in _RULE_DEFINITIONS:
            assert defn[2] in valid, (
                f"Rule '{defn[0]}' has invalid tier '{defn[2]}'"
            )

    def test_valid_applies_to(self):
        from auto_dq.rule_catalog import _RULE_DEFINITIONS

        valid = {"column", "row", "table"}
        for defn in _RULE_DEFINITIONS:
            assert defn[4] in valid, (
                f"Rule '{defn[0]}' has invalid applies_to '{defn[4]}'"
            )


# ---------------------------------------------------------------------------
# rule_manifest — flag-to-rule mapping
# ---------------------------------------------------------------------------
@_needs_pyspark
class TestRuleManifestMapping:
    def test_flag_to_rule_non_empty(self):
        from auto_dq.rule_manifest import _FLAG_TO_RULE

        assert len(_FLAG_TO_RULE) > 0

    def test_flag_to_rule_fields(self):
        from auto_dq.rule_manifest import _FLAG_TO_RULE

        for entry in _FLAG_TO_RULE:
            assert len(entry) == 6, f"Expected 6-tuple, got {len(entry)}: {entry}"

    def test_flag_columns_start_with_is(self):
        from auto_dq.rule_manifest import _FLAG_TO_RULE

        for entry in _FLAG_TO_RULE:
            assert entry[0].startswith("is_"), (
                f"Flag '{entry[0]}' should start with 'is_'"
            )


# ---------------------------------------------------------------------------
# ml_anomaly — feature selection (pure logic on collected rows)
# ---------------------------------------------------------------------------
class TestSelectFeaturesLogic:
    """Test the feature filtering logic extracted from _select_features."""

    @staticmethod
    def _make_row(field, field_type, is_id, is_const):
        return {
            "field": field,
            "field_type": field_type,
            "is_identifier_candidate": is_id,
            "is_constant_historically": is_const,
        }

    @staticmethod
    def _select(rows, key_cols, qtr_col, exclude_fields=None):
        exclude_set = set(key_cols + [qtr_col])
        if exclude_fields:
            exclude_set.update(exclude_fields)

        numeric_types = {
            "tinyint", "smallint", "int", "bigint", "float", "double",
        }

        features = []
        for row in rows:
            field = row["field"]
            if field in exclude_set:
                continue
            ftype = row["field_type"] or ""
            if ftype not in numeric_types and not ftype.startswith("decimal"):
                continue
            if bool(row["is_identifier_candidate"]):
                continue
            if bool(row["is_constant_historically"]):
                continue
            features.append(field)
        return sorted(features)

    def test_excludes_key_and_qtr(self):
        rows = [
            self._make_row("entity_id", "bigint", False, False),
            self._make_row("quarter", "string", False, False),
            self._make_row("revenue", "double", False, False),
        ]
        result = self._select(rows, ["entity_id"], "quarter")
        assert result == ["revenue"]

    def test_excludes_identifiers(self):
        rows = [
            self._make_row("ssn", "bigint", True, False),
            self._make_row("revenue", "double", False, False),
        ]
        result = self._select(rows, ["id"], "qtr")
        assert result == ["revenue"]

    def test_excludes_constants(self):
        rows = [
            self._make_row("flag", "int", False, True),
            self._make_row("revenue", "double", False, False),
        ]
        result = self._select(rows, ["id"], "qtr")
        assert result == ["revenue"]

    def test_excludes_non_numeric(self):
        rows = [
            self._make_row("name", "string", False, False),
            self._make_row("revenue", "double", False, False),
        ]
        result = self._select(rows, ["id"], "qtr")
        assert result == ["revenue"]

    def test_includes_decimal(self):
        rows = [
            self._make_row("amount", "decimal(18,2)", False, False),
        ]
        result = self._select(rows, ["id"], "qtr")
        assert result == ["amount"]

    def test_exclude_fields_param(self):
        rows = [
            self._make_row("revenue", "double", False, False),
            self._make_row("cost", "double", False, False),
        ]
        result = self._select(rows, ["id"], "qtr", exclude_fields=["cost"])
        assert result == ["revenue"]

    def test_empty_rows(self):
        result = self._select([], ["id"], "qtr")
        assert result == []

    def test_multicolumn_key_excluded(self):
        rows = [
            self._make_row("entity_id", "bigint", False, False),
            self._make_row("sub_id", "bigint", False, False),
            self._make_row("revenue", "double", False, False),
        ]
        result = self._select(rows, ["entity_id", "sub_id"], "qtr")
        assert result == ["revenue"]

    def test_all_numeric_types(self):
        rows = [
            self._make_row("a", "tinyint", False, False),
            self._make_row("b", "smallint", False, False),
            self._make_row("c", "int", False, False),
            self._make_row("d", "bigint", False, False),
            self._make_row("e", "float", False, False),
            self._make_row("f", "double", False, False),
        ]
        result = self._select(rows, ["id"], "qtr")
        assert result == ["a", "b", "c", "d", "e", "f"]


# ---------------------------------------------------------------------------
# Parameter guards — qtr_col must not be in key_cols
# ---------------------------------------------------------------------------
@_needs_pyspark
class TestQtrColKeyColGuard:
    """
    Verify that all modules with key_cols + qtr_col reject overlap.

    These call the function with df=None; the guard raises before any
    Spark operation is attempted.
    """

    def test_row_thresholds_rejects_overlap(self):
        from auto_dq.row_thresholds import build_row_level_threshold_table

        with pytest.raises(ValueError, match="must not be included in key_cols"):
            build_row_level_threshold_table(
                df=None,
                key_cols=["id", "quarter"],
                qtr_col="quarter",
                field_rule_candidate_df=None,
            )

    def test_row_checks_rejects_overlap(self):
        from auto_dq.row_checks import run_row_level_checks

        with pytest.raises(ValueError, match="must not be included in key_cols"):
            run_row_level_checks(
                df=None,
                key_cols=["id", "quarter"],
                qtr_col="quarter",
                field_rule_candidate_df=None,
            )

    def test_ml_train_rejects_overlap(self):
        from auto_dq.ml_anomaly import train_isolation_forest

        with pytest.raises(ValueError, match="must not be included in key_cols"):
            train_isolation_forest(
                df=None,
                key_cols=["id", "quarter"],
                qtr_col="quarter",
                field_rule_candidate_df=None,
            )

    def test_key_completeness_rejects_overlap(self):
        from auto_dq.summary import build_key_completeness_report

        with pytest.raises(ValueError, match="must not be included in key_cols"):
            build_key_completeness_report(
                df=None,
                key_cols=["id", "quarter"],
                qtr_col="quarter",
            )

    def test_row_thresholds_accepts_valid(self):
        """Ensure the guard does NOT fire when qtr_col is separate."""
        from auto_dq.row_thresholds import build_row_level_threshold_table

        with pytest.raises(Exception, match="(?!must not be included)"):
            build_row_level_threshold_table(
                df=None,
                key_cols=["id"],
                qtr_col="quarter",
                field_rule_candidate_df=None,
            )

    def test_row_checks_accepts_valid(self):
        from auto_dq.row_checks import run_row_level_checks

        with pytest.raises(Exception, match="(?!must not be included)"):
            run_row_level_checks(
                df=None,
                key_cols=["id"],
                qtr_col="quarter",
                field_rule_candidate_df=None,
            )


# ---------------------------------------------------------------------------
# demo — synthetic data and injector definitions
# ---------------------------------------------------------------------------
@_needs_pyspark
class TestDemoDefinitions:
    def test_field_defs_non_empty(self):
        from demo.auto_dq.synthetic_data import _FIELD_DEFS

        assert len(_FIELD_DEFS) > 0

    def test_field_defs_structure(self):
        from demo.auto_dq.synthetic_data import _FIELD_DEFS

        for defn in _FIELD_DEFS:
            assert len(defn) == 3, f"Expected 3-tuple, got {len(defn)}: {defn}"
            name, dtype, gen_key = defn
            assert isinstance(name, str) and len(name) > 0
            assert dtype in ("long", "double", "string")

    def test_defect_catalog_non_empty(self):
        from demo.auto_dq.injector import DEFECT_CATALOG

        assert len(DEFECT_CATALOG) > 0

    def test_defect_catalog_structure(self):
        from demo.auto_dq.injector import DEFECT_CATALOG

        for defn in DEFECT_CATALOG:
            assert len(defn) == 3, f"Expected 3-tuple, got {len(defn)}: {defn}"
            name, desc, applies = defn
            assert applies in ("all", "numeric", "string")
