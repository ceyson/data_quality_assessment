# Auto DQ — Decision Log

> Project accounting of architectural decisions, accepted designs,
> implementation status, and planned work.
>
> Last updated: 2026-06-29

---

## Status Key

| Status | Meaning |
|--------|---------|
| **Accepted & Implemented** | Decision made, code complete, tests passing |
| **Accepted & Documented** | Decision made, design documented, not yet coded |
| **Planned** | Agreed-upon future work, no implementation started |
| **Deferred** | Considered but intentionally postponed |

---

## 1. Accepted & Implemented

### D-001: Inductive Rule Inference

- **Decision**: Rules and thresholds are derived automatically from historical data patterns, not declared manually.
- **Rationale**: No complete inventory of valid behavior exists for ~5,000 fields. Manual rule authoring is infeasible at scale.
- **Artifacts**: `intuit_rules.py`, `row_thresholds.py`
- **Reference**: `docs/spec.md` §1, `docs/architecture.md`

### D-002: Separation of Profiling and Scoring

- **Decision**: Profiling/baseline-building is a separate, expensive process (`nb_profile_baseline.py`) distinct from the cheaper scoring process (`nb_score_data.py`).
- **Rationale**: Historic profiling scales linearly with quarter count (~57s for 9 quarters) and is only needed when onboarding or refreshing. Scoring is O(1) per quarter and runs every reporting cycle.
- **Artifacts**: `nb_profile_baseline.py`, `nb_score_data.py`

### D-003: Tiered Check Architecture

- **Decision**: DQ checks organized into tiers with distinct data dependencies:
  - **Tier 1 (Structural)**: Column-level checks against full-history rule candidates.
  - **Tier 2 (Statistical)**: Row-level delta checks comparing matched keys across adjacent quarters.
  - **Tier 2.5 (Distributional)**: PSI checks comparing column distributions between adjacent quarters.
  - **Tier 3 (ML)**: Isolation Forest anomaly detection, INFO-only.
- **Rationale**: Tiers progress from cheap/deterministic to expensive/probabilistic, enabling fail-fast patterns.
- **Artifacts**: `column_checks.py`, `row_checks.py`, `psi_checks.py`, `ml_anomaly.py`
- **Reference**: `docs/interpretation_guide.md`, `docs/spec.md` §4

### D-004: Severity & Status Model

- **Decision**: Three-level severity model: `FAIL` (blocks pipeline), `WARN` (requires review, does not block), `INFO` (awareness signal, does not block).
- **Rationale**: ML anomalies and advisory checks should not gate pipelines. Only deterministic structural/statistical violations should block.
- **Artifacts**: `summary.py`, `column_checks.py`, `row_checks.py`
- **Reference**: `docs/pipeline_gating_guide.md`, `docs/spec.md` §3

### D-005: Override Mechanism

- **Decision**: Users can override rule severity or disable rules via a Delta overrides table. Priority: specific field+rule > field-wildcard > rule-wildcard.
- **Rationale**: Auto-inferred rules may be too strict or irrelevant for specific fields. Operational experience should be captured without modifying framework code.
- **Artifacts**: `column_checks.py` (`_apply_overrides`), `row_checks.py`
- **Reference**: `docs/rule_catalog.md` §Overrides

### D-006: Multi-Quarter Incoming Data Pattern

- **Decision**: Scoring notebook accepts incoming data containing one new quarter + zero or more amended prior quarters. Each is scored independently and tagged with `quarter_type` = `new` or `amended`.
- **Rationale**: Production data pipelines routinely include retroactive amendments alongside new quarters. Amended data must be validated against the same production rules but distinguished in audit results.
- **Artifacts**: `nb_score_data.py`

### D-007: Amendment Detection Module

- **Decision**: A dedicated module compares current-run historic profiles against a stored baseline to detect retroactive changes in prior-quarter data.
- **Rationale**: Amendments may not be explicitly flagged by upstream systems. Detecting profile-level drift in historical quarters provides an early warning independent of the scoring pipeline.
- **Artifacts**: `amendment_detection.py`, `test_amendment_detection.py`
- **Reference**: `docs/interpretation_guide.md` §Amendment Detection

### D-008: Unity Catalog Artifact Naming Convention

- **Decision**: All DQ artifact tables are constructed as `catalog.schema.{prefix}{base_name}` where:
  - `catalog` and `schema` are Databricks job parameters
  - `artifact_prefix` defaults to `auto_dq_` (e.g., `auto_dq_column_audit`)
  - Each identifier part is backtick-wrapped if it contains hyphens or special characters
- **Rationale**: Consistent naming convention across DQ artifacts (parallel to `recon_` prefix for reconciliation). Catalog and schema are environment-specific and must come from job config.
- **Artifacts**: `nb_score_data.py`, `nb_profile_baseline.py`

### D-009: Warehouse Column on All Artifacts

- **Decision**: Every artifact table includes a `warehouse` column populated from a Databricks job parameter.
- **Rationale**: Enables downstream queries to filter/join DQ results by warehouse. Required for multi-warehouse environments where the same DQ framework runs across different data warehouses.
- **Artifacts**: `nb_score_data.py` (`_stamp`), `nb_profile_baseline.py` (`_stamp`)

### D-010: Row-Level Thresholds from Empirical Distributions

- **Decision**: Absolute and relative delta thresholds are derived from P95/P99 of historical pairwise changes, with safety multipliers and minimum-pair requirements.
- **Rationale**: Hardcoded thresholds would not adapt to field-specific variability. Empirical derivation captures the true change distribution per field.
- **Artifacts**: `row_thresholds.py`
- **Reference**: `docs/rule_catalog.md` §Threshold Derivation

### D-011: ML Anomaly Detection as INFO-Only

- **Decision**: All ML signals (Isolation Forest) are severity `INFO` and never gate-blocking.
- **Rationale**: ML models have irreducible false positive rates. They surface rows for human review but should not halt production pipelines.
- **Artifacts**: `ml_anomaly.py`
- **Reference**: `docs/ml_methodology.md`

### D-012: Tier Toggles for Scoring

- **Decision**: Scoring notebook exposes `run_psi`, `run_row_checks`, and `run_ml` as job parameters (all defaulting to their typical values).
- **Rationale**: Allows operators to disable expensive tiers for specific runs without modifying notebook code (e.g., skip PSI during initial testing).
- **Artifacts**: `nb_score_data.py`

---

## 2. Accepted & Documented (Not Yet Implemented)

### D-013: Value-Stratified Row-Level Thresholds

- **Decision**: Relative delta thresholds must be stratified by prior-value magnitude bands, not applied as a single per-field threshold.
- **Rationale**: Small-value records (e.g., $1K → $2K = 100% relative change) are flagged as outliers even when the absolute change is normal. Current single-threshold approach produces false positives for institutions with small balance sheets.
- **Proposed approach**: Bin prior values into magnitude bands (quantile-based, log-scale, or configurable), derive separate relative thresholds per band, with fallback to global threshold for sparse bands.
- **Reference**: `docs/rule_catalog.md` §Necessary Enhancement: Value-Stratified Row-Level Thresholds

### D-014: Threshold Overrides

- **Decision**: Users should be able to override auto-derived thresholds (absolute/relative delta bounds, PSI thresholds) per field via a Delta configuration table.
- **Rationale**: Some fields have known seasonality or structural breaks that the empirical derivation cannot anticipate.
- **Reference**: `docs/rule_catalog.md` §Planned Enhancement: Threshold Overrides

---

## 3. Planned (Future Work)

### D-015: Schema Drift Detection

- **Description**: Detect when incoming data has columns added, removed, or with changed types compared to the profiled baseline.
- **Priority**: Medium
- **Notes**: Currently, new columns are silently ignored and dropped columns produce nulls in checks.

### D-016: CI/CD Test Pipeline

- **Description**: Automated test execution on PR, integrated with the repository hosting platform.
- **Priority**: Medium
- **Notes**: 111 unit tests exist. Need pipeline definition (e.g., GitHub Actions, Azure DevOps).

### D-017: PSI Performance Optimization

- **Description**: PSI checks are the second most expensive step after historic profiling. Explore bin caching or pre-computed histograms.
- **Priority**: Low
- **Notes**: PSI is O(1) per quarter but has a high constant factor.

### D-018: `datetime.utcnow()` Deprecation Cleanup

- **Description**: Replace all `datetime.utcnow()` calls with `datetime.now(timezone.utc)` per Python 3.12 deprecation.
- **Priority**: Low
- **Notes**: 29 deprecation warnings in test output. Notebooks already use `datetime.now(timezone.utc)`.
- **Location**: `src/auto_dq/summary.py` line 314

---

## 4. Deferred

### D-019: Real-Time / Streaming DQ

- **Description**: Adapt the framework for streaming or micro-batch data quality checks.
- **Reason deferred**: Current use case is quarterly batch processing. Streaming adds significant complexity with no immediate need.

### D-020: Multi-Tenant Artifact Isolation

- **Description**: Support multiple independent DQ configurations (different rule sets, thresholds) within the same catalog/schema.
- **Reason deferred**: Current deployment is single-tenant per schema. The `warehouse` column provides initial segmentation. Full multi-tenancy requires namespace redesign.

---

## Artifact Summary

| Artifact | Type | Status |
|----------|------|--------|
| `nb_profile_baseline.py` | Notebook | Implemented |
| `nb_score_data.py` | Notebook | Implemented |
| `profiler.py` | Library | Implemented |
| `historic.py` | Library | Implemented |
| `intuit_rules.py` | Library | Implemented |
| `rule_manifest.py` | Library | Implemented |
| `column_checks.py` | Library | Implemented |
| `row_checks.py` | Library | Implemented |
| `row_thresholds.py` | Library | Implemented |
| `psi_checks.py` | Library | Implemented |
| `ml_anomaly.py` | Library | Implemented |
| `amendment_detection.py` | Library | Implemented |
| `summary.py` | Library | Implemented |
| `spec.md` | Documentation | Complete |
| `architecture.md` | Documentation | Complete |
| `interpretation_guide.md` | Documentation | Complete |
| `rule_catalog.md` | Documentation | Complete |
| `pipeline_gating_guide.md` | Documentation | Complete |
| `ml_methodology.md` | Documentation | Complete |
| `demo_guide.md` | Documentation | Complete |
| `decision_log.md` | Documentation | Complete |
| Unit tests (111) | Tests | Passing |

---

## Test Coverage

- **111 unit tests** across 14 test files
- All core library modules covered
- Defect injection tests verify detection capability
- Amendment detection: 6 dedicated tests
- Scaling validated: 32 fields × 3,000 institutions × 9 quarters
