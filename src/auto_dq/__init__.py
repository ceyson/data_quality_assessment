"""
auto_dq — Automated Data Quality Framework

Profiles production data, infers rules from historical patterns, derives
empirical thresholds, and scores incoming data at column and row levels.
Surfaces ML-based anomaly signals for human review.

Modules:
    profiler         — Column-level statistical profiling
    historic         — Longitudinal profile persistence
    intuit_rules     — Deterministic rule inference from history
    rule_catalog     — Static catalog of all framework rules
    rule_manifest    — Field-to-rule mapping (long-form)
    column_checks    — Column-aggregate scoring vs. history
    row_thresholds   — Empirical delta threshold derivation
    row_checks       — Row-level T-1 → T0 regression/transition checks
    psi_checks       — Population Stability Index per column
    ml_anomaly       — Isolation Forest anomaly detection
    summary          — Scoring summary and key completeness reporting
"""

__version__ = "0.1.0"
