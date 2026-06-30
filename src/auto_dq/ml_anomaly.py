"""
ml_anomaly — Isolation Forest anomaly detection (Tier 3).

Trains an Isolation Forest on z-score normalized, imputed historical features
and scores incoming data for multivariate outliers. All signals are INFO
severity by default — surfaced for human review but not gate-blocking.

Operating mode is **outlier detection** (not novelty detection): the model
learns the historical distribution including any existing anomalies, and
flags rows whose feature pattern is globally unusual.

Preprocessing:
    1. Feature selection: exclude keys, identifiers, constants; or use an
       explicit ``features`` list to restrict to critical columns.
    2. Z-score normalization using historical profile means/stddevs.
       This prevents magnitude-based comparisons across differently-scaled
       fields — anomalies are identified by *relative deviation from
       historical norms*, not by raw size.
    3. Null imputation with historical median + binary null indicator flag.
    4. Training: sklearn IsolationForest with ``contamination='auto'``
       (original paper heuristic; no assumed contamination rate).
    5. Scoring with SHAP local interpretation (TreeExplainer) for flagged
       outliers, providing per-feature attribution of the anomaly score.
    6. Model persistence: MLflow model registry (optional).
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType

logger = logging.getLogger("auto_dq.ml_anomaly")


def _select_features(
    field_rule_candidate_df: DataFrame,
    key_cols: list[str],
    qtr_col: str,
    exclude_fields: Optional[list[str]] = None,
) -> list[str]:
    """Select numeric, non-identifier, non-constant fields for IForest input."""
    rows = field_rule_candidate_df.select(
        "field",
        "field_type",
        "is_identifier_candidate",
        "is_constant_historically",
    ).collect()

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


def _build_zscore_params(
    field_rule_candidate_df: DataFrame,
    features: list[str],
) -> dict[str, dict]:
    """
    Extract historical mean, stddev, and median per feature for z-score
    normalization and imputation.
    """
    rows = field_rule_candidate_df.filter(
        F.col("field").isin(features)
    ).select(
        "field", "avg_mean_value", "avg_stddev", "median_of_medians"
    ).collect()

    params = {}
    for row in rows:
        field = row["field"]
        mean = float(row["avg_mean_value"]) if row["avg_mean_value"] is not None else 0.0
        stddev = float(row["avg_stddev"]) if row["avg_stddev"] is not None else 1.0
        median = float(row["median_of_medians"]) if row["median_of_medians"] is not None else 0.0
        if stddev < 1e-12:
            stddev = 1.0
        params[field] = {"mean": mean, "stddev": stddev, "median": median}

    return params


# Maximum number of features IsolationForest should operate on.
# Beyond this, detection quality degrades due to feature masking
# (each tree only selects ~8 random splits out of 2×N columns).
_MAX_IFOREST_FEATURES = 500


def train_isolation_forest(
    df: DataFrame,
    key_cols: list[str],
    qtr_col: str,
    field_rule_candidate_df: DataFrame,
    features: Optional[list[str]] = None,
    exclude_fields: Optional[list[str]] = None,
    max_feature_count: int = _MAX_IFOREST_FEATURES,
    n_estimators: int = 100,
    max_samples: str = "auto",
    contamination: str | float = "auto",
    random_state: int = 42,
    max_features: float = 1.0,
    mlflow_experiment_name: Optional[str] = None,
    mlflow_model_name: Optional[str] = None,
    run_id: Optional[str] = None,
    source_label: Optional[str] = None,
    dataset_label: Optional[str] = None,
) -> dict:
    """
    Train an Isolation Forest model on historical data.

    Parameters
    ----------
    df : DataFrame
        Historical data (all training quarters).
    key_cols : list[str]
        Composite key columns.
    qtr_col : str
        Quarter column name.
    field_rule_candidate_df : DataFrame
        Output of ``build_field_rule_candidate_table()``. Provides means,
        stddevs, and medians for z-score normalization.
    features : list[str] | None
        Explicit feature list to restrict the model to critical columns.
        If None, auto-selected from rule candidates (all eligible numeric
        fields). **Strongly recommended** to pass a curated list of
        critical/policy-relevant columns rather than relying on
        auto-selection, especially when the full feature set exceeds
        several hundred columns.
    exclude_fields : list[str] | None
        Fields to exclude from auto-selection. Ignored if ``features``
        is provided explicitly.
    max_feature_count : int
        Maximum allowed features (default 500). Raises ``ValueError``
        if the selected feature set exceeds this. IsolationForest
        detection quality degrades significantly beyond ~500 features
        due to feature masking — see ml_methodology.md for details.
    n_estimators : int
        Number of trees in the forest.
    max_samples : str | int
        Number of samples per tree.
    contamination : str | float
        Proportion of outliers or ``'auto'`` (default). ``'auto'`` uses the
        original paper's offset heuristic rather than assuming a fixed
        contamination rate, which is preferred when the true anomaly rate
        is unknown. The actual flagging decision is controlled by
        ``anomaly_threshold`` in ``score_with_isolation_forest()``.
    random_state : int
        Random seed.
    max_features : float
        Fraction of features per tree.
    mlflow_experiment_name : str | None
        MLflow experiment name. If None, MLflow logging is skipped.
    mlflow_model_name : str | None
        MLflow registered model name.
    run_id, source_label, dataset_label : str | None
        Versioning metadata.

    Returns
    -------
    dict
        Keys: ``model``, ``features``, ``zscore_params``, ``hyperparameters``,
        ``mlflow_run_id`` (if MLflow was used).
    """
    from sklearn.ensemble import IsolationForest

    if qtr_col in key_cols:
        raise ValueError(
            f"qtr_col '{qtr_col}' must not be included in key_cols. "
            f"key_cols identifies entities; qtr_col identifies time periods."
        )

    if features is None:
        features = _select_features(
            field_rule_candidate_df, key_cols, qtr_col, exclude_fields
        )

    if not features:
        raise ValueError("No features available for Isolation Forest training.")

    if len(features) > max_feature_count:
        raise ValueError(
            f"Feature count ({len(features)}) exceeds max_feature_count "
            f"({max_feature_count}). IsolationForest detection quality "
            f"degrades beyond ~{max_feature_count} features due to feature "
            f"masking. Pass an explicit `features` list of critical columns "
            f"or increase `max_feature_count` if you accept the tradeoff."
        )

    logger.info("Training Isolation Forest with %d features", len(features))

    zscore_params = _build_zscore_params(field_rule_candidate_df, features)

    # Collect training data — select only features that exist in DataFrame.
    available = set(df.columns)
    train_features = [f for f in features if f in available]
    if not train_features:
        raise ValueError("No training features found in DataFrame.")

    # Reject non-numeric features (strings, dates, etc.).  Auto-selection
    # already filters to numeric types, but an explicit ``features`` list
    # may inadvertently include non-numeric columns whose cast("double")
    # would silently produce nulls.
    schema_map = {f.name: str(f.dataType).lower() for f in df.schema.fields}
    _numeric_prefixes = ("int", "long", "short", "byte", "float", "double",
                         "decimal", "tinyint", "smallint", "bigint")
    non_numeric = [
        f for f in train_features
        if not any(schema_map.get(f, "").startswith(p) for p in _numeric_prefixes)
    ]
    if non_numeric:
        raise ValueError(
            f"Non-numeric features cannot be used with IsolationForest: "
            f"{non_numeric}. String and categorical fields are covered by "
            f"Tier 1–2 column-level and allowed-value-set checks."
        )

    # Build pandas training matrix.
    select_cols = [F.col(c).cast("double").alias(c) for c in train_features]
    train_pdf = df.select(*select_cols).toPandas()

    # Z-score normalize and impute.
    X_cols = []
    col_names = []
    for feat in train_features:
        params = zscore_params.get(feat, {"mean": 0.0, "stddev": 1.0, "median": 0.0})
        raw = train_pdf[feat].values.astype(np.float64)
        is_null = np.isnan(raw)

        # Impute nulls with historical median.
        imputed = np.where(is_null, params["median"], raw)

        # Z-score normalize.
        z = (imputed - params["mean"]) / params["stddev"]

        X_cols.append(z)
        col_names.append(feat)

        # Null indicator flag.
        X_cols.append(is_null.astype(np.float64))
        col_names.append(f"{feat}__null_flag")

    X = np.column_stack(X_cols)

    logger.info(
        "Training matrix: %d rows × %d columns (%d features + %d null flags)",
        X.shape[0],
        X.shape[1],
        len(train_features),
        len(train_features),
    )

    # Train.
    model = IsolationForest(
        n_estimators=n_estimators,
        max_samples=max_samples,
        contamination=contamination,
        random_state=random_state,
        max_features=max_features,
        n_jobs=-1,
    )
    model.fit(X)

    hyperparams = {
        "n_estimators": n_estimators,
        "max_samples": max_samples,
        "contamination": contamination,
        "random_state": random_state,
        "max_features": max_features,
        "n_features": len(train_features),
        "n_columns": X.shape[1],
        "n_training_rows": X.shape[0],
    }

    result = {
        "model": model,
        "features": train_features,
        "zscore_params": zscore_params,
        "hyperparameters": hyperparams,
    }

    # MLflow logging (optional).
    if mlflow_experiment_name is not None:
        try:
            import mlflow
            import mlflow.sklearn

            mlflow.set_experiment(mlflow_experiment_name)
            with mlflow.start_run(run_name=f"auto_dq_iforest_{run_id or 'manual'}") as mlrun:
                mlflow.log_params(hyperparams)
                mlflow.log_param("features", train_features)
                if run_id:
                    mlflow.log_param("auto_dq_run_id", run_id)
                if source_label:
                    mlflow.log_param("source_label", source_label)
                if dataset_label:
                    mlflow.log_param("dataset_label", dataset_label)

                mlflow.sklearn.log_model(
                    model,
                    "isolation_forest",
                    registered_model_name=mlflow_model_name,
                )

                result["mlflow_run_id"] = mlrun.info.run_id
                logger.info("Model logged to MLflow run %s", mlrun.info.run_id)

        except ImportError:
            logger.warning("MLflow not available; skipping model logging")
        except Exception:
            logger.exception("MLflow logging failed")

    logger.info("Isolation Forest training complete")
    return result


def score_with_isolation_forest(
    df: DataFrame,
    key_cols: list[str],
    qtr_col: str,
    model_artifact: dict,
    current_qtr: Optional[object] = None,
    anomaly_threshold: float = -0.5,
    use_shap: bool = True,
    shap_top_n: int = 5,
    run_id: Optional[str] = None,
    source_label: Optional[str] = None,
    dataset_label: Optional[str] = None,
) -> DataFrame:
    """
    Score data with a trained Isolation Forest model.

    Parameters
    ----------
    df : DataFrame
        Data to score (typically the current time period).
    key_cols : list[str]
        Composite key columns (carried through to output).
    qtr_col : str
        Time period column name.
    model_artifact : dict
        Output of ``train_isolation_forest()``.
    current_qtr : object | None
        Time period identifier for filtering.
    anomaly_threshold : float
        Score threshold below which a row is flagged as anomalous.
        sklearn IsolationForest returns negative scores for anomalies.
    use_shap : bool
        If True (default), compute SHAP local feature attributions for
        each flagged outlier using ``shap.TreeExplainer``. This provides
        per-feature decomposition of the anomaly score, replacing
        heuristic z-score deviations with model-aware attributions.
        Falls back to z-score deviations if ``shap`` is not installed.
    shap_top_n : int
        Number of top SHAP contributors to report per anomaly (default 5).
    run_id, source_label, dataset_label : str | None
        Versioning metadata.

    Returns
    -------
    DataFrame
        One row per key with columns: key_cols, anomaly_score, is_anomaly,
        top_deviations, shap_top_deviations, rule_name, rule_class, tier,
        severity, status, message.
    """
    model = model_artifact["model"]
    features = model_artifact["features"]
    zscore_params = model_artifact["zscore_params"]

    run_ts = datetime.utcnow()

    # Filter to current time period if specified.
    scored_df = df
    if current_qtr is not None:
        scored_df = scored_df.filter(F.col(qtr_col) == F.lit(current_qtr))

    # Check feature availability.
    available = set(scored_df.columns)
    missing_features = [f for f in features if f not in available]
    if missing_features:
        raise ValueError(
            f"Features missing from scoring data: {missing_features}"
        )

    logger.info("Scoring %d features with Isolation Forest", len(features))

    # Select key columns + features for scoring.
    select_cols = (
        [F.col(k) for k in key_cols]
        + [F.col(c).cast("double").alias(c) for c in features]
    )
    score_input = scored_df.select(*select_cols)

    # Collect to pandas for scoring.
    score_pdf = score_input.toPandas()

    # Z-score normalize and impute.
    X_cols = []
    col_names = []
    z_values = {}

    for feat in features:
        params = zscore_params.get(feat, {"mean": 0.0, "stddev": 1.0, "median": 0.0})
        raw = score_pdf[feat].values.astype(np.float64)
        is_null = np.isnan(raw)

        imputed = np.where(is_null, params["median"], raw)
        z = (imputed - params["mean"]) / params["stddev"]

        X_cols.append(z)
        col_names.append(feat)
        z_values[feat] = z

        X_cols.append(is_null.astype(np.float64))
        col_names.append(f"{feat}__null_flag")

    X = np.column_stack(X_cols)

    # Score.
    anomaly_scores = model.score_samples(X)
    is_anomaly = anomaly_scores < anomaly_threshold
    n_anomalies = int(is_anomaly.sum())

    logger.info(
        "Scored %d rows: %d anomalies (%.1f%%)",
        len(anomaly_scores),
        n_anomalies,
        100.0 * n_anomalies / max(len(anomaly_scores), 1),
    )

    # Compute z-score top deviations (always available).
    top_deviations = []
    for i in range(len(anomaly_scores)):
        if is_anomaly[i]:
            devs = {
                feat: abs(float(z_values[feat][i]))
                for feat in features
            }
            sorted_devs = sorted(devs.items(), key=lambda x: x[1], reverse=True)[:shap_top_n]
            top_str = ", ".join(
                f"{feat}({z_values[feat][i]:+.2f}σ)" for feat, _ in sorted_devs
            )
            top_deviations.append(top_str)
        else:
            top_deviations.append(None)

    # SHAP local interpretation for flagged outliers.
    shap_top_deviations: list[str | None] = [None] * len(anomaly_scores)
    if use_shap and n_anomalies > 0:
        try:
            import shap

            explainer = shap.TreeExplainer(model)
            anomaly_indices = np.where(is_anomaly)[0]
            X_anomalies = X[anomaly_indices]

            shap_values = explainer.shap_values(X_anomalies)

            logger.info(
                "SHAP values computed for %d anomalous rows", len(anomaly_indices)
            )

            for idx_pos, idx_orig in enumerate(anomaly_indices):
                sv = shap_values[idx_pos]
                # Map SHAP values back to feature names.
                # col_names has [feat0, feat0__null_flag, feat1, ...]
                feature_shap = {}
                for col_idx, col_name in enumerate(col_names):
                    if col_name.endswith("__null_flag"):
                        continue
                    feature_shap[col_name] = float(sv[col_idx])

                sorted_shap = sorted(
                    feature_shap.items(),
                    key=lambda x: abs(x[1]),
                    reverse=True,
                )[:shap_top_n]
                shap_str = ", ".join(
                    f"{feat}(shap={val:+.4f})" for feat, val in sorted_shap
                )
                shap_top_deviations[idx_orig] = shap_str

        except ImportError:
            logger.warning(
                "shap package not installed; falling back to z-score deviations. "
                "Install with: pip install shap"
            )
        except Exception:
            logger.exception("SHAP computation failed; falling back to z-score deviations")

    # Build result DataFrame.
    score_pdf["anomaly_score"] = anomaly_scores
    score_pdf["is_anomaly"] = is_anomaly
    score_pdf["top_deviations"] = top_deviations
    score_pdf["shap_top_deviations"] = shap_top_deviations

    # Keep only key columns + scoring results.
    result_cols = key_cols + [
        "anomaly_score", "is_anomaly", "top_deviations", "shap_top_deviations",
    ]
    result_pdf = score_pdf[result_cols].copy()

    # Add audit columns.
    result_pdf["rule_name"] = "ml_isolation_forest"
    result_pdf["rule_class"] = "ml_anomaly"
    result_pdf["tier"] = "ml"
    result_pdf["severity"] = "INFO"
    result_pdf["status"] = np.where(is_anomaly, "INFO", "PASS")
    result_pdf["message"] = [
        (
            f"Anomaly score={s:.4f}; "
            + (f"SHAP: {sh}" if sh else f"z-score: {d}")
            if a
            else f"Normal (score={s:.4f})"
        )
        for s, a, d, sh in zip(
            anomaly_scores, is_anomaly, top_deviations, shap_top_deviations
        )
    ]

    spark = df.sparkSession
    result = spark.createDataFrame(result_pdf)

    # Stamp metadata.
    result = result.withColumn(
        "run_timestamp", F.lit(run_ts).cast("timestamp")
    )
    if current_qtr is not None:
        result = result.withColumn("qtr", F.lit(current_qtr))
    if run_id is not None:
        result = result.withColumn("run_id", F.lit(run_id))
    if source_label is not None:
        result = result.withColumn("source_label", F.lit(source_label))
    if dataset_label is not None:
        result = result.withColumn("dataset_label", F.lit(dataset_label))

    if "mlflow_run_id" in model_artifact:
        result = result.withColumn(
            "mlflow_run_id", F.lit(model_artifact["mlflow_run_id"])
        )

    logger.info("Isolation Forest scoring complete")
    return result
