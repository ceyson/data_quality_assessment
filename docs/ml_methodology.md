# Auto DQ — ML Anomaly Detection Methodology

## Purpose

The ML anomaly detection module (Tier 3) complements deterministic and statistical rules by identifying multivariate anomalies — rows whose combination of feature values deviates significantly from historical patterns, even when individual features may appear normal.

All ML signals are **INFO** severity by default. They surface rows for human review but do not block the pipeline.

---

## Detection Mode: Outlier Detection

The module operates in **outlier detection** mode (not novelty detection):

- **Outlier detection** (`novelty=False`): The model is trained on the full historical population, which may include some anomalies. It identifies rows that are globally unusual within the learned distribution.
- **Novelty detection** (`novelty=True`): Would require a "clean" training set known to be anomaly-free. Since historical data is unlabeled, this mode is not appropriate.

The distinction matters because outlier detection does not assume the training data is pristine — it learns what "typical" looks like from the full history and flags deviations from that.

---

## Algorithm: Isolation Forest

We use scikit-learn's `IsolationForest` — an unsupervised anomaly detection algorithm well-suited for high-dimensional, mixed-distribution data:

- **Runtime**: Python 3.11, sklearn ~1.5
- **Why Isolation Forest**: No distributional assumptions, handles mixed feature ranges, scales to hundreds of features, interpretable via anomaly scores and SHAP.

### Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `n_estimators` | 100 | Number of isolation trees |
| `max_samples` | `"auto"` | Samples per tree (auto = min(256, n_samples)) |
| `contamination` | `"auto"` | Threshold calibration heuristic (see below) |
| `random_state` | 42 | Reproducibility seed |
| `max_features` | 1.0 | Fraction of features per tree |

### Why `contamination="auto"`

The `contamination` parameter controls how sklearn sets the decision threshold on training data. A fixed value (e.g., `0.05`) assumes 5% of historical rows are anomalous — a guess with no basis when ground truth is unavailable.

`"auto"` uses the original paper's offset heuristic instead, avoiding the need to specify a contamination rate. The actual flagging decision is controlled separately by `anomaly_threshold` in `score_with_isolation_forest()`, which operates on the raw anomaly score and is directly interpretable.

---

## Preprocessing Pipeline

### 1. Feature Selection

Features are automatically selected from the rule candidate table:

- **Include**: Numeric fields (tinyint, smallint, int, bigint, float, double, decimal)
- **Exclude**: Key columns, time-period column, identifier candidates, historically constant fields, user-specified exclusions

**Critical column restriction**: Pass an explicit `features` list to `train_isolation_forest()` to restrict the model to policy-relevant or high-priority fields. This is useful when only a subset of columns are critical for anomaly detection. If `features` is not provided, all eligible numeric fields are used.

```python
# Auto-select all eligible features
model = train_isolation_forest(df=train_data, ...)

# Restrict to critical columns only
model = train_isolation_forest(df=train_data, features=critical_cols, ...)
```

Similarly, `profile_spark_df(columns=critical_cols)` restricts profiling to a subset of fields.

### 2. Z-Score Normalization

Each feature is normalized using historical profile statistics:

```
z_i = (x_i - historical_mean_i) / historical_stddev_i
```

- **historical_mean_i**: `avg_mean_value` from `build_field_rule_candidate_table()`
- **historical_stddev_i**: `avg_stddev` from `build_field_rule_candidate_table()`
- If `stddev < 1e-12`, it is replaced with 1.0 to avoid division by near-zero.

**Why this matters**: Without normalization, fields with large absolute magnitudes would dominate every tree split, causing the model to detect "large" or "small" entities rather than genuinely anomalous patterns. After z-scoring, a value of `+2.0σ` means "2 standard deviations above the historical mean for this field" — regardless of whether the raw value is 10,000,000 or 0.15. Anomalies are identified by *relative deviation from historical norms*, not by raw size.

### 3. Null Imputation + Flag

For each feature with missing values:

1. **Impute** null values with the historical median (`median_of_medians` from rule candidates).
2. **Add a binary null indicator flag** column (`feature_name__null_flag`).

This approach:
- Preserves the information that a value was missing (which itself may be anomalous).
- Avoids biasing the model with arbitrary fill values.
- Doubles the feature count (N features → 2N columns including null flags).

### 4. Correlated Features

Correlated features are **retained** by design. In anomaly detection for data quality:

- A break in expected correlation between features is itself an anomaly signal worth detecting.
- Removing one of a correlated pair eliminates the ability to catch cases where the pair diverges.
- IForest is inherently robust to correlation — each tree randomly selects split features, so correlated features do not cause the numerical instability they would in regression.
- Detection breadth (more features = more signal surface) is preferred over model parsimony in a DQ context.

### 5. Training Matrix

The final training matrix has shape `(n_rows, 2 × n_features)`:
- N z-score normalized feature columns
- N binary null flag columns

---

## Training

```python
model = IsolationForest(
    n_estimators=100,
    max_samples="auto",
    contamination="auto",
    random_state=42,
    max_features=1.0,
    n_jobs=-1,
)
model.fit(X_train)
```

Training data is all historical time periods (excluding the current period being scored).

---

## Scoring

### Score Computation

sklearn's `score_samples()` returns the anomaly score for each row:
- **Negative scores** indicate anomalies (more negative = more anomalous).
- **Positive scores** indicate normal observations.
- Default threshold: `anomaly_threshold = -0.5`

Users should tune `anomaly_threshold` based on review of initial results rather than relying on the `contamination` parameter's threshold calibration.

### Z-Score Top Deviations

For each flagged anomaly, the top N features with the largest absolute z-scores are reported as a complementary signal:

```
anomaly_score = -0.42
  top deviations: field_a(+3.1σ), field_b(-2.8σ), field_c(+2.3σ)
```

### SHAP Local Interpretation

When `use_shap=True` (default), SHAP (SHapley Additive exPlanations) local interpretation is computed for each flagged outlier using `shap.TreeExplainer`:

```
anomaly_score = -0.42
  SHAP: field_a(shap=+0.0812), field_b(shap=-0.0534), field_c(shap=+0.0419)
```

**Why SHAP over z-scores**: Z-score deviations measure marginal feature deviation — how far each feature is from its historical mean, independently. SHAP values decompose the *model's actual anomaly score* into per-feature contributions, accounting for feature interactions and the model's learned structure. A feature may have a moderate z-score but a large SHAP value because the model considers it in combination with other features.

SHAP values are computed **only for anomalous rows** (not the full dataset) to minimize computational cost. The `shap_top_n` parameter controls how many top contributors to report (default 5).

If the `shap` package is not installed, the system falls back to z-score deviations with a warning.

---

## Model Persistence

If MLflow is available and configured:

1. An MLflow experiment is created/used.
2. Hyperparameters and feature lists are logged as params.
3. The trained model is logged via `mlflow.sklearn.log_model()`.
4. Optionally registered in the MLflow Model Registry.
5. The MLflow run ID is attached to scoring results for traceability.

```python
model_artifact = train_isolation_forest(
    df=train_data,
    key_cols=["entity_id"],
    qtr_col="time_period",
    field_rule_candidate_df=rule_candidates,
    features=critical_cols,  # optional: restrict to critical columns
    mlflow_experiment_name="/auto_dq/anomaly_detection",
    mlflow_model_name="auto_dq_iforest",
)
```

---

## Interpretation Guide

| Score Range | Interpretation | Action |
|-------------|----------------|--------|
| > 0 | Normal | No action |
| -0.5 to 0 | Mildly unusual | Review if combined with other signals |
| -0.5 to -1.0 | Anomalous | Review SHAP / top deviations |
| < -1.0 | Highly anomalous | Priority review |

---

## Limitations

- **Unsupervised**: No labeled training data. The model detects statistical deviations, not necessarily data quality issues.
- **Scale sensitivity**: Despite z-score normalization, extreme outliers in training data can shift reference distributions.
- **Periodic retraining**: The model should be retrained periodically as the data distribution evolves.
- **Driver memory**: Scoring currently collects data to the driver via `toPandas()`. For datasets exceeding driver memory, consider partitioned scoring or Spark MLlib alternatives.
- **SHAP compute cost**: TreeExplainer is efficient for tree models but adds overhead proportional to the number of anomalous rows × features.

---

## Future Enhancements

1. **Spark MLlib IForest**: Distributed training for very large datasets.
2. **Ensemble scoring**: Combine IForest with Local Outlier Factor or Autoencoders.
3. **Drift-aware retraining**: Automatically retrain when PSI signals distribution shift.
4. **Labeled feedback loop**: Incorporate analyst feedback to tune contamination and threshold.
