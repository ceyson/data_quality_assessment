# Auto DQ — Interpreting Data Quality Results

A practical guide for understanding DQ check outputs, avoiding common misinterpretations, and taking appropriate action. Written for analysts of all levels — statistical expertise is helpful but not required.

---

## How to Read a DQ Result Row

Every check produces rows with these key columns:

| Column | What It Tells You |
|--------|------------------|
| `field` | Which data column triggered the finding |
| `rule_name` | Which specific check fired (e.g., `historically_never_null`) |
| `severity` | **FAIL** (definite problem), **WARN** (likely problem), **INFO** (investigate) |
| `status` | FAIL, WARN, INFO, or PASS |
| `tier` | structural (1), statistical (2), distribution (2.5), or ml (3) |
| `message` | Human-readable description of what was found |

### The Severity Ladder

```
FAIL  →  "This almost certainly indicates a data quality problem."
          Action: Investigate immediately. May block pipeline.

WARN  →  "This is unusual compared to history — probably worth checking."
          Action: Review within the reporting period.

INFO  →  "Something looks different. May or may not be a real issue."
          Action: Review if time permits or if multiple INFOs cluster.

PASS  →  "This field/row looks normal."
          No action needed.
```

---

## Tier 1: Structural Checks — "Has this ever happened before?"

### What they do (intuitive)

These checks look at absolute historical invariants. If a field has **never** been null across every quarter of historical data and suddenly has nulls, that's a structural violation.

Think of it like a form that has always had every box filled in. If someone submits one with a blank box, it's probably an error — not a new policy.

### What they do (technical)

Deterministic checks derived from 100% historical consistency. A `historically_never_null` rule fires only when `null_count == 0` across ALL profiled quarters. Any single violation in the current period triggers FAIL.

### Common findings and what to do

| Rule | Plain English | Likely Cause | Action |
|------|--------------|--------------|--------|
| `historically_never_null` | "This field has never been empty, but now it is" | Missing data in source, ETL bug, schema change | Check upstream source; verify ETL logic |
| `historically_never_zero` | "This field has never been zero, but now it is" | Default/placeholder value injected; division error | Check if zeros are legitimate or placeholder |
| `present_to_null` | "A value that existed last quarter disappeared" | Record corruption; partial update | Compare specific record across periods |
| `duplicate_key` | "Two rows have the same ID" | ETL duplication; source system error | Deduplicate; identify which row is authoritative |

### Avoiding false positives

- **New business rule**: If a field that was mandatory becomes optional, you'll get `historically_never_null` failures. This is a legitimate change — override the rule for that field.
- **One-time backfill**: A retroactive data correction can trigger `present_to_null` or `positive_to_zero`. Review whether the change was intentional.
- **Short history**: With only 2–3 quarters of history, "never" is less meaningful. Consider whether the invariant is truly universal.

---

## Tier 2: Statistical Checks — "Is this outside the normal range?"

### What they do (intuitive)

These checks compare current values against what's been seen in the past. If a field's average has always been between 100 and 120, and this quarter it's 85, that's flagged.

Think of it like checking your utility bill: you know it's usually $80–$120/month. If it suddenly says $250, you'd want to investigate — even though $250 is a valid number.

### What they do (technical)

Empirical bounds derived from historical min/max/mean/stddev. A `mean_drift` fires when the current mean falls outside `historical_mean ± k × historical_stddev`. These are NOT confidence intervals — they're empirical ranges that capture historical variability.

### Key statistical concepts in plain language

#### Mean Drift

- **Technical**: Current mean is outside `mean ± k×σ` of historical distribution of means.
- **Intuitive**: "The average value this quarter is unusually high or low compared to what we've seen before." Like your class average suddenly dropping from 75% to 55% — it *could* happen, but you'd want to know why.

#### Standard Deviation Instability

- **Technical**: Current stddev is outside the historical `[min_stddev, max_stddev]` range.
- **Intuitive**: "The spread of values changed dramatically." If test scores normally range from 60–90, and this quarter they range from 20–100, the spread (variability) has changed even if the average stayed the same. This could indicate mixed populations, data entry errors, or a fundamental change in the data source.

#### Distinct Count Drift

- **Technical**: Current `approx_count_distinct` is outside historical `[min, max]`.
- **Intuitive**: "We're seeing significantly more (or fewer) unique values than usual." If a 'state' field usually has 50–51 distinct values and suddenly has 200, something is wrong (e.g., free-text instead of dropdown, concatenated records).

### Common findings and what to do

| Rule | Plain English | Likely Cause | Action |
|------|--------------|--------------|--------|
| `mean_drift` | "Average is abnormally high/low" | Outlier injection; changed source; seasonal shift | Check if change is legitimate; compare distributions |
| `missing_pct_drift` | "More blanks than ever before" | Source system issue; ETL failure | Check source completeness |
| `min_value_below_history` | "Lowest value is lower than ever seen" | Negative injected where none existed; extreme outlier | Inspect the specific rows with the minimum |
| `allowed_value_violation` | "New categories appeared" | Code list changed; free-text leak | Verify with business owner if new values are valid |

### Avoiding false positives

- **Seasonal patterns**: A financial metric that varies by quarter (e.g., holiday revenue) may trigger `mean_drift` legitimately. Consider whether the historical window captures a full cycle.
- **Growth trends**: A monotonically increasing field (e.g., cumulative users) will always trigger `max_value_above_history`. This is expected — consider overriding or using relative delta checks instead.
- **Small populations**: With few rows, statistical measures are inherently noisy. A single outlier in 10 rows changes the mean by 10%; in 10,000 rows, it barely moves. Weight your concern accordingly.

---

## Tier 2.5: PSI (Population Stability Index) — "Has the overall shape of the data changed?"

### What it does (intuitive)

PSI asks: "Does the distribution of values *this* quarter look like *last* quarter?"

Imagine sorting everyone's income into buckets ($0–$25K, $25–$50K, etc.). Last quarter, 20% were in the $50–$75K bucket. This quarter it's only 5%. Even if the average income didn't change much, the *shape* of the distribution shifted. PSI detects this.

This is like a teacher noticing that instead of the usual bell curve of grades, suddenly half the class scored 100% and the other half scored 0%. The average might still be 50%, but something is clearly different.

### What it does (technical)

PSI measures the divergence between two distributions using the formula:

```
PSI = Σ (P_current(i) - P_reference(i)) × ln(P_current(i) / P_reference(i))
```

Where `P(i)` is the proportion of values in bin `i`. It's symmetric-like (not truly symmetric, but penalizes shifts in both directions) and always non-negative.

### How to interpret PSI values

| PSI Value | Interpretation | What It Means in Plain Language |
|-----------|---------------|-------------------------------|
| < 0.10 | **Stable** | "Looks the same as before — no action needed." |
| 0.10 – 0.25 | **Moderate shift** | "The shape changed somewhat. Worth a look, could be seasonal or a data issue." |
| > 0.25 | **Significant shift** | "The distribution looks meaningfully different. Investigate what changed." |

### Examples

- PSI = 0.03 → "This field's distribution is essentially unchanged. Normal."
- PSI = 0.15 → "Some shift detected. Check: Did a new product line launch? Did a data source change?"
- PSI = 0.45 → "Major change. Possible causes: different population, ETL bug, encoding change, or genuine business shift."

### Avoiding false positives

- **Small bins with few observations**: If a bin has 1 observation and goes to 0, PSI inflates dramatically. The implementation uses floor/ceiling adjustments (adding small epsilon to empty bins), but be cautious with sparse categorical fields.
- **Legitimate business change**: Merging two data sources, launching a new product, or regulatory changes can cause genuine distribution shifts. PSI correctly detects these — but they aren't *errors*.
- **Seasonal fields**: Revenue, transaction counts, etc. naturally shift by quarter. High PSI on a seasonal field may be routine.

---

## Tier 3: ML Anomaly Detection — "Does this row look weird when you consider everything together?"

### What it does (intuitive)

The Isolation Forest looks at each entity's *combination* of values across all critical numeric fields simultaneously and asks: "Is this entity unusual compared to the historical population?"

A single field might look fine on its own, but the *combination* might be bizarre. For example: a bank with $10B in assets is normal. Having 3 branches is normal. But a bank with $10B in assets AND only 3 branches is extremely unusual — that combination doesn't match historical patterns.

Think of it as a "gut check" — an experienced analyst might look at a row and say "something feels off here" even though no single number is wrong. The ML model formalizes that intuition.

### What it does (technical)

Isolation Forest partitions the feature space using random axis-aligned splits. Anomalies are easier to isolate (fewer splits needed) than normal points. The model operates on z-score normalized features (so scale differences don't matter) and reports a score where more negative = more anomalous.

### How to read ML results

Each flagged row includes:

| Column | What It Tells You |
|--------|------------------|
| `anomaly_score` | How unusual (more negative = more anomalous). Normal rows are > 0. |
| `is_anomaly` | True/False — did it exceed the threshold? |
| `top_deviations` | Which fields deviate most from historical norms (z-score basis) |
| `shap_top_deviations` | Which fields *contributed most to the anomaly score* (model-aware) |

### Interpreting SHAP vs z-score deviations

- **Z-score deviations** (`top_deviations`): "This field is X standard deviations from the historical average." Simple and intuitive, but considers each field independently.
- **SHAP deviations** (`shap_top_deviations`): "According to the model, this field contributed the most to making this row look anomalous." More sophisticated — accounts for field interactions.

**When they agree**: Both point to the same fields → high confidence those fields are the issue.
**When they disagree**: SHAP may highlight a field whose value is only moderately unusual in isolation but is unusual *given the other values*. This often indicates a broken correlation (e.g., assets grew but capital ratio didn't follow).

### Example interpretation

```
institution_id: 4523
anomaly_score: -0.72
is_anomaly: True
top_deviations: total_assets(+3.1σ), net_income(-2.8σ), tier1_ratio(-1.9σ)
shap_top_deviations: net_income(shap=-0.082), total_assets(shap=+0.054), tier1_ratio(shap=-0.041)
```

**Plain English**: "Institution 4523 is unusual. Its total assets are much higher than average (+3.1σ), but its net income is much lower than average (-2.8σ), and its capital ratio is also below average. The model thinks the net income is the most 'surprising' feature — a bank this large normally has higher income."

**What to investigate**: Compare this institution's values with similar-sized institutions. Is the net income genuinely low (data entry error?) or is this a legitimate distressed institution?

### Avoiding false positives

- **Genuine outliers ≠ data quality issues**: A very large or very small institution will always look "anomalous" in a multivariate sense. ML INFO signals require human judgment to distinguish "unusual but correct" from "unusual because wrong."
- **New population members**: A newly acquired institution entering the dataset for the first time may have a profile unlike historical peers. This is expected for one quarter.
- **Score ≈ -0.5**: Scores just below the threshold are borderline. Only prioritize scores well below threshold (< -0.7).
- **Few anomalies**: If <1% of rows are flagged, the model is working well. If >10% are flagged, the threshold may be too aggressive or the current quarter genuinely shifted (check PSI first).

---

## Amendment Detection — "Did someone change historical data?"

### What it does (intuitive)

Sometimes prior-quarter data gets amended after the fact — corrections, restatements, late filings. If you re-run the DQ pipeline on the updated dataset, the historical profile shifts, and all the rules derived from it shift too. Without amendment detection, these changes happen silently.

The amendment detection module compares the current run's historical profile against the *stored baseline profile* from the last run. If any metric (mean, null count, row count, etc.) for any field in any prior quarter changed, it's flagged.

Think of it as version control for your data: "What changed since last time?"

### What it does (technical)

After building the historic profile (Step 3), the pipeline:
1. Loads the baseline profile from `historic_profile_baseline` Delta table
2. Joins baseline and current profiles on (quarter, field)
3. Compares each metric with absolute/relative tolerance
4. Flags any metric that changed beyond tolerance
5. Saves the current profile as the new baseline

### How to read amendment results

The `amendment_summary` artifact contains:

| Key | What It Tells You |
|-----|------------------|
| `total_amendments` | Total number of changed (quarter, field, metric) combinations |
| `affected_quarters` | Which prior quarters had data changes |
| `affected_fields` | Which fields were affected |
| `by_quarter` | Per-quarter breakdown: how many fields and metrics changed |
| `by_field` | Per-field breakdown: how many quarters and which metrics changed |

### Example interpretation

```
Amendments:    12 metric changes in 2 prior quarter(s)
  2024Q1: 3 fields, 6 metrics changed
  2024Q3: 2 fields, 6 metrics changed
```

**Plain English**: "Someone amended data in Q1 and Q3. In Q1, three fields were affected (e.g., total_assets mean/stddev/min changed). In Q3, two fields changed."

**What to investigate**:
- Were these corrections expected? (Late filings, regulatory restatements)
- Do the changes materially affect the DQ rules? (If the historical mean shifted, prior WARNs may resolve or new ones may appear)
- Should the pipeline re-evaluate prior quarters' DQ results?

### Important caveats

- **First run**: No baseline exists, so amendment detection is skipped. The baseline is established at the end of the first run.
- **Not all changes are problems**: Amended data is normal in many reporting workflows. The framework surfaces the changes so analysts can assess impact — it doesn't automatically treat amendments as errors.
- **Profile-level, not row-level**: Amendment detection identifies *which fields in which quarters changed*, based on aggregate statistics. It does not identify *which specific records* were modified. For record-level amendment tracking, a row-level snapshot comparison would be needed (future enhancement).

---

## Cross-Tier Investigation Strategy

When you receive DQ results, work **top-down by severity**:

### Step 0: Check for Amendments

If amendments are reported, review them first — they provide context for everything else. A "drift" in the current quarter may actually be caused by amended prior data shifting the baseline.

### Step 1: Address FAILs (Tier 1)

These are near-certain issues. Check:
- Were nulls introduced by an ETL change?
- Are duplicate keys real duplicates or legitimate?
- Did a schema change that needs rule overrides?

### Step 2: Review WARNs (Tier 2 + 2.5)

Focus on fields with **multiple** warnings — if both `mean_drift` and `psi_drift` fire on the same field, it's more likely a real issue than either alone.

Check:
- Is the drift gradual or sudden? (Sudden → likely ETL issue; gradual → possible trend)
- Does the change affect all entities or just some? (Use row-level checks to narrow down)

### Step 3: Examine INFOs (Tier 3 ML)

Look for **clusters** of anomalous entities:
- If 50 entities are flagged and all share the same `top_deviation` field → likely a column-level issue (go back to Tier 2)
- If anomalies are scattered across different fields → likely genuine outliers (may not be DQ issues)

### Decision matrix

| Signal Pattern | Likely Interpretation | Action |
|---------------|----------------------|--------|
| Tier 1 FAIL only | Clear structural violation | Fix at source |
| Tier 2 WARN only | Statistical drift | Review with business context |
| Tier 2.5 PSI WARN | Distribution shifted | Compare populations; check data source |
| Tier 3 INFO only | Unusual entities | Investigate if combined with other signals |
| Tier 1 + Tier 2 on same field | Structural + statistical | High confidence — prioritize this field |
| Tier 2 + Tier 3 on same entity | Column drift + multivariate anomaly | Row-level issue — inspect specific entity |
| Tier 3 only, many entities, same field | ML detects what looks like a column issue | Re-examine Tier 2 checks; may need threshold tuning |

---

## Common Misinterpretations

### ❌ "A WARN means there's definitely a problem"

**Reality**: WARN means the current value is outside historical ranges. This includes legitimate business changes, seasonal effects, and organic growth. Always check business context before declaring an issue.

### ❌ "A PASS means the data is correct"

**Reality**: PASS means the data matches historical patterns. If historical data was *also* wrong in the same way, the framework won't catch it. The system detects *changes*, not absolute correctness.

### ❌ "High PSI means the data is wrong"

**Reality**: PSI measures distributional change, not data quality. A merger, regulatory change, or new product launch can cause legitimate PSI > 0.25. Ask: "Did something real change in the business?"

### ❌ "ML flagged this row, so it must be bad data"

**Reality**: ML detects statistical unusualness, not errors. An institution that genuinely differs from peers (very large, newly acquired, unique business model) will be flagged. ML INFO signals require human judgment.

### ❌ "No FAILs means everything is fine"

**Reality**: Tier 1 only catches deterministic invariant violations. Subtle drift, gradual degradation, or novel error patterns may only surface as WARNs or INFOs. Review the full output.

### ❌ "The z-score of +3σ means the value is wrong"

**Reality**: A z-score of +3σ means the value is 3 standard deviations above the historical mean for that field. With thousands of entities, some legitimate +3σ values are statistically expected. Look for patterns (many entities on the same field) rather than isolated high z-scores.

---

## Quick Reference: When to Override vs. When to Investigate

| Situation | Action |
|-----------|--------|
| Business rule changed (e.g., field now optional) | Override the rule for that field |
| Seasonal variation causes repeated WARNs | Consider widening the historical window or adding seasonal adjustment |
| A new entity type looks different from peers | Document as known outlier; optionally exclude from ML training |
| ETL source system changed format | Investigate; likely a real DQ issue |
| Multiple checks fire on the same field/entity | High priority — likely a real issue |
| A single INFO on one entity with score near threshold | Low priority — likely normal variation |

---

## Glossary

| Term | Plain Language Definition |
|------|--------------------------|
| **Z-score** | How many "typical spreads" a value is from the average. +2 means "quite a bit above average"; -3 means "far below average." |
| **Standard deviation (σ)** | The typical amount values vary from the average. Small σ = values are tightly clustered; large σ = values are spread out. |
| **PSI** | A single number measuring how much a distribution's shape changed between two time periods. Higher = more change. |
| **Distinct count** | How many unique values exist in a column. A "gender" field might have 3; a "transaction_id" might have millions. |
| **Cardinality** | Same as distinct count — how many unique values a field contains. |
| **Imputation** | Filling in missing values with a reasonable substitute (usually the historical median) so the model can still process the row. |
| **SHAP value** | A measure of how much each individual feature contributes to a specific prediction. Positive SHAP = pushes toward anomaly; negative = pushes toward normal. |
| **Isolation Forest** | An algorithm that detects unusual data points by measuring how easy they are to "separate" from the rest. Easy to isolate = anomalous. |
| **Contamination** | The assumed proportion of anomalies in the data. We use "auto" (no assumption) rather than guessing a percentage. |
| **Threshold** | A cutoff value that determines when a score triggers a flag. Can be tuned based on how sensitive you want detection to be. |
| **Feature masking** | A high-dimensional problem where too many irrelevant features hide the signal from the few anomalous ones. |
| **Distribution** | The overall pattern/shape of values — not just the average, but how they're spread, where they cluster, and how the tails behave. |
