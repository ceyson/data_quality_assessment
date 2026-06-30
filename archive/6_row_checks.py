from __future__ import annotations

from typing import Optional
from pyspark import StorageLevel
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, NumericType


def run_row_level_checks(
    df: DataFrame,
    key_cols: list[str],
    qtr_col: str,
    field_rule_candidate_df: DataFrame,
    field_threshold_df: Optional[DataFrame] = None,
    current_qtr: Optional[object] = None,
    prior_qtr: Optional[object] = None,
    all_rows_changed_threshold: float = 1.0,
    all_rows_changed_severity: str = "WARN",
    degeneracy_severity: str = "WARN",
    missing_keys_severity: str = "WARN",
    new_keys_severity: str = "WARN",
    row_count_severity: str = "WARN",
    rel_delta_prior_floor: float = 1e-12,
    persist_slices: bool = True,
    include_passed: bool = False,
) -> DataFrame:
    """
    Automated row-level T-1 vs T0 DQ engine.
    """
    if not key_cols:
        raise ValueError("key_cols must be non-empty.")
    if qtr_col not in df.columns:
        raise ValueError(f"Quarter column '{qtr_col}' not found in df.")
    if not (0 < all_rows_changed_threshold <= 1.0):
        raise ValueError("all_rows_changed_threshold must be in (0, 1].")

    schema_map = {f.name: f.dataType for f in df.schema.fields}
    missing_key_cols = [c for c in key_cols if c not in schema_map]
    if missing_key_cols:
        raise ValueError(f"Key columns not found in df: {missing_key_cols}")

    quarter_values = [
        r[qtr_col]
        for r in (
            df.select(qtr_col)
            .where(F.col(qtr_col).isNotNull())
            .distinct()
            .orderBy(qtr_col)
            .collect()
        )
    ]
    if len(quarter_values) < 2:
        raise ValueError("Need at least two quarters for row-level checks.")

    if current_qtr is None:
        current_qtr = quarter_values[-1]
    if prior_qtr is None:
        prior_candidates = [q for q in quarter_values if q < current_qtr]
        if not prior_candidates:
            raise ValueError(
                f"Could not infer prior_qtr for current_qtr={current_qtr!r}"
            )
        prior_qtr = prior_candidates[-1]

    rule_required = {
        "field",
        "is_historically_never_null",
        "is_historically_never_missing",
        "is_historically_blank_free",
        "is_historically_never_zero",
        "is_constant_historically",
        "is_identifier_candidate",
    }
    missing_rule_cols = rule_required - set(field_rule_candidate_df.columns)
    if missing_rule_cols:
        raise ValueError(
            f"field_rule_candidate_df is missing required columns: {sorted(missing_rule_cols)}"
        )

    if field_threshold_df is not None:
        threshold_required = {
            "field",
            "apply_abs_delta_check",
            "apply_rel_delta_check",
            "abs_delta_warn_threshold",
            "rel_delta_warn_threshold",
        }
        missing_threshold_cols = threshold_required - set(field_threshold_df.columns)
        if missing_threshold_cols:
            raise ValueError(
                f"field_threshold_df is missing required columns: {sorted(missing_threshold_cols)}"
            )

    rule_rows = field_rule_candidate_df.select(
        "field",
        "is_historically_never_null",
        "is_historically_never_missing",
        "is_historically_blank_free",
        "is_historically_never_zero",
        "is_constant_historically",
        "is_identifier_candidate",
    ).collect()

    ptn_fields = []
    ptb_fields = []
    ptz_fields = []
    ntz_fields = []
    sf_fields = []
    nonconstant_fields = []

    for row in rule_rows:
        field = row["field"]
        if field not in schema_map or field in set(key_cols + [qtr_col]):
            continue

        dtype = schema_map[field]
        is_string = isinstance(dtype, StringType)
        is_numeric = isinstance(dtype, NumericType)
        is_identifier = bool(row["is_identifier_candidate"])
        is_nonconstant = not bool(row["is_constant_historically"])

        if bool(row["is_historically_never_null"]) or bool(
            row["is_historically_never_missing"]
        ):
            ptn_fields.append(field)

        if is_string and bool(row["is_historically_blank_free"]):
            ptb_fields.append(field)

        if is_numeric and bool(row["is_historically_never_zero"]):
            ptz_fields.append(field)

        if is_numeric and is_nonconstant and not is_identifier:
            ntz_fields.append(field)
            sf_fields.append(field)

        if is_nonconstant and not is_identifier:
            nonconstant_fields.append(field)

    abs_delta_fields = []
    rel_delta_fields = []
    abs_threshold_map = {}
    rel_threshold_map = {}

    if field_threshold_df is not None:
        threshold_rows = field_threshold_df.collect()
        for row in threshold_rows:
            field = row["field"]
            if field not in schema_map or field in set(key_cols + [qtr_col]):
                continue
            if bool(row["apply_abs_delta_check"]):
                abs_delta_fields.append(field)
                abs_threshold_map[field] = row["abs_delta_warn_threshold"]
            if bool(row["apply_rel_delta_check"]):
                rel_delta_fields.append(field)
                rel_threshold_map[field] = row["rel_delta_warn_threshold"]

    compare_fields = sorted(
        set(ptn_fields)
        | set(ptb_fields)
        | set(ptz_fields)
        | set(ntz_fields)
        | set(sf_fields)
        | set(abs_delta_fields)
        | set(rel_delta_fields)
        | set(nonconstant_fields)
    )

    if not compare_fields:
        raise ValueError("No fields selected for row-level comparison.")

    quarter_select_cols = key_cols + compare_fields

    prior_df = df.filter(F.col(qtr_col) == F.lit(prior_qtr)).select(
        *quarter_select_cols
    )
    current_df = df.filter(F.col(qtr_col) == F.lit(current_qtr)).select(
        *quarter_select_cols
    )

    if persist_slices:
        prior_df = prior_df.persist(StorageLevel.MEMORY_AND_DISK)
        current_df = current_df.persist(StorageLevel.MEMORY_AND_DISK)

    try:
        prior_count = prior_df.count()
        current_count = current_df.count()

        if prior_count == 0:
            raise ValueError(f"No rows found for prior_qtr={prior_qtr!r}")
        if current_count == 0:
            raise ValueError(f"No rows found for current_qtr={current_qtr!r}")

        spark = df.sparkSession

        output_cols = [
            "prior_qtr",
            "current_qtr",
            *key_cols,
            "field",
            "rule_name",
            "rule_class",
            "severity",
            "status",
            "prior_value",
            "current_value",
            "message",
        ]

        def _emit_key_rule(
            key_df: DataFrame,
            field_name: str,
            rule_name: str,
            rule_class: str,
            severity: str,
            prior_value_expr,
            current_value_expr,
            message_expr,
        ) -> DataFrame:
            return key_df.select(
                F.lit(prior_qtr).alias("prior_qtr"),
                F.lit(current_qtr).alias("current_qtr"),
                *[F.col(k) for k in key_cols],
                F.lit(field_name).alias("field"),
                F.lit(rule_name).alias("rule_name"),
                F.lit(rule_class).alias("rule_class"),
                F.lit(severity).alias("severity"),
                F.lit("FAIL" if severity == "FAIL" else "WARN").alias("status"),
                prior_value_expr.cast("string").alias("prior_value"),
                current_value_expr.cast("string").alias("current_value"),
                message_expr.alias("message"),
            )

        result_dfs = []

        dup_prior = prior_df.groupBy(*key_cols).count().filter(F.col("count") > 1)
        result_dfs.append(
            _emit_key_rule(
                dup_prior,
                "__KEY__",
                "duplicate_key_prior_qtr",
                "key_integrity",
                "FAIL",
                F.col("count"),
                F.lit(None),
                F.concat(
                    F.lit("Duplicate key found in prior quarter. duplicate_count="),
                    F.col("count").cast("string"),
                ),
            )
        )

        dup_current = current_df.groupBy(*key_cols).count().filter(F.col("count") > 1)
        result_dfs.append(
            _emit_key_rule(
                dup_current,
                "__KEY__",
                "duplicate_key_current_qtr",
                "key_integrity",
                "FAIL",
                F.lit(None),
                F.col("count"),
                F.concat(
                    F.lit("Duplicate key found in current quarter. duplicate_count="),
                    F.col("count").cast("string"),
                ),
            )
        )

        prior_keys = prior_df.select(*key_cols).distinct()
        current_keys = current_df.select(*key_cols).distinct()

        missing_keys = prior_keys.join(current_keys, on=key_cols, how="left_anti")
        result_dfs.append(
            _emit_key_rule(
                missing_keys,
                "__KEY__",
                "missing_key_from_current_qtr",
                "population_integrity",
                missing_keys_severity,
                F.lit("present_in_prior"),
                F.lit("missing_in_current"),
                F.lit(
                    "Key exists in prior quarter but is missing from current quarter."
                ),
            )
        )

        new_keys = current_keys.join(prior_keys, on=key_cols, how="left_anti")
        result_dfs.append(
            _emit_key_rule(
                new_keys,
                "__KEY__",
                "new_key_in_current_qtr",
                "population_integrity",
                new_keys_severity,
                F.lit("absent_in_prior"),
                F.lit("present_in_current"),
                F.lit("Key exists in current quarter but not in prior quarter."),
            )
        )

        row_count_status = (
            "PASS"
            if prior_count == current_count
            else ("FAIL" if row_count_severity == "FAIL" else "WARN")
        )
        row_count_df = spark.range(1).select(
            F.lit(prior_qtr).alias("prior_qtr"),
            F.lit(current_qtr).alias("current_qtr"),
            *[
                F.lit(None).cast(schema_map[k].simpleString()).alias(k)
                for k in key_cols
            ],
            F.lit("__TABLE__").alias("field"),
            F.lit("row_count_mismatch").alias("rule_name"),
            F.lit("population_integrity").alias("rule_class"),
            F.lit(row_count_severity).alias("severity"),
            F.lit(row_count_status).alias("status"),
            F.lit(str(prior_count)).alias("prior_value"),
            F.lit(str(current_count)).alias("current_value"),
            F.lit(
                f"Prior row_count={prior_count}, current row_count={current_count}"
            ).alias("message"),
        )
        result_dfs.append(
            row_count_df
            if include_passed
            else row_count_df.filter(F.col("status") != "PASS")
        )

        prior_alias_cols = [F.col(k) for k in key_cols] + [
            F.col(c).alias(f"{c}__prior") for c in compare_fields
        ]
        current_alias_cols = [F.col(k) for k in key_cols] + [
            F.col(c).alias(f"{c}__current") for c in compare_fields
        ]

        matched_df = prior_df.select(*prior_alias_cols).join(
            current_df.select(*current_alias_cols), on=key_cols, how="inner"
        )

        matched_count = matched_df.count()

        def _emit_structs(structs: list, status_value: str) -> Optional[DataFrame]:
            if not structs:
                return None
            return (
                matched_df.select(
                    *[F.col(k) for k in key_cols],
                    F.explode(F.array(*structs)).alias("rule"),
                )
                .select(
                    F.lit(prior_qtr).alias("prior_qtr"),
                    F.lit(current_qtr).alias("current_qtr"),
                    *[F.col(k) for k in key_cols],
                    F.col("rule.field").alias("field"),
                    F.col("rule.rule_name").alias("rule_name"),
                    F.col("rule.rule_class").alias("rule_class"),
                    F.col("rule.severity").alias("severity"),
                    F.lit(status_value).alias("status"),
                    F.col("rule.prior_value").alias("prior_value"),
                    F.col("rule.current_value").alias("current_value"),
                    F.col("rule.message").alias("message"),
                    F.col("rule.is_triggered").alias("is_triggered"),
                )
                .filter(F.col("is_triggered"))
                .drop("is_triggered")
            )

        ptn_structs = []
        for c in ptn_fields:
            prior_col = F.col(f"{c}__prior")
            current_col = F.col(f"{c}__current")
            ptn_structs.append(
                F.struct(
                    F.lit(c).alias("field"),
                    F.lit("present_to_null").alias("rule_name"),
                    F.lit("field_regression").alias("rule_class"),
                    F.lit("FAIL").alias("severity"),
                    prior_col.cast("string").alias("prior_value"),
                    current_col.cast("string").alias("current_value"),
                    (prior_col.isNotNull() & current_col.isNull()).alias(
                        "is_triggered"
                    ),
                    F.concat(
                        F.lit(
                            "Prior value was present and current value is null for field "
                        ),
                        F.lit(c),
                    ).alias("message"),
                )
            )
        df_ptn = _emit_structs(ptn_structs, "FAIL")
        if df_ptn is not None:
            result_dfs.append(df_ptn)

        ptb_structs = []
        for c in ptb_fields:
            prior_col = F.col(f"{c}__prior")
            current_col = F.col(f"{c}__current")
            prior_present = prior_col.isNotNull() & (
                F.trim(prior_col.cast("string")) != ""
            )
            current_blank = current_col.isNotNull() & (
                F.trim(current_col.cast("string")) == ""
            )
            ptb_structs.append(
                F.struct(
                    F.lit(c).alias("field"),
                    F.lit("present_to_blank").alias("rule_name"),
                    F.lit("field_regression").alias("rule_class"),
                    F.lit("FAIL").alias("severity"),
                    prior_col.cast("string").alias("prior_value"),
                    current_col.cast("string").alias("current_value"),
                    (prior_present & current_blank).alias("is_triggered"),
                    F.concat(
                        F.lit(
                            "Prior value was present and current value is blank for field "
                        ),
                        F.lit(c),
                    ).alias("message"),
                )
            )
        df_ptb = _emit_structs(ptb_structs, "FAIL")
        if df_ptb is not None:
            result_dfs.append(df_ptb)

        ptz_structs = []
        for c in ptz_fields:
            prior_col = F.col(f"{c}__prior").cast("double")
            current_col = F.col(f"{c}__current").cast("double")
            ptz_structs.append(
                F.struct(
                    F.lit(c).alias("field"),
                    F.lit("positive_to_zero").alias("rule_name"),
                    F.lit("field_regression").alias("rule_class"),
                    F.lit("FAIL").alias("severity"),
                    F.col(f"{c}__prior").cast("string").alias("prior_value"),
                    F.col(f"{c}__current").cast("string").alias("current_value"),
                    (
                        prior_col.isNotNull()
                        & current_col.isNotNull()
                        & (prior_col > 0)
                        & (current_col == 0)
                    ).alias("is_triggered"),
                    F.concat(
                        F.lit("Prior value was > 0 and current value is 0 for field "),
                        F.lit(c),
                    ).alias("message"),
                )
            )
        df_ptz = _emit_structs(ptz_structs, "FAIL")
        if df_ptz is not None:
            result_dfs.append(df_ptz)

        ntz_structs = []
        for c in ntz_fields:
            prior_col = F.col(f"{c}__prior").cast("double")
            current_col = F.col(f"{c}__current").cast("double")
            ntz_structs.append(
                F.struct(
                    F.lit(c).alias("field"),
                    F.lit("nonzero_to_zero").alias("rule_name"),
                    F.lit("field_regression").alias("rule_class"),
                    F.lit("WARN").alias("severity"),
                    F.col(f"{c}__prior").cast("string").alias("prior_value"),
                    F.col(f"{c}__current").cast("string").alias("current_value"),
                    (
                        prior_col.isNotNull()
                        & current_col.isNotNull()
                        & (prior_col != 0)
                        & (current_col == 0)
                    ).alias("is_triggered"),
                    F.concat(
                        F.lit(
                            "Prior value was nonzero and current value is 0 for field "
                        ),
                        F.lit(c),
                    ).alias("message"),
                )
            )
        df_ntz = _emit_structs(ntz_structs, "WARN")
        if df_ntz is not None:
            result_dfs.append(df_ntz)

        sf_structs = []
        for c in sf_fields:
            prior_col = F.col(f"{c}__prior").cast("double")
            current_col = F.col(f"{c}__current").cast("double")
            sf_structs.append(
                F.struct(
                    F.lit(c).alias("field"),
                    F.lit("sign_flip").alias("rule_name"),
                    F.lit("value_transition").alias("rule_class"),
                    F.lit("WARN").alias("severity"),
                    F.col(f"{c}__prior").cast("string").alias("prior_value"),
                    F.col(f"{c}__current").cast("string").alias("current_value"),
                    (
                        prior_col.isNotNull()
                        & current_col.isNotNull()
                        & (prior_col != 0)
                        & (current_col != 0)
                        & ((prior_col > 0) != (current_col > 0))
                    ).alias("is_triggered"),
                    F.concat(F.lit("Value changed sign for field "), F.lit(c)).alias(
                        "message"
                    ),
                )
            )
        df_sf = _emit_structs(sf_structs, "WARN")
        if df_sf is not None:
            result_dfs.append(df_sf)

        abs_structs = []
        for c in abs_delta_fields:
            threshold = abs_threshold_map.get(c)
            if threshold is None:
                continue
            prior_col = F.col(f"{c}__prior").cast("double")
            current_col = F.col(f"{c}__current").cast("double")
            abs_delta = F.abs(current_col - prior_col)
            abs_structs.append(
                F.struct(
                    F.lit(c).alias("field"),
                    F.lit("absolute_delta_exceeds_threshold").alias("rule_name"),
                    F.lit("value_transition").alias("rule_class"),
                    F.lit("WARN").alias("severity"),
                    F.col(f"{c}__prior").cast("string").alias("prior_value"),
                    F.col(f"{c}__current").cast("string").alias("current_value"),
                    (
                        prior_col.isNotNull()
                        & current_col.isNotNull()
                        & (abs_delta > F.lit(float(threshold)))
                    ).alias("is_triggered"),
                    F.concat(
                        F.lit("Absolute delta exceeds threshold for field "),
                        F.lit(c),
                        F.lit(". threshold="),
                        F.lit(str(float(threshold))),
                    ).alias("message"),
                )
            )
        df_abs = _emit_structs(abs_structs, "WARN")
        if df_abs is not None:
            result_dfs.append(df_abs)

        rel_structs = []
        for c in rel_delta_fields:
            threshold = rel_threshold_map.get(c)
            if threshold is None:
                continue
            prior_col = F.col(f"{c}__prior").cast("double")
            current_col = F.col(f"{c}__current").cast("double")
            rel_delta = F.abs(current_col - prior_col) / F.abs(prior_col)
            rel_structs.append(
                F.struct(
                    F.lit(c).alias("field"),
                    F.lit("relative_delta_exceeds_threshold").alias("rule_name"),
                    F.lit("value_transition").alias("rule_class"),
                    F.lit("WARN").alias("severity"),
                    F.col(f"{c}__prior").cast("string").alias("prior_value"),
                    F.col(f"{c}__current").cast("string").alias("current_value"),
                    (
                        prior_col.isNotNull()
                        & current_col.isNotNull()
                        & (F.abs(prior_col) > F.lit(rel_delta_prior_floor))
                        & (rel_delta > F.lit(float(threshold)))
                    ).alias("is_triggered"),
                    F.concat(
                        F.lit("Relative delta exceeds threshold for field "),
                        F.lit(c),
                        F.lit(". threshold="),
                        F.lit(str(float(threshold))),
                    ).alias("message"),
                )
            )
        df_rel = _emit_structs(rel_structs, "WARN")
        if df_rel is not None:
            result_dfs.append(df_rel)

        if matched_count > 0:
            changed_summary_dfs = []
            for c in nonconstant_fields:
                prior_col = F.col(f"{c}__prior")
                current_col = F.col(f"{c}__current")
                changed_expr = F.when(
                    prior_col.isNull() & current_col.isNull(), F.lit(False)
                ).otherwise(
                    F.coalesce(prior_col.cast("string"), F.lit("__NULL__"))
                    != F.coalesce(current_col.cast("string"), F.lit("__NULL__"))
                )
                one = matched_df.agg(
                    F.count(F.lit(1)).alias("matched_row_count"),
                    F.sum(F.when(changed_expr, 1).otherwise(0)).alias(
                        "changed_row_count"
                    ),
                ).select(
                    F.lit(prior_qtr).alias("prior_qtr"),
                    F.lit(current_qtr).alias("current_qtr"),
                    *[
                        F.lit(None).cast(schema_map[k].simpleString()).alias(k)
                        for k in key_cols
                    ],
                    F.lit(c).alias("field"),
                    F.lit("all_rows_changed_for_field").alias("rule_name"),
                    F.lit("field_transition_summary").alias("rule_class"),
                    F.lit(all_rows_changed_severity).alias("severity"),
                    F.when(
                        (F.col("matched_row_count") > 0)
                        & (
                            (F.col("changed_row_count") / F.col("matched_row_count"))
                            >= F.lit(all_rows_changed_threshold)
                        ),
                        F.lit(
                            "FAIL" if all_rows_changed_severity == "FAIL" else "WARN"
                        ),
                    )
                    .otherwise(F.lit("PASS"))
                    .alias("status"),
                    F.col("changed_row_count").cast("string").alias("prior_value"),
                    F.col("matched_row_count").cast("string").alias("current_value"),
                    F.concat(
                        F.lit("changed_row_count="),
                        F.col("changed_row_count").cast("string"),
                        F.lit(", matched_row_count="),
                        F.col("matched_row_count").cast("string"),
                        F.lit(", change_rate="),
                        (F.col("changed_row_count") / F.col("matched_row_count")).cast(
                            "string"
                        ),
                    ).alias("message"),
                )
                changed_summary_dfs.append(one)

            if changed_summary_dfs:
                df_changed = changed_summary_dfs[0]
                for other in changed_summary_dfs[1:]:
                    df_changed = df_changed.unionByName(other)
                result_dfs.append(
                    df_changed
                    if include_passed
                    else df_changed.filter(F.col("status") != "PASS")
                )

            distinct_structs = [
                F.countDistinct(F.col(c)).alias(f"{c}__distinct_count")
                for c in nonconstant_fields
            ]
            if distinct_structs:
                current_distincts = current_df.agg(*distinct_structs)
                degenerate_dfs = []
                for c in nonconstant_fields:
                    one = current_distincts.select(
                        F.lit(prior_qtr).alias("prior_qtr"),
                        F.lit(current_qtr).alias("current_qtr"),
                        *[
                            F.lit(None).cast(schema_map[k].simpleString()).alias(k)
                            for k in key_cols
                        ],
                        F.lit(c).alias("field"),
                        F.lit("degenerate_current_field").alias("rule_name"),
                        F.lit("field_transition_summary").alias("rule_class"),
                        F.lit(degeneracy_severity).alias("severity"),
                        F.when(
                            F.col(f"{c}__distinct_count") == 1,
                            F.lit("FAIL" if degeneracy_severity == "FAIL" else "WARN"),
                        )
                        .otherwise(F.lit("PASS"))
                        .alias("status"),
                        F.lit("historically non-constant").alias("prior_value"),
                        F.col(f"{c}__distinct_count")
                        .cast("string")
                        .alias("current_value"),
                        F.concat(
                            F.lit("Current distinct_count="),
                            F.col(f"{c}__distinct_count").cast("string"),
                            F.lit(" for historically non-constant field."),
                        ).alias("message"),
                    )
                    degenerate_dfs.append(one)

                df_deg = degenerate_dfs[0]
                for other in degenerate_dfs[1:]:
                    df_deg = df_deg.unionByName(other)
                result_dfs.append(
                    df_deg
                    if include_passed
                    else df_deg.filter(F.col("status") != "PASS")
                )

        results_df = result_dfs[0]
        for other in result_dfs[1:]:
            results_df = results_df.unionByName(other)

        status_rank = (
            F.when(F.col("status") == "FAIL", F.lit(1))
            .when(F.col("status") == "WARN", F.lit(2))
            .when(F.col("status") == "PASS", F.lit(3))
            .otherwise(F.lit(4))
        )

        return (
            results_df.select(*output_cols)
            .withColumn("status_rank", status_rank)
            .orderBy("status_rank", "rule_name", "field", *key_cols)
            .drop("status_rank")
        )

    finally:
        if persist_slices:
            prior_df.unpersist()
            current_df.unpersist()
