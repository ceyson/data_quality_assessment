"""
synthetic_data — Generate realistic synthetic financial institution data.

Produces a multi-quarter DataFrame with institution-level reporting fields
suitable for end-to-end framework testing and stakeholder demos.
"""

from __future__ import annotations

import logging
import random
from typing import Optional

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType,
    StructField,
    LongType,
    DoubleType,
    StringType,
)

logger = logging.getLogger("auto_dq.demo.synthetic_data")

# Representative field definitions: (name, type, generator_key)
_FIELD_DEFS = [
    # Key / identifier
    ("institution_id", "long", "id"),
    ("quarter", "string", "quarter"),
    ("institution_name", "string", "name"),
    ("charter_type", "string", "charter"),
    ("state_code", "string", "state"),
    # Balance sheet
    ("total_assets", "double", "large_positive"),
    ("total_liabilities", "double", "large_positive"),
    ("total_equity", "double", "medium_positive"),
    ("total_deposits", "double", "large_positive"),
    ("total_loans", "double", "large_positive"),
    ("cash_and_equivalents", "double", "medium_positive"),
    ("securities", "double", "medium_positive"),
    ("intangible_assets", "double", "small_positive"),
    ("other_assets", "double", "medium_positive"),
    # Income statement
    ("net_income", "double", "signed_medium"),
    ("interest_income", "double", "medium_positive"),
    ("interest_expense", "double", "medium_positive"),
    ("net_interest_income", "double", "signed_medium"),
    ("noninterest_income", "double", "medium_positive"),
    ("noninterest_expense", "double", "medium_positive"),
    ("provision_for_loan_losses", "double", "small_positive"),
    # Ratios
    ("tier1_capital_ratio", "double", "ratio"),
    ("total_capital_ratio", "double", "ratio"),
    ("leverage_ratio", "double", "ratio"),
    ("efficiency_ratio", "double", "ratio"),
    ("roa", "double", "small_ratio"),
    ("roe", "double", "small_ratio"),
    ("nim", "double", "small_ratio"),
    # Asset quality
    ("npl_ratio", "double", "small_ratio"),
    ("charge_off_rate", "double", "tiny_ratio"),
    ("allowance_to_loans", "double", "small_ratio"),
    # Counts
    ("num_branches", "long", "count"),
    ("num_employees", "long", "count_large"),
]

_CHARTER_TYPES = ["National", "State Member", "State Nonmember", "Savings"]
_STATE_CODES = [
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA",
    "HI", "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD",
    "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ",
    "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC",
    "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY",
]
_NAMES_PREFIX = [
    "First", "National", "Community", "Heritage", "Pioneer",
    "Citizens", "Valley", "Metro", "Pacific", "Central",
    "United", "Liberty", "Eagle", "Summit", "Horizon",
]
_NAMES_SUFFIX = [
    "Bank", "Savings Bank", "Trust", "Financial", "Bancshares",
]


def _gen_value(rng: random.Random, gen_key: str, inst_scale: float) -> object:
    """Generate a single field value based on generator key."""
    if gen_key == "large_positive":
        return round(rng.gauss(5_000_000, 2_000_000) * inst_scale, 2)
    elif gen_key == "medium_positive":
        return round(rng.gauss(1_000_000, 500_000) * inst_scale, 2)
    elif gen_key == "small_positive":
        return round(max(0.0, rng.gauss(100_000, 50_000) * inst_scale), 2)
    elif gen_key == "signed_medium":
        return round(rng.gauss(200_000, 300_000) * inst_scale, 2)
    elif gen_key == "ratio":
        return round(rng.gauss(0.12, 0.03), 4)
    elif gen_key == "small_ratio":
        return round(rng.gauss(0.01, 0.005), 6)
    elif gen_key == "tiny_ratio":
        return round(max(0.0, rng.gauss(0.002, 0.001)), 6)
    elif gen_key == "count":
        return int(max(1, int(rng.gauss(25, 15) * inst_scale)))
    elif gen_key == "count_large":
        return int(max(1, int(rng.gauss(500, 300) * inst_scale)))
    elif gen_key == "charter":
        return rng.choice(_CHARTER_TYPES)
    elif gen_key == "state":
        return rng.choice(_STATE_CODES)
    elif gen_key == "name":
        return f"{rng.choice(_NAMES_PREFIX)} {rng.choice(_NAMES_SUFFIX)}"
    return None


def generate_synthetic_data(
    spark: SparkSession,
    n_institutions: int = 500,
    quarters: Optional[list[str]] = None,
    seed: int = 42,
    null_rate: float = 0.0,
    include_all_fields: bool = True,
    n_extra_numeric_fields: int = 0,
) -> DataFrame:
    """
    Generate a synthetic multi-quarter financial institution DataFrame.

    Parameters
    ----------
    spark : SparkSession
        Active Spark session.
    n_institutions : int
        Number of unique institutions.
    quarters : list[str] | None
        List of quarter identifiers. Defaults to 10 years of quarters.
    seed : int
        Random seed for reproducibility.
    null_rate : float
        Fraction of values randomly set to null (0.0 = no nulls).
    include_all_fields : bool
        If True, include all defined fields. If False, use a minimal set.
    n_extra_numeric_fields : int
        Number of additional synthetic double columns to add for stress testing.
        Generator keys cycle through: large_positive, medium_positive,
        small_positive, signed_medium, ratio, small_ratio.

    Returns
    -------
    DataFrame
        Synthetic data with one row per (institution_id, quarter).
    """
    if quarters is None:
        quarters = [
            f"{year}Q{q}"
            for year in range(2015, 2025)
            for q in range(1, 5)
        ]

    field_defs = list(_FIELD_DEFS if include_all_fields else _FIELD_DEFS[:15])

    # Extend with extra numeric fields for stress testing.
    if n_extra_numeric_fields > 0:
        _extra_gen_keys = [
            "large_positive", "medium_positive", "small_positive",
            "signed_medium", "ratio", "small_ratio",
        ]
        for i in range(n_extra_numeric_fields):
            gen_key = _extra_gen_keys[i % len(_extra_gen_keys)]
            field_defs.append((f"extra_field_{i:04d}", "double", gen_key))

    total_fields = len(field_defs)
    total_rows = n_institutions * len(quarters)

    # For wide/large DataFrames, use Spark-native generation to avoid
    # serialising millions of Python objects through py4j.
    # Threshold: only switch when data is genuinely huge (>100 columns or >1M cells).
    use_spark_native = total_fields > 100 and total_fields * total_rows > 1_000_000

    if use_spark_native:
        result = _generate_spark_native(
            spark, field_defs, quarters, n_institutions, seed
        )
    else:
        result = _generate_python_rows(
            spark, field_defs, quarters, n_institutions, seed, null_rate
        )

    logger.info(
        "Generated synthetic data: %d institutions × %d quarters = %d rows, %d fields",
        n_institutions,
        len(quarters),
        total_rows,
        total_fields,
    )
    return result


def _generate_python_rows(
    spark: SparkSession,
    field_defs: list,
    quarters: list[str],
    n_institutions: int,
    seed: int,
    null_rate: float,
) -> DataFrame:
    """Original pure-Python row generation — fine for small DataFrames."""
    rng = random.Random(seed)

    inst_meta = {}
    for i in range(1, n_institutions + 1):
        inst_meta[i] = {
            "scale": rng.uniform(0.1, 10.0),
            "charter": rng.choice(_CHARTER_TYPES),
            "state": rng.choice(_STATE_CODES),
            "name": f"{rng.choice(_NAMES_PREFIX)} {rng.choice(_NAMES_SUFFIX)} #{i}",
        }

    rows = []
    for qtr in quarters:
        for inst_id in range(1, n_institutions + 1):
            meta = inst_meta[inst_id]
            row = {}
            for field_name, field_type, gen_key in field_defs:
                if gen_key == "id":
                    row[field_name] = inst_id
                elif gen_key == "quarter":
                    row[field_name] = qtr
                elif gen_key == "name":
                    row[field_name] = meta["name"]
                elif gen_key == "charter":
                    row[field_name] = meta["charter"]
                elif gen_key == "state":
                    row[field_name] = meta["state"]
                else:
                    val = _gen_value(rng, gen_key, meta["scale"])
                    if null_rate > 0 and rng.random() < null_rate:
                        val = None
                    row[field_name] = val
            rows.append(tuple(row.get(fd[0]) for fd in field_defs))

    type_map = {"long": LongType(), "double": DoubleType(), "string": StringType()}
    schema = StructType([
        StructField(name, type_map[ftype], nullable=True)
        for name, ftype, _ in field_defs
    ])
    return spark.createDataFrame(rows, schema=schema)


def _generate_spark_native(
    spark: SparkSession,
    field_defs: list,
    quarters: list[str],
    n_institutions: int,
    seed: int,
) -> DataFrame:
    """Spark-native generation using rand() — avoids py4j serialisation."""
    # 1. Build institution dimension (small — only n_institutions rows).
    rng = random.Random(seed)
    inst_rows = []
    for i in range(1, n_institutions + 1):
        inst_rows.append((
            i,
            f"{rng.choice(_NAMES_PREFIX)} {rng.choice(_NAMES_SUFFIX)} #{i}",
            rng.choice(_CHARTER_TYPES),
            rng.choice(_STATE_CODES),
            rng.uniform(0.1, 10.0),
        ))
    inst_df = spark.createDataFrame(
        inst_rows,
        "institution_id long, institution_name string, charter_type string, "
        "state_code string, _scale double",
    )

    # 2. Build quarter dimension.
    qtr_df = spark.createDataFrame(
        [(q,) for q in quarters], "quarter string"
    )

    # 3. Cross join → one row per (institution, quarter).
    base_df = inst_df.crossJoin(qtr_df)

    # 4. Add numeric columns using Spark rand() expressions.
    #    Map gen_key → (mean, stddev, round_digits, non_negative).
    _gen_params = {
        "large_positive":  (5_000_000.0, 2_000_000.0, 2, False),
        "medium_positive": (1_000_000.0, 500_000.0,   2, False),
        "small_positive":  (100_000.0,   50_000.0,    2, True),
        "signed_medium":   (200_000.0,   300_000.0,   2, False),
        "ratio":           (0.12,        0.03,        4, False),
        "small_ratio":     (0.01,        0.005,       6, False),
        "tiny_ratio":      (0.002,       0.001,       6, True),
        "count":           (25.0,        15.0,        0, True),
        "count_large":     (500.0,       300.0,       0, True),
    }

    # Build all column expressions first, then apply in batches of 50
    # via select() to keep Catalyst plans manageable.
    numeric_cols = []  # list of (field_name, gen_key, params)
    col_idx = 0
    for field_name, field_type, gen_key in field_defs:
        if gen_key in ("id", "quarter", "name", "charter", "state"):
            continue
        params = _gen_params.get(gen_key)
        if params is None:
            continue
        numeric_cols.append((field_name, gen_key, params, seed + col_idx))
        col_idx += 1

    BATCH_SIZE = 50
    for batch_start in range(0, len(numeric_cols), BATCH_SIZE):
        batch = numeric_cols[batch_start : batch_start + BATCH_SIZE]
        new_exprs = []
        for field_name, gen_key, params, col_seed in batch:
            mean, stddev, digits, non_neg = params

            # Approximate Gaussian: Box-Muller using Spark rand().
            u1 = F.rand(col_seed)
            u2 = F.rand(col_seed + 100_000)
            gaussian = F.sqrt(F.lit(-2.0) * F.log(u1)) * F.cos(
                F.lit(2.0 * 3.141592653589793) * u2
            )

            if gen_key in ("count", "count_large"):
                expr = F.round(
                    (F.lit(mean) + gaussian * F.lit(stddev)) * F.col("_scale")
                ).cast("long")
                if non_neg:
                    expr = F.greatest(expr, F.lit(1).cast("long"))
            else:
                expr = F.round(
                    (F.lit(mean) + gaussian * F.lit(stddev)) * F.col("_scale"),
                    digits,
                )
                if non_neg:
                    expr = F.greatest(expr, F.lit(0.0))

            new_exprs.append(expr.alias(field_name))

        # Single select: existing columns + batch of new columns.
        existing = [F.col(c) for c in base_df.columns]
        base_df = base_df.select(*(existing + new_exprs))

        # Checkpoint every batch to prevent plan bloat across batches.
        if batch_start + BATCH_SIZE < len(numeric_cols):
            base_df = base_df.localCheckpoint(eager=True)

    # 5. Drop the internal scale column.
    base_df = base_df.drop("_scale")

    # 6. Coalesce to a small number of partitions — localCheckpoint above
    #    inherits the default parallelism (often 200+), which makes all
    #    downstream operations slow on local[*].
    base_df = base_df.coalesce(8)

    # 7. Reorder columns to match field_defs order.
    ordered_cols = [fd[0] for fd in field_defs if fd[0] in base_df.columns]
    return base_df.select(*ordered_cols)
