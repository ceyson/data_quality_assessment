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
        return round(max(0, rng.gauss(100_000, 50_000) * inst_scale), 2)
    elif gen_key == "signed_medium":
        return round(rng.gauss(200_000, 300_000) * inst_scale, 2)
    elif gen_key == "ratio":
        return round(rng.gauss(0.12, 0.03), 4)
    elif gen_key == "small_ratio":
        return round(rng.gauss(0.01, 0.005), 6)
    elif gen_key == "tiny_ratio":
        return round(max(0, rng.gauss(0.002, 0.001)), 6)
    elif gen_key == "count":
        return max(1, int(rng.gauss(25, 15) * inst_scale))
    elif gen_key == "count_large":
        return max(1, int(rng.gauss(500, 300) * inst_scale))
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

    field_defs = _FIELD_DEFS if include_all_fields else _FIELD_DEFS[:15]

    rng = random.Random(seed)

    # Assign each institution a stable scale factor and attributes.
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
                    # Apply random null injection.
                    if null_rate > 0 and rng.random() < null_rate:
                        val = None
                    row[field_name] = val
            rows.append(tuple(row.get(fd[0]) for fd in field_defs))

    # Build schema.
    type_map = {"long": LongType(), "double": DoubleType(), "string": StringType()}
    schema = StructType([
        StructField(name, type_map[ftype], nullable=True)
        for name, ftype, _ in field_defs
    ])

    result = spark.createDataFrame(rows, schema=schema)

    logger.info(
        "Generated synthetic data: %d institutions × %d quarters = %d rows, %d fields",
        n_institutions,
        len(quarters),
        len(rows),
        len(field_defs),
    )
    return result
