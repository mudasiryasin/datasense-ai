"""Tests for src.data_quality."""

import numpy as np
import pandas as pd
import pytest

from src import data_quality as dq


# --- Missing values --------------------------------------------------------

def test_missing_counts_percentages_and_order():
    df = pd.DataFrame({
        "a": [1, None, 3, 4, 5, 6, 7, 8, 9, 10],
        "b": [None, None, None, 4, 5, 6, 7, 8, 9, 10],
        "c": list(range(10)),
    })
    result = dq.analyze_missing_values(df)
    assert result["Column"].tolist() == ["b", "a"]  # complete column omitted
    assert result["Missing"].tolist() == [3, 1]
    assert result["Missing %"].tolist() == [30.0, 10.0]


@pytest.mark.parametrize(
    "pct, expected",
    [(0.5, "Low"), (4.99, "Low"), (5.0, "Moderate"), (19.99, "Moderate"),
     (20.0, "High"), (100.0, "High")],
)
def test_severity_boundaries(pct, expected):
    assert dq.percentage_severity(pct) == expected


# --- Duplicates ------------------------------------------------------------

def test_duplicates_count_pct_and_preview():
    df = pd.DataFrame({"a": [1, 1, 2, 3, 1], "b": ["x", "x", "y", "z", "x"]})
    result = dq.analyze_duplicates(df)
    assert result["count"] == 2
    assert result["pct"] == 40.0
    assert len(result["preview"]) == 3  # all three copies of (1, 'x')


def test_duplicate_preview_is_limited():
    df = pd.DataFrame({"a": [1] * 50})
    assert len(dq.analyze_duplicates(df)["preview"]) == 10


# --- Constant and near-constant columns ------------------------------------

def test_constant_columns():
    df = pd.DataFrame({"same": ["A", "A", None], "varied": [1, 2, 3]})
    result = dq.detect_constant_columns(df)
    assert result["Column"].tolist() == ["same"]
    assert result["Constant Value"].tolist() == ["A"]


def test_near_constant_detected_and_constant_excluded():
    df = pd.DataFrame({
        "near": ["yes"] * 19 + ["no"],     # 95% dominant
        "constant": ["k"] * 20,
        "mixed": ["a", "b"] * 10,
    })
    result = dq.detect_near_constant_columns(df)
    assert result["Column"].tolist() == ["near"]
    assert result["Dominant Value"].iloc[0] == "yes"
    assert result["Dominant %"].iloc[0] == 95.0


def test_near_constant_needs_enough_values():
    df = pd.DataFrame({"near": ["yes"] * 18 + ["no"]})  # only 19 values
    assert dq.detect_near_constant_columns(df).empty


# --- Possible identifiers --------------------------------------------------

def test_obvious_identifier_detected():
    df = pd.DataFrame({
        "CustomerID": [f"C{i}" for i in range(30)],
        "city": ["Lahore", "Karachi", "Multan"] * 10,
    })
    result = dq.detect_possible_identifiers(df)
    assert result["Column"].tolist() == ["CustomerID"]
    assert "ID-like column name" in result["Reason"].iloc[0]


def test_low_uniqueness_and_continuous_columns_not_flagged():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "number_of_children": [0, 1, 2, 3] * 10,     # ID-like word, low uniqueness
        "income": rng.normal(50_000, 9_000, 40),     # unique floats are not IDs
        "joined": pd.date_range("2024-01-01", periods=40).strftime("%Y-%m-%d"),
    })
    assert dq.detect_possible_identifiers(df).empty


# --- Category inconsistencies ----------------------------------------------

def test_category_variants_grouped():
    df = pd.DataFrame({"gender": ["Male", "male", " Male", "Female", "Female"]})
    result = dq.detect_category_inconsistencies(df)
    assert len(result) == 1
    row = result.iloc[0]
    assert row["Normalized"] == "male"
    for label in ["'Male'", "'male'", "' Male'"]:
        assert label in row["Variants"]
    assert "Female" not in row["Variants"]
    assert row["Rows Affected"] == 3


def test_consistent_categories_not_flagged():
    df = pd.DataFrame({"city": ["Lahore", "Karachi", "Lahore"]})
    assert dq.detect_category_inconsistencies(df).empty


# --- Outliers --------------------------------------------------------------

def test_iqr_outliers():
    # 1..10 plus 100: Q1 = 3.5, Q3 = 8.5, IQR = 5, bounds = [-4, 16]
    df = pd.DataFrame({"x": list(range(1, 11)) + [100]})
    result = dq.detect_numeric_outliers(df)
    row = result.iloc[0]
    assert row["Column"] == "x"
    assert row["Outliers"] == 1
    assert row["Lower Bound"] == pytest.approx(-4.0)
    assert row["Upper Bound"] == pytest.approx(16.0)
    assert row["Min Outlier"] == 100 and row["Max Outlier"] == 100
    assert row["Outlier %"] == pytest.approx(9.09)


def test_outlier_check_skips_unsuitable_columns():
    df = pd.DataFrame({
        "few": [1, 2, 3, 100] + [None] * 8,   # fewer than 10 valid values
        "zero_iqr": [5] * 11 + [50],          # IQR = 0
        "flag": [True, False] * 6,            # boolean, not numeric
    })
    assert dq.detect_numeric_outliers(df).empty


# --- Infinite values -------------------------------------------------------

def test_infinite_values():
    df = pd.DataFrame({"v": [1.0, np.inf, -np.inf, np.inf, np.nan], "ok": [1.0] * 5})
    result = dq.detect_infinite_values(df)
    assert result["Column"].tolist() == ["v"]
    assert result.iloc[0]["+inf"] == 2
    assert result.iloc[0]["-inf"] == 1
    assert result.iloc[0]["Total"] == 3


# --- Class balance ---------------------------------------------------------

def test_balanced_binary_target():
    df = pd.DataFrame({"y": ["yes", "no"] * 20})
    result = dq.analyze_class_balance(df, "y")
    assert result["applicable"] and not result["imbalanced"]
    assert result["threshold_pct"] == 20.0
    assert result["table"]["Percentage"].tolist() == [50.0, 50.0]


def test_imbalanced_binary_target():
    df = pd.DataFrame({"y": [0] * 90 + [1] * 10})
    result = dq.analyze_class_balance(df, "y")
    assert result["applicable"] and result["imbalanced"]
    assert result["minority_pct"] == 10.0


def test_high_cardinality_target_not_applicable():
    df = pd.DataFrame({"price": np.arange(100) * 1.5})
    result = dq.analyze_class_balance(df, "price")
    assert not result["applicable"]
    assert "not applicable" in result["reason"]


# --- Combined summary ------------------------------------------------------

def test_quality_summary_on_clean_data():
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    summary = dq.generate_quality_summary(df)
    assert summary["findings"].empty
    assert summary["totals"]["columns_flagged"] == 0
    assert summary["class_balance"] is None


def test_quality_summary_collects_findings():
    df = pd.DataFrame({
        "g": ["Male", "male"] + ["Female"] * 8,
        "v": [1.0, np.inf] + [2.0] * 8,
    })
    summary = dq.generate_quality_summary(df, target_column="g")
    checks = set(summary["findings"]["Check"])
    assert {"Infinite values", "Category inconsistency", "Class imbalance"} <= checks
    assert summary["findings"]["Severity"].iloc[0] == "High"  # most severe first
    assert summary["totals"]["columns_flagged"] == 2
