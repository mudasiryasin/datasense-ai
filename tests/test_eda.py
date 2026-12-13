"""Tests for src.eda."""

import numpy as np
import pandas as pd
import pytest

from src import eda


@pytest.fixture
def df() -> pd.DataFrame:
    return pd.DataFrame({
        "age": [20, 30, 40, 50, np.nan],
        "income": [200.0, 300.0, 400.0, 500.0, 600.0],
        "city": ["A", "B", "A", None, "A"],
        "member": [True, False, True, True, False],
        "tier": pd.Categorical(["x", "y", "x", "y", "x"]),
        "joined": pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01",
                                  "2024-04-01", "2024-05-01"]),
    })


# --- Column groups ---------------------------------------------------------

def test_numeric_columns(df):
    assert eda.get_numeric_columns(df) == ["age", "income"]  # text and bool excluded


def test_categorical_columns(df):
    assert eda.get_categorical_columns(df) == ["city", "member", "tier"]


def test_datetime_columns_and_counts(df):
    assert eda.get_datetime_columns(df) == ["joined"]
    assert eda.column_group_counts(df) == {"numeric": 2, "categorical": 3, "datetime": 1, "total": 6}


def test_text_dates_are_not_converted():
    text_dates = pd.DataFrame({"d": ["2024-01-01", "2024-02-01"]})
    assert eda.get_datetime_columns(text_dates) == []


# --- Numeric summary -------------------------------------------------------

def test_describe_numeric():
    data = pd.DataFrame({"v": [1.0, 2.0, 3.0, 4.0, 5.0, np.nan, np.inf]})
    stats = eda.describe_numeric(data, "v")
    assert stats["count"] == 5
    assert stats["missing"] == 2  # NaN and inf excluded
    assert stats["mean"] == 3.0
    assert stats["median"] == 3.0
    assert stats["q1"] == 2.0 and stats["q3"] == 4.0
    assert stats["min"] == 1.0 and stats["max"] == 5.0
    assert stats["std"] == pytest.approx(np.std([1, 2, 3, 4, 5], ddof=1))


def test_describe_numeric_all_missing():
    stats = eda.describe_numeric(pd.DataFrame({"v": [np.nan, np.nan]}), "v")
    assert stats["count"] == 0
    assert stats["mean"] is None and stats["max"] is None


# --- Category counts -------------------------------------------------------

def test_category_counts_and_top_n():
    data = pd.DataFrame({"c": list("aaaabbbccd") + [None]})
    table, hidden, hidden_rows = eda.category_counts(data, "c", top_n=2)
    assert table["Value"].tolist() == ["a", "b"]
    assert table["Count"].tolist() == [4, 3]
    assert table["Percentage"].tolist() == [40.0, 30.0]  # of non-missing values
    assert hidden == 2       # 'c' and 'd' not shown
    assert hidden_rows == 3  # 2 x 'c' + 1 x 'd'


def test_default_categorical_skips_high_cardinality():
    data = pd.DataFrame({"id": [f"C{i}" for i in range(30)], "city": ["A", "B", "C"] * 10})
    assert eda.default_categorical_index(data, ["id", "city"]) == 1
    assert eda.default_categorical_index(data, ["id"]) == 0


def test_describe_categorical(df):
    info = eda.describe_categorical(df, "city")
    assert info == {"unique": 2, "top": "A", "top_count": 3, "top_pct": 75.0, "missing": 1}


# --- Relationships ---------------------------------------------------------

def test_relationship_types(df):
    assert eda.relationship_type(df, "age", "income") == "numeric-numeric"
    assert eda.relationship_type(df, "age", "city") == "categorical-numeric"
    assert eda.relationship_type(df, "city", "age") == "categorical-numeric"
    assert eda.relationship_type(df, "city", "member") == "categorical-categorical"
    assert eda.relationship_type(df, "joined", "income") == "datetime-numeric"
    assert eda.relationship_type(df, "joined", "city") is None


def test_chart_data_drops_only_needed_columns(df):
    data = eda.chart_data(df, ["income", "city"])
    assert len(data) == 4          # only the row with missing city is dropped
    assert len(df) == 5            # original not modified
    assert df["age"].isna().sum() == 1


def test_grouped_numeric_summary():
    data = pd.DataFrame({"g": ["a", "a", "b", "b", "b", None],
                         "v": [1.0, 3.0, 10.0, 20.0, np.nan, 5.0]})
    summary = eda.grouped_numeric_summary(data, "g", "v")
    assert summary.index.tolist() == ["a", "b"]
    assert summary.loc["a", "Count"] == 2 and summary.loc["a", "Mean"] == 2.0
    assert summary.loc["b", "Count"] == 2 and summary.loc["b", "Max"] == 20.0


def test_limit_categories():
    data = pd.DataFrame({"c": list("aaabbc")})
    limited, hidden = eda.limit_categories(data, "c", top_n=2)
    assert set(limited["c"]) == {"a", "b"}
    assert hidden == 1


# --- Correlations ----------------------------------------------------------

def test_correlation_matrix_and_known_relationship():
    data = pd.DataFrame({
        "x": [1.0, 2.0, 3.0, 4.0, 5.0],
        "double": [2.0, 4.0, 6.0, 8.0, 10.0],
        "reverse": [5.0, 4.0, 3.0, 2.0, 1.0],
        "label": list("abcde"),
    })
    corr = eda.compute_correlations(data)
    assert corr.shape == (3, 3)  # numeric columns only
    assert corr.loc["x", "double"] == pytest.approx(1.0)
    assert corr.loc["x", "reverse"] == pytest.approx(-1.0)


def test_strongest_pairs_exclude_self_and_mirrored():
    data = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": [1, 2, 3, 5, 4], "c": [5, 3, 4, 1, 2]})
    pairs = eda.strongest_correlations(eda.compute_correlations(data))
    assert len(pairs) == 3  # 3 columns -> 3 unique pairs, no diagonal
    assert all(pairs["Feature A"] != pairs["Feature B"])
    keys = {frozenset(p) for p in zip(pairs["Feature A"], pairs["Feature B"])}
    assert len(keys) == 3   # no A-B / B-A duplicates
    assert pairs["Correlation"].abs().is_monotonic_decreasing


def test_correlations_handle_missing_and_too_few_columns():
    data = pd.DataFrame({"a": [1.0, 2.0, np.nan, 4.0], "b": [2.0, 4.0, 6.0, np.nan]})
    corr = eda.compute_correlations(data, "spearman")
    assert corr.loc["a", "b"] == pytest.approx(1.0)
    assert eda.compute_correlations(pd.DataFrame({"a": [1, 2]})).empty
    assert eda.strongest_correlations(pd.DataFrame()).empty


def test_invalid_correlation_method():
    with pytest.raises(ValueError):
        eda.compute_correlations(pd.DataFrame({"a": [1, 2], "b": [2, 1]}), "kendall")


# --- Snapshot --------------------------------------------------------------

def test_snapshot_statements(df):
    snapshot = eda.eda_snapshot(df)
    assert snapshot["largest_std"][0] == "income"
    assert snapshot["strongest_correlation"][:2] == ("age", "income")
    text = " ".join(eda.snapshot_statements(snapshot))
    assert "2 numeric, 3 categorical and 1 datetime" in text
    assert "'city' has 2 distinct values" in text


def test_snapshot_without_numeric_columns():
    snapshot = eda.eda_snapshot(pd.DataFrame({"t": ["a", "b", None]}))
    assert snapshot["largest_std"] is None and snapshot["strongest_correlation"] is None
    assert len(eda.snapshot_statements(snapshot)) == 2
