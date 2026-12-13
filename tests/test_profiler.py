"""Tests for src.profiler."""

import numpy as np
import pandas as pd
import pytest

from src import profiler


@pytest.fixture
def df() -> pd.DataFrame:
    """Small dataset: 5 rows, 4 columns, 4 missing cells, 1 duplicate row
    (the 4th row repeats the 2nd)."""
    return pd.DataFrame(
        {
            "age": [25, 30, np.nan, 30, 41],
            "city": ["Lahore", "Karachi", "Lahore", "Karachi", None],
            "active": [True, False, True, False, True],
            "score": [1.5, np.nan, 3.0, np.nan, 4.5],
        }
    )


def test_overview_counts(df):
    overview = profiler.dataset_overview(df)
    assert overview["rows"] == 5
    assert overview["columns"] == 4
    assert overview["missing_cells"] == 4


def test_duplicate_count():
    data = pd.DataFrame({"a": [1, 1, 2, 1], "b": ["x", "x", "y", "x"]})
    assert profiler.count_duplicate_rows(data) == 2
    assert profiler.dataset_overview(data)["duplicate_pct"] == 50.0


def test_duplicates_with_missing_values(df):
    # Rows with missing values in the same positions still count as duplicates.
    assert profiler.count_duplicate_rows(df) == 1


def test_no_duplicates():
    assert profiler.count_duplicate_rows(pd.DataFrame({"a": [1, 2, 3]})) == 0


def test_column_profile_structure(df):
    profile = profiler.column_profile(df)
    assert list(profile.columns) == [
        "Column", "Type", "Kind", "Non-Null", "Missing", "Missing %", "Unique",
    ]
    assert len(profile) == df.shape[1]
    assert profile["Column"].tolist() == ["age", "city", "active", "score"]


def test_column_profile_counts(df):
    profile = profiler.column_profile(df).set_index("Column")
    assert profile.loc["age", "Missing"] == 1
    assert profile.loc["age", "Non-Null"] == 4
    assert profile.loc["age", "Missing %"] == 20.0
    assert profile.loc["score", "Missing"] == 2
    # Unique counts ignore missing values.
    assert profile.loc["age", "Unique"] == 3
    assert profile.loc["city", "Unique"] == 2
    assert profile.loc["active", "Unique"] == 2


def test_column_kinds(df):
    data = df.assign(
        joined=pd.to_datetime(["2024-01-01"] * 5),
        tier=pd.Categorical(["a", "b", "a", "b", "a"]),
    )
    kinds = profiler.column_profile(data).set_index("Column")["Kind"]
    assert kinds["age"] == profiler.NUMERIC
    assert kinds["city"] == profiler.TEXT
    assert kinds["active"] == profiler.BOOLEAN
    assert kinds["joined"] == profiler.DATETIME
    assert kinds["tier"] == profiler.CATEGORICAL


def test_type_summary(df):
    summary = profiler.type_summary(df)
    assert summary.to_dict() == {"Numeric": 2, "Text": 1, "Boolean": 1}


def test_missing_value_summary_sorted_and_filtered(df):
    missing = profiler.missing_value_summary(df)
    # Only columns with missing values, highest percentage first.
    assert missing["Column"].tolist() == ["score", "age", "city"]
    assert missing["Missing"].tolist() == [2, 1, 1]
    assert missing["Missing %"].tolist() == [40.0, 20.0, 20.0]


def test_numeric_summary_excludes_booleans(df):
    stats = profiler.numeric_summary(df)
    assert stats.index.tolist() == ["age", "score"]
    assert {"count", "mean", "std", "min", "25%", "50%", "75%", "max"} <= set(stats.columns)
    assert stats.loc["score", "mean"] == pytest.approx(3.0)


def test_text_summary(df):
    stats = profiler.text_summary(df)
    assert stats.index.tolist() == ["city"]
    assert stats.loc["city", "Count"] == 4
    assert stats.loc["city", "Unique"] == 2
    assert stats.loc["city", "Frequency"] == 2


def test_summaries_empty_when_no_matching_columns():
    numbers_only = pd.DataFrame({"a": [1, 2]})
    text_only = pd.DataFrame({"t": ["x", "y"]})
    assert profiler.text_summary(numbers_only).empty
    assert profiler.numeric_summary(text_only).empty
