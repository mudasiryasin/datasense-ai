"""Tests for src.cleaner. Every operation must leave its input unchanged."""

import numpy as np
import pandas as pd
import pytest

from src import cleaner


@pytest.fixture
def df() -> pd.DataFrame:
    return pd.DataFrame({
        "income": [10.0, np.nan, 30.0, 100.0, np.nan],
        "city": ["Lahore", None, " lahore", "Karachi ", "Lahore"],
        "joined": ["2024-01-01", "2024-02-01", None, "2024-03-01", "2024-04-01"],
        "code": ["1", "2", "3", None, "5"],
    })


def unchanged(original: pd.DataFrame, snapshot: pd.DataFrame) -> bool:
    return original.equals(snapshot)


# --- Duplicates ------------------------------------------------------------

def test_remove_duplicates_keeps_input():
    data = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]})
    snapshot = data.copy()
    result = cleaner.remove_duplicates(data)
    assert result["a"].tolist() == [1, 2]
    assert list(result.index) == [0, 1]
    assert unchanged(data, snapshot)


# --- Missing values: numeric -----------------------------------------------

def test_median_imputation(df):
    snapshot = df.copy()
    result = cleaner.fill_missing(df, "income", cleaner.MEDIAN)
    assert result["income"].tolist() == [10.0, 30.0, 30.0, 100.0, 30.0]
    assert unchanged(df, snapshot)


def test_mean_imputation(df):
    result = cleaner.fill_missing(df, "income", cleaner.MEAN)
    assert result["income"].isna().sum() == 0
    assert result.loc[1, "income"] == pytest.approx(140 / 3)


def test_mean_imputation_on_integer_column_keeps_fraction():
    data = pd.DataFrame({"n": pd.array([1, 2, None], dtype="Int64")})
    result = cleaner.fill_missing(data, "n", cleaner.MEAN)
    assert result["n"].tolist() == [1.0, 2.0, 1.5]


def test_drop_rows_with_missing_numeric(df):
    result = cleaner.fill_missing(df, "income", cleaner.DROP)
    assert len(result) == 3
    assert result["income"].notna().all()


def test_numeric_strategies_offered():
    assert cleaner.strategies_for(pd.Series([1.0, np.nan])) == (cleaner.MEDIAN, cleaner.MEAN, cleaner.DROP)
    assert cleaner.strategies_for(pd.to_datetime(pd.Series(["2024-01-01", None]))) == (cleaner.DROP,)


# --- Missing values: categorical -------------------------------------------

def test_mode_imputation(df):
    result = cleaner.fill_missing(df, "city", cleaner.MODE)
    assert result.loc[1, "city"] == "Lahore"


def test_custom_replacement(df):
    snapshot = df.copy()
    result = cleaner.fill_missing(df, "city", cleaner.CUSTOM, "Not recorded")
    assert result.loc[1, "city"] == "Not recorded"
    assert unchanged(df, snapshot)


@pytest.mark.parametrize("value", [None, "", "   "])
def test_custom_replacement_requires_value(df, value):
    with pytest.raises(cleaner.CleaningError):
        cleaner.fill_missing(df, "city", cleaner.CUSTOM, value)


def test_custom_replacement_on_category_dtype():
    data = pd.DataFrame({"c": pd.Categorical(["a", None, "b"])})
    result = cleaner.fill_missing(data, "c", cleaner.CUSTOM, "z")
    assert result["c"].tolist() == ["a", "z", "b"]


def test_drop_rows_with_missing_category(df):
    assert len(cleaner.fill_missing(df, "city", cleaner.DROP)) == 4


def test_numeric_strategy_refused_for_text(df):
    with pytest.raises(cleaner.CleaningError):
        cleaner.fill_missing(df, "city", cleaner.MEDIAN)


# --- Text formatting -------------------------------------------------------

@pytest.mark.parametrize("operation, expected", [
    ("trim", ["Lahore", None, "lahore", "Karachi", "Lahore"]),
    ("lower", ["lahore", None, " lahore", "karachi ", "lahore"]),
    ("upper", ["LAHORE", None, " LAHORE", "KARACHI ", "LAHORE"]),
    ("title", ["Lahore", None, " Lahore", "Karachi ", "Lahore"]),
    ("trim_title", ["Lahore", None, "Lahore", "Karachi", "Lahore"]),
    ("trim_lower", ["lahore", None, "lahore", "karachi", "lahore"]),
])
def test_text_operations(df, operation, expected):
    snapshot = df.copy()
    result = cleaner.standardize_text(df, "city", operation)
    assert [None if pd.isna(v) else v for v in result["city"]] == expected
    assert unchanged(df, snapshot)


def test_trim_and_case_merges_variants():
    data = pd.DataFrame({"g": ["Male", "male", " Male", "Female"]})
    result = cleaner.standardize_text(data, "g", "trim_title")
    assert result["g"].nunique() == 2
    examples = cleaner.text_change_examples(data["g"], result["g"])
    assert set(examples["Before"]) == {"'male'", "' Male'"}
    assert set(examples["After"]) == {"'Male'"}


def test_text_operation_on_numeric_column_refused(df):
    with pytest.raises(cleaner.CleaningError):
        cleaner.standardize_text(df, "income", "trim")


# --- Type conversion -------------------------------------------------------

def test_numeric_conversion(df):
    snapshot = df.copy()
    result = cleaner.convert_column_type(df, "code", cleaner.TO_NUMERIC)
    assert pd.api.types.is_numeric_dtype(result["code"])
    assert result["code"].isna().sum() == 1  # the value that was already missing
    assert unchanged(df, snapshot)


def test_invalid_numeric_conversion_refused():
    data = pd.DataFrame({"v": ["1", "two", "3"]})
    preview = cleaner.conversion_preview(data, "v", cleaner.TO_NUMERIC)
    assert preview == {"non_missing": 3, "converted": 2, "failed": 1, "failed_examples": ["two"]}
    with pytest.raises(cleaner.CleaningError, match="1 value"):
        cleaner.convert_column_type(data, "v", cleaner.TO_NUMERIC)


def test_datetime_conversion(df):
    result = cleaner.convert_column_type(df, "joined", cleaner.TO_DATETIME)
    assert pd.api.types.is_datetime64_any_dtype(result["joined"])
    assert result["joined"].notna().sum() == 4


def test_invalid_datetime_conversion_refused():
    data = pd.DataFrame({"d": ["2024-01-01", "not a date", "2024-03-01"]})
    assert cleaner.conversion_preview(data, "d", cleaner.TO_DATETIME)["failed"] == 1
    with pytest.raises(cleaner.CleaningError):
        cleaner.convert_column_type(data, "d", cleaner.TO_DATETIME)


def test_numeric_to_text():
    data = pd.DataFrame({"n": [1.0, 2.0, np.nan]})
    result = cleaner.convert_column_type(data, "n", cleaner.TO_TEXT)
    assert result["n"].tolist()[:2] == ["1", "2"]
    assert pd.isna(result["n"].iloc[2])


def test_conversions_offered(df):
    assert cleaner.conversions_for(df["joined"]) == (cleaner.TO_NUMERIC, cleaner.TO_DATETIME)
    assert cleaner.conversions_for(df["income"]) == (cleaner.TO_TEXT,)
    assert cleaner.conversions_for(pd.Series([True, False])) == ()


# --- Outliers --------------------------------------------------------------

@pytest.fixture
def outlier_df() -> pd.DataFrame:
    # 1..10 plus 100: IQR bounds are [-4, 16]
    return pd.DataFrame({"x": [float(v) for v in range(1, 11)] + [100.0], "id": range(11)})


def test_outlier_removal(outlier_df):
    snapshot = outlier_df.copy()
    result = cleaner.handle_outliers(outlier_df, "x", cleaner.REMOVE_OUTLIERS)
    assert len(result) == 10 and result["x"].max() == 10
    assert unchanged(outlier_df, snapshot)


def test_outlier_capping(outlier_df):
    snapshot = outlier_df.copy()
    result = cleaner.handle_outliers(outlier_df, "x", cleaner.CAP_OUTLIERS)
    assert len(result) == 11
    assert result["x"].max() == pytest.approx(16.0)
    assert unchanged(outlier_df, snapshot)


def test_outlier_treatment_needs_flagged_values():
    data = pd.DataFrame({"x": [float(v) for v in range(1, 12)]})
    with pytest.raises(cleaner.CleaningError):
        cleaner.handle_outliers(data, "x", cleaner.CAP_OUTLIERS)


def test_bounded_scale_detection():
    assert cleaner.looks_bounded_scale(pd.Series([1, 2, 3, 4, 5, 5, 1, np.nan]))
    assert not cleaner.looks_bounded_scale(pd.Series([1.5, 2.0, 3.0]))
    assert not cleaner.looks_bounded_scale(pd.Series(range(1, 23)))


def test_describe_change():
    before = pd.DataFrame({"c": ["a", None, "a"]})
    after = cleaner.fill_missing(before, "c", cleaner.DROP)
    assert cleaner.describe_change(before, after, "c") == {
        "rows_before": 3, "rows_after": 2, "rows_removed": 1,
        "missing_before": 1, "missing_after": 0, "unique_before": 1, "unique_after": 1,
    }
