"""Dataset profiling.

Functions that summarise a DataFrame's structure: overall counts, a
per-column profile, a data-type summary, descriptive statistics and a
missing-value summary. All results are plain pandas objects so they can be
displayed directly in Streamlit or reused by later modules.
"""

import pandas as pd

# Broad column kinds, based only on the actual pandas dtype.
NUMERIC = "Numeric"
TEXT = "Text"
CATEGORICAL = "Categorical"
DATETIME = "Datetime"
BOOLEAN = "Boolean"
OTHER = "Other"

KIND_ORDER = [NUMERIC, TEXT, CATEGORICAL, DATETIME, BOOLEAN, OTHER]


def column_kind(series: pd.Series) -> str:
    """Return the broad kind of a column based on its pandas dtype.

    Text columns ('object' or 'str' dtype) are reported as Text, not
    Categorical; only pandas' own 'category' dtype counts as Categorical.
    """
    dtype = series.dtype
    # Booleans are checked first because pandas also treats them as numeric.
    if pd.api.types.is_bool_dtype(dtype):
        return BOOLEAN
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return DATETIME
    if isinstance(dtype, pd.CategoricalDtype):
        return CATEGORICAL
    if pd.api.types.is_numeric_dtype(dtype):
        return NUMERIC
    if pd.api.types.is_string_dtype(dtype) or pd.api.types.is_object_dtype(dtype):
        return TEXT
    return OTHER


def count_duplicate_rows(df: pd.DataFrame) -> int:
    """Number of rows that exactly repeat an earlier row."""
    return int(df.duplicated().sum())


def dataset_overview(df: pd.DataFrame) -> dict:
    """High-level counts for the whole dataset."""
    rows, columns = df.shape
    duplicates = count_duplicate_rows(df)
    return {
        "rows": rows,
        "columns": columns,
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": duplicates,
        "duplicate_pct": round(duplicates / rows * 100, 2) if rows else 0.0,
    }


def column_profile(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: dtype, kind, non-null, missing and unique counts."""
    missing = df.isna().sum()
    return pd.DataFrame(
        {
            "Column": df.columns.astype(str),
            "Type": [str(dtype) for dtype in df.dtypes],
            "Kind": [column_kind(df[column]) for column in df.columns],
            "Non-Null": df.notna().sum().to_numpy(),
            "Missing": missing.to_numpy(),
            "Missing %": (missing / len(df) * 100).round(2).to_numpy(),
            "Unique": df.nunique(dropna=True).to_numpy(),
        }
    )


def type_summary(df: pd.DataFrame) -> pd.Series:
    """Count of columns per broad kind, omitting kinds with zero columns."""
    kinds = pd.Series([column_kind(df[column]) for column in df.columns], dtype=str)
    counts = kinds.value_counts()
    return counts.reindex([k for k in KIND_ORDER if k in counts.index])


def missing_value_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Columns that contain missing values, sorted from most to least missing."""
    missing = df.isna().sum()
    missing = missing[missing > 0]
    summary = pd.DataFrame(
        {
            "Column": missing.index.astype(str),
            "Missing": missing.to_numpy(),
            "Missing %": (missing / len(df) * 100).round(2).to_numpy(),
        }
    )
    # A stable sort keeps the original column order for equal percentages.
    return summary.sort_values("Missing %", ascending=False, kind="stable", ignore_index=True)


def numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Descriptive statistics for numeric columns, one row per column.

    Boolean columns are excluded. Returns an empty DataFrame if there are no
    numeric columns.
    """
    columns = [c for c in df.columns if column_kind(df[c]) == NUMERIC]
    if not columns:
        return pd.DataFrame()
    return df[columns].describe().T


def text_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Count, unique, most frequent value and its frequency for text and
    categorical columns, one row per column.

    Returns an empty DataFrame if there are no such columns.
    """
    columns = [c for c in df.columns if column_kind(df[c]) in (TEXT, CATEGORICAL)]
    if not columns:
        return pd.DataFrame()
    subset = df[columns].astype("object")
    return pd.DataFrame(
        {
            "Count": subset.notna().sum(),
            "Unique": subset.nunique(dropna=True),
            "Most Frequent": [_most_frequent(subset[c])[0] for c in columns],
            "Frequency": [_most_frequent(subset[c])[1] for c in columns],
        },
        index=columns,
    )


def _most_frequent(series: pd.Series) -> tuple[str, int]:
    """Most common non-missing value (as text) and how often it occurs."""
    counts = series.value_counts(dropna=True)
    if counts.empty:
        return "", 0
    return str(counts.index[0]), int(counts.iloc[0])
