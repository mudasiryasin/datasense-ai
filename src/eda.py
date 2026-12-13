"""Exploratory data analysis.

Deterministic calculations and data preparation for the Exploratory
Analysis page: column groups, numeric and categorical summaries,
correlations, grouped summaries and a short computed "EDA snapshot".
Plotly figures are built in the UI layer (src/ui/charts.py).

Missing values: functions that prepare data for a chart drop rows only
where the columns *that chart needs* are missing (or infinite). They always
work on a copy, so the dataset in session state is never modified.
"""

import numpy as np
import pandas as pd

from src.profiler import BOOLEAN, CATEGORICAL, DATETIME, NUMERIC, TEXT, column_kind

DEFAULT_TOP_N = 15
SNAPSHOT_MAX_CATEGORIES = 20  # more distinct values: summarised as high-cardinality
TOP_N_OPTIONS = (5, 10, 15, 20)
CORRELATION_METHODS = ("pearson", "spearman")


# ---------------------------------------------------------------------------
# Column groups
# ---------------------------------------------------------------------------

def get_numeric_columns(df: pd.DataFrame) -> list:
    """Numeric columns, excluding booleans."""
    return [c for c in df.columns if column_kind(df[c]) == NUMERIC]


def get_categorical_columns(df: pd.DataFrame) -> list:
    """Text, categorical and boolean columns."""
    return [c for c in df.columns if column_kind(df[c]) in (TEXT, CATEGORICAL, BOOLEAN)]


def get_datetime_columns(df: pd.DataFrame) -> list:
    """Columns whose pandas dtype is already datetime (no text conversion)."""
    return [c for c in df.columns if column_kind(df[c]) == DATETIME]


def default_categorical_index(df: pd.DataFrame, columns: list) -> int:
    """Index of the first column with at most SNAPSHOT_MAX_CATEGORIES distinct
    values, so the page does not open on an ID-like column. 0 if none."""
    for index, column in enumerate(columns):
        if df[column].nunique() <= SNAPSHOT_MAX_CATEGORIES:
            return index
    return 0


def column_group_counts(df: pd.DataFrame) -> dict:
    return {
        "numeric": len(get_numeric_columns(df)),
        "categorical": len(get_categorical_columns(df)),
        "datetime": len(get_datetime_columns(df)),
        "total": df.shape[1],
    }


# ---------------------------------------------------------------------------
# Chart data preparation
# ---------------------------------------------------------------------------

def chart_data(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Copy of the given columns with rows dropped where any of them is
    missing or infinite. Other columns' missing values do not matter."""
    columns = list(dict.fromkeys(columns))  # unique, order kept
    subset = df[columns].copy()
    for column in columns:
        if column_kind(subset[column]) == NUMERIC:
            subset[column] = subset[column].replace([np.inf, -np.inf], np.nan)
    return subset.dropna()


def limit_categories(data: pd.DataFrame, column: str, top_n: int = DEFAULT_TOP_N) -> tuple:
    """Keep only rows belonging to the ``top_n`` most frequent categories.

    Returns (filtered data, number of categories hidden).
    """
    counts = data[column].value_counts()
    keep = counts.index[:top_n]
    return data[data[column].isin(keep)], max(len(counts) - top_n, 0)


# ---------------------------------------------------------------------------
# Numeric features
# ---------------------------------------------------------------------------

def describe_numeric(df: pd.DataFrame, column: str) -> dict:
    """Count, missing, mean, median, std, min, Q1, Q3 and max of a column.

    Missing and infinite values are excluded. Statistics are None when the
    column has no valid values.
    """
    values = chart_data(df, [column])[column].astype(float)
    stats = values.describe()  # count, mean, std, min, 25%, 50%, 75%, max
    def stat(name: str, min_count: int = 1) -> float | None:
        return float(stats[name]) if len(values) >= min_count else None

    return {
        "count": int(stats["count"]),
        "missing": int(len(df) - len(values)),
        "mean": stat("mean"),
        "median": stat("50%"),
        "std": stat("std", min_count=2),
        "min": stat("min"),
        "q1": stat("25%"),
        "q3": stat("75%"),
        "max": stat("max"),
    }


# ---------------------------------------------------------------------------
# Categorical features
# ---------------------------------------------------------------------------

def category_counts(df: pd.DataFrame, column: str, top_n: int = DEFAULT_TOP_N) -> tuple:
    """Frequency table of the ``top_n`` most common values (missing excluded).

    Returns (table with Value / Count / Percentage, number of other
    categories not shown, number of rows in those other categories).
    Percentages are of non-missing values.
    """
    counts = df[column].dropna().value_counts()
    total = counts.sum()
    top = counts.head(top_n)
    table = pd.DataFrame(
        {
            "Value": top.index.astype(str),
            "Count": top.to_numpy(),
            "Percentage": (top / total * 100).round(2).to_numpy() if total else [],
        }
    )
    return table, max(len(counts) - top_n, 0), int(counts.iloc[top_n:].sum())


def describe_categorical(df: pd.DataFrame, column: str) -> dict:
    """Unique count, most frequent value, its frequency and missing count."""
    values = df[column].dropna()
    counts = values.value_counts()
    return {
        "unique": int(len(counts)),
        "top": str(counts.index[0]) if len(counts) else None,
        "top_count": int(counts.iloc[0]) if len(counts) else 0,
        "top_pct": round(float(counts.iloc[0] / len(values) * 100), 2) if len(counts) else 0.0,
        "missing": int(df[column].isna().sum()),
    }


# ---------------------------------------------------------------------------
# Relationships
# ---------------------------------------------------------------------------

def variable_role(series: pd.Series) -> str:
    """'numeric', 'categorical', 'datetime' or 'other' for chart selection."""
    kind = column_kind(series)
    if kind == NUMERIC:
        return "numeric"
    if kind in (TEXT, CATEGORICAL, BOOLEAN):
        return "categorical"
    if kind == DATETIME:
        return "datetime"
    return "other"


def relationship_type(df: pd.DataFrame, x: str, y: str) -> str | None:
    """Which chart suits two variables, based on their roles.

    Returns 'numeric-numeric', 'categorical-numeric', 'categorical-categorical',
    'datetime-numeric', or None when the pair is not supported. Order does
    not matter: (numeric, categorical) is reported as 'categorical-numeric'.
    """
    roles = {variable_role(df[x]), variable_role(df[y])}
    if len(roles) == 1:
        role = roles.pop()
        return f"{role}-{role}" if role in ("numeric", "categorical") else None
    if roles == {"categorical", "numeric"}:
        return "categorical-numeric"
    if roles == {"datetime", "numeric"}:
        return "datetime-numeric"
    return None


def grouped_numeric_summary(df: pd.DataFrame, category: str, numeric: str) -> pd.DataFrame:
    """Count, mean, median, std, min and max of ``numeric`` for each
    category, sorted by count (largest groups first)."""
    data = chart_data(df, [category, numeric])
    grouped = data.groupby(category, observed=True)[numeric]
    summary = grouped.agg(["count", "mean", "median", "std", "min", "max"])
    summary = summary.sort_values("count", ascending=False, kind="stable")
    summary.index = summary.index.astype(str)
    summary.columns = ["Count", "Mean", "Median", "Std", "Min", "Max"]
    return summary


def contingency_table(df: pd.DataFrame, a: str, b: str, top_n: int = 10) -> pd.DataFrame:
    """Counts for each combination of two categorical columns, limited to
    the ``top_n`` most frequent categories of each."""
    data = chart_data(df, [a, b])
    data, _ = limit_categories(data, a, top_n)
    data, _ = limit_categories(data, b, top_n)
    return pd.crosstab(data[a].astype(str), data[b].astype(str))


# ---------------------------------------------------------------------------
# Correlations
# ---------------------------------------------------------------------------

def compute_correlations(df: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    """Correlation matrix of numeric columns (pairwise, missing values and
    infinities ignored). Empty if there are fewer than two numeric columns."""
    if method not in CORRELATION_METHODS:
        raise ValueError(f"method must be one of {CORRELATION_METHODS}")
    columns = get_numeric_columns(df)
    if len(columns) < 2:
        return pd.DataFrame()
    numeric = df[columns].astype(float).replace([np.inf, -np.inf], np.nan)
    return numeric.corr(method=method)


def strongest_correlations(corr: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Feature pairs ranked by absolute correlation.

    Uses only the upper triangle of the matrix, so self-correlations and
    mirrored duplicates (A-B vs B-A) are excluded. Undefined (NaN)
    correlations are skipped.
    """
    columns = ["Feature A", "Feature B", "Correlation"]
    if corr.empty:
        return pd.DataFrame(columns=columns)
    upper = np.triu(np.ones(corr.shape, dtype=bool), k=1)
    pairs = corr.where(upper).stack().dropna()
    pairs = pairs.reindex(pairs.abs().sort_values(ascending=False, kind="stable").index)
    table = pairs.head(top_n).reset_index()
    table.columns = columns
    table["Correlation"] = table["Correlation"].round(3)
    return table


# ---------------------------------------------------------------------------
# EDA snapshot
# ---------------------------------------------------------------------------

def eda_snapshot(df: pd.DataFrame) -> dict:
    """Directly computed facts about the dataset, kept structured so later
    steps (such as the AI module) can reuse them."""
    numeric = get_numeric_columns(df)
    categorical = get_categorical_columns(df)

    # Missing values and infinities are ignored column by column.
    values = df[numeric].astype(float).replace([np.inf, -np.inf], np.nan)
    spread = values.std().dropna()
    skew = values.skew().dropna()
    most_skewed = skew.abs().idxmax() if len(skew) else None

    pairs = strongest_correlations(compute_correlations(df), top_n=1)
    return {
        "rows": len(df),
        "counts": column_group_counts(df),
        "largest_std": (str(spread.idxmax()), float(spread.max())) if len(spread) else None,
        "most_skewed": (str(most_skewed), float(skew[most_skewed])) if most_skewed is not None else None,
        "categorical": {c: describe_categorical(df, c) for c in categorical},
        "strongest_correlation": (
            (str(pairs.iloc[0, 0]), str(pairs.iloc[0, 1]), float(pairs.iloc[0, 2]))
            if len(pairs) else None
        ),
    }


def snapshot_statements(snapshot: dict, max_categorical: int = 5) -> list:
    """Plain-language sentences built only from the computed snapshot."""
    counts = snapshot["counts"]
    statements = [
        f"The dataset has {snapshot['rows']:,} rows and {counts['total']} features: "
        f"{counts['numeric']} numeric, {counts['categorical']} categorical and "
        f"{counts['datetime']} datetime."
    ]
    if snapshot["largest_std"]:
        name, value = snapshot["largest_std"]
        statements.append(
            f"'{name}' has the largest standard deviation ({value:,.2f}). "
            "Columns use different units, so this compares raw spread only."
        )
    if snapshot["most_skewed"]:
        name, value = snapshot["most_skewed"]
        direction = "right (positive)" if value > 0 else "left (negative)"
        statements.append(
            f"'{name}' is the most skewed numeric feature (skewness {value:.2f}, {direction})."
        )
    categorical = snapshot["categorical"]
    regular = [(n, i) for n, i in categorical.items()
               if i["top"] is not None and i["unique"] <= SNAPSHOT_MAX_CATEGORIES]
    many = [(n, i) for n, i in categorical.items() if i["unique"] > SNAPSHOT_MAX_CATEGORIES]
    for name, info in regular[:max_categorical]:
        statements.append(
            f"'{name}' has {info['unique']} distinct values; the most frequent is "
            f"'{info['top']}' ({info['top_pct']:.1f}% of non-missing values)."
        )
    if len(regular) > max_categorical:
        statements.append(f"{len(regular) - max_categorical} more categorical feature(s) not listed.")
    if many:
        listed = ", ".join(f"'{n}' ({i['unique']})" for n, i in many)
        statements.append(
            f"High-cardinality text feature(s) with more than {SNAPSHOT_MAX_CATEGORIES} "
            f"distinct values: {listed}. These are often identifiers, dates or free text."
        )
    if snapshot["strongest_correlation"]:
        a, b, r = snapshot["strongest_correlation"]
        statements.append(
            f"The strongest absolute Pearson correlation is between '{a}' and '{b}' (r = {r:.2f})."
        )
    return statements
