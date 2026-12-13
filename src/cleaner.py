"""Data cleaning operations.

Deterministic, user-selected cleaning steps. Every function returns a NEW
DataFrame and never modifies its input, so the caller can keep the previous
version for Undo. Previews call the same functions and compare the result
with the input, which guarantees the preview matches what Apply will do.

Nothing here is chosen automatically and no AI is involved: the user picks
each operation, column and strategy.

Operations that remove rows reset the index (0..n-1) so tables stay tidy.
"""

import numpy as np
import pandas as pd

from src import data_quality as dq
from src.profiler import CATEGORICAL, DATETIME, NUMERIC, TEXT, column_kind

# Missing-value strategies
MEDIAN, MEAN, MODE, CUSTOM, DROP = "median", "mean", "mode", "custom", "drop"
NUMERIC_STRATEGIES = (MEDIAN, MEAN, DROP)
CATEGORICAL_STRATEGIES = (MODE, CUSTOM, DROP)
DATETIME_STRATEGIES = (DROP,)

# Text formatting operations
TEXT_OPERATIONS = ("trim", "lower", "upper", "title", "trim_lower", "trim_upper", "trim_title")

# Type conversion targets
TO_NUMERIC, TO_DATETIME, TO_TEXT = "numeric", "datetime", "text"

# Outlier strategies
REMOVE_OUTLIERS, CAP_OUTLIERS = "remove", "cap"

# A numeric column "looks bounded" (like a 1-5 rating) when it has few
# whole-number values in a narrow range.
BOUNDED_MAX_DISTINCT = 11
BOUNDED_MAX_RANGE = 10


class CleaningError(Exception):
    """An operation was refused; the message is safe to show to the user."""


# ---------------------------------------------------------------------------
# Duplicates and missing values
# ---------------------------------------------------------------------------

def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate rows, keeping the first occurrence."""
    return df.drop_duplicates(keep="first").reset_index(drop=True)


def drop_missing_rows(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Drop rows where ``column`` is missing."""
    return df.dropna(subset=[column]).reset_index(drop=True)


def strategies_for(series: pd.Series) -> tuple:
    """Missing-value strategies offered for a column, based on its type."""
    kind = column_kind(series)
    if kind == NUMERIC:
        return NUMERIC_STRATEGIES
    if kind == DATETIME:
        return DATETIME_STRATEGIES
    return CATEGORICAL_STRATEGIES


def fill_value(series: pd.Series, strategy: str):
    """The value that median / mean / mode imputation would use.

    Median and mean ignore missing and infinite values. Mode picks the most
    frequent value; ties are resolved by taking the first in sorted order.
    Returns None if the column has no usable values.
    """
    if strategy in (MEDIAN, MEAN):
        values = pd.to_numeric(series, errors="coerce").astype(float)
        values = values[np.isfinite(values)]
        if values.empty:
            return None
        return float(values.median() if strategy == MEDIAN else values.mean())
    if strategy == MODE:
        modes = series.dropna().mode()
        return None if modes.empty else modes.iloc[0]
    raise ValueError(f"No computed fill value for strategy '{strategy}'.")


def fill_missing(df: pd.DataFrame, column: str, strategy: str, custom_value=None) -> pd.DataFrame:
    """Fill missing values in ``column`` (median, mean, mode or custom value).

    For ``strategy='drop'`` rows with a missing value are removed instead.
    """
    if strategy == DROP:
        return drop_missing_rows(df, column)
    if strategy not in strategies_for(df[column]):
        raise CleaningError(f"Strategy '{strategy}' is not available for column '{column}'.")

    if strategy == CUSTOM:
        if custom_value is None or str(custom_value).strip() == "":
            raise CleaningError("Enter a replacement value first.")
        value = custom_value
    else:
        value = fill_value(df[column], strategy)
        if value is None:
            raise CleaningError(f"'{column}' has no values to compute the {strategy} from.")

    out = df.copy()
    series = out[column]
    if isinstance(series.dtype, pd.CategoricalDtype) and value not in series.cat.categories:
        series = series.cat.add_categories([value])
    if pd.api.types.is_integer_dtype(series.dtype) and not float(value).is_integer():
        series = series.astype(float)  # a fractional mean cannot be stored as an integer
    out[column] = series.fillna(value)
    return out


# ---------------------------------------------------------------------------
# Text formatting
# ---------------------------------------------------------------------------

def _format_text(value: str, operation: str) -> str:
    if operation.startswith("trim"):
        value = value.strip()
    case = operation.removeprefix("trim").removeprefix("_")
    if case == "lower":
        return value.lower()
    if case == "upper":
        return value.upper()
    if case == "title":
        return value.title()
    return value


def standardize_text(df: pd.DataFrame, column: str, operation: str) -> pd.DataFrame:
    """Apply a formatting operation to the text values of ``column``.

    Operations: trim, lower, upper, title, or trim followed by a case change
    (trim_lower, trim_upper, trim_title). Only string values are changed;
    missing values and non-text values are left as they are. No semantic
    mapping (such as 'M' -> 'Male') is ever done.
    """
    if operation not in TEXT_OPERATIONS:
        raise ValueError(f"Unknown text operation '{operation}'.")
    if column_kind(df[column]) not in (TEXT, CATEGORICAL):
        raise CleaningError(f"'{column}' is not a text column.")
    out = df.copy()
    was_category = isinstance(out[column].dtype, pd.CategoricalDtype)
    values = out[column].astype(object) if was_category else out[column]
    formatted = values.map(lambda v: _format_text(v, operation) if isinstance(v, str) else v)
    out[column] = formatted.astype("category") if was_category else formatted
    return out


def text_change_examples(before: pd.Series, after: pd.Series, limit: int = 10) -> pd.DataFrame:
    """Distinct (before -> after) label changes with how many rows each affects.

    Values are shown in quotes so leading/trailing spaces are visible.
    """
    changed = before.notna() & (before.astype(object) != after.astype(object))
    pairs = pd.DataFrame({"Before": before[changed].astype(str), "After": after[changed].astype(str)})
    if pairs.empty:
        return pd.DataFrame(columns=["Before", "After", "Rows"])
    counts = pairs.value_counts().reset_index(name="Rows").head(limit)
    counts["Before"] = counts["Before"].map(lambda v: f"'{v}'")
    counts["After"] = counts["After"].map(lambda v: f"'{v}'")
    return counts


# ---------------------------------------------------------------------------
# Type conversion
# ---------------------------------------------------------------------------

def conversions_for(series: pd.Series) -> tuple:
    """Type conversions offered for a column."""
    kind = column_kind(series)
    if kind == TEXT:
        return (TO_NUMERIC, TO_DATETIME)
    if kind == NUMERIC:
        return (TO_TEXT,)
    return ()


def _converted(series: pd.Series, target: str) -> pd.Series:
    if target == TO_NUMERIC:
        return pd.to_numeric(series, errors="coerce")
    if target == TO_DATETIME:
        # The format is inferred from the values; anything that does not
        # match it becomes NaT and is reported as a failure, never guessed.
        return pd.to_datetime(series, errors="coerce")
    if target == TO_TEXT:
        values = series
        finite = values.dropna()
        if len(finite) and np.all(np.mod(finite.astype(float), 1) == 0):
            values = values.astype("Int64")  # show 3 rather than 3.0
        return values.astype(str).where(series.notna())
    raise ValueError(f"Unknown conversion target '{target}'.")


def conversion_preview(df: pd.DataFrame, column: str, target: str, max_examples: int = 5) -> dict:
    """How many non-missing values convert successfully, and examples of
    values that would fail. Does not modify ``df``."""
    series = df[column]
    result = _converted(series, target)
    failed = series.notna() & result.isna()
    return {
        "non_missing": int(series.notna().sum()),
        "converted": int((series.notna() & result.notna()).sum()),
        "failed": int(failed.sum()),
        "failed_examples": [str(v) for v in series[failed].unique()[:max_examples]],
    }


def convert_column_type(df: pd.DataFrame, column: str, target: str) -> pd.DataFrame:
    """Convert ``column`` to numeric, datetime or text.

    The conversion is refused (CleaningError) if any non-missing value
    cannot be converted, so no data is silently turned into missing values.
    """
    if target not in conversions_for(df[column]):
        raise CleaningError(f"Converting '{column}' to {target} is not supported.")
    preview = conversion_preview(df, column, target)
    if preview["failed"]:
        raise CleaningError(
            f"{preview['failed']} value(s) in '{column}' cannot be converted to {target}. "
            "Fix or remove them first; nothing was changed."
        )
    out = df.copy()
    out[column] = _converted(df[column], target)
    return out


# ---------------------------------------------------------------------------
# Potential outliers
# ---------------------------------------------------------------------------

def outlier_bounds(df: pd.DataFrame, column: str) -> tuple | None:
    """Current IQR (lower, upper) bounds for ``column`` from the Data Quality
    detector, or None if it flags no potential outliers there."""
    found = dq.detect_numeric_outliers(df[[column]])
    if found.empty:
        return None
    row = found.iloc[0]
    return float(row["Lower Bound"]), float(row["Upper Bound"])


def outlier_mask(df: pd.DataFrame, column: str, bounds: tuple) -> pd.Series:
    """True for finite values outside the bounds (missing values are False)."""
    values = pd.to_numeric(df[column], errors="coerce").astype(float)
    lower, upper = bounds
    return np.isfinite(values) & ((values < lower) | (values > upper))


def handle_outliers(df: pd.DataFrame, column: str, strategy: str) -> pd.DataFrame:
    """Remove rows with, or cap, values outside the current IQR bounds."""
    bounds = outlier_bounds(df, column)
    if bounds is None:
        raise CleaningError(f"No potential outliers are currently flagged in '{column}'.")
    if strategy == REMOVE_OUTLIERS:
        return df[~outlier_mask(df, column, bounds)].reset_index(drop=True)
    if strategy == CAP_OUTLIERS:
        out = df.copy()
        out[column] = out[column].clip(lower=bounds[0], upper=bounds[1])
        return out
    raise ValueError(f"Unknown outlier strategy '{strategy}'.")


def looks_bounded_scale(series: pd.Series) -> bool:
    """True for a numeric column of few whole numbers in a narrow range,
    such as a 1-5 rating, where IQR may flag valid endpoint values."""
    values = pd.to_numeric(series, errors="coerce").astype(float)
    values = values[np.isfinite(values)]
    if values.empty or not np.all(np.mod(values, 1) == 0):
        return False
    return (values.nunique() <= BOUNDED_MAX_DISTINCT
            and values.max() - values.min() <= BOUNDED_MAX_RANGE)


# ---------------------------------------------------------------------------
# Comparison helper for previews and history
# ---------------------------------------------------------------------------

def describe_change(before: pd.DataFrame, after: pd.DataFrame, column: str | None = None) -> dict:
    """Rows, missing values and (for a column) distinct values, before and after."""
    change = {
        "rows_before": len(before),
        "rows_after": len(after),
        "rows_removed": len(before) - len(after),
    }
    if column is not None:
        change.update(
            missing_before=int(before[column].isna().sum()),
            missing_after=int(after[column].isna().sum()),
            unique_before=int(before[column].nunique()),
            unique_after=int(after[column].nunique()),
        )
    return change
