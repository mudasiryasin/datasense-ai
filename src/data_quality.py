"""Data-quality checks.

Deterministic, read-only diagnostics built on pandas and NumPy. Every
function inspects a DataFrame and returns its findings; none of them modify
the data. ``generate_quality_summary`` runs all checks and also produces a
flat list of findings (check, column, severity, details) that later steps,
including the AI module, can interpret.

Thresholds
----------
The thresholds below are **project-level diagnostic choices** made for
DataSense AI. They are reasonable defaults for flagging things worth a
closer look, not universal statistical rules.
"""

import re

import numpy as np
import pandas as pd

from src.profiler import BOOLEAN, CATEGORICAL, NUMERIC, TEXT, column_kind

# --- Missing values / duplicates (percentage of rows) ----------------------
MODERATE_PCT = 5.0   # Low: > 0% and < 5%
HIGH_PCT = 20.0      # Moderate: 5% to < 20%; High: 20% or more

# --- Near-constant columns -------------------------------------------------
NEAR_CONSTANT_PCT = 95.0      # dominant value share of non-null values
MIN_NON_NULL = 20             # minimum non-null values for ratio-based checks

# --- Possible identifiers --------------------------------------------------
ID_UNIQUE_RATIO = 0.95        # unique / non-null, for the uniqueness rule
ID_NAME_MIN_UNIQUE_RATIO = 0.5  # a name match also needs this much uniqueness
ID_NAME_TOKENS = {"id", "code", "number", "no", "num", "key", "uuid"}

# --- Outliers (IQR method) -------------------------------------------------
IQR_MULTIPLIER = 1.5
MIN_VALID_FOR_IQR = 10        # minimum finite values needed for an IQR check

# --- Class balance ---------------------------------------------------------
MAX_TEXT_CLASSES = 20         # text/categorical targets with more are skipped
MAX_NUMERIC_CLASSES = 10      # numeric targets need this few distinct values
MINORITY_SHARE_OF_EQUAL = 0.4  # imbalance if smallest class < 40% of an equal
                               # share (= 20% for binary, 13.3% for 3 classes)

# --- Severity labels -------------------------------------------------------
HIGH, MODERATE, LOW, INFO = "High", "Moderate", "Low", "Informational"
SEVERITY_ORDER = [HIGH, MODERATE, LOW, INFO]

SEVERITY_GUIDE = {
    "Missing values": "Low < 5%, Moderate 5% to < 20%, High ≥ 20% of rows",
    "Duplicate rows": "Low < 5%, Moderate 5% to < 20%, High ≥ 20% of rows",
    "Infinite values": "High: most calculations cannot handle infinity",
    "Category inconsistency": "Moderate: variants split one category into several",
    "Potential outliers": "Low < 5%, Moderate ≥ 5% of valid values (outliers may be genuine)",
    "Class imbalance": "Moderate: smallest class below the imbalance threshold",
    "Constant column": "Low: a single value carries no information",
    "Near-constant column": "Informational: one value dominates",
    "Possible identifier": "Informational: usually excluded from analysis",
}


def percentage_severity(pct: float) -> str:
    """Map a percentage of affected rows to Low / Moderate / High."""
    if pct >= HIGH_PCT:
        return HIGH
    if pct >= MODERATE_PCT:
        return MODERATE
    return LOW


def _text_columns(df: pd.DataFrame) -> list:
    return [c for c in df.columns if column_kind(df[c]) in (TEXT, CATEGORICAL)]


def _numeric_columns(df: pd.DataFrame) -> list:
    """Numeric columns, excluding booleans."""
    return [c for c in df.columns if column_kind(df[c]) == NUMERIC]


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------

def analyze_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Columns with missing values: count, percentage and severity,
    sorted from highest to lowest percentage."""
    missing = df.isna().sum()
    missing = missing[missing > 0]
    pct = (missing / len(df) * 100).round(2)
    result = pd.DataFrame(
        {
            "Column": missing.index.astype(str),
            "Missing": missing.to_numpy(),
            "Missing %": pct.to_numpy(),
            "Severity": [percentage_severity(p) for p in pct],
        }
    )
    return result.sort_values("Missing %", ascending=False, kind="stable", ignore_index=True)


def analyze_duplicates(df: pd.DataFrame, preview_rows: int = 10) -> dict:
    """Duplicate-row count and percentage, plus a short preview.

    The preview shows every copy (including the first occurrence) of
    duplicated rows, limited to ``preview_rows`` rows.
    """
    is_duplicate = df.duplicated()
    count = int(is_duplicate.sum())
    pct = round(count / len(df) * 100, 2) if len(df) else 0.0
    preview = df[df.duplicated(keep=False)].head(preview_rows) if count else df.head(0)
    return {"count": count, "pct": pct, "preview": preview}


def detect_constant_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Columns with exactly one distinct non-null value."""
    records = []
    for column in df.columns:
        values = df[column].dropna()
        if len(values) and values.nunique() == 1:
            records.append({"Column": str(column), "Constant Value": str(values.iloc[0])})
    return pd.DataFrame(records, columns=["Column", "Constant Value"])


def detect_near_constant_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Columns where one value makes up at least NEAR_CONSTANT_PCT % of the
    non-null values, without being fully constant.

    Only columns with at least MIN_NON_NULL non-null values are checked.
    """
    records = []
    for column in df.columns:
        values = df[column].dropna()
        if len(values) < MIN_NON_NULL:
            continue
        counts = values.value_counts()
        if len(counts) < 2:
            continue  # constant: reported by detect_constant_columns
        share = counts.iloc[0] / len(values) * 100
        if share >= NEAR_CONSTANT_PCT:
            records.append(
                {
                    "Column": str(column),
                    "Dominant Value": str(counts.index[0]),
                    "Dominant %": round(share, 2),
                }
            )
    return pd.DataFrame(records, columns=["Column", "Dominant Value", "Dominant %"])


def _name_tokens(name: str) -> set:
    """Split a column name into lower-case words: 'CustomerID' -> {customer, id}."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name))
    return {token.lower() for token in re.split(r"[^A-Za-z0-9]+", spaced) if token}


def _looks_like_dates(values: pd.Series) -> bool:
    """True if nearly all text values parse as dates (e.g. '2024-01-31')."""
    sample = values.astype(str).head(200)
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return parsed.notna().mean() >= 0.9


def detect_possible_identifiers(df: pd.DataFrame) -> pd.DataFrame:
    """Columns that may be identifiers. These are hints, not conclusions.

    A column is flagged when, with at least MIN_NON_NULL non-null values:
    - its name contains an ID-like word (id, code, number, no, ...) and at
      least ID_NAME_MIN_UNIQUE_RATIO of its values are unique, or
    - it is a text or integer column whose values are at least
      ID_UNIQUE_RATIO unique.
    Decimal (float), boolean and date-like columns are not flagged by
    uniqueness alone, because continuous measurements and dates are
    naturally highly unique.
    """
    records = []
    for column in df.columns:
        values = df[column].dropna()
        if len(values) < MIN_NON_NULL:
            continue
        ratio = values.nunique() / len(values)
        kind = column_kind(df[column])

        name_match = bool(_name_tokens(column) & ID_NAME_TOKENS)
        id_like_type = (kind == TEXT and not _looks_like_dates(values)) or (
            kind == NUMERIC and pd.api.types.is_integer_dtype(df[column].dtype)
        )

        reasons = []
        if name_match and ratio >= ID_NAME_MIN_UNIQUE_RATIO:
            reasons.append("ID-like column name")
        if id_like_type and ratio >= ID_UNIQUE_RATIO:
            reasons.append(f"{ratio:.0%} of values are unique")
        if reasons:
            records.append(
                {
                    "Column": str(column),
                    "Unique %": round(ratio * 100, 2),
                    "Reason": "; ".join(reasons),
                }
            )
    return pd.DataFrame(records, columns=["Column", "Unique %", "Reason"])


def detect_category_inconsistencies(df: pd.DataFrame) -> pd.DataFrame:
    """Text labels that differ only by letter case or surrounding spaces.

    Labels are normalised with strip() and casefold(). When several original
    labels share one normalised form they are reported as possible variants,
    e.g. 'Male', 'male', ' Male' -> 'male'. Nothing is merged or replaced, and
    no fuzzy or semantic matching (such as 'USA' vs 'United States') is done.
    """
    records = []
    for column in _text_columns(df):
        counts = df[column].dropna().astype(str).value_counts()
        normalized = counts.index.str.strip().str.casefold()
        for norm_value, group in counts.groupby(normalized, sort=False):
            if len(group) > 1:
                variants = ", ".join(f"'{label}' ({n})" for label, n in group.items())
                records.append(
                    {
                        "Column": str(column),
                        "Normalized": norm_value,
                        "Variants": variants,
                        "Rows Affected": int(group.sum()),
                    }
                )
    return pd.DataFrame(records, columns=["Column", "Normalized", "Variants", "Rows Affected"])


def detect_numeric_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Potential outliers in numeric columns using the IQR method.

    IQR = Q3 - Q1; values below Q1 - 1.5 x IQR or above Q3 + 1.5 x IQR are
    flagged. Missing and infinite values are ignored. Columns with fewer than
    MIN_VALID_FOR_IQR finite values, or with IQR = 0, are skipped because the
    bounds would not be meaningful. Flagged values are not necessarily errors.
    """
    records = []
    for column in _numeric_columns(df):
        values = pd.to_numeric(df[column], errors="coerce").astype(float)
        values = values[np.isfinite(values)]
        if len(values) < MIN_VALID_FOR_IQR:
            continue
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr == 0:
            continue
        lower, upper = q1 - IQR_MULTIPLIER * iqr, q3 + IQR_MULTIPLIER * iqr
        outliers = values[(values < lower) | (values > upper)]
        if outliers.empty:
            continue
        records.append(
            {
                "Column": str(column),
                "Outliers": len(outliers),
                "Outlier %": round(len(outliers) / len(values) * 100, 2),
                "Lower Bound": lower,
                "Upper Bound": upper,
                "Min Outlier": outliers.min(),
                "Max Outlier": outliers.max(),
            }
        )
    columns = ["Column", "Outliers", "Outlier %", "Lower Bound", "Upper Bound",
               "Min Outlier", "Max Outlier"]
    return pd.DataFrame(records, columns=columns)


def detect_infinite_values(df: pd.DataFrame) -> pd.DataFrame:
    """Counts of +inf and -inf in floating-point columns."""
    records = []
    for column in df.columns:
        if not pd.api.types.is_float_dtype(df[column].dtype):
            continue  # only float columns can hold infinity
        values = df[column].to_numpy(dtype=float, na_value=np.nan)
        positive, negative = int(np.isposinf(values).sum()), int(np.isneginf(values).sum())
        if positive or negative:
            records.append(
                {"Column": str(column), "+inf": positive, "-inf": negative,
                 "Total": positive + negative}
            )
    return pd.DataFrame(records, columns=["Column", "+inf", "-inf", "Total"])


def analyze_class_balance(df: pd.DataFrame, target_column: str) -> dict:
    """Class frequencies for a user-selected target column.

    The target is treated as a classification target only when it is
    boolean, text/categorical with at most MAX_TEXT_CLASSES classes, or
    numeric with at most MAX_NUMERIC_CLASSES distinct values. With k classes,
    a potential imbalance is flagged when the smallest class holds less than
    MINORITY_SHARE_OF_EQUAL x (100 / k) percent of the valid observations:
    20% for a binary target, 13.3% for three classes, 10% for four.

    Returns a dict with keys: applicable, reason, table, n_classes,
    minority_pct, threshold_pct, imbalanced, missing.
    """
    series = df[target_column]
    values = series.dropna()
    result = {
        "applicable": False, "reason": "", "table": pd.DataFrame(), "n_classes": 0,
        "minority_pct": None, "threshold_pct": None, "imbalanced": False,
        "missing": int(series.isna().sum()),
    }

    n_classes = values.nunique()
    kind = column_kind(series)
    if n_classes < 2:
        result["reason"] = "The target has fewer than two distinct values."
        return result
    if kind == NUMERIC and n_classes > MAX_NUMERIC_CLASSES:
        result["reason"] = (
            f"This numeric column has {n_classes} distinct values (more than "
            f"{MAX_NUMERIC_CLASSES}), so it looks like a continuous/regression "
            "target. Class-balance analysis is not applicable."
        )
        return result
    if kind in (TEXT, CATEGORICAL) and n_classes > MAX_TEXT_CLASSES:
        result["reason"] = (
            f"This column has {n_classes} distinct values (more than "
            f"{MAX_TEXT_CLASSES}), so it does not look like a class label. "
            "Class-balance analysis is not applicable."
        )
        return result
    if kind not in (NUMERIC, TEXT, CATEGORICAL, BOOLEAN):
        result["reason"] = "Class-balance analysis is not applicable to this column type."
        return result

    counts = values.value_counts()
    pct = (counts / len(values) * 100).round(2)
    threshold = round(MINORITY_SHARE_OF_EQUAL * 100 / n_classes, 2)
    result.update(
        applicable=True,
        table=pd.DataFrame(
            {"Class": counts.index.astype(str), "Count": counts.to_numpy(),
             "Percentage": pct.to_numpy()}
        ),
        n_classes=int(n_classes),
        minority_pct=float(pct.min()),
        threshold_pct=threshold,
        imbalanced=bool(pct.min() < threshold),
    )
    return result


# ---------------------------------------------------------------------------
# Combined summary
# ---------------------------------------------------------------------------

def _finding(check: str, column: str, severity: str, details: str) -> dict:
    return {"Check": check, "Column": column, "Severity": severity, "Details": details}


def build_findings(results: dict) -> pd.DataFrame:
    """Turn individual check results into one flat findings table,
    ordered by severity."""
    def records(key: str) -> list:
        return results[key].to_dict("records")

    findings = []
    for row in records("missing"):
        findings.append(_finding("Missing values", row["Column"], row["Severity"],
                                 f"{row['Missing']} missing ({row['Missing %']:.2f}%)"))

    duplicates = results["duplicates"]
    if duplicates["count"]:
        findings.append(_finding("Duplicate rows", "(all columns)",
                                 percentage_severity(duplicates["pct"]),
                                 f"{duplicates['count']} duplicate row(s) ({duplicates['pct']:.2f}%)"))

    for row in records("infinite"):
        findings.append(_finding("Infinite values", row["Column"], HIGH,
                                 f"{row['Total']} infinite value(s)"))
    for row in records("categories"):
        findings.append(_finding("Category inconsistency", row["Column"], MODERATE,
                                 f"Variants of '{row['Normalized']}': {row['Variants']}"))
    for row in records("outliers"):
        severity = MODERATE if row["Outlier %"] >= MODERATE_PCT else LOW
        findings.append(_finding("Potential outliers", row["Column"], severity,
                                 f"{row['Outliers']} value(s) ({row['Outlier %']:.2f}%) outside "
                                 f"[{row['Lower Bound']:,.2f}, {row['Upper Bound']:,.2f}]"))

    balance = results["class_balance"]
    if balance and balance["imbalanced"]:
        findings.append(_finding("Class imbalance", results["target_column"], MODERATE,
                                 f"Smallest class is {balance['minority_pct']:.2f}% "
                                 f"(threshold {balance['threshold_pct']:.2f}%)"))

    for row in records("constant"):
        findings.append(_finding("Constant column", row["Column"], LOW,
                                 f"Only value: '{row['Constant Value']}'. Potentially uninformative"))
    for row in records("near_constant"):
        findings.append(_finding("Near-constant column", row["Column"], INFO,
                                 f"'{row['Dominant Value']}' is {row['Dominant %']:.2f}% "
                                 "of non-null values"))
    for row in records("identifiers"):
        findings.append(_finding("Possible identifier", row["Column"], INFO, row["Reason"]))

    table = pd.DataFrame(findings, columns=["Check", "Column", "Severity", "Details"])
    order = {level: i for i, level in enumerate(SEVERITY_ORDER)}
    return table.sort_values("Severity", key=lambda s: s.map(order), kind="stable",
                             ignore_index=True)


def generate_quality_summary(df: pd.DataFrame, target_column: str | None = None) -> dict:
    """Run every check and return all results plus summary counts.

    Keys: missing, duplicates, constant, near_constant, identifiers,
    categories, outliers, infinite, class_balance (None without a target),
    target_column, findings, and totals (missing_cells, duplicate_rows,
    outlier_values, columns_flagged, severity_counts).
    """
    results = {
        "missing": analyze_missing_values(df),
        "duplicates": analyze_duplicates(df),
        "constant": detect_constant_columns(df),
        "near_constant": detect_near_constant_columns(df),
        "identifiers": detect_possible_identifiers(df),
        "categories": detect_category_inconsistencies(df),
        "outliers": detect_numeric_outliers(df),
        "infinite": detect_infinite_values(df),
        "class_balance": analyze_class_balance(df, target_column) if target_column else None,
        "target_column": target_column,
    }
    findings = build_findings(results)
    results["findings"] = findings

    column_findings = findings[findings["Column"] != "(all columns)"]
    results["totals"] = {
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": results["duplicates"]["count"],
        "outlier_values": int(results["outliers"]["Outliers"].sum()),
        "columns_flagged": int(column_findings["Column"].nunique()),
        "severity_counts": {
            level: int((findings["Severity"] == level).sum()) for level in SEVERITY_ORDER
        },
    }
    return results
