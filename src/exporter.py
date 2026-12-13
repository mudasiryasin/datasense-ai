"""Export: downloadable files built in memory.

- CSV and Excel copies of the current working dataset,
- a Markdown analysis and cleaning report.

Everything is generated as bytes in memory for Streamlit download buttons;
nothing is written to disk and no external service is called. The report
contains aggregate statistics, column names, findings and cleaning
descriptions, never data rows.
"""

import io
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

from src import data_quality as dq
from src import eda, profiler

CLEANED_SHEET = "Cleaned Data"
HISTORY_SHEET = "Cleaning History"
NO_CLEANING_TEXT = "No cleaning operations have been applied."
NO_AI_TEXT = "No AI Insights report has been generated for the current dataset."
MAX_REPORT_ITEMS = 10  # cap for each list in the report


# ---------------------------------------------------------------------------
# File names and dataset files
# ---------------------------------------------------------------------------

def export_filename(original_name: str, suffix: str, extension: str) -> str:
    """'<original stem>_<suffix>.<extension>', e.g. customers_cleaned.csv."""
    stem = Path(original_name or "dataset").stem or "dataset"
    return f"{stem}_{suffix}.{extension}"


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """UTF-8 CSV without the index. Dates are written as text, such as
    2023-09-03 (or 2023-09-03 10:30:00 when a time is present)."""
    return df.to_csv(index=False).encode("utf-8")


def _excel_safe(df: pd.DataFrame) -> pd.DataFrame:
    """Excel cannot store timezone-aware datetimes; drop the timezone."""
    out = df.copy()
    for column in out.columns:
        if isinstance(out[column].dtype, pd.DatetimeTZDtype):
            out[column] = out[column].dt.tz_localize(None)
    return out


def history_table(history: list) -> pd.DataFrame:
    """Cleaning history as a Step / Operation table."""
    if not history:
        return pd.DataFrame({"Step": ["-"], "Operation": [NO_CLEANING_TEXT]})
    return pd.DataFrame({
        "Step": range(1, len(history) + 1),
        "Operation": [step["description"] for step in history],
    })


def dataframe_to_excel_bytes(df: pd.DataFrame, history: list) -> bytes:
    """.xlsx workbook with the 'Cleaned Data' and 'Cleaning History' sheets.
    Datetime columns are stored as real Excel dates."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        _excel_safe(df).to_excel(writer, sheet_name=CLEANED_SHEET, index=False)
        history_table(history).to_excel(writer, sheet_name=HISTORY_SHEET, index=False)
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------

def _bullets(items: list, empty: str, limit: int = MAX_REPORT_ITEMS) -> list:
    if not items:
        return [f"- {empty}"]
    lines = [f"- {item}" for item in items[:limit]]
    if len(items) > limit:
        lines.append(f"- … and {len(items) - limit} more")
    return lines


def _demote_headings(markdown: str) -> str:
    """Nest the AI report's headings under the report's own '## AI Insights'."""
    return re.sub(r"^(#{1,5}) ", lambda m: "#" + m.group(1) + " ", markdown, flags=re.MULTILINE)


def build_analysis_report(
    df: pd.DataFrame,
    filename: str,
    history: list,
    original_shape: tuple | None = None,
    ai_report: dict | None = None,
    generated_at: datetime | None = None,
) -> str:
    """Markdown report describing the CURRENT working dataset.

    ``history`` is the current cleaning history (undone steps are not in it).
    ``ai_report`` must only be passed if it belongs to the current dataset;
    it is included as written and is never regenerated here.
    """
    generated_at = generated_at or datetime.now()
    overview = profiler.dataset_overview(df)
    counts = eda.column_group_counts(df)
    quality = dq.generate_quality_summary(df)

    lines = [
        "# DataSense AI Analysis Report",
        "",
        "## Dataset",
        f"- **Filename:** {filename or '-'}",
        f"- **Generated:** {generated_at:%Y-%m-%d %H:%M}",
        f"- **Rows:** {overview['rows']:,}",
        f"- **Columns:** {overview['columns']:,}",
    ]
    if original_shape is not None:
        lines.append(f"- **Original upload:** {original_shape[0]:,} rows × {original_shape[1]:,} columns")
    lines.append(f"- **Cleaning operations applied:** {len(history)}")

    lines += [
        "",
        "## Current Dataset Overview",
        f"- Numeric columns: {counts['numeric']}",
        f"- Categorical columns: {counts['categorical']}",
        f"- Datetime columns: {counts['datetime']}",
        f"- Missing cells: {overview['missing_cells']:,}",
        f"- Duplicate rows: {overview['duplicate_rows']:,} ({overview['duplicate_pct']:.2f}%)",
        "",
        "| Column | Type | Missing % | Unique |",
        "|---|---|---|---|",
    ]
    profile = profiler.column_profile(df)
    for row in profile.head(50).to_dict("records"):
        lines.append(f"| {row['Column']} | {row['Kind']} ({row['Type']}) | "
                     f"{row['Missing %']:.2f}% | {row['Unique']:,} |")
    if len(profile) > 50:
        lines.append(f"\n… and {len(profile) - 50} more columns")

    lines += ["", "## Data Quality Summary", ""] + _quality_lines(quality)
    lines += ["", "## Exploratory Analysis Summary", ""] + _eda_lines(df)

    lines += ["", "## Cleaning History", ""]
    if history:
        lines += [f"{i}. {step['description']}" for i, step in enumerate(history, start=1)]
    else:
        lines.append(NO_CLEANING_TEXT)

    lines += ["", "## AI Insights", ""]
    if ai_report:
        lines += [
            f"_Generated by {ai_report.get('model', 'the configured model')} from the computed "
            "summary of the current dataset. Recommendations are advisory; review them with "
            "domain knowledge._",
            "",
            _demote_headings(ai_report["text"].strip()),
        ]
    else:
        lines.append(NO_AI_TEXT)

    lines += [
        "",
        "---",
        "_Statistics in this report were computed locally by DataSense AI. Potential outliers "
        "are statistical flags, and correlation measures association, not causation._",
        "",
    ]
    return "\n".join(lines)


def _quality_lines(quality: dict) -> list:
    severity = quality["totals"]["severity_counts"]
    lines = [
        "Findings by severity: " + ", ".join(f"{level} {count}" for level, count in severity.items()),
        "",
        "**Missing values**",
    ]
    lines += _bullets(
        [f"{r['Column']}: {r['Missing']} ({r['Missing %']:.2f}% of rows, {r['Severity']})"
         for r in quality["missing"].to_dict("records")],
        "No missing values.")
    dup = quality["duplicates"]
    lines += ["", "**Duplicate rows**",
              f"- {dup['count']} duplicate row(s) ({dup['pct']:.2f}%)" if dup["count"]
              else "- No duplicate rows."]
    lines += ["", "**Column issues**"]
    column_issues = (
        [f"Constant column: {r['Column']}" for r in quality["constant"].to_dict("records")]
        + [f"Near-constant column: {r['Column']} (one value is {r['Dominant %']:.2f}% of non-null values)"
           for r in quality["near_constant"].to_dict("records")]
        + [f"Possible identifier: {r['Column']} ({r['Unique %']:.2f}% unique; {r['Reason']})"
           for r in quality["identifiers"].to_dict("records")]
        + [f"Label variants in {r['Column']}: {r['Variants']}"
           for r in quality["categories"].to_dict("records")]
    )
    lines += _bullets(column_issues, "No constant, near-constant, identifier or label-variant issues.")
    lines += ["", "**Numeric issues**"]
    numeric_issues = (
        [f"Potential outliers in {r['Column']}: {r['Outliers']} value(s), {r['Outlier %']:.2f}% of "
         f"valid values, outside [{r['Lower Bound']:,.2f}, {r['Upper Bound']:,.2f}] (IQR rule)"
         for r in quality["outliers"].to_dict("records")]
        + [f"Infinite values in {r['Column']}: {r['Total']}"
           for r in quality["infinite"].to_dict("records")]
    )
    lines += _bullets(numeric_issues, "No potential outliers or infinite values.")
    return lines


def _eda_lines(df: pd.DataFrame) -> list:
    lines = _bullets(eda.snapshot_statements(eda.eda_snapshot(df)), "No summary available.")
    pairs = eda.strongest_correlations(eda.compute_correlations(df), top_n=5)
    if not pairs.empty:
        lines += ["", "**Strongest numeric correlations (Pearson)**"]
        lines += [f"- {r['Feature A']} – {r['Feature B']}: r = {r['Correlation']:.3f}"
                  for r in pairs.to_dict("records")]
    return lines


def report_to_bytes(report: str) -> bytes:
    return report.encode("utf-8")
