"""Tests for src.exporter (files are built in memory only)."""

import io
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import cleaner, exporter

SAMPLE_CSV = Path(__file__).resolve().parent.parent / "sample_data" / "sample_customers.csv"


@pytest.fixture
def sample() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_CSV)


@pytest.fixture
def cleaned(sample) -> tuple:
    """Sample after the demo cleaning steps, with its history."""
    steps = [
        (cleaner.remove_duplicates, (), "Removed duplicate rows: 80 → 79 rows"),
        (cleaner.fill_missing, ("annual_income", cleaner.MEDIAN), "Median imputation for annual_income"),
        (cleaner.convert_column_type, ("signup_date", cleaner.TO_DATETIME), "Converted signup_date"),
    ]
    df, history = sample, []
    for function, args, description in steps:
        history.append({"description": description, "previous": df})
        df = function(df, *args)
    return df, history


def test_export_filename():
    assert exporter.export_filename("customers.csv", "cleaned", "csv") == "customers_cleaned.csv"
    assert exporter.export_filename("Sales 2024.xlsx", "analysis_report", "md") == "Sales 2024_analysis_report.md"
    assert exporter.export_filename("", "cleaned", "csv") == "dataset_cleaned.csv"


# --- CSV -------------------------------------------------------------------

def test_csv_round_trip_without_index(cleaned):
    df, _ = cleaned
    data = exporter.dataframe_to_csv_bytes(df)
    back = pd.read_csv(io.BytesIO(data))
    assert back.shape == df.shape == (79, 9)
    assert list(back.columns) == list(df.columns)  # no extra index column
    assert data.decode("utf-8").splitlines()[0].startswith("customer_id,")


def test_csv_dates_are_readable_text(cleaned):
    df, _ = cleaned
    text = exporter.dataframe_to_csv_bytes(df).decode("utf-8")
    assert "2023-11-01" in text  # signup_date written as a date, not a number
    back = pd.read_csv(io.BytesIO(text.encode()), parse_dates=["signup_date"])
    assert back["signup_date"].equals(df["signup_date"].astype(back["signup_date"].dtype))


# --- Excel -----------------------------------------------------------------

def test_excel_sheets_and_data(cleaned):
    df, history = cleaned
    sheets = pd.read_excel(io.BytesIO(exporter.dataframe_to_excel_bytes(df, history)), sheet_name=None)
    assert list(sheets) == [exporter.CLEANED_SHEET, exporter.HISTORY_SHEET]
    data = sheets[exporter.CLEANED_SHEET]
    assert data.shape == (79, 9)
    assert pd.api.types.is_datetime64_any_dtype(data["signup_date"])  # real Excel dates
    assert data["annual_income"].isna().sum() == 0
    log = sheets[exporter.HISTORY_SHEET]
    assert log["Step"].tolist() == [1, 2, 3]
    assert log["Operation"].iloc[0] == "Removed duplicate rows: 80 → 79 rows"


def test_excel_without_history(sample):
    sheets = pd.read_excel(io.BytesIO(exporter.dataframe_to_excel_bytes(sample, [])), sheet_name=None)
    assert sheets[exporter.CLEANED_SHEET].shape == (80, 9)
    assert sheets[exporter.HISTORY_SHEET]["Operation"].tolist() == [exporter.NO_CLEANING_TEXT]


def test_excel_handles_timezone_aware_dates():
    df = pd.DataFrame({"t": pd.to_datetime(["2024-01-01T10:00:00+05:00"])})
    back = pd.read_excel(io.BytesIO(exporter.dataframe_to_excel_bytes(df, [])))
    assert back.loc[0, "t"] == pd.Timestamp("2024-01-01 10:00")


# --- Report ----------------------------------------------------------------

HEADINGS = ["# DataSense AI Analysis Report", "## Dataset", "## Current Dataset Overview",
            "## Data Quality Summary", "## Exploratory Analysis Summary", "## Cleaning History",
            "## AI Insights"]


def test_report_headings_and_dimensions(cleaned):
    df, history = cleaned
    report = exporter.build_analysis_report(df, "sample_customers.csv", history, original_shape=(80, 9),
                                            generated_at=datetime(2026, 12, 14, 9, 30))
    positions = [report.index(h) for h in HEADINGS]
    assert positions == sorted(positions)
    assert "**Generated:** 2026-12-14 09:30" in report
    assert "**Rows:** 79" in report and "**Columns:** 9" in report
    assert "**Original upload:** 80 rows × 9 columns" in report
    assert "Datetime columns: 1" in report


def test_report_quality_and_eda_content(sample):
    report = exporter.build_analysis_report(sample, "s.csv", [])
    assert "annual_income: 4 (5.00% of rows, Moderate)" in report
    assert "1 duplicate row(s) (1.25%)" in report
    assert "Possible identifier: customer_id" in report
    assert "Label variants in gender" in report
    assert "Potential outliers in satisfaction_score: 11 value(s)" in report
    assert "annual_income – total_purchases: r = 0.620" in report
    assert "most skewed numeric feature" in report


def test_report_cleaning_history(cleaned, sample):
    df, history = cleaned
    report = exporter.build_analysis_report(df, "s.csv", history)
    assert "1. Removed duplicate rows: 80 → 79 rows" in report
    assert "3. Converted signup_date" in report
    # After Undo the history is shorter, and the report only lists what remains.
    shorter = exporter.build_analysis_report(df, "s.csv", history[:1])
    assert "2. Median imputation" not in shorter
    assert exporter.NO_CLEANING_TEXT in exporter.build_analysis_report(sample, "s.csv", [])


def test_report_ai_section(sample):
    ai = {"text": "## Dataset Overview\nCurrent findings.", "model": "openai/gpt-oss-20b"}
    with_ai = exporter.build_analysis_report(sample, "s.csv", [], ai_report=ai)
    assert "### Dataset Overview" in with_ai  # nested under ## AI Insights
    assert "Current findings." in with_ai
    assert "openai/gpt-oss-20b" in with_ai
    without = exporter.build_analysis_report(sample, "s.csv", [], ai_report=None)
    assert exporter.NO_AI_TEXT in without


def test_report_contains_no_rows(sample):
    report = exporter.build_analysis_report(sample, "s.csv", [])
    for column in ["customer_id", "signup_date"]:
        values = set(sample[column].dropna().astype(str))
        assert not any(value in report for value in values), column
    row = ",".join(sample.iloc[0].astype(str))
    assert row not in report


def test_report_handles_minimal_dataset():
    df = pd.DataFrame({"t": ["a", "b", None]})
    report = exporter.build_analysis_report(df, "tiny.csv", [])
    assert "No potential outliers or infinite values." in report
    assert all(h in report for h in HEADINGS)
    assert exporter.report_to_bytes(report).decode("utf-8") == report


def test_report_with_infinite_values():
    df = pd.DataFrame({"v": [1.0, np.inf, 3.0]})
    assert "Infinite values in v: 1" in exporter.build_analysis_report(df, "x.csv", [])
