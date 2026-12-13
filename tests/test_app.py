"""Streamlit interface tests using Streamlit's AppTest.

AppTest cannot simulate a browser file upload, so these tests place a loaded
dataset directly into session state, as a successful upload would.
"""

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import cleaner

ROOT = Path(__file__).resolve().parent.parent
APP_FILE = str(ROOT / "app.py")
SAMPLE_CSV = ROOT / "sample_data" / "sample_customers.csv"

PAGES = [
    "Home", "Upload & Overview", "Data Quality", "Exploratory Analysis",
    "AI Insights", "Data Cleaning", "Export",
]


def open_page(page: str, dataset: pd.DataFrame | None = None) -> AppTest:
    at = AppTest.from_file(APP_FILE, default_timeout=30)
    if dataset is not None:
        at.session_state["dataset"] = dataset
        at.session_state["filename"] = SAMPLE_CSV.name
        at.session_state["file_info"] = {"type": "CSV", "size_bytes": SAMPLE_CSV.stat().st_size}
    at.run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception
    return at


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders(page):
    open_page(page)


def test_upload_page_empty_state():
    at = open_page("Upload & Overview")
    assert any("Upload a CSV or Excel dataset to begin" in i.value for i in at.info)
    assert not at.error
    assert len(at.metric) == 0


def test_upload_page_with_dataset():
    df = pd.read_csv(SAMPLE_CSV)
    at = open_page("Upload & Overview", df)

    assert "loaded successfully" in at.success[0].value
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Rows"] == "80"
    assert metrics["Columns"] == "9"
    assert metrics["Missing Values"] == "12"
    assert metrics["Duplicate Rows"] == "1"

    # Preview (10 rows), column profile, numeric + text stats, missing summary.
    tables = at.dataframe
    assert len(tables[0].value) == 10
    assert len(tables[1].value) == 9
    assert len(tables) == 5

    tab_labels = [t.label for t in at.tabs]
    for label in ["Column Profile", "Summary Statistics",
                  "Missing Values & Duplicates", "File Information"]:
        assert label in tab_labels


def test_data_quality_empty_state():
    at = open_page("Data Quality")
    assert any("before running data-quality analysis" in i.value for i in at.info)
    assert not at.error
    assert len(at.metric) == 0


def test_data_quality_with_dataset():
    at = open_page("Data Quality", pd.read_csv(SAMPLE_CSV))

    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Missing Cells"] == "12"
    assert metrics["Duplicate Rows"] == "1"
    assert int(metrics["Potential Outliers"]) > 0
    assert int(metrics["Columns Flagged"]) > 0

    tab_labels = [t.label for t in at.tabs]
    for label in ["Overview", "Missing Values", "Duplicate Rows", "Column Issues",
                  "Numerical Issues", "Class Balance"]:
        assert label in tab_labels
    assert len(at.dataframe) >= 5  # findings + several issue tables


@pytest.mark.parametrize("target", ["membership_tier", "annual_income", "customer_id"])
def test_data_quality_target_selector(target):
    at = open_page("Data Quality", pd.read_csv(SAMPLE_CSV))
    at.selectbox(key="dq_target").set_value(target).run()
    assert not at.exception
    if target == "membership_tier":  # Gold is 10% of rows: flagged
        assert any("Potential class imbalance" in w.value for w in at.warning)
    else:
        assert any("not applicable" in i.value for i in at.info)


def test_data_quality_returns_to_empty_state_after_removal():
    at = open_page("Data Quality", pd.read_csv(SAMPLE_CSV))
    at.sidebar.radio[0].set_value("Upload & Overview").run()
    at.button[0].click().run()  # "Remove dataset"
    at.sidebar.radio[0].set_value("Data Quality").run()
    assert "dataset" not in at.session_state
    assert any("before running data-quality analysis" in i.value for i in at.info)


def test_eda_empty_state():
    at = open_page("Exploratory Analysis")
    assert any("before starting exploratory analysis" in i.value for i in at.info)
    assert len(at.get("plotly_chart")) == 0


def test_eda_with_dataset():
    at = open_page("Exploratory Analysis", pd.read_csv(SAMPLE_CSV))
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Numeric Columns"] == "4"
    assert metrics["Categorical Columns"] == "5"
    assert metrics["Total Features"] == "9"

    tab_labels = [t.label for t in at.tabs]
    for label in ["EDA Snapshot", "Numeric Distributions", "Categorical Distributions",
                  "Relationships", "Correlations"]:
        assert label in tab_labels

    # All tabs render: histogram, box, category bar, relationship chart, heatmap.
    assert len(at.get("plotly_chart")) == 5
    # The categorical tab opens on a low-cardinality column, not customer_id.
    assert at.selectbox(key="eda_categorical").value == "gender"
    assert not any("possible identifier" in w.value for w in at.warning)
    assert metrics["Median"] and metrics["Most Frequent"]
    assert any("association, not causation" in i.value for i in at.info)


@pytest.mark.parametrize("x, y", [
    ("age", "annual_income"),        # scatter
    ("membership_tier", "age"),      # box by category
    ("gender", "membership_tier"),   # grouped bars
    ("customer_id", "age"),          # high-cardinality category
    ("age", "age"),                  # same column
])
def test_eda_relationship_combinations(x, y):
    at = open_page("Exploratory Analysis", pd.read_csv(SAMPLE_CSV))
    at.selectbox(key="eda_rel_x").set_value(x).run()
    at.selectbox(key="eda_rel_y").set_value(y).run()
    assert not at.exception


def test_eda_controls_do_not_crash():
    at = open_page("Exploratory Analysis", pd.read_csv(SAMPLE_CSV))
    at.selectbox(key="eda_numeric").set_value("satisfaction_score").run()
    at.slider(key="eda_bins").set_value(10).run()
    at.selectbox(key="eda_categorical").set_value("customer_id").run()
    assert any("possible identifier" in w.value for w in at.warning)
    at.selectbox(key="eda_top_n").set_value(5).run()
    at.radio(key="eda_corr_method").set_value("Spearman").run()
    assert not at.exception


def test_eda_with_insufficient_data():
    text_only = pd.DataFrame({"name": ["a", "b", "c"]})
    at = open_page("Exploratory Analysis", text_only)
    assert not at.exception
    messages = [i.value for i in at.info]
    assert any("no numeric columns" in m for m in messages)
    assert any("At least two numeric columns are required" in m for m in messages)


def test_ai_insights_empty_state():
    at = open_page("AI Insights")
    assert any("before generating AI insights" in i.value for i in at.info)
    assert len(at.button) == 0


def test_ai_insights_without_api_key():
    at = open_page("AI Insights", pd.read_csv(SAMPLE_CSV))
    assert any("requires a Groq API key" in w.value for w in at.warning)
    assert len(at.button) == 0                 # nothing to click, no API call
    assert len(at.expander) == 1               # context preview still available


def test_ai_insights_generate_with_mocked_api(fake_groq):
    at = open_page("AI Insights", pd.read_csv(SAMPLE_CSV))
    assert len(fake_groq.calls) == 0           # no call until the button is pressed
    at.button(key="ai_generate").click().run()
    assert not at.exception
    assert len(fake_groq.calls) == 1
    assert any("Mocked insight text" in m.value for m in at.markdown)
    assert at.button(key="ai_generate").label == "Regenerate Insights"

    # The result survives reruns and navigation without new API calls.
    at.sidebar.radio[0].set_value("Exploratory Analysis").run()
    at.sidebar.radio[0].set_value("AI Insights").run()
    assert any("Mocked insight text" in m.value for m in at.markdown)
    assert len(fake_groq.calls) == 1

    # Regenerate makes exactly one new call.
    at.button(key="ai_generate").click().run()
    assert len(fake_groq.calls) == 2


def test_ai_insights_cleared_when_dataset_removed(fake_groq):
    at = open_page("AI Insights", pd.read_csv(SAMPLE_CSV))
    at.button(key="ai_generate").click().run()
    assert "ai_insights" in at.session_state
    at.sidebar.radio[0].set_value("Upload & Overview").run()
    at.button[0].click().run()                 # Remove dataset
    assert "ai_insights" not in at.session_state


def test_ai_insights_not_shown_for_replaced_dataset(fake_groq):
    at = open_page("AI Insights", pd.read_csv(SAMPLE_CSV))
    at.button(key="ai_generate").click().run()
    at.session_state["dataset"] = pd.read_csv(SAMPLE_CSV).head(40)  # a different dataset
    at.run()
    assert not any("Mocked insight text" in m.value for m in at.markdown)
    assert at.button(key="ai_generate").label == "Generate AI Insights"


def test_ai_insights_api_error_is_shown(fake_groq):
    import groq
    import httpx

    request = httpx.Request("POST", "https://api.groq.test")
    fake_groq.error = groq.RateLimitError(
        "limit", response=httpx.Response(429, request=request), body=None)
    at = open_page("AI Insights", pd.read_csv(SAMPLE_CSV))
    at.button(key="ai_generate").click().run()
    assert not at.exception
    assert any("rate limit" in e.value for e in at.error)
    assert "ai_insights" not in at.session_state


def cleaning_page() -> AppTest:
    return open_page("Data Cleaning", pd.read_csv(SAMPLE_CSV))


def rows_metric(at: AppTest) -> str:
    return {m.label: m.value for m in at.metric}["Rows"]


def test_cleaning_empty_state():
    at = open_page("Data Cleaning")
    assert any("before cleaning data" in i.value for i in at.info)
    assert len(at.button) == 0


def test_cleaning_page_metrics_and_sections():
    at = cleaning_page()
    metrics = {m.label: m.value for m in at.metric}
    assert metrics == {"Rows": "80", "Columns": "9", "Missing Cells": "12", "Duplicate Rows": "1"}
    assert any("Original dataset: **80 rows**" in m.value for m in at.markdown)
    for label in ["Missing Values", "Duplicate Rows", "Category Formatting", "Data Types",
                  "Potential Outliers"]:
        assert label in [t.label for t in at.tabs]
    assert at.button(key="clean_undo").disabled


def test_preview_does_not_change_data():
    at = cleaning_page()
    at.selectbox(key="clean_missing_col").set_value("annual_income").run()
    at.radio(key="clean_missing_strategy_annual_income").set_value(cleaner.DROP).run()
    at.selectbox(key="clean_cat_col").set_value("city").run()
    assert at.session_state["dataset"].equals(pd.read_csv(SAMPLE_CSV))
    assert at.session_state["cleaning_history"] == []


def test_remove_duplicates_and_undo():
    at = cleaning_page()
    at.button(key="clean_apply_duplicates").click().run()
    assert rows_metric(at) == "79"
    assert any("Removed duplicate rows: 80 → 79 rows" in m.value for m in at.markdown)
    assert len(at.session_state["original_dataset"]) == 80

    at.button(key="clean_undo").click().run()
    assert rows_metric(at) == "80"
    assert at.session_state["cleaning_history"] == []


def test_median_imputation_category_and_datetime_steps():
    at = cleaning_page()
    at.selectbox(key="clean_missing_col").set_value("annual_income").run()
    assert any("Current median: **825,500.00**" in m.value for m in at.markdown)
    at.button(key="clean_apply_missing").click().run()
    assert at.session_state["dataset"]["annual_income"].isna().sum() == 0

    at.selectbox(key="clean_cat_col").set_value("gender").run()
    at.button(key="clean_apply_category").click().run()  # default: trim + Title Case
    assert set(at.session_state["dataset"]["gender"]) == {"Male", "Female"}

    at.selectbox(key="clean_type_col").set_value("signup_date").run()
    at.radio(key="clean_type_target_signup_date").set_value(cleaner.TO_DATETIME).run()
    at.button(key="clean_apply_type").click().run()
    assert pd.api.types.is_datetime64_any_dtype(at.session_state["dataset"]["signup_date"])
    assert len(at.session_state["cleaning_history"]) == 3
    assert len(at.session_state["original_dataset"]) == 80
    assert at.session_state["original_dataset"]["annual_income"].isna().sum() == 4


def test_invalid_numeric_conversion_is_blocked():
    at = cleaning_page()
    at.selectbox(key="clean_type_col").set_value("signup_date").run()  # default: Text → Numeric
    assert any("cannot be converted" in w.value for w in at.warning)
    assert at.button(key="clean_apply_type").disabled


def test_outlier_caution_for_bounded_scale():
    at = cleaning_page()
    at.selectbox(key="clean_outlier_col").set_value("satisfaction_score").run()
    assert any("valid endpoint values in bounded or ordinal variables" in w.value for w in at.warning)
    assert at.radio(key="clean_outlier_strategy").value == "review"
    at.selectbox(key="clean_outlier_col").set_value("annual_income").run()
    assert not any("bounded or ordinal" in w.value for w in at.warning)


def test_reset_requires_confirmation():
    at = cleaning_page()
    at.button(key="clean_apply_duplicates").click().run()
    assert at.button(key="clean_reset").disabled
    at.checkbox(key="clean_reset_confirm").check().run()
    at.button(key="clean_reset").click().run()
    assert rows_metric(at) == "80"
    assert at.session_state["cleaning_history"] == []
    assert at.session_state["filename"] == SAMPLE_CSV.name


def test_cleaning_clears_ai_report_and_other_pages_use_working_data():
    at = cleaning_page()
    at.session_state["ai_insights"] = {"text": "old", "signature": None, "target": None,
                                       "model": "m", "truncated": False}
    at.button(key="clean_apply_duplicates").click().run()
    assert "ai_insights" not in at.session_state

    at.selectbox(key="clean_type_col").set_value("signup_date").run()
    at.radio(key="clean_type_target_signup_date").set_value(cleaner.TO_DATETIME).run()
    at.button(key="clean_apply_type").click().run()

    at.sidebar.radio[0].set_value("Data Quality").run()
    assert {m.label: m.value for m in at.metric}["Duplicate Rows"] == "0"
    at.sidebar.radio[0].set_value("Exploratory Analysis").run()
    assert {m.label: m.value for m in at.metric}["Datetime Columns"] == "1"
    at.sidebar.radio[0].set_value("Upload & Overview").run()
    assert any("2 applied cleaning operation" in i.value for i in at.info)
    at.sidebar.radio[0].set_value("Data Cleaning").run()
    assert rows_metric(at) == "79"  # cleaned data persists across pages


@pytest.fixture
def export_spy(monkeypatch):
    """Record the bytes the Export page generates (AppTest cannot download)."""
    from src import exporter
    captured = {}

    def spy(name):
        original = getattr(exporter, name)
        def wrapper(*args, **kwargs):
            result = original(*args, **kwargs)
            captured[name] = result
            return result
        monkeypatch.setattr(exporter, name, wrapper)

    for name in ["dataframe_to_csv_bytes", "dataframe_to_excel_bytes", "build_analysis_report"]:
        spy(name)
    return captured


def test_export_empty_state():
    at = open_page("Export")
    assert any("before exporting results" in i.value for i in at.info)
    assert len(at.get("download_button")) == 0


def test_export_page_with_original_data(export_spy):
    import io
    at = open_page("Export", pd.read_csv(SAMPLE_CSV))
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Rows"] == "80" and metrics["Cleaning Steps"] == "0"
    assert any("matches the original upload" in m.value for m in at.markdown)

    buttons = {b.proto.label: b.proto.url for b in at.get("download_button")}
    assert list(buttons) == ["Download CSV", "Download Excel", "Download Report"]
    assert buttons["Download CSV"].endswith(".csv")
    assert buttons["Download Excel"].endswith(".xlsx")
    assert buttons["Download Report"].endswith(".md")
    assert pd.read_csv(io.BytesIO(export_spy["dataframe_to_csv_bytes"])).shape == (80, 9)


def test_export_uses_working_data_and_excludes_stale_ai(export_spy, fake_groq):
    import io
    at = open_page("AI Insights", pd.read_csv(SAMPLE_CSV))
    at.button(key="ai_generate").click().run()
    at.sidebar.radio[0].set_value("Export").run()
    assert "Mocked insight text" in export_spy["build_analysis_report"]  # current report included

    at.sidebar.radio[0].set_value("Data Cleaning").run()
    at.button(key="clean_apply_duplicates").click().run()
    at.sidebar.radio[0].set_value("Export").run()

    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Rows"] == "79" and metrics["Cleaning Steps"] == "1"
    assert any("Original dataset: **80 rows**" in m.value for m in at.markdown)
    assert pd.read_csv(io.BytesIO(export_spy["dataframe_to_csv_bytes"])).shape == (79, 9)
    sheets = pd.read_excel(io.BytesIO(export_spy["dataframe_to_excel_bytes"]), sheet_name=None)
    assert len(sheets["Cleaned Data"]) == 79
    report = export_spy["build_analysis_report"]
    assert "**Rows:** 79" in report and "1. Removed duplicate rows: 80 → 79 rows" in report
    assert "Mocked insight text" not in report  # stale report not presented as current
    assert "No AI Insights report has been generated" in report
    assert len(fake_groq.calls) == 1  # export never calls the API


def test_export_reflects_session_ai_signature(export_spy):
    at = open_page("Export", pd.read_csv(SAMPLE_CSV))
    at.session_state["ai_insights"] = {"text": "## Old\nStale text", "model": "m",
                                       "truncated": False, "target": None,
                                       "signature": ("other.csv", 0, (1, 1))}
    at.run()
    assert "Stale text" not in export_spy["build_analysis_report"]


def test_final_ui_has_no_development_wording():
    at = open_page("Home")
    text = " ".join(x.value for x in list(at.markdown) + list(at.caption) + list(at.info)
                    + list(at.sidebar.caption))
    for phrase in ["under active development", "Development status", "Step 6", "next development phase"]:
        assert phrase not in text


def test_dataset_persists_across_pages():
    df = pd.read_csv(SAMPLE_CSV)
    at = open_page("Upload & Overview", df)
    at.sidebar.radio[0].set_value("Data Quality").run()
    assert {m.label for m in at.metric} >= {"Missing Cells", "Columns Flagged"}
    at.sidebar.radio[0].set_value("Exploratory Analysis").run()
    assert {m.label for m in at.metric} >= {"Numeric Columns", "Total Features"}
    at.sidebar.radio[0].set_value("Upload & Overview").run()
    assert "dataset" in at.session_state
    assert any("sample_customers.csv" in c.value for c in at.sidebar.caption)
    assert len(at.metric) >= 4
