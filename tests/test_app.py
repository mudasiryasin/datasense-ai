"""Streamlit interface tests using Streamlit's AppTest.

AppTest cannot simulate a browser file upload, so these tests place a loaded
dataset directly into session state, as a successful upload would.
"""

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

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


def test_dataset_persists_across_pages():
    df = pd.read_csv(SAMPLE_CSV)
    at = open_page("Upload & Overview", df)
    at.sidebar.radio[0].set_value("Data Quality").run()
    at.sidebar.radio[0].set_value("Upload & Overview").run()
    assert "dataset" in at.session_state
    assert any("sample_customers.csv" in c.value for c in at.sidebar.caption)
    assert len(at.metric) >= 4
