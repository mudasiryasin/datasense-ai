"""DataSense AI - Streamlit entry point.

Run with:
    streamlit run app.py

Implemented so far: Home and Upload & Overview. Other pages are placeholders.
Uploaded data is kept only in memory (Streamlit session state).
"""

import pandas as pd
import streamlit as st

from src.data_loader import SUPPORTED_EXTENSIONS, DatasetLoadError, load_dataset
from src import profiler

APP_TITLE = "DataSense AI"
APP_SUBTITLE = "AI-Powered Data Cleaning & Exploratory Data Analysis Assistant"

PAGES = [
    "Home",
    "Upload & Overview",
    "Data Quality",
    "Exploratory Analysis",
    "AI Insights",
    "Data Cleaning",
    "Export",
]

# (step title, short description) for the workflow on the Home page
WORKFLOW_STEPS = [
    ("Upload", "Load a CSV or Excel dataset."),
    ("Profile", "Review structure, column types and basic statistics."),
    ("Inspect Quality", "Find missing values, duplicates, type issues and outliers."),
    ("Explore", "Examine distributions and relationships with interactive charts."),
    ("Get AI Recommendations", "Receive explanations and preprocessing suggestions."),
    ("Clean", "Apply the cleaning operations you choose."),
    ("Export", "Download the cleaned dataset and an analysis summary."),
]

PREVIEW_ROWS = 10

# Session-state keys holding the current dataset (in memory only).
DATASET_KEY = "dataset"
FILENAME_KEY = "filename"
FILE_INFO_KEY = "file_info"
UPLOAD_ID_KEY = "upload_id"  # identifies the last processed upload
LOAD_ERROR_KEY = "load_error"


# ---------------------------------------------------------------------------
# Session state helpers
# ---------------------------------------------------------------------------

def clear_dataset() -> None:
    """Remove the current dataset and any load error from session state."""
    for key in (DATASET_KEY, FILENAME_KEY, FILE_INFO_KEY, LOAD_ERROR_KEY):
        st.session_state.pop(key, None)


def handle_upload(uploaded_file) -> None:
    """Load a newly uploaded file into session state.

    Each upload is processed once; later reruns reuse the stored DataFrame.
    """
    if uploaded_file is None or uploaded_file.file_id == st.session_state.get(UPLOAD_ID_KEY):
        return

    clear_dataset()
    st.session_state[UPLOAD_ID_KEY] = uploaded_file.file_id
    try:
        df = load_dataset(uploaded_file, uploaded_file.name)
    except DatasetLoadError as error:
        st.session_state[LOAD_ERROR_KEY] = str(error)
        return
    except Exception:  # never let a bad file crash the app
        st.session_state[LOAD_ERROR_KEY] = (
            "An unexpected error occurred while reading this file. "
            "Please check that it is a valid CSV or Excel file."
        )
        return

    st.session_state[DATASET_KEY] = df
    st.session_state[FILENAME_KEY] = uploaded_file.name
    st.session_state[FILE_INFO_KEY] = {
        "type": uploaded_file.name.rsplit(".", 1)[-1].upper(),
        "size_bytes": uploaded_file.size,
    }


def format_file_size(size_bytes: int) -> str:
    """Human-readable file size, e.g. '12.3 KB'."""
    if size_bytes < 1024:
        return f"{size_bytes:,} bytes"
    if size_bytes < 1024**2:
        return f"{size_bytes / 1024:,.1f} KB"
    return f"{size_bytes / 1024**2:,.1f} MB"


# ---------------------------------------------------------------------------
# Layout: sidebar and pages
# ---------------------------------------------------------------------------

def render_sidebar() -> str:
    """Draw the sidebar navigation and return the selected page name."""
    with st.sidebar:
        st.title(APP_TITLE)
        st.caption("Navigation")
        page = st.radio("Go to", PAGES, label_visibility="collapsed")
        st.divider()
    return page


def render_sidebar_status() -> None:
    """Show which dataset is loaded. Called after the page has run, so an
    upload made on this run is already reflected."""
    with st.sidebar:
        if DATASET_KEY in st.session_state:
            rows, cols = st.session_state[DATASET_KEY].shape
            st.caption(
                f"Loaded dataset: **{st.session_state[FILENAME_KEY]}** "
                f"({rows:,} rows × {cols:,} columns)"
            )
        else:
            st.caption("No dataset loaded")
        st.caption("Development status: Step 2, dataset upload and profiling")


def render_home() -> None:
    """Home page: introduction and the planned workflow."""
    st.write(
        "Upload, understand, clean and explore your datasets "
        "with intelligent assistance."
    )

    st.subheader("How it works")
    columns = st.columns(len(WORKFLOW_STEPS))
    for number, (column, (title, description)) in enumerate(
        zip(columns, WORKFLOW_STEPS), start=1
    ):
        with column:
            with st.container(border=True):
                st.markdown(f"**{number}. {title}**")
                st.caption(description)

    st.info(
        "DataSense AI is under active development. Home and Upload & Overview "
        "are available now; the other modules will be added step by step.",
        icon="ℹ️",
    )


def render_upload_overview() -> None:
    """Upload & Overview page: file upload followed by the dataset profile."""
    st.subheader("Upload & Overview")

    uploaded_file = st.file_uploader(
        "Upload a CSV or Excel (.xlsx) file",
        type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS],
        accept_multiple_files=False,
        help="The file is processed in memory and is not saved or sent anywhere.",
    )
    handle_upload(uploaded_file)

    if LOAD_ERROR_KEY in st.session_state:
        st.error(st.session_state[LOAD_ERROR_KEY])
        return

    if DATASET_KEY not in st.session_state:
        st.info("Upload a CSV or Excel dataset to begin.")
        return

    df = st.session_state[DATASET_KEY]
    filename = st.session_state[FILENAME_KEY]

    st.success(f"Dataset loaded successfully: **{filename}**")
    if uploaded_file is None:
        st.caption("This dataset is kept for the current session. Upload a new file to replace it.")
        st.button("Remove dataset", on_click=clear_dataset)

    render_overview_metrics(df)
    render_preview(df)

    profile_tab, stats_tab, missing_tab, info_tab = st.tabs(
        ["Column Profile", "Summary Statistics", "Missing Values & Duplicates", "File Information"]
    )
    with profile_tab:
        render_column_profile(df)
    with stats_tab:
        render_summary_statistics(df)
    with missing_tab:
        render_missing_and_duplicates(df)
    with info_tab:
        render_file_information(df)


def render_placeholder(page_name: str) -> None:
    """Shown for modules that are not implemented yet."""
    st.subheader(page_name)
    st.warning("Module will be implemented in the next development phase.")


# ---------------------------------------------------------------------------
# Upload & Overview sections
# ---------------------------------------------------------------------------

def render_overview_metrics(df: pd.DataFrame) -> None:
    """Row of metric cards: rows, columns, missing values, duplicate rows."""
    overview = profiler.dataset_overview(df)
    st.markdown("#### Overview")
    rows_col, cols_col, missing_col, dup_col = st.columns(4)
    rows_col.metric("Rows", f"{overview['rows']:,}")
    cols_col.metric("Columns", f"{overview['columns']:,}")
    missing_col.metric("Missing Values", f"{overview['missing_cells']:,}")
    dup_col.metric("Duplicate Rows", f"{overview['duplicate_rows']:,}")


def render_preview(df: pd.DataFrame) -> None:
    """First few rows of the dataset."""
    st.markdown("#### Dataset Preview")
    st.caption(f"First {min(PREVIEW_ROWS, len(df))} of {len(df):,} rows")
    st.dataframe(df.head(PREVIEW_ROWS), width="stretch")


def render_column_profile(df: pd.DataFrame) -> None:
    """Data-type summary followed by the per-column profile table."""
    st.markdown("##### Data Types")
    counts = profiler.type_summary(df)
    for column, (kind, count) in zip(st.columns(len(counts)), counts.items()):
        column.metric(f"{kind} columns", count)
    st.caption(
        "Kinds are based on pandas data types. Text columns may hold free text, "
        "categories or values (such as dates) that are stored as text."
    )

    st.markdown("##### Column Profile")
    st.dataframe(
        profiler.column_profile(df),
        width="stretch",
        hide_index=True,
        column_config={"Missing %": st.column_config.NumberColumn(format="%.2f%%")},
    )


def render_summary_statistics(df: pd.DataFrame) -> None:
    """Descriptive statistics, split into numeric and text columns."""
    numeric_tab, text_tab = st.tabs(["Numeric Columns", "Text / Categorical Columns"])
    with numeric_tab:
        numeric = profiler.numeric_summary(df)
        if numeric.empty:
            st.info("This dataset has no numeric columns.")
        else:
            st.dataframe(numeric.round(2), width="stretch")
    with text_tab:
        text = profiler.text_summary(df)
        if text.empty:
            st.info("This dataset has no text or categorical columns.")
        else:
            st.dataframe(text, width="stretch")


def render_missing_and_duplicates(df: pd.DataFrame) -> None:
    """Simple, informational missing-value and duplicate summaries."""
    st.markdown("##### Missing Values")
    missing = profiler.missing_value_summary(df)
    if missing.empty:
        st.success("No missing values found.")
    else:
        st.caption(f"{len(missing)} of {df.shape[1]} columns contain missing values.")
        st.dataframe(
            missing,
            width="stretch",
            hide_index=True,
            column_config={"Missing %": st.column_config.NumberColumn(format="%.2f%%")},
        )

    st.markdown("##### Duplicate Rows")
    overview = profiler.dataset_overview(df)
    if overview["duplicate_rows"] == 0:
        st.success("No duplicate rows found.")
    else:
        st.write(
            f"**{overview['duplicate_rows']:,}** rows "
            f"({overview['duplicate_pct']:.2f}% of the dataset) exactly repeat an earlier row."
        )
    st.caption("This summary is informational. No data has been changed.")


def render_file_information(df: pd.DataFrame) -> None:
    """Uploaded file name, type, size and dataset dimensions."""
    info = st.session_state.get(FILE_INFO_KEY, {})
    rows, cols = df.shape
    details = {
        "File name": st.session_state.get(FILENAME_KEY, "-"),
        "File type": info.get("type", "-"),
        "File size": format_file_size(info["size_bytes"]) if "size_bytes" in info else "-",
        "Dimensions": f"{rows:,} rows × {cols:,} columns",
    }
    for label, value in details.items():
        st.markdown(f"**{label}:** {value}")


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="📊", layout="wide")

    page = render_sidebar()

    st.title(APP_TITLE)
    st.markdown(f"##### {APP_SUBTITLE}")
    st.divider()

    if page == "Home":
        render_home()
    elif page == "Upload & Overview":
        render_upload_overview()
    else:
        render_placeholder(page)

    render_sidebar_status()


if __name__ == "__main__":
    main()
