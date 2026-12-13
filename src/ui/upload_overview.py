"""Upload & Overview page: file upload followed by the dataset profile."""

import pandas as pd
import streamlit as st

from src import profiler
from src.data_loader import SUPPORTED_EXTENSIONS
from src.ui import session

PREVIEW_ROWS = 10


def render() -> None:
    """Draw the Upload & Overview page."""
    st.subheader("Upload & Overview")

    uploaded_file = st.file_uploader(
        "Upload a CSV or Excel (.xlsx) file",
        type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS],
        accept_multiple_files=False,
        help="The file is processed in memory and is not saved or sent anywhere.",
    )
    session.handle_upload(uploaded_file)

    if session.LOAD_ERROR_KEY in st.session_state:
        st.error(st.session_state[session.LOAD_ERROR_KEY])
        return

    df = session.get_dataset()
    if df is None:
        st.info("Upload a CSV or Excel dataset to begin.")
        return

    st.success(f"Dataset loaded successfully: **{session.get_filename()}**")
    applied = len(session.get_history())
    if applied:
        st.info(f"This dataset has {applied} applied cleaning operation(s). The overview "
                "below describes the current working dataset (see Data Cleaning).")
    if uploaded_file is None:
        st.caption("This dataset is kept for the current session. Upload a new file to replace it.")
        st.button("Remove dataset", on_click=session.clear_dataset)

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


def format_file_size(size_bytes: int) -> str:
    """Human-readable file size, e.g. '12.3 KB'."""
    if size_bytes < 1024:
        return f"{size_bytes:,} bytes"
    if size_bytes < 1024**2:
        return f"{size_bytes / 1024:,.1f} KB"
    return f"{size_bytes / 1024**2:,.1f} MB"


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
    info = st.session_state.get(session.FILE_INFO_KEY, {})
    rows, cols = df.shape
    details = {
        "File name": session.get_filename() or "-",
        "File type": info.get("type", "-"),
        "File size": format_file_size(info["size_bytes"]) if "size_bytes" in info else "-",
        "Dimensions": f"{rows:,} rows × {cols:,} columns",
    }
    for label, value in details.items():
        st.markdown(f"**{label}:** {value}")
