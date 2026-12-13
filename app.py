"""DataSense AI - Streamlit entry point.

Run with:
    streamlit run app.py

This file handles page setup, navigation and the Home page. Each other page
lives in src/ui/. Uploaded data is kept only in memory (Streamlit session
state).
"""

import streamlit as st

from src.ui import (ai_insights_page, data_cleaning_page, data_quality_page, eda_page,
                    export_page, session, upload_overview)

APP_TITLE = "DataSense AI"
APP_SUBTITLE = "AI-Powered Data Cleaning & Exploratory Data Analysis Assistant"

# Page name -> render function (Home is defined below).
PAGES = {
    "Home": None,
    "Upload & Overview": upload_overview.render,
    "Data Quality": data_quality_page.render,
    "Exploratory Analysis": eda_page.render,
    "AI Insights": ai_insights_page.render,
    "Data Cleaning": data_cleaning_page.render,
    "Export": export_page.render,
}

# (step title, short description) for the workflow on the Home page
WORKFLOW_STEPS = [
    ("Upload", "Load a CSV or Excel dataset."),
    ("Profile", "Review structure, column types and basic statistics."),
    ("Inspect Quality", "Find missing values, duplicates, label variants and potential outliers."),
    ("Explore", "Examine distributions, relationships and correlations with interactive charts."),
    ("Get AI Insights", "Receive an explanation of the findings and preprocessing suggestions."),
    ("Clean", "Apply the cleaning operations you choose, with preview, Undo and Reset."),
    ("Export", "Download the cleaned dataset and an analysis report."),
]


def render_sidebar() -> str:
    """Draw the sidebar navigation and return the selected page name."""
    with st.sidebar:
        st.title(APP_TITLE)
        st.caption("Navigation")
        page = st.radio("Go to", list(PAGES), label_visibility="collapsed")
        st.divider()
    return page


def render_sidebar_status() -> None:
    """Show which dataset is loaded. Called after the page has run, so an
    upload or cleaning step made on this run is already reflected."""
    with st.sidebar:
        df = session.get_dataset()
        if df is None:
            st.caption("No dataset loaded")
            return
        rows, cols = df.shape
        st.caption(
            f"Loaded dataset: **{session.get_filename()}** "
            f"({rows:,} rows × {cols:,} columns)"
        )
        steps = len(session.get_history())
        if steps:
            st.caption(f"Cleaning steps applied: {steps}")


def render_home() -> None:
    """Home page: what the tool does and its workflow."""
    st.write(
        "DataSense AI helps you understand and prepare tabular data. Upload a CSV or "
        "Excel file to profile it, diagnose data-quality problems, explore it with "
        "interactive charts, get an AI explanation of the findings, clean it step by "
        "step and export the result."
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
        "Start with **Upload & Overview** in the sidebar. To try the tool, use "
        "`sample_data/sample_customers.csv`, a small synthetic dataset.",
        icon="ℹ️",
    )
    st.caption(
        "All statistics and cleaning run locally. Your data stays in memory for this "
        "session; only a compact summary of computed findings is sent to the AI service, "
        "and only when you request AI Insights."
    )


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="📊", layout="wide")

    page = render_sidebar()

    st.title(APP_TITLE)
    st.markdown(f"##### {APP_SUBTITLE}")
    st.divider()

    (PAGES[page] or render_home)()

    render_sidebar_status()


if __name__ == "__main__":
    main()
