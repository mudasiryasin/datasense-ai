"""DataSense AI - Streamlit entry point.

Run with:
    streamlit run app.py

Implemented so far: Home, Upload & Overview, Data Quality, Exploratory
Analysis, AI Insights and Data Cleaning. Other pages are placeholders. Page
content lives in src/ui/; uploaded data is kept only in memory (Streamlit
session state).
"""

import streamlit as st

from src.ui import (ai_insights_page, data_cleaning_page, data_quality_page, eda_page,
                    session, upload_overview)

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
        df = session.get_dataset()
        if df is not None:
            rows, cols = df.shape
            st.caption(
                f"Loaded dataset: **{session.get_filename()}** "
                f"({rows:,} rows × {cols:,} columns)"
            )
        else:
            st.caption("No dataset loaded")
        st.caption("Development status: Step 6, user-controlled data cleaning")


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
        "DataSense AI is under active development. Upload & Overview, Data Quality, "
        "Exploratory Analysis, AI Insights and Data Cleaning are available now; Export "
        "will be added next.",
        icon="ℹ️",
    )


def render_placeholder(page_name: str) -> None:
    """Shown for modules that are not implemented yet."""
    st.subheader(page_name)
    st.warning("Module will be implemented in the next development phase.")


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="📊", layout="wide")

    page = render_sidebar()

    st.title(APP_TITLE)
    st.markdown(f"##### {APP_SUBTITLE}")
    st.divider()

    if page == "Home":
        render_home()
    elif page == "Upload & Overview":
        upload_overview.render()
    elif page == "Data Quality":
        data_quality_page.render()
    elif page == "Exploratory Analysis":
        eda_page.render()
    elif page == "AI Insights":
        ai_insights_page.render()
    elif page == "Data Cleaning":
        data_cleaning_page.render()
    else:
        render_placeholder(page)

    render_sidebar_status()


if __name__ == "__main__":
    main()
