"""Export page: download the working dataset and an analysis report.

All files are generated in memory (src/exporter.py); the browser handles
the download. Nothing is written to disk and no AI request is made.
"""

import streamlit as st

from src import exporter, profiler
from src.ui import session


def render() -> None:
    """Draw the Export page."""
    st.subheader("Export")

    df = session.get_dataset()
    if df is None:
        st.info("Upload a dataset in Upload & Overview before exporting results.")
        return
    session.ensure_original()

    filename = session.get_filename()
    history = session.get_history()
    original = session.get_original()

    st.caption(f"Dataset: **{filename}**. Exports use the current working dataset, including "
               "any cleaning operations you have applied.")

    overview = profiler.dataset_overview(df)
    rows_col, cols_col, steps_col, missing_col, dup_col = st.columns(5)
    rows_col.metric("Rows", f"{overview['rows']:,}")
    cols_col.metric("Columns", f"{overview['columns']:,}")
    steps_col.metric("Cleaning Steps", len(history))
    missing_col.metric("Missing Cells", f"{overview['missing_cells']:,}")
    dup_col.metric("Duplicate Rows", f"{overview['duplicate_rows']:,}")

    if history:
        st.markdown(f"Original dataset: **{len(original):,} rows** · Current dataset: "
                    f"**{len(df):,} rows** · Cleaning operations applied: **{len(history)}**")
    else:
        st.markdown("The working dataset currently matches the original upload.")

    st.markdown("#### Download Dataset")
    csv_col, excel_col = st.columns(2)
    with csv_col:
        st.download_button(
            "Download CSV", data=exporter.dataframe_to_csv_bytes(df),
            file_name=exporter.export_filename(filename, "cleaned", "csv"),
            mime="text/csv", key="export_csv", width="stretch",
        )
    with excel_col:
        st.download_button(
            "Download Excel", data=exporter.dataframe_to_excel_bytes(df, history),
            file_name=exporter.export_filename(filename, "cleaned", "xlsx"),
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="export_xlsx", width="stretch",
        )
    st.caption("CSV: UTF-8, no index column. Excel: a 'Cleaned Data' sheet and a "
               "'Cleaning History' sheet. Dates stay dates in both.")

    st.markdown("#### Analysis & Cleaning Report")
    ai_report = session.current_ai_report()
    report = exporter.build_analysis_report(
        df, filename, history,
        original_shape=original.shape if original is not None else None,
        ai_report=ai_report,
    )
    st.download_button(
        "Download Report", data=exporter.report_to_bytes(report),
        file_name=exporter.export_filename(filename, "analysis_report", "md"),
        mime="text/markdown", key="export_report",
    )
    if ai_report:
        st.caption("The report includes the AI Insights generated for the current dataset.")
    else:
        st.caption("No AI Insights report exists for the current dataset, so the report's AI "
                   "section says so. Generate one on the AI Insights page to include it.")
    with st.expander("Preview report"):
        st.markdown(report)
