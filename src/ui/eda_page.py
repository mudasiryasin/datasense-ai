"""Exploratory Analysis page: distributions, relationships and correlations."""

import pandas as pd
import streamlit as st

from src import data_quality as dq
from src import eda
from src.ui import charts, session

NONE = "None"
MAX_COLOR_CATEGORIES = 20  # colour options for scatter plots
RELATIONSHIP_TOP_N = 15    # categories shown in relationship charts


def render() -> None:
    """Draw the Exploratory Analysis page."""
    st.subheader("Exploratory Analysis")

    df = session.get_dataset()
    if df is None:
        st.info("Upload a dataset in Upload & Overview before starting exploratory analysis.")
        return

    st.caption(
        f"Dataset: **{session.get_filename()}**. Explore distributions, relationships "
        "and correlations in the uploaded dataset. Rows with missing values are left out "
        "only of the charts that use those columns; your data is not changed."
    )

    counts = eda.column_group_counts(df)
    num_col, cat_col, dt_col, total_col = st.columns(4)
    num_col.metric("Numeric Columns", counts["numeric"])
    cat_col.metric("Categorical Columns", counts["categorical"])
    dt_col.metric("Datetime Columns", counts["datetime"])
    total_col.metric("Total Features", counts["total"])

    tabs = st.tabs(["EDA Snapshot", "Numeric Distributions", "Categorical Distributions",
                    "Relationships", "Correlations"])
    with tabs[0]:
        render_snapshot(df)
    with tabs[1]:
        render_numeric(df)
    with tabs[2]:
        render_categorical(df)
    with tabs[3]:
        render_relationships(df)
    with tabs[4]:
        render_correlations(df)


def show_chart(fig, key: str) -> None:
    st.plotly_chart(fig, width="stretch", key=key)


def fmt(value: float | None) -> str:
    return "–" if value is None else f"{value:,.2f}"


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

def render_snapshot(df: pd.DataFrame) -> None:
    st.markdown("##### EDA Snapshot")
    st.caption("Facts computed directly from the data. No AI is involved.")
    for statement in eda.snapshot_statements(eda.eda_snapshot(df)):
        st.markdown(f"- {statement}")


def render_numeric(df: pd.DataFrame) -> None:
    columns = eda.get_numeric_columns(df)
    if not columns:
        st.info("This dataset has no numeric columns.")
        return

    column = st.selectbox("Numeric column", columns, key="eda_numeric")
    stats = eda.describe_numeric(df, column)
    if stats["count"] == 0:
        st.info(f"'{column}' has no valid (non-missing, finite) values to display.")
        return

    first, second = st.columns(4), st.columns(4)
    for slot, label, value in zip(
        first + second,
        ["Count", "Mean", "Median", "Std Dev", "Min", "Q1", "Q3", "Max"],
        [stats["count"], stats["mean"], stats["median"], stats["std"],
         stats["min"], stats["q1"], stats["q3"], stats["max"]],
    ):
        slot.metric(label, f"{value:,}" if label == "Count" else fmt(value))
    if stats["missing"]:
        st.caption(f"{stats['missing']} missing or infinite value(s) excluded.")

    data = eda.chart_data(df, [column])
    bins = st.slider("Number of bins", min_value=5, max_value=100, value=30, key="eda_bins")
    hist_col, box_col = st.columns([3, 2])
    with hist_col:
        show_chart(charts.histogram(data, column, bins), "eda_hist")
    with box_col:
        show_chart(charts.box(data, column), "eda_box")
    st.caption(
        "Points beyond the whiskers are potential outliers under the IQR rule; "
        "they are not necessarily errors."
    )


def render_categorical(df: pd.DataFrame) -> None:
    columns = eda.get_categorical_columns(df)
    if not columns:
        st.info("This dataset has no categorical columns.")
        return

    select_col, top_col = st.columns([3, 1])
    column = select_col.selectbox("Categorical column", columns,
                                  index=eda.default_categorical_index(df, columns),
                                  key="eda_categorical")
    top_n = top_col.selectbox("Show top", eda.TOP_N_OPTIONS,
                              index=eda.TOP_N_OPTIONS.index(eda.DEFAULT_TOP_N), key="eda_top_n")

    info = eda.describe_categorical(df, column)
    if info["top"] is None:
        st.info(f"'{column}' has no non-missing values to display.")
        return

    unique_col, top_val_col, freq_col, missing_col = st.columns(4)
    unique_col.metric("Unique Values", info["unique"])
    top_val_col.metric("Most Frequent", info["top"])
    freq_col.metric("Frequency", f"{info['top_count']:,} ({info['top_pct']:.1f}%)")
    missing_col.metric("Missing", info["missing"])

    if not dq.detect_possible_identifiers(df[[column]]).empty:
        st.warning(
            f"'{column}' looks like a possible identifier (see Data Quality), so its "
            "distribution may not be analytically meaningful."
        )

    table, hidden, hidden_rows = eda.category_counts(df, column, top_n)
    show_chart(charts.category_bar(table, column), "eda_cat_bar")
    if hidden:
        st.caption(
            f"Showing the top {top_n} of {info['unique']} categories. "
            f"{hidden} other categories ({hidden_rows:,} rows) are not displayed."
        )


def render_relationships(df: pd.DataFrame) -> None:
    options = (eda.get_numeric_columns(df) + eda.get_categorical_columns(df)
               + eda.get_datetime_columns(df))
    if len(options) < 2:
        st.info("At least two columns are required to explore relationships.")
        return

    st.caption(
        "Chart type follows the column types: numeric vs numeric → scatter plot, "
        "categorical vs numeric → box plot, categorical vs categorical → grouped bars"
        + (", datetime vs numeric → line chart." if eda.get_datetime_columns(df) else ".")
    )
    x_col, y_col = st.columns(2)
    x = x_col.selectbox("First variable (x)", options, index=0, key="eda_rel_x")
    y = y_col.selectbox("Second variable (y)", options, index=1, key="eda_rel_y")
    if x == y:
        st.info("Choose two different columns.")
        return

    kind = eda.relationship_type(df, x, y)
    if kind is None:
        st.info("This combination of column types is not supported. Try a numeric column.")
        return
    if kind == "numeric-numeric":
        render_scatter(df, x, y)
    elif kind == "categorical-numeric":
        category, numeric = (x, y) if eda.variable_role(df[x]) == "categorical" else (y, x)
        render_category_numeric(df, category, numeric)
    elif kind == "categorical-categorical":
        render_category_category(df, x, y)
    elif kind == "datetime-numeric":
        date, numeric = (x, y) if eda.variable_role(df[x]) == "datetime" else (y, x)
        data = eda.chart_data(df, [date, numeric])
        show_chart(charts.time_line(data, date, numeric), "eda_time")
        excluded_note(df, data)


def excluded_note(df: pd.DataFrame, data: pd.DataFrame) -> None:
    dropped = len(df) - len(data)
    if dropped:
        st.caption(f"{dropped} row(s) with missing values in the selected columns are excluded.")


def render_scatter(df: pd.DataFrame, x: str, y: str) -> None:
    color_options = [c for c in eda.get_categorical_columns(df)
                     if df[c].nunique() <= MAX_COLOR_CATEGORIES]
    color = st.selectbox("Colour by (optional)", [NONE] + color_options, key="eda_color")
    color = None if color == NONE else color

    data = eda.chart_data(df, [x, y] + ([color] if color else []))
    if data.empty:
        st.info("No rows have values for all selected columns.")
        return
    show_chart(charts.scatter(data, x, y, color), "eda_scatter")
    excluded_note(df, data)


def render_category_numeric(df: pd.DataFrame, category: str, numeric: str) -> None:
    data = eda.chart_data(df, [category, numeric])
    if data.empty:
        st.info("No rows have values for both selected columns.")
        return
    data, hidden = eda.limit_categories(data, category, RELATIONSHIP_TOP_N)
    if hidden:
        st.warning(
            f"'{category}' has many categories; only the {RELATIONSHIP_TOP_N} most "
            f"frequent are shown ({hidden} hidden)."
        )
    show_chart(charts.box_by_category(data, category, numeric), "eda_box_by_cat")
    excluded_note(df, eda.chart_data(df, [category, numeric]))

    st.markdown(f"##### {numeric} by {category}")
    summary = eda.grouped_numeric_summary(df, category, numeric).head(RELATIONSHIP_TOP_N)
    st.dataframe(summary.round(2), width="stretch")


def render_category_category(df: pd.DataFrame, a: str, b: str) -> None:
    table = eda.contingency_table(df, a, b, top_n=10)
    if table.empty:
        st.info("No rows have values for both selected columns.")
        return
    if df[a].nunique() > 10 or df[b].nunique() > 10:
        st.warning("Only the 10 most frequent categories of each column are shown.")
    show_chart(charts.grouped_bar(table, a, b), "eda_grouped_bar")
    with st.expander("Counts table"):
        st.dataframe(table, width="stretch")


def render_correlations(df: pd.DataFrame) -> None:
    if len(eda.get_numeric_columns(df)) < 2:
        st.info("At least two numeric columns are required for correlation analysis.")
        return

    method = st.radio(
        "Method", ["Pearson", "Spearman"], horizontal=True, key="eda_corr_method",
        help="Pearson measures linear association; Spearman measures monotonic "
             "(rank-based) association and is less sensitive to outliers.",
    ).lower()
    corr = eda.compute_correlations(df, method)
    show_chart(charts.correlation_heatmap(corr, method), "eda_corr")
    if corr.isna().any().any():
        st.caption("Blank cells: correlation is undefined (for example, a constant column).")

    st.markdown("##### Strongest Relationships")
    st.dataframe(eda.strongest_correlations(corr, top_n=10), width="stretch", hide_index=True)
    st.info("Correlation measures association, not causation.", icon="ℹ️")
