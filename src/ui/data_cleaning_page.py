"""Data Cleaning page: user-selected cleaning of the working dataset.

Selecting options only updates the preview. The working dataset changes
only when an Apply button is pressed; the original upload is never changed.
All operations come from src/cleaner.py; no AI is involved.
"""

import pandas as pd
import streamlit as st

from src import cleaner, data_quality as dq, profiler
from src.ui import session

MESSAGE_KEY = "cleaning_message"  # one-off success message shown after a rerun

STRATEGY_LABELS = {
    cleaner.MEDIAN: "Median imputation",
    cleaner.MEAN: "Mean imputation",
    cleaner.MODE: "Mode imputation (most frequent value)",
    cleaner.CUSTOM: "Custom replacement value",
    cleaner.DROP: "Drop rows where this column is missing",
}
TEXT_OPERATION_LABELS = {
    "trim_case": "Trim whitespace + normalise case",
    "trim": "Trim whitespace",
    "lower": "Lowercase",
    "upper": "Uppercase",
    "title": "Title case",
}
CASE_LABELS = {"title": "Title Case", "lower": "lower case", "upper": "UPPER CASE"}
CONVERSION_LABELS = {
    cleaner.TO_DATETIME: "Text → Datetime",
    cleaner.TO_NUMERIC: "Text → Numeric",
    cleaner.TO_TEXT: "Numeric → Text",
}
OUTLIER_LABELS = {
    "review": "Review only (no change)",
    cleaner.REMOVE_OUTLIERS: "Remove rows outside the IQR bounds",
    cleaner.CAP_OUTLIERS: "Cap values to the IQR bounds",
}


def render() -> None:
    """Draw the Data Cleaning page."""
    st.subheader("Data Cleaning")

    df = session.get_dataset()
    if df is None:
        st.info("Upload a dataset in Upload & Overview before cleaning data.")
        return
    session.ensure_original()

    message = st.session_state.pop(MESSAGE_KEY, None)
    if message:
        st.success(message)

    render_status(df)
    tabs = st.tabs(["Missing Values", "Duplicate Rows", "Category Formatting",
                    "Data Types", "Potential Outliers"])
    with tabs[0]:
        render_missing(df)
    with tabs[1]:
        render_duplicates(df)
    with tabs[2]:
        render_categories(df)
    with tabs[3]:
        render_types(df)
    with tabs[4]:
        render_outliers(df)

    st.divider()
    render_history()


def apply(new_df: pd.DataFrame, description: str) -> None:
    """Make the cleaned copy the working dataset, record it and rerun."""
    session.apply_cleaning(new_df, description)
    st.session_state[MESSAGE_KEY] = f"Applied: {description}"
    st.rerun()


def try_operation(operation, *args):
    """Run a cleaner function for a preview; show its refusal message if any."""
    try:
        return operation(*args)
    except cleaner.CleaningError as error:
        st.warning(str(error))
        return None


def before_after(label: str, before, after) -> str:
    return f"**{label}:** {before:,} → {after:,}"


# ---------------------------------------------------------------------------
# Status, metrics, history
# ---------------------------------------------------------------------------

def render_status(df: pd.DataFrame) -> None:
    st.caption(
        f"Dataset: **{session.get_filename()}**. Cleaning operations modify the working "
        "dataset only. The originally uploaded dataset is preserved until the session ends."
    )
    original = session.get_original()
    st.markdown(
        f"Original dataset: **{len(original):,} rows** · Current working dataset: "
        f"**{len(df):,} rows** · Cleaning operations applied: **{len(session.get_history())}**"
    )
    overview = profiler.dataset_overview(df)
    rows_col, cols_col, missing_col, dup_col = st.columns(4)
    rows_col.metric("Rows", f"{overview['rows']:,}")
    cols_col.metric("Columns", f"{overview['columns']:,}")
    missing_col.metric("Missing Cells", f"{overview['missing_cells']:,}")
    dup_col.metric("Duplicate Rows", f"{overview['duplicate_rows']:,}")


def render_history() -> None:
    history = session.get_history()
    st.markdown("##### Cleaning History")
    if history:
        for number, step in enumerate(history, start=1):
            st.markdown(f"{number}. {step['description']}")
    else:
        st.caption("No cleaning operations applied yet.")

    undo_col, reset_col = st.columns(2)
    with undo_col:
        if st.button("Undo Last Action", key="clean_undo", disabled=not history):
            undone = session.undo_last_cleaning()
            st.session_state[MESSAGE_KEY] = f"Undone: {undone}"
            st.rerun()
    with reset_col:
        confirm = st.checkbox(
            "I understand that reset discards all cleaning operations",
            key="clean_reset_confirm", disabled=not history,
        )
        if st.button("Reset to Original", key="clean_reset", disabled=not (history and confirm)):
            session.reset_to_original()
            st.session_state[MESSAGE_KEY] = "Reset: the working dataset is the original upload again."
            st.rerun()


# ---------------------------------------------------------------------------
# Missing values
# ---------------------------------------------------------------------------

def render_missing(df: pd.DataFrame) -> None:
    columns = [c for c in df.columns if df[c].isna().any()]
    if not columns:
        st.success("The working dataset has no missing values.")
        return

    column = st.selectbox("Column with missing values", columns, key="clean_missing_col")
    strategies = cleaner.strategies_for(df[column])
    strategy = st.radio("Strategy", strategies, key=f"clean_missing_strategy_{column}",
                        format_func=STRATEGY_LABELS.get)
    custom = None
    if strategy == cleaner.CUSTOM:
        custom = st.text_input("Replacement value", key="clean_custom_value").strip()
        if not custom:
            st.caption("Enter a replacement value to see the preview.")
            return
    if cleaner.MEDIAN in strategies:
        st.caption("Median is less sensitive to skew and outliers than the mean. "
                   "Choose the strategy that fits your data.")

    result = try_operation(cleaner.fill_missing, df, column, strategy, custom)
    if result is None:
        return
    change = cleaner.describe_change(df, result, column)
    with st.container(border=True):
        st.markdown("**Preview**")
        st.markdown(f"Selected column: **{column}** · Missing values: **{change['missing_before']}** "
                    f"· Strategy: **{STRATEGY_LABELS[strategy]}**")
        if strategy in (cleaner.MEDIAN, cleaner.MEAN, cleaner.MODE):
            value = cleaner.fill_value(df[column], strategy)
            shown = f"{value:,.2f}" if isinstance(value, float) else f"'{value}'"
            st.markdown(f"Current {strategy}: **{shown}**")
        elif strategy == cleaner.CUSTOM:
            st.markdown(f"Replacement value: **'{custom}'**")
        st.markdown(before_after("Rows", change["rows_before"], change["rows_after"])
                    + (f" (removed {change['rows_removed']:,})" if change["rows_removed"] else ""))
        st.markdown(before_after(f"Missing values in {column}",
                                 change["missing_before"], change["missing_after"]))

    if st.button("Apply", type="primary", key="clean_apply_missing"):
        if strategy == cleaner.DROP:
            description = (f"Dropped rows with missing {column}: "
                           f"{change['rows_before']:,} → {change['rows_after']:,} rows")
        else:
            description = (f"{STRATEGY_LABELS[strategy].split(' (')[0]} for {column}: "
                           f"filled {change['missing_before']} missing value(s)")
        apply(result, description)


# ---------------------------------------------------------------------------
# Duplicates
# ---------------------------------------------------------------------------

def render_duplicates(df: pd.DataFrame) -> None:
    duplicates = dq.analyze_duplicates(df)
    if not duplicates["count"]:
        st.success("The working dataset has no duplicate rows.")
        return
    st.write(f"**{duplicates['count']:,}** duplicate row(s) "
             f"({duplicates['pct']:.2f}% of the dataset). The first occurrence of each is kept.")
    st.caption(f"Duplicated rows, including first occurrences (up to {len(duplicates['preview'])}):")
    st.dataframe(duplicates["preview"], width="stretch")

    result = cleaner.remove_duplicates(df)
    st.markdown(before_after("Rows", len(df), len(result)))
    if st.button("Remove Duplicate Rows", type="primary", key="clean_apply_duplicates"):
        apply(result, f"Removed duplicate rows: {len(df):,} → {len(result):,} rows")


# ---------------------------------------------------------------------------
# Category formatting
# ---------------------------------------------------------------------------

def render_categories(df: pd.DataFrame) -> None:
    columns = [c for c in df.columns if profiler.column_kind(df[c]) in (profiler.TEXT, profiler.CATEGORICAL)]
    if not columns:
        st.info("The working dataset has no text columns.")
        return
    flagged = sorted(set(dq.detect_category_inconsistencies(df)["Column"]))
    if flagged:
        st.caption("Columns with label variants found by Data Quality: " + ", ".join(flagged))
    st.caption("Only formatting is changed (spaces and letter case). Different spellings or "
               "abbreviations such as 'M' and 'Male' need domain knowledge and are not merged.")

    column = st.selectbox("Text column", columns,
                          index=columns.index(flagged[0]) if flagged else 0, key="clean_cat_col")
    choice = st.radio("Operation", list(TEXT_OPERATION_LABELS), key="clean_cat_op",
                      format_func=TEXT_OPERATION_LABELS.get)
    operation = choice
    if choice == "trim_case":
        case = st.radio("Case", list(CASE_LABELS), horizontal=True, key="clean_cat_case",
                        format_func=CASE_LABELS.get)
        operation = f"trim_{case}"

    result = cleaner.standardize_text(df, column, operation)
    change = cleaner.describe_change(df, result, column)
    examples = cleaner.text_change_examples(df[column], result[column])
    with st.container(border=True):
        st.markdown("**Preview**")
        st.markdown(before_after(f"Distinct values in {column}",
                                 change["unique_before"], change["unique_after"]))
        if examples.empty:
            st.caption("This operation would not change any values.")
        else:
            st.caption("Changed values (up to 10), quoted so spaces are visible:")
            st.dataframe(examples, hide_index=True)

    label = TEXT_OPERATION_LABELS[choice].lower() + (
        f" ({CASE_LABELS[operation.split('_')[1]]})" if choice == "trim_case" else "")
    if st.button("Apply", type="primary", key="clean_apply_category", disabled=examples.empty):
        apply(result, f"Standardised {column} using {label}: "
                      f"{change['unique_before']} → {change['unique_after']} distinct values")


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

def render_types(df: pd.DataFrame) -> None:
    columns = [c for c in df.columns if cleaner.conversions_for(df[c])]
    if not columns:
        st.info("No supported type conversions for this dataset.")
        return
    st.caption("Supported: text → datetime, text → numeric, numeric → text. "
               "A conversion is refused if any value cannot be converted, so no data is lost.")

    column = st.selectbox("Column", columns, key="clean_type_col")
    st.caption(f"Current type: {profiler.column_kind(df[column])} ({df[column].dtype})")
    target = st.radio("Convert to", cleaner.conversions_for(df[column]), horizontal=True,
                      key=f"clean_type_target_{column}", format_func=CONVERSION_LABELS.get)

    preview = cleaner.conversion_preview(df, column, target)
    with st.container(border=True):
        st.markdown("**Preview**")
        st.markdown(f"Values converted successfully: **{preview['converted']:,} of "
                    f"{preview['non_missing']:,}** non-missing · Failures: **{preview['failed']:,}**")
        if preview["failed"]:
            examples = ", ".join(f"'{v}'" for v in preview["failed_examples"])
            st.warning(f"{preview['failed']} value(s) cannot be converted (for example {examples}). "
                       "The conversion is not allowed until they are fixed or removed.")

    if st.button("Apply", type="primary", key="clean_apply_type", disabled=bool(preview["failed"])):
        result = try_operation(cleaner.convert_column_type, df, column, target)
        if result is not None:
            apply(result, f"Converted {column} ({CONVERSION_LABELS[target]}): "
                          f"{preview['converted']}/{preview['non_missing']} values converted")


# ---------------------------------------------------------------------------
# Potential outliers
# ---------------------------------------------------------------------------

def render_outliers(df: pd.DataFrame) -> None:
    flagged = dq.detect_numeric_outliers(df)
    if flagged.empty:
        st.success("No potential outliers are flagged in the working dataset.")
        return
    st.caption("Potential outliers are statistical flags (IQR rule), not confirmed errors. "
               "The default is to review only.")

    column = st.selectbox("Numeric column with potential outliers", list(flagged["Column"]),
                          key="clean_outlier_col")
    bounds = cleaner.outlier_bounds(df, column)
    mask = cleaner.outlier_mask(df, column, bounds)
    if cleaner.looks_bounded_scale(df[column]):
        st.warning("IQR may flag valid endpoint values in bounded or ordinal variables. "
                   "Review these values carefully before removing or capping them.")

    strategy = st.radio("Treatment", list(OUTLIER_LABELS), key="clean_outlier_strategy",
                        format_func=OUTLIER_LABELS.get)
    affected = df.loc[mask, column].value_counts().sort_index().reset_index()
    affected.columns = ["Flagged value", "Rows"]
    with st.container(border=True):
        st.markdown("**Preview**")
        st.markdown(f"IQR lower bound: **{bounds[0]:,.2f}** · IQR upper bound: **{bounds[1]:,.2f}** "
                    f"· Flagged values: **{int(mask.sum())}**")
        st.dataframe(affected.head(10), hide_index=True)
        if strategy == cleaner.REMOVE_OUTLIERS:
            st.markdown(before_after("Rows", len(df), len(df) - int(mask.sum())))
        elif strategy == cleaner.CAP_OUTLIERS:
            st.markdown(f"{int(mask.sum())} value(s) would be set to the nearest bound; "
                        "the row count stays the same.")

    if strategy == "review":
        st.caption("Review only: nothing will be changed.")
        return
    if st.button("Apply", type="primary", key="clean_apply_outlier"):
        result = cleaner.handle_outliers(df, column, strategy)
        if strategy == cleaner.REMOVE_OUTLIERS:
            description = (f"Removed rows with potential outliers in {column}: "
                           f"{len(df):,} → {len(result):,} rows")
        else:
            description = f"Capped {int(mask.sum())} potential outlier(s) in {column} to the IQR bounds"
        apply(result, description)
