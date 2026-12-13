"""Data Quality page: read-only diagnostics for the loaded dataset."""

import pandas as pd
import streamlit as st

from src import data_quality as dq
from src.ui import session

NO_TARGET = "No target selected"
TARGET_KEY = "dq_target"


def render() -> None:
    """Draw the Data Quality page."""
    st.subheader("Data Quality")

    df = session.get_dataset()
    if df is None:
        st.info("Upload a dataset in Upload & Overview before running data-quality analysis.")
        return

    st.caption(
        f"Dataset: **{session.get_filename()}**. These checks are diagnostic only: "
        "nothing in your dataset is changed."
    )

    # The summary needs the (optional) target chosen in the Class Balance tab,
    # so reserve space for it here and fill it in after the tabs are built.
    summary_area = st.container()
    tabs = st.tabs(
        ["Overview", "Missing Values", "Duplicate Rows", "Column Issues",
         "Numerical Issues", "Class Balance"]
    )

    with tabs[5]:
        target = st.selectbox(
            "Target column (optional)",
            [NO_TARGET] + [str(c) for c in df.columns],
            key=TARGET_KEY,
            help="Choose the column you would predict, to check whether its classes are balanced.",
        )
    target = None if target == NO_TARGET else target
    results = dq.generate_quality_summary(df, target)

    with summary_area:
        render_summary_metrics(results["totals"])
    with tabs[0]:
        render_overview(results)
    with tabs[1]:
        render_missing(results["missing"])
    with tabs[2]:
        render_duplicates(results["duplicates"])
    with tabs[3]:
        render_column_issues(results)
    with tabs[4]:
        render_numerical_issues(results)
    with tabs[5]:
        render_class_balance(results)


def show_table(table: pd.DataFrame, empty_message: str, **kwargs) -> None:
    """Show a findings table, or a 'no issue' message when it is empty."""
    if table.empty:
        st.success(empty_message)
    else:
        st.dataframe(table, width="stretch", hide_index=True, **kwargs)


PCT = st.column_config.NumberColumn(format="%.2f%%")


def render_summary_metrics(totals: dict) -> None:
    missing_col, dup_col, outlier_col, flagged_col = st.columns(4)
    missing_col.metric("Missing Cells", f"{totals['missing_cells']:,}")
    dup_col.metric("Duplicate Rows", f"{totals['duplicate_rows']:,}")
    outlier_col.metric("Potential Outliers", f"{totals['outlier_values']:,}",
                       help="Values outside the IQR bounds, across all numeric columns.")
    flagged_col.metric("Columns Flagged", f"{totals['columns_flagged']:,}",
                       help="Columns with at least one finding.")


def render_overview(results: dict) -> None:
    st.markdown("##### Quality Overview")
    counts = results["totals"]["severity_counts"]
    for column, level in zip(st.columns(len(dq.SEVERITY_ORDER)), dq.SEVERITY_ORDER):
        column.metric(level, counts[level])

    show_table(results["findings"], "No data-quality issues detected.")

    with st.expander("How severity is assigned"):
        st.dataframe(
            pd.DataFrame(dq.SEVERITY_GUIDE.items(), columns=["Check", "Severity rule"]),
            width="stretch", hide_index=True,
        )
        st.caption(
            "These thresholds are project-level diagnostic choices, not universal "
            "statistical rules. A finding is a prompt to look closer, not a verdict."
        )


def render_missing(missing: pd.DataFrame) -> None:
    st.markdown("##### Missing Values")
    st.caption(
        f"Severity: Low < {dq.MODERATE_PCT:g}%, Moderate {dq.MODERATE_PCT:g}% "
        f"to < {dq.HIGH_PCT:g}%, High ≥ {dq.HIGH_PCT:g}% of rows."
    )
    show_table(missing, "No missing values detected.", column_config={"Missing %": PCT})


def render_duplicates(duplicates: dict) -> None:
    st.markdown("##### Duplicate Rows")
    if not duplicates["count"]:
        st.success("No duplicate rows detected.")
        return
    st.write(
        f"**{duplicates['count']:,}** row(s) exactly repeat an earlier row "
        f"({duplicates['pct']:.2f}% of the dataset)."
    )
    st.caption(
        f"Preview of duplicated rows, including their first occurrence "
        f"(up to {len(duplicates['preview'])} rows). The left column is the row index."
    )
    st.dataframe(duplicates["preview"], width="stretch")


def render_column_issues(results: dict) -> None:
    st.markdown("##### Constant Columns")
    st.caption("Only one distinct non-null value: potentially uninformative.")
    show_table(results["constant"], "No constant columns detected.")

    st.markdown("##### Near-Constant Columns")
    st.caption(
        f"One value makes up at least {dq.NEAR_CONSTANT_PCT:g}% of non-null values "
        f"(checked for columns with at least {dq.MIN_NON_NULL} non-null values). "
        "This is a potential issue, not proof the column is useless."
    )
    show_table(results["near_constant"], "No near-constant columns detected.",
               column_config={"Dominant %": PCT})

    st.markdown("##### Possible Identifiers")
    st.caption(
        "Flagged by an ID-like name (id, code, number, no, ...) or by very high "
        f"uniqueness (≥ {dq.ID_UNIQUE_RATIO:.0%} of values in text or integer columns). "
        "A highly unique column is not necessarily an ID."
    )
    show_table(results["identifiers"], "No possible identifier columns detected.",
               column_config={"Unique %": PCT})

    st.markdown("##### Category Inconsistencies")
    st.caption(
        "Labels that differ only by upper/lower case or leading/trailing spaces. "
        "Counts are shown in brackets. Nothing has been merged."
    )
    show_table(results["categories"], "No inconsistent category labels detected.")


def render_numerical_issues(results: dict) -> None:
    st.markdown("##### Potential Outliers (IQR method)")
    st.caption(
        f"Values below Q1 − {dq.IQR_MULTIPLIER:g}×IQR or above Q3 + {dq.IQR_MULTIPLIER:g}×IQR. "
        f"Columns with fewer than {dq.MIN_VALID_FOR_IQR} valid values or IQR = 0 are skipped."
    )
    st.info(
        "IQR outliers are statistical flags, not necessarily data errors. Bounded or "
        "ordinal variables, such as 1–5 satisfaction ratings, can contain perfectly "
        "valid values that the IQR rule still flags.",
        icon="ℹ️",
    )
    number = st.column_config.NumberColumn(format="%.2f")
    show_table(
        results["outliers"], "No potential outliers detected.",
        column_config={"Outlier %": PCT, "Lower Bound": number, "Upper Bound": number,
                       "Min Outlier": number, "Max Outlier": number},
    )

    st.markdown("##### Infinite Values")
    st.caption("Positive or negative infinity in numeric columns (counted separately from missing values).")
    show_table(results["infinite"], "No infinite values detected.")


def render_class_balance(results: dict) -> None:
    balance = results["class_balance"]
    if balance is None:
        st.caption("Select a target column above to check its class balance.")
        return
    if not balance["applicable"]:
        st.info(balance["reason"])
        return

    target = results["target_column"]
    st.dataframe(balance["table"], width="stretch", hide_index=True,
                 column_config={"Percentage": PCT})
    if balance["missing"]:
        st.caption(f"{balance['missing']} row(s) with a missing target are excluded.")
    if target in set(results["categories"]["Column"]):
        st.caption(
            "This column contains label variants (see Column Issues), "
            "which may split one class into several."
        )

    message = (
        f"Smallest class: {balance['minority_pct']:.2f}% of valid values. "
        f"Threshold for {balance['n_classes']} classes: {balance['threshold_pct']:.2f}% "
        f"({dq.MINORITY_SHARE_OF_EQUAL:.0%} of an equal share)."
    )
    if balance["imbalanced"]:
        st.warning("Potential class imbalance. " + message)
    else:
        st.success("No class imbalance detected. " + message)
