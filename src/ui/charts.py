"""Plotly figure builders for the Exploratory Analysis page.

Each function receives data already prepared by src/eda.py (missing values
handled there) and returns a Plotly figure. Colours come from the Streamlit
theme; only the correlation heatmap sets a scale, because it must show
negative, near-zero and positive values distinctly.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Red for negative, white near zero, blue for positive.
CORRELATION_SCALE = "RdBu"


def _style(fig: go.Figure, title: str) -> go.Figure:
    """Apply the shared title and margin style."""
    fig.update_layout(title={"text": title, "x": 0}, margin={"l": 10, "r": 10, "t": 60, "b": 10})
    return fig


def histogram(data: pd.DataFrame, column: str, bins: int) -> go.Figure:
    fig = px.histogram(data, x=column, nbins=bins)
    fig.update_layout(yaxis_title="Count", bargap=0.05)
    return _style(fig, f"Distribution of {column}")


def box(data: pd.DataFrame, column: str) -> go.Figure:
    fig = px.box(data, y=column, points="outliers")
    return _style(fig, f"Box plot of {column}")


def category_bar(table: pd.DataFrame, column: str) -> go.Figure:
    """Horizontal bar chart of a category frequency table (largest on top)."""
    fig = px.bar(table, x="Count", y="Value", orientation="h",
                 hover_data={"Percentage": ":.2f"})
    fig.update_layout(yaxis={"categoryorder": "total ascending", "title": column})
    return _style(fig, f"Most frequent values of {column}")


def scatter(data: pd.DataFrame, x: str, y: str, color: str | None = None) -> go.Figure:
    fig = px.scatter(data, x=x, y=y, color=color, opacity=0.75)
    return _style(fig, f"{y} vs {x}")


def box_by_category(data: pd.DataFrame, category: str, numeric: str) -> go.Figure:
    order = data[category].value_counts().index.tolist()
    fig = px.box(data, x=category, y=numeric, points="outliers",
                 category_orders={category: order})
    return _style(fig, f"{numeric} by {category}")


def grouped_bar(table: pd.DataFrame, a: str, b: str) -> go.Figure:
    """Grouped bar chart from a contingency table (rows = a, columns = b)."""
    long = table.reset_index().melt(id_vars=a, var_name=b, value_name="Count")
    fig = px.bar(long, x=a, y="Count", color=b, barmode="group")
    return _style(fig, f"{a} by {b}")


def time_line(data: pd.DataFrame, x: str, y: str) -> go.Figure:
    fig = px.line(data.sort_values(x), x=x, y=y, markers=True)
    return _style(fig, f"{y} over {x}")


def correlation_heatmap(corr: pd.DataFrame, method: str) -> go.Figure:
    fig = px.imshow(
        corr, zmin=-1, zmax=1, color_continuous_scale=CORRELATION_SCALE,
        text_auto=".2f", aspect="auto",
    )
    fig.update_layout(coloraxis_colorbar={"title": "r"})
    return _style(fig, f"{method.title()} correlation matrix")
