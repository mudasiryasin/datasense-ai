"""AI insights: LLM interpretation of the locally computed analysis.

All statistics come from the deterministic modules (profiler, data_quality,
eda). This module:

1. builds a compact, structured *analysis context* from those results,
2. turns it into a prompt with strict grounding rules, and
3. sends it to Groq only when the user asks, returning the model's report.

Privacy: the raw DataFrame is never sent. The context holds dimensions,
column names and types, aggregate statistics and quality/EDA findings.
Values from possible identifier and other high-cardinality columns are
never included, category labels are shortened, and every list is capped.
"""

import json
import os

import pandas as pd
from dotenv import load_dotenv

from src import data_quality as dq
from src import eda, profiler

DEFAULT_MODEL = "openai/gpt-oss-20b"
TEMPERATURE = 0.2
MAX_COMPLETION_TOKENS = 3000  # includes the model's internal reasoning tokens
REQUEST_TIMEOUT_SECONDS = 60
PLACEHOLDER_KEY = "your_groq_api_key_here"

# Context size limits.
MAX_COLUMNS_LISTED = 50
MAX_MISSING = 10
MAX_OUTLIERS = 10
MAX_INCONSISTENCIES = 8
MAX_NUMERIC_SUMMARIES = 12
MAX_CATEGORICAL_SUMMARIES = 8
MAX_CORRELATIONS = 5
MAX_CLASSES = 10
MAX_LABEL_LENGTH = 40
CATEGORY_VALUE_LIMIT = 20  # columns with more distinct values never send values

REPORT_SECTIONS = [
    "Dataset Overview",
    "Key Data Quality Findings",
    "Exploratory Findings",
    "Recommended Preprocessing",
    "Cautions",
]

SYSTEM_PROMPT = """You are a careful data science analysis assistant inside the DataSense AI application.

You receive a JSON summary of analysis that the application has ALREADY computed locally with pandas/NumPy. You do not have the raw dataset and must never claim to have seen individual rows.

Rules:
1. Base every statement only on the supplied JSON. Do not invent statistics, percentages, column names, values or findings. If a number is not in the JSON, do not state it.
2. If the evidence is insufficient to conclude something, say that more information or domain knowledge is needed.
3. Clearly separate observations (what the analysis shows) from recommendations (what the user could consider doing).
4. Correlation is association, not causation. Never imply that one variable causes another. Prefer stating the coefficient itself (for example "r = 0.62"). Do not invent your own strength categories; if you add a strength word, use exactly these project-level guidelines (practical conventions for this application, not universal statistical laws): |r| < 0.30 weak; 0.30 <= |r| < 0.50 moderate; 0.50 <= |r| < 0.70 moderately strong; |r| >= 0.70 strong. These four labels (weak, moderate, moderately strong, strong) are the ONLY allowed correlation labels; never use any other wording such as "negligible", "very weak", "moderately weak", "moderate-to-strong" or "highly correlated". If unsure, quote the r value without a label.
5. IQR outliers are POTENTIAL outliers: statistical flags, not confirmed errors. Check numeric_summary: if a flagged column has a small, bounded, discrete range (for example min 1 and max 5, like a 1-5 rating scale), say explicitly that the flags may be valid endpoint values of that scale, recommend domain review first, and do NOT recommend capping, transformation or removal merely because the IQR rule flagged them; such treatment needs additional evidence.
   IQR bounds are thresholds, not observed values: "lower_bound" and "upper_bound" are IQR decision thresholds, NOT the observed minimum or maximum. A negative lower bound does NOT mean the data contains negative values. Before saying flagged values are unusually low or high, consult the observed min and max in numeric_summary. Never claim negative values exist unless the observed min in numeric_summary is negative, and never describe a value as present in the data merely because it appears as an IQR bound.
6. Possible identifier columns are heuristic flags and may be false positives; be cautious.
7. The JSON describes the current working dataset. The user may already have cleaned it, and you are not told whether they have. Never say or imply that any cleaning, removal, imputation or transformation has been performed, and never state that none has been performed. Phrase recommendations as suggestions ("consider ...", "review ...").
8. If a column is stored as text/categorical but its name strongly suggests a date or time (for example it contains "date", "time", "timestamp", "created" or "updated", such as "signup_date"), recommend first validating that it holds date/time values and parsing it to a datetime type if appropriate, BEFORE suggesting categorical encoding, hashing or dimensionality reduction for it. This is a recommendation only.
9. Skewness: report the numeric skewness value and, optionally, its direction (positive = right skew, negative = left skew). Do not add unsupported qualitative labels such as "mildly", "moderately", "highly" or "severely" skewed; no skewness scale is supplied.
10. Percentage denominators differ: missing-value percentages are percentages of total rows; outlier percentages are percentages of valid (non-missing, finite) values in that column. Keep these meanings clear; never put both under one shared, ambiguous heading such as "% of Valid".
11. Be concise and practical. Use Markdown."""


class AIInsightsError(Exception):
    """A user-facing error from AI generation.

    ``kind`` is 'configuration' (fix settings), 'temporary' (try again later)
    or 'response' (the model returned something unusable).
    """

    def __init__(self, message: str, kind: str):
        super().__init__(message)
        self.kind = kind


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def get_settings() -> tuple:
    """Return (api_key or None, model) from the environment / local .env."""
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key == PLACEHOLDER_KEY:
        api_key = None
    model = os.getenv("GROQ_MODEL", "").strip() or DEFAULT_MODEL
    return api_key, model


# ---------------------------------------------------------------------------
# Analysis context
# ---------------------------------------------------------------------------

def _round(value, digits: int = 3):
    """Round floats for a compact context; leave other values unchanged."""
    if isinstance(value, float):
        return round(value, digits)
    return value


def _label(value) -> str:
    """Shorten a category label so long free text is never sent in full."""
    text = str(value)
    return text if len(text) <= MAX_LABEL_LENGTH else text[: MAX_LABEL_LENGTH - 1] + "…"


def _records(table: pd.DataFrame, columns: dict, limit: int) -> list:
    """Rename and round the first ``limit`` rows of a findings table."""
    rows = table.head(limit)[list(columns)].rename(columns=columns)
    return [{k: _round(v) for k, v in row.items()} for row in rows.to_dict("records")]


def build_analysis_context(df: pd.DataFrame, target_column: str | None = None) -> dict:
    """Compact, JSON-serialisable summary of the local analysis.

    Reuses profiler, data_quality and eda results. Contains no data rows.
    """
    quality = dq.generate_quality_summary(df, target_column)
    snapshot = eda.eda_snapshot(df)
    overview = profiler.dataset_overview(df)
    identifiers = set(quality["identifiers"]["Column"])

    kinds = {str(c): profiler.column_kind(df[c]) for c in df.columns}
    counts = eda.column_group_counts(df)

    context = {
        "dataset": {
            "rows": overview["rows"],
            "columns": overview["columns"],
            "numeric_columns": counts["numeric"],
            "categorical_columns": counts["categorical"],
            "datetime_columns": counts["datetime"],
            "column_types": dict(list(kinds.items())[:MAX_COLUMNS_LISTED]),
            "column_types_truncated": len(kinds) > MAX_COLUMNS_LISTED,
        },
        "missing_values": {
            "total_missing_cells": quality["totals"]["missing_cells"],
            "columns_with_missing": len(quality["missing"]),
            "top_columns": _records(
                quality["missing"],
                {"Column": "column", "Missing": "missing", "Missing %": "missing_pct",
                 "Severity": "severity"},
                MAX_MISSING,
            ),
        },
        "duplicates": {
            "duplicate_rows": quality["duplicates"]["count"],
            "duplicate_pct": quality["duplicates"]["pct"],
        },
        "column_quality": _column_quality(df, quality, identifiers),
        "numeric_quality": {
            "potential_outliers_iqr": _records(
                quality["outliers"],
                {"Column": "column", "Outliers": "count", "Outlier %": "pct_of_valid",
                 "Lower Bound": "lower_bound", "Upper Bound": "upper_bound"},
                MAX_OUTLIERS,
            ),
            "infinite_values": _records(
                quality["infinite"], {"Column": "column", "Total": "count"}, MAX_OUTLIERS
            ),
        },
        "class_balance": _class_balance(quality, target_column),
        "numeric_summary": _numeric_summary(df),
        "eda": _eda_summary(df, snapshot, identifiers),
        "methods": {
            "missing_severity": "Low < 5%, Moderate 5% to < 20%, High >= 20% of rows",
            "outliers": "IQR rule: outside Q1 - 1.5*IQR or Q3 + 1.5*IQR",
            "near_constant": f"one value >= {dq.NEAR_CONSTANT_PCT:g}% of non-null values",
            "correlation": "Pearson, pairwise complete observations",
        },
    }
    return context


def _column_quality(df: pd.DataFrame, quality: dict, identifiers: set) -> dict:
    # Label variants are only sent for low-cardinality, non-identifier columns.
    safe = {str(c) for c in df.columns
            if str(c) not in identifiers and df[c].nunique() <= CATEGORY_VALUE_LIMIT}
    inconsistencies = quality["categories"]
    inconsistencies = inconsistencies[inconsistencies["Column"].isin(safe)]
    return {
        "constant_columns": quality["constant"]["Column"].tolist(),
        "near_constant_columns": [
            {"column": r["Column"], "dominant_value": _label(r["Dominant Value"]),
             "dominant_pct": _round(r["Dominant %"])}
            for r in quality["near_constant"].to_dict("records")
        ],
        "possible_identifiers": _records(
            quality["identifiers"],
            {"Column": "column", "Unique %": "unique_pct", "Reason": "reason"},
            MAX_COLUMNS_LISTED,
        ),
        "category_inconsistencies": [
            {"column": r["Column"], "normalized_label": _label(r["Normalized"]),
             "variants_with_counts": r["Variants"][:160], "rows_affected": r["Rows Affected"]}
            for r in inconsistencies.head(MAX_INCONSISTENCIES).to_dict("records")
        ],
    }


def _class_balance(quality: dict, target_column: str | None) -> dict | None:
    balance = quality["class_balance"]
    if balance is None:
        return None
    result = {
        "target_column": target_column,
        "applicable": balance["applicable"],
        "reason_if_not_applicable": balance["reason"] or None,
    }
    if balance["applicable"]:
        classes = balance["table"].head(MAX_CLASSES)
        result.update(
            n_classes=balance["n_classes"],
            smallest_class_pct=balance["minority_pct"],
            imbalance_threshold_pct=balance["threshold_pct"],
            potential_imbalance=balance["imbalanced"],
            class_percentages={_label(c): _round(p) for c, p in
                               zip(classes["Class"], classes["Percentage"])},
        )
    return result


def _numeric_summary(df: pd.DataFrame) -> dict:
    summary = {}
    for column in eda.get_numeric_columns(df)[:MAX_NUMERIC_SUMMARIES]:
        stats = eda.describe_numeric(df, column)
        summary[str(column)] = {k: _round(v) for k, v in stats.items()}
    return summary


def _eda_summary(df: pd.DataFrame, snapshot: dict, identifiers: set) -> dict:
    categorical = []
    high_cardinality = []
    for column, info in snapshot["categorical"].items():
        if column in identifiers or info["unique"] > CATEGORY_VALUE_LIMIT:
            high_cardinality.append({"column": str(column), "distinct_values": info["unique"]})
        elif info["top"] is not None:
            categorical.append({
                "column": str(column),
                "distinct_values": info["unique"],
                "most_frequent": _label(info["top"]),
                "most_frequent_pct": info["top_pct"],
                "missing": info["missing"],
            })

    largest, skewed = snapshot["largest_std"], snapshot["most_skewed"]
    pairs = eda.strongest_correlations(eda.compute_correlations(df), MAX_CORRELATIONS)
    return {
        "largest_std": {"column": largest[0], "std": _round(largest[1])} if largest else None,
        "most_skewed": {"column": skewed[0], "skewness": _round(skewed[1])} if skewed else None,
        "strongest_correlations": [
            {"feature_a": str(a), "feature_b": str(b), "r": _round(float(r))}
            for a, b, r in pairs.itertuples(index=False)
        ],
        "categorical_summary": categorical[:MAX_CATEGORICAL_SUMMARIES],
        "high_cardinality_text_columns": high_cardinality[:MAX_CATEGORICAL_SUMMARIES],
    }


# ---------------------------------------------------------------------------
# Prompt and API call
# ---------------------------------------------------------------------------

def build_messages(context: dict) -> list:
    """System and user messages for the chat completion."""
    sections = "\n".join(f"## {name}" for name in REPORT_SECTIONS)
    user_prompt = (
        "Here is the locally computed analysis of the user's dataset as JSON:\n\n"
        f"```json\n{json.dumps(context, indent=1, default=str)}\n```\n\n"
        "Write a concise report using exactly these Markdown section headings, in this order:\n"
        f"{sections}\n\n"
        "Guidance:\n"
        "- Dataset Overview: interpret the overall structure (size, column types).\n"
        "- Key Data Quality Findings: the most important detected issues, with their figures.\n"
        "- Exploratory Findings: notable distribution, skewness, category and correlation "
        "patterns. Describe correlations as associations only, quoting r values and using "
        "only the project strength guidelines from the system instructions.\n"
        "- Recommended Preprocessing: practical, conditional, evidence-based suggestions "
        "(for example: investigate missing values, consider removing exact duplicates, "
        "review identifier-like fields, consider standardising inconsistent labels, "
        "investigate potential outliers, consider suitable encoding or scaling later). "
        "For potential outliers in bounded rating-like columns, recommend domain review "
        "rather than capping or removal. For date-like text columns, recommend validating "
        "and parsing them as dates before any encoding. Do not comment on whether any cleaning has already been applied.\n"
        "- Cautions: limitations such as correlation not implying causation, outlier flags "
        "being statistical, identifier heuristics producing false positives, and the need "
        "for domain knowledge.\n\n"
        "Only use figures that appear in the JSON. If something cannot be determined from "
        "it, say so instead of guessing."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def _create_client(api_key: str):
    """Create the Groq client (imported lazily; replaced by a mock in tests)."""
    from groq import Groq

    return Groq(api_key=api_key, timeout=REQUEST_TIMEOUT_SECONDS, max_retries=1)


def generate_ai_insights(context: dict, api_key: str, model: str, client=None) -> dict:
    """Send the context to Groq and return {'text', 'model', 'truncated'}.

    No tools, browsing or function calling are enabled: the model only sees
    the messages built from ``context``.

    Raises:
        AIInsightsError: with a short, user-safe message (never the API key).
    """
    import groq

    if not api_key:
        raise AIInsightsError(
            "AI Insights requires a Groq API key. Add GROQ_API_KEY to your local .env file.",
            "configuration",
        )
    client = client or _create_client(api_key)
    try:
        response = client.chat.completions.create(
            model=model,
            messages=build_messages(context),
            temperature=TEMPERATURE,
            max_completion_tokens=MAX_COMPLETION_TOKENS,
        )
    except groq.AuthenticationError:
        raise AIInsightsError(
            "The Groq API key was rejected. Check GROQ_API_KEY in your .env file.",
            "configuration") from None
    except groq.PermissionDeniedError:
        raise AIInsightsError(
            f"This API key is not permitted to use the model '{model}'.",
            "configuration") from None
    except groq.NotFoundError:
        raise AIInsightsError(
            f"The model '{model}' is not available. Check GROQ_MODEL in your .env file.",
            "configuration") from None
    except groq.BadRequestError:
        raise AIInsightsError(
            f"Groq rejected the request for model '{model}'. Check GROQ_MODEL in your .env file.",
            "configuration") from None
    except groq.RateLimitError:
        raise AIInsightsError(
            "The Groq rate limit was reached. Please wait a moment and try again.",
            "temporary") from None
    except groq.APIConnectionError:  # includes timeouts
        raise AIInsightsError(
            "Could not reach Groq. Check your internet connection and try again.",
            "temporary") from None
    except groq.APIStatusError as error:
        raise AIInsightsError(
            f"Groq returned an error (HTTP {error.status_code}). Please try again later.",
            "temporary") from None
    except Exception:
        raise AIInsightsError(
            "An unexpected error occurred while contacting Groq.", "temporary") from None

    return _extract_text(response, model)


def _extract_text(response, model: str) -> dict:
    """Pull the report text out of a chat completion response."""
    try:
        choice = response.choices[0]
        text = (choice.message.content or "").strip()
        finish_reason = getattr(choice, "finish_reason", None)
    except (AttributeError, IndexError, TypeError):
        raise AIInsightsError("Groq returned a response in an unexpected format.",
                              "response") from None
    if not text:
        raise AIInsightsError("Groq returned an empty response. Please try again.", "response")
    return {"text": text, "model": model, "truncated": finish_reason == "length"}
