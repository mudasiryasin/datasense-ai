"""Tests for src.ai_insights. No real API calls are made (see conftest.py)."""

import json
from pathlib import Path

import groq
import httpx
import numpy as np
import pandas as pd
import pytest

from src import ai_insights as ai
from tests.conftest import FakeClient, make_response

SAMPLE_CSV = Path(__file__).resolve().parent.parent / "sample_data" / "sample_customers.csv"
REQUEST = httpx.Request("POST", "https://api.groq.test/chat")


@pytest.fixture
def sample() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_CSV)


def leaves(value):
    """Every key and scalar value in a nested dict/list structure."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from leaves(item)
    elif isinstance(value, list):
        for item in value:
            yield from leaves(item)
    else:
        yield value


def keyed_leaves(value, key=None):
    """(key, scalar) pairs for every scalar in a nested structure."""
    if isinstance(value, dict):
        for k, item in value.items():
            yield from keyed_leaves(item, k)
    elif isinstance(value, list):
        for item in value:
            yield from keyed_leaves(item, key)
    else:
        yield key, value


def lists(value):
    """Every list inside a nested structure."""
    if isinstance(value, dict):
        for item in value.values():
            yield from lists(item)
    elif isinstance(value, list):
        yield value
        for item in value:
            yield from lists(item)


# --- Context builder -------------------------------------------------------

def test_context_sections_and_dimensions(sample):
    context = ai.build_analysis_context(sample)
    assert set(context) == {"dataset", "missing_values", "duplicates", "column_quality",
                            "numeric_quality", "class_balance", "numeric_summary", "eda",
                            "methods"}
    assert context["dataset"]["rows"] == 80
    assert context["dataset"]["columns"] == 9
    assert context["dataset"]["numeric_columns"] == 4
    assert context["class_balance"] is None  # no target selected
    json.dumps(context)  # must be JSON-serialisable


def test_context_includes_quality_findings(sample):
    context = ai.build_analysis_context(sample)
    assert context["missing_values"]["total_missing_cells"] == 12
    assert context["missing_values"]["top_columns"][0]["column"] == "annual_income"
    assert context["duplicates"]["duplicate_rows"] == 1
    quality = context["column_quality"]
    assert [i["column"] for i in quality["possible_identifiers"]] == ["customer_id"]
    assert {i["column"] for i in quality["category_inconsistencies"]} == {"gender", "city"}
    outliers = {o["column"] for o in context["numeric_quality"]["potential_outliers_iqr"]}
    assert "satisfaction_score" in outliers


def test_context_includes_eda_findings(sample):
    eda = ai.build_analysis_context(sample)["eda"]
    top = eda["strongest_correlations"][0]
    assert {top["feature_a"], top["feature_b"]} == {"annual_income", "total_purchases"}
    assert len(eda["strongest_correlations"]) <= ai.MAX_CORRELATIONS
    assert eda["most_skewed"]["column"] == "annual_income"
    assert {c["column"] for c in eda["categorical_summary"]} == {"gender", "city", "membership_tier"}


def test_context_class_balance_with_target(sample):
    balance = ai.build_analysis_context(sample, "membership_tier")["class_balance"]
    assert balance["applicable"] and balance["potential_imbalance"]
    assert balance["class_percentages"]["Gold"] == 10.0


# --- Privacy ---------------------------------------------------------------

def make_private_dataset(rows: int) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    return pd.DataFrame({
        "patient_id": [f"P{i:05d}" for i in range(rows)],
        "email": [f"person{i}@example.com" for i in range(rows)],
        "notes": [f"free text note number {i} about this person" for i in range(rows)],
        "group": rng.choice(["A", "B", "a"], rows),
        "score": rng.normal(50, 10, rows),
    })


def test_no_row_level_values_are_sent():
    df = make_private_dataset(200)
    context = ai.build_analysis_context(df, "group")
    sent = {str(v) for v in leaves(context)}

    # No identifier, email or free-text cell value appears anywhere.
    for column in ["patient_id", "email", "notes"]:
        assert sent.isdisjoint(set(df[column])), column
    # Numeric cell values only appear as the column min/max summary statistics.
    cells = set(df["score"].round(3))
    matches = {k for k, v in keyed_leaves(context) if isinstance(v, float) and v in cells}
    assert matches <= {"min", "max"}
    # No list is as long as a column: nothing is sent row by row.
    assert all(len(items) < len(df) for items in lists(context))


def test_context_size_does_not_grow_with_rows():
    small = len(json.dumps(ai.build_analysis_context(make_private_dataset(100))))
    large = len(json.dumps(ai.build_analysis_context(make_private_dataset(5000))))
    assert large < small * 1.2


def test_long_labels_are_shortened():
    df = pd.DataFrame({"comment": ["x" * 300] * 25 + ["short"]})
    context = ai.build_analysis_context(df)
    labels = [c["most_frequent"] for c in context["eda"]["categorical_summary"]]
    assert labels and all(len(label) <= ai.MAX_LABEL_LENGTH for label in labels)


# --- Prompt ----------------------------------------------------------------

def test_prompt_contents(sample):
    context = ai.build_analysis_context(sample)
    system, user = ai.build_messages(context)
    assert system["role"] == "system" and user["role"] == "user"
    assert json.dumps(context, indent=1) in user["content"]  # supplied context
    assert "Do not invent statistics" in system["content"]   # anti-hallucination
    assert "never claim to have seen individual rows" in system["content"]
    assert "Correlation is association, not causation" in system["content"]
    assert "POTENTIAL outliers" in system["content"]
    assert "never state that none has been performed" in system["content"]
    for section in ai.REPORT_SECTIONS:
        assert f"## {section}" in user["content"]


def test_prompt_correlation_strength_guidelines():
    system = ai.build_messages({})[0]["content"]
    assert "Do not invent your own strength categories" in system
    for rule in ["|r| < 0.30 weak", "0.30 <= |r| < 0.50 moderate",
                 "0.50 <= |r| < 0.70 moderately strong", "|r| >= 0.70 strong"]:
        assert rule in system
    assert "not universal statistical laws" in system


def test_prompt_only_allowed_correlation_labels():
    system = ai.build_messages({})[0]["content"]
    assert "ONLY allowed correlation labels" in system
    assert "never use any other wording" in system
    for banned in ["negligible", "very weak", "moderate-to-strong", "highly correlated"]:
        assert f'"{banned}"' in system  # listed as forbidden examples
    assert "quote the r value without a label" in system


def test_prompt_iqr_bounds_are_thresholds():
    system = ai.build_messages({})[0]["content"]
    assert "IQR bounds are thresholds, not observed values" in system
    assert "NOT the observed minimum or maximum" in system
    assert "A negative lower bound does NOT mean the data contains negative values" in system
    assert "consult the observed min and max in numeric_summary" in system
    assert "Never claim negative values exist unless the observed min" in system


def test_prompt_no_unsupported_skewness_labels():
    system = ai.build_messages({})[0]["content"]
    assert "report the numeric skewness value" in system
    assert "Do not add unsupported qualitative labels" in system
    assert "no skewness scale is supplied" in system


def test_prompt_percentage_denominators():
    system = ai.build_messages({})[0]["content"]
    assert "missing-value percentages are percentages of total rows" in system
    assert "outlier percentages are percentages of valid" in system
    assert '"% of Valid"' in system


def test_prompt_bounded_scale_outlier_caution():
    system, user = (m["content"] for m in ai.build_messages({}))
    assert "small, bounded, discrete range" in system
    assert "valid endpoint values" in system
    assert "do NOT recommend capping, transformation or removal merely because" in system
    assert "domain review" in user


def test_prompt_date_like_text_columns():
    system, user = (m["content"] for m in ai.build_messages({}))
    assert "name strongly suggests a date or time" in system
    assert "parsing it to a datetime type" in system
    assert "BEFORE suggesting categorical encoding, hashing or dimensionality reduction" in system
    assert "parsing them as dates before any encoding" in user


# --- Settings --------------------------------------------------------------

def test_settings_missing_and_placeholder_key(monkeypatch):
    assert ai.get_settings() == (None, ai.DEFAULT_MODEL)
    monkeypatch.setenv("GROQ_API_KEY", ai.PLACEHOLDER_KEY)
    assert ai.get_settings()[0] is None


def test_settings_from_environment(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_MODEL", "some/other-model")
    assert ai.get_settings() == ("test-key", "some/other-model")


# --- API wrapper -----------------------------------------------------------

def test_successful_generation():
    client = FakeClient(content="  ## Dataset Overview\nText.  ")
    result = ai.generate_ai_insights({"dataset": {}}, "test-key", "model-x", client=client)
    assert result == {"text": "## Dataset Overview\nText.", "model": "model-x", "truncated": False}
    call = client.calls[0]
    assert call["model"] == "model-x"
    assert call["temperature"] == ai.TEMPERATURE
    assert "tools" not in call  # no tools / function calling


def test_missing_key_is_configuration_error():
    with pytest.raises(ai.AIInsightsError) as info:
        ai.generate_ai_insights({}, None, "model-x", client=FakeClient())
    assert info.value.kind == "configuration"


@pytest.mark.parametrize("content", [None, "", "   "])
def test_empty_response(content):
    client = FakeClient(content=content)
    with pytest.raises(ai.AIInsightsError) as info:
        ai.generate_ai_insights({}, "test-key", "model-x", client=client)
    assert info.value.kind == "response"


def test_malformed_response():
    client = FakeClient()
    client.chat.completions.create = lambda **kwargs: object()  # no .choices
    with pytest.raises(ai.AIInsightsError) as info:
        ai.generate_ai_insights({}, "test-key", "model-x", client=client)
    assert info.value.kind == "response"


def test_truncated_response_is_flagged():
    client = FakeClient()
    client.chat.completions.create = lambda **kwargs: make_response("Partial", "length")
    assert ai.generate_ai_insights({}, "k", "m", client=client)["truncated"] is True


def status_error(cls, code):
    return cls("error", response=httpx.Response(code, request=REQUEST), body=None)


@pytest.mark.parametrize("error, kind", [
    (status_error(groq.AuthenticationError, 401), "configuration"),
    (status_error(groq.NotFoundError, 404), "configuration"),
    (status_error(groq.RateLimitError, 429), "temporary"),
    (status_error(groq.InternalServerError, 500), "temporary"),
    (groq.APIConnectionError(request=REQUEST), "temporary"),
    (groq.APITimeoutError(request=REQUEST), "temporary"),
    (RuntimeError("boom"), "temporary"),
])
def test_api_errors_are_mapped(error, kind):
    client = FakeClient(error=error)
    with pytest.raises(ai.AIInsightsError) as info:
        ai.generate_ai_insights({}, "dummy-test-key", "model-x", client=client)
    assert info.value.kind == kind
    assert "dummy-test-key" not in str(info.value)  # the key is never shown
