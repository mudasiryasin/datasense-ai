"""Tests for the original / working dataset model in src.ui.session.

Session state is replaced by a plain dict, so the helpers can be tested
without running Streamlit.
"""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from streamlit.runtime.uploaded_file_manager import UploadedFile, UploadedFileRec

from src import cleaner
from src.ui import session

SAMPLE_CSV = Path(__file__).resolve().parent.parent / "sample_data" / "sample_customers.csv"


@pytest.fixture
def state(monkeypatch) -> dict:
    fake_state = {}
    monkeypatch.setattr(session, "st", SimpleNamespace(session_state=fake_state))
    return fake_state


def upload(name: str, data: bytes, file_id: str):
    session.handle_upload(UploadedFile(UploadedFileRec(file_id, name, "text/csv", data), None))


@pytest.fixture
def loaded(state) -> dict:
    upload(SAMPLE_CSV.name, SAMPLE_CSV.read_bytes(), "first")
    return state


def test_upload_creates_independent_copies(loaded):
    original, working = session.get_original(), session.get_dataset()
    assert original is not working
    assert original.equals(working)
    assert session.get_history() == []
    working.loc[0, "age"] = -1  # even an in-place change must not reach the original
    assert original.loc[0, "age"] != -1


def test_apply_changes_only_working_copy(loaded):
    original_before = session.get_original().copy()
    loaded["ai_insights"] = {"text": "old report"}
    session.apply_cleaning(cleaner.remove_duplicates(session.get_dataset()), "Removed duplicates")

    assert len(session.get_dataset()) == 79
    assert session.get_original().equals(original_before)
    assert [h["description"] for h in session.get_history()] == ["Removed duplicates"]
    assert "ai_insights" not in loaded  # stale report invalidated


def test_signature_changes_after_cleaning(loaded):
    before = session.dataset_signature()
    session.apply_cleaning(cleaner.remove_duplicates(session.get_dataset()), "Removed duplicates")
    assert session.dataset_signature() != before


def test_undo_restores_previous_states(loaded):
    states = [session.get_dataset()]
    session.apply_cleaning(cleaner.remove_duplicates(states[-1]), "step 1")
    states.append(session.get_dataset())
    session.apply_cleaning(cleaner.fill_missing(states[-1], "annual_income", cleaner.MEDIAN), "step 2")

    loaded["ai_insights"] = {"text": "report"}
    assert session.undo_last_cleaning() == "step 2"
    assert session.get_dataset().equals(states[1])
    assert "ai_insights" not in loaded
    assert session.undo_last_cleaning() == "step 1"
    assert session.get_dataset().equals(states[0])
    assert session.undo_last_cleaning() is None  # nothing left to undo
    assert session.get_history() == []


def test_reset_restores_original_and_keeps_file_info(loaded):
    session.apply_cleaning(cleaner.remove_duplicates(session.get_dataset()), "step 1")
    loaded["ai_insights"] = {"text": "report"}
    session.reset_to_original()

    assert session.get_dataset().equals(session.get_original())
    assert session.get_dataset() is not session.get_original()
    assert session.get_history() == []
    assert "ai_insights" not in loaded
    assert session.get_filename() == SAMPLE_CSV.name
    assert loaded[session.FILE_INFO_KEY]["type"] == "CSV"


def test_new_upload_replaces_both_and_clears_history(loaded):
    session.apply_cleaning(cleaner.remove_duplicates(session.get_dataset()), "step 1")
    upload("other.csv", b"a,b\n1,2\n3,4\n", "second")
    assert session.get_filename() == "other.csv"
    assert session.get_original().shape == (2, 2)
    assert session.get_dataset().shape == (2, 2)
    assert session.get_history() == []


def test_remove_dataset_clears_everything(loaded):
    session.apply_cleaning(cleaner.remove_duplicates(session.get_dataset()), "step 1")
    loaded["ai_insights"] = {"text": "report"}
    session.clear_dataset()
    for key in ["dataset", "original_dataset", "cleaning_history", "filename",
                "file_info", "ai_insights"]:
        assert key not in loaded


def test_ensure_original_for_directly_placed_dataset(state):
    state["dataset"] = pd.DataFrame({"a": [1, 2]})
    session.ensure_original()
    assert session.get_original().equals(state["dataset"])
    assert session.get_original() is not state["dataset"]
    assert session.get_history() == []
