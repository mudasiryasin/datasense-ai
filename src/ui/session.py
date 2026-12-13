"""Session-state helpers for the uploaded dataset.

Two copies of the data live only in Streamlit session state (memory) for the
current browser session; they are never written to disk or sent anywhere:

- the ORIGINAL dataset, exactly as loaded, which cleaning never modifies;
- the WORKING dataset (key "dataset"), which every page analyses and which
  user-selected cleaning operations replace.

Each applied cleaning step is recorded in the cleaning history together with
the working dataset as it was before the step, which makes Undo possible.
"""

import pandas as pd
import streamlit as st

from src.data_loader import DatasetLoadError, load_dataset

DATASET_KEY = "dataset"  # the working dataset used by every page
ORIGINAL_KEY = "original_dataset"  # as uploaded; never modified
HISTORY_KEY = "cleaning_history"  # list of {"description", "previous"}
FILENAME_KEY = "filename"
FILE_INFO_KEY = "file_info"
UPLOAD_ID_KEY = "upload_id"  # identifies the last processed upload
LOAD_ERROR_KEY = "load_error"
AI_INSIGHTS_KEY = "ai_insights"  # generated report, tied to one dataset


def get_dataset() -> pd.DataFrame | None:
    """The current working dataset, or None if nothing is loaded."""
    return st.session_state.get(DATASET_KEY)


def get_original() -> pd.DataFrame | None:
    """The dataset exactly as uploaded, or None if nothing is loaded."""
    return st.session_state.get(ORIGINAL_KEY)


def get_history() -> list:
    """Applied cleaning steps, oldest first."""
    return st.session_state.get(HISTORY_KEY, [])


def ensure_original() -> None:
    """Make sure a separate original copy and a history exist for the
    working dataset (for example when a dataset was placed in session
    state directly rather than through an upload)."""
    df = get_dataset()
    if df is not None and ORIGINAL_KEY not in st.session_state:
        st.session_state[ORIGINAL_KEY] = df.copy(deep=True)
        st.session_state[HISTORY_KEY] = []


def apply_cleaning(new_df: pd.DataFrame, description: str) -> None:
    """Make ``new_df`` the working dataset and record the step for Undo.

    Any stored AI report is removed, because it describes the old data.
    """
    ensure_original()
    history = list(get_history())
    history.append({"description": description, "previous": get_dataset()})
    st.session_state[HISTORY_KEY] = history
    st.session_state[DATASET_KEY] = new_df
    st.session_state.pop(AI_INSIGHTS_KEY, None)


def undo_last_cleaning() -> str | None:
    """Restore the working dataset from before the last step.

    Returns the description of the undone step, or None if there was none.
    """
    history = list(get_history())
    if not history:
        return None
    last = history.pop()
    st.session_state[HISTORY_KEY] = history
    st.session_state[DATASET_KEY] = last["previous"]
    st.session_state.pop(AI_INSIGHTS_KEY, None)
    return last["description"]


def reset_to_original() -> None:
    """Discard all cleaning: the working dataset becomes a fresh copy of the
    original. The file name and file information are kept."""
    original = get_original()
    if original is None:
        return
    st.session_state[DATASET_KEY] = original.copy(deep=True)
    st.session_state[HISTORY_KEY] = []
    st.session_state.pop(AI_INSIGHTS_KEY, None)


def get_filename() -> str:
    return st.session_state.get(FILENAME_KEY, "")


def dataset_signature() -> tuple | None:
    """Identifies the loaded dataset object, so results computed for one
    dataset are never shown for another."""
    df = get_dataset()
    return None if df is None else (get_filename(), id(df), df.shape)


def current_ai_report() -> dict | None:
    """The stored AI report if it was generated for the current working
    dataset; None if there is none or it belongs to an older dataset."""
    stored = st.session_state.get(AI_INSIGHTS_KEY)
    if stored and stored.get("signature") == dataset_signature():
        return stored
    return None


def clear_dataset() -> None:
    """Remove the working and original datasets, the cleaning history, any
    load error and results derived from them."""
    for key in (DATASET_KEY, ORIGINAL_KEY, HISTORY_KEY, FILENAME_KEY, FILE_INFO_KEY,
                LOAD_ERROR_KEY, AI_INSIGHTS_KEY):
        st.session_state.pop(key, None)


def handle_upload(uploaded_file) -> None:
    """Load a newly uploaded file into session state.

    Each upload is processed once; later reruns reuse the stored DataFrame.
    """
    if uploaded_file is None or uploaded_file.file_id == st.session_state.get(UPLOAD_ID_KEY):
        return

    clear_dataset()
    st.session_state[UPLOAD_ID_KEY] = uploaded_file.file_id
    try:
        df = load_dataset(uploaded_file, uploaded_file.name)
    except DatasetLoadError as error:
        st.session_state[LOAD_ERROR_KEY] = str(error)
        return
    except Exception:  # never let a bad file crash the app
        st.session_state[LOAD_ERROR_KEY] = (
            "An unexpected error occurred while reading this file. "
            "Please check that it is a valid CSV or Excel file."
        )
        return

    # Two independent copies: cleaning only ever replaces the working one.
    st.session_state[ORIGINAL_KEY] = df
    st.session_state[DATASET_KEY] = df.copy(deep=True)
    st.session_state[HISTORY_KEY] = []
    st.session_state[FILENAME_KEY] = uploaded_file.name
    st.session_state[FILE_INFO_KEY] = {
        "type": uploaded_file.name.rsplit(".", 1)[-1].upper(),
        "size_bytes": uploaded_file.size,
    }
