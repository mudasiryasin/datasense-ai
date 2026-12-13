"""Session-state helpers for the uploaded dataset.

The dataset lives only in Streamlit session state (memory) for the current
browser session. It is never written to disk or sent anywhere.
"""

import pandas as pd
import streamlit as st

from src.data_loader import DatasetLoadError, load_dataset

DATASET_KEY = "dataset"
FILENAME_KEY = "filename"
FILE_INFO_KEY = "file_info"
UPLOAD_ID_KEY = "upload_id"  # identifies the last processed upload
LOAD_ERROR_KEY = "load_error"
AI_INSIGHTS_KEY = "ai_insights"  # generated report, tied to one dataset


def get_dataset() -> pd.DataFrame | None:
    """The currently loaded dataset, or None if nothing is loaded."""
    return st.session_state.get(DATASET_KEY)


def get_filename() -> str:
    return st.session_state.get(FILENAME_KEY, "")


def dataset_signature() -> tuple | None:
    """Identifies the loaded dataset object, so results computed for one
    dataset are never shown for another."""
    df = get_dataset()
    return None if df is None else (get_filename(), id(df), df.shape)


def clear_dataset() -> None:
    """Remove the current dataset, any load error and results derived from it."""
    for key in (DATASET_KEY, FILENAME_KEY, FILE_INFO_KEY, LOAD_ERROR_KEY, AI_INSIGHTS_KEY):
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

    st.session_state[DATASET_KEY] = df
    st.session_state[FILENAME_KEY] = uploaded_file.name
    st.session_state[FILE_INFO_KEY] = {
        "type": uploaded_file.name.rsplit(".", 1)[-1].upper(),
        "size_bytes": uploaded_file.size,
    }
