"""Dataset loading.

Reads an uploaded CSV or Excel (.xlsx) file into a pandas DataFrame and
checks that it contains usable data. Files are read directly from memory;
nothing is written to disk.

Any problem is reported by raising ``DatasetLoadError`` with a message that
is safe to show to the user.
"""

from pathlib import Path
from typing import BinaryIO
import zipfile

import pandas as pd

SUPPORTED_EXTENSIONS = (".csv", ".xlsx")

# Tried in order when reading CSV files. latin-1 accepts any byte sequence,
# so it acts as the final fallback.
CSV_ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")


class DatasetLoadError(Exception):
    """Raised when an uploaded file cannot be turned into a usable dataset."""


def get_file_extension(filename: str) -> str:
    """Return the lower-case extension of a filename, e.g. '.csv'."""
    return Path(filename).suffix.lower()


def load_dataset(file: BinaryIO, filename: str) -> pd.DataFrame:
    """Load a CSV or Excel file into a validated DataFrame.

    Args:
        file: A binary file-like object (such as a Streamlit UploadedFile).
        filename: The original file name, used to detect the file type.

    Raises:
        DatasetLoadError: if the type is unsupported or the file cannot be
            read or contains no usable data.
    """
    extension = get_file_extension(filename)

    if extension == ".csv":
        df = read_csv_file(file)
    elif extension == ".xlsx":
        df = read_excel_file(file)
    else:
        supported = ", ".join(SUPPORTED_EXTENSIONS)
        raise DatasetLoadError(
            f"Unsupported file type '{extension or 'none'}'. "
            f"Please upload one of: {supported}."
        )

    validate_dataset(df)
    return df


def read_csv_file(file: BinaryIO) -> pd.DataFrame:
    """Read a CSV file, retrying with fallback encodings if needed."""
    for encoding in CSV_ENCODINGS:
        file.seek(0)
        try:
            return pd.read_csv(file, encoding=encoding)
        except UnicodeDecodeError:
            continue  # try the next encoding
        except pd.errors.EmptyDataError:
            raise DatasetLoadError("The CSV file is empty.") from None
        except pd.errors.ParserError as error:
            raise DatasetLoadError(
                f"The CSV file could not be parsed. Check that it is a valid, "
                f"consistently delimited file. Details: {error}"
            ) from None

    # Not reachable in practice because latin-1 decodes any bytes.
    raise DatasetLoadError("The CSV file's text encoding could not be read.")


def read_excel_file(file: BinaryIO) -> pd.DataFrame:
    """Read the first worksheet of an .xlsx workbook."""
    file.seek(0)
    try:
        return pd.read_excel(file, sheet_name=0, engine="openpyxl")
    except (zipfile.BadZipFile, KeyError, OSError):
        raise DatasetLoadError(
            "The Excel file could not be opened. It may be corrupt or not a "
            "real .xlsx workbook."
        ) from None
    except Exception as error:  # openpyxl raises many different error types
        raise DatasetLoadError(
            f"The Excel file could not be read. Details: {error}"
        ) from None


def validate_dataset(df: pd.DataFrame) -> None:
    """Check that a loaded DataFrame contains at least one row and column.

    Raises:
        DatasetLoadError: if the dataset has no columns or no data rows.
    """
    if df.shape[1] == 0:
        raise DatasetLoadError("The file does not contain any columns.")
    if df.shape[0] == 0:
        raise DatasetLoadError(
            "The file contains column headers but no data rows."
        )
    if df.isna().all().all():
        raise DatasetLoadError("The file contains no usable data: every cell is empty.")
