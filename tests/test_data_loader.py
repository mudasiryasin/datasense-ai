"""Tests for src.data_loader."""

import io
from pathlib import Path

import pandas as pd
import pytest

from src.data_loader import DatasetLoadError, get_file_extension, load_dataset

SAMPLE_CSV = Path(__file__).resolve().parent.parent / "sample_data" / "sample_customers.csv"


def as_file(content: bytes) -> io.BytesIO:
    return io.BytesIO(content)


def test_get_file_extension_is_lower_case():
    assert get_file_extension("Data.CSV") == ".csv"
    assert get_file_extension("report.final.xlsx") == ".xlsx"
    assert get_file_extension("no_extension") == ""


def test_valid_csv_loads():
    df = load_dataset(as_file(b"name,age\nAna,30\nBo,25\n"), "people.csv")
    assert df.shape == (2, 2)
    assert list(df.columns) == ["name", "age"]
    assert df["age"].tolist() == [30, 25]


def test_csv_with_non_utf8_encoding_loads():
    content = "city,value\nMünchen,1\nZürich,2\n".encode("cp1252")
    df = load_dataset(as_file(content), "cities.csv")
    assert df["city"].tolist() == ["München", "Zürich"]


def test_valid_xlsx_loads():
    buffer = io.BytesIO()
    pd.DataFrame({"x": [1, 2, 3], "y": ["a", "b", "c"]}).to_excel(buffer, index=False)
    df = load_dataset(as_file(buffer.getvalue()), "table.xlsx")
    assert df.shape == (3, 2)
    assert df["y"].tolist() == ["a", "b", "c"]


def test_sample_dataset_loads():
    with open(SAMPLE_CSV, "rb") as file:
        df = load_dataset(file, SAMPLE_CSV.name)
    assert df.shape == (80, 9)


@pytest.mark.parametrize("filename", ["notes.txt", "data.json", "old.xls", "no_extension"])
def test_unsupported_type_rejected(filename):
    with pytest.raises(DatasetLoadError, match="Unsupported file type"):
        load_dataset(as_file(b"a,b\n1,2\n"), filename)


def test_empty_csv_rejected():
    with pytest.raises(DatasetLoadError, match="empty"):
        load_dataset(as_file(b""), "empty.csv")


def test_headers_only_csv_rejected():
    with pytest.raises(DatasetLoadError, match="no data rows"):
        load_dataset(as_file(b"a,b,c\n"), "headers.csv")


def test_empty_workbook_rejected():
    buffer = io.BytesIO()
    pd.DataFrame().to_excel(buffer, index=False)
    with pytest.raises(DatasetLoadError):
        load_dataset(as_file(buffer.getvalue()), "blank.xlsx")


def test_corrupt_xlsx_rejected():
    with pytest.raises(DatasetLoadError, match="could not be"):
        load_dataset(as_file(b"this is not a real workbook"), "broken.xlsx")
