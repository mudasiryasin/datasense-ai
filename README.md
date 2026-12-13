# DataSense AI

**AI-Powered Data Cleaning and Exploratory Data Analysis Assistant**

> 🚧 **Development in progress.** Dataset upload and profiling work today. Data-quality analysis, EDA, AI recommendations, cleaning and export are planned and not implemented yet.

## Overview

DataSense AI is a Streamlit web application that helps analysts and students prepare tabular datasets for analysis. The user uploads a CSV or Excel file. The app then profiles its structure, detects common data-quality problems (missing values, duplicates, inconsistent types, suspicious values, outliers and class imbalance) and presents exploratory analysis with interactive charts.

On top of these computed statistics, a large language model will explain the findings in plain language and recommend preprocessing steps. The user decides which cleaning operations to apply, then exports the cleaned dataset. The AI only interprets statistics the application has calculated; it does not edit the data itself.

## Features

| Module | Description | Status |
|---|---|---|
| Dataset upload | Load CSV and Excel (`.xlsx`) files with validation and clear error messages | ✅ Implemented |
| Overview & profiling | Preview, row/column counts, column profile, data-type summary, summary statistics, missing-value and duplicate counts | ✅ Implemented |
| Data quality | Type issues, suspicious values, outliers, class imbalance | Planned |
| Exploratory analysis | Distributions, correlations and relationships with interactive Plotly charts | Planned |
| AI recommendations | LLM-generated explanations and preprocessing suggestions | Planned |
| Data cleaning | User-selected cleaning operations | Planned |
| Export | Download the cleaned dataset and an analysis summary | Planned |

### Upload & Overview (implemented)

- **Upload**: one `.csv` or `.xlsx` file at a time. For Excel files, the first worksheet is read. CSV files are read as UTF-8, with fallback to Windows-1252 / Latin-1 for other encodings. Legacy `.xls` files are not supported.
- **Validation**: unsupported, empty, corrupt or unparseable files produce a clear message instead of a crash.
- **Overview**: rows, columns, total missing values and duplicate rows.
- **Dataset preview**: the first 10 rows.
- **Column profile**: pandas dtype, broad kind (numeric, text, categorical, datetime, boolean), non-null, missing, missing % and unique counts for every column, plus a count of columns per kind.
- **Summary statistics**: count, mean, standard deviation, minimum, quartiles and maximum for numeric columns; count, unique, most frequent value and its frequency for text columns.
- **Missing values & duplicates**: columns with missing values, sorted by missing %, and the number and percentage of duplicate rows. This is informational only; no data is changed.
- **File information**: file name, type, size and dimensions.

The loaded dataset stays available while you switch between pages during the session.

## Data Privacy

Uploaded files are processed **in memory only**. They are not written to disk, not stored in a database and not sent to any external service. The dataset is discarded when the browser session ends. No AI service is connected yet.

## Technology Stack

- **Python 3.13**
- **Streamlit**: user interface
- **pandas / NumPy**: data handling
- **Plotly**: interactive visualizations
- **SciPy / scikit-learn**: statistical analysis where needed
- **openpyxl**: Excel support
- **python-dotenv**: configuration via `.env`
- **LLM API**: provider to be selected in a later development step

## Project Structure

```text
datasense-ai/
├── app.py              # Streamlit entry point
├── README.md
├── requirements.txt
├── .gitignore
├── .env.example        # Template for environment variables
├── pytest.ini          # Test configuration
├── src/
│   ├── __init__.py
│   ├── data_loader.py  # CSV / Excel loading and validation
│   ├── profiler.py     # Overview, column profile and statistics
│   ├── data_quality.py # Data-quality checks
│   ├── eda.py          # Exploratory analysis and charts
│   ├── ai_insights.py  # LLM explanations and recommendations
│   ├── cleaner.py      # Cleaning operations
│   └── utils.py        # Shared helpers
├── assets/             # Images and static files
├── sample_data/
│   └── sample_customers.csv  # Synthetic demo dataset
└── tests/
    ├── test_data_loader.py
    ├── test_profiler.py
    └── test_app.py           # Streamlit interface tests
```

## Setup

Requires Python 3.12 or newer (developed on 3.13). Run these commands in Windows PowerShell from the `datasense-ai` folder:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

If PowerShell refuses to run the activation script, allow local scripts for your user account once, then activate again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

The app opens in your browser at <http://localhost:8501>. To try it, open **Upload & Overview** and upload `sample_data/sample_customers.csv`.

## Sample Data

`sample_data/sample_customers.csv` is a small synthetic dataset created for this project (80 rows, 9 columns: customer ID, age, gender, city, membership tier, annual income, total purchases, satisfaction score and signup date). It contains no real personal data. It deliberately includes a few missing values and one duplicated record so the profiling features have something to show.

## Running Tests

With the virtual environment activated:

```powershell
pytest
```

## Current Status

**Step 2: Dataset Upload and Profiling**

Implemented:

- CSV upload
- Excel (`.xlsx`) upload
- Dataset preview
- Basic overview metrics
- Column profiling
- Summary statistics
- Missing-value summary
- Duplicate detection (count only)

Not implemented yet: data cleaning, advanced data-quality analysis, EDA charts, AI recommendations, LLM integration and export. Their pages are placeholders.
