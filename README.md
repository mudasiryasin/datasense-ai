# DataSense AI

**AI-Powered Data Cleaning and Exploratory Data Analysis Assistant**

> 🚧 **Development in progress.** Dataset upload, profiling, data-quality analysis and exploratory analysis work today. Data cleaning, AI recommendations and export are planned and not implemented yet.

## Overview

DataSense AI is a Streamlit web application that helps analysts and students prepare tabular datasets for analysis. The user uploads a CSV or Excel file. The app then profiles its structure, detects common data-quality problems (missing values, duplicates, inconsistent types, suspicious values, outliers and class imbalance) and presents exploratory analysis with interactive charts.

On top of these computed statistics, a large language model will explain the findings in plain language and recommend preprocessing steps. The user decides which cleaning operations to apply, then exports the cleaned dataset. The AI only interprets statistics the application has calculated; it does not edit the data itself.

## Features

| Module | Description | Status |
|---|---|---|
| Dataset upload | Load CSV and Excel (`.xlsx`) files with validation and clear error messages | ✅ Implemented |
| Overview & profiling | Preview, row/column counts, column profile, data-type summary, summary statistics, missing-value and duplicate counts | ✅ Implemented |
| Data quality | Missing values, duplicates, constant / near-constant columns, possible identifiers, label inconsistencies, potential outliers, infinite values, optional class balance | ✅ Implemented |
| Exploratory analysis | Distributions, relationships, correlations and a computed EDA snapshot with interactive Plotly charts | ✅ Implemented |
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

### Data Quality (implemented)

Read-only diagnostics that run automatically on the loaded dataset. **Nothing is changed, merged or removed.** All checks are deterministic (pandas / NumPy); no AI service is involved.

| Check | What is reported | Rule |
|---|---|---|
| Missing values | Count, %, severity per column | Low < 5%, Moderate 5% to < 20%, High ≥ 20% of rows |
| Duplicate rows | Count, %, preview of up to 10 duplicated rows | Exact row repeats |
| Constant columns | Column and its single value | One distinct non-null value |
| Near-constant columns | Dominant value and its share | One value ≥ 95% of non-null values (columns with ≥ 20 non-null values) |
| Possible identifiers | Uniqueness and reason | ID-like name (id, code, number, no, …) with ≥ 50% unique values, or ≥ 95% unique values in a text/integer column (date-like text excluded) |
| Category inconsistencies | Label variants and their counts | Labels that match after trimming spaces and ignoring case, e.g. `Male` / `male` / ` Male` |
| Potential outliers | Count, %, IQR bounds, min/max outlier | Outside Q1 − 1.5×IQR or Q3 + 1.5×IQR (≥ 10 valid values, IQR > 0) |
| Infinite values | +inf / −inf counts | Floating-point columns |
| Class balance (optional) | Class counts and % for a chosen target | Applies to boolean/text targets with ≤ 20 classes or numeric targets with ≤ 10 values; imbalance if the smallest class is below 40% of an equal share (20% for binary) |

The page shows summary metrics (missing cells, duplicate rows, potential outliers, columns flagged), findings grouped by severity (High, Moderate, Low, Informational), and an explanation of how severity is assigned. These thresholds are project-level diagnostic choices, not universal statistical rules: a finding is a prompt to look closer, not proof of an error. No overall "quality score" is calculated.

> **Interpreting outliers:** IQR outliers are statistical flags, not necessarily data errors. Bounded or ordinal variables, such as 1–5 satisfaction ratings, can contain perfectly valid values that the IQR rule still flags.

### Exploratory Analysis (implemented)

Interactive Plotly charts chosen by column type. All calculations are deterministic (pandas / NumPy); no AI is involved and the data is never modified.

- **EDA Snapshot**: short statements computed directly from the data: feature counts by type, largest standard deviation, most skewed numeric feature, category counts and most frequent values, and the strongest numeric correlation.
- **Numeric distributions**: count, mean, median, standard deviation, min, Q1, Q3 and max, plus a histogram (adjustable bins) and a box plot.
- **Categorical distributions**: unique values, most frequent value and its frequency, missing count, and a bar chart of the top 5 / 10 / 15 / 20 values. Columns that look like identifiers show a note.
- **Relationships**: numeric vs numeric → scatter plot (optional colour by category); categorical vs numeric → box plot with a per-category summary table; categorical vs categorical → grouped bar chart; datetime vs numeric → line chart (only when a column already has a datetime type).
- **Correlations**: Pearson or Spearman heatmap on a −1 to +1 scale, and the 10 strongest feature pairs (self-pairs and mirrored duplicates excluded). Correlation measures association, not causation.

Charts drop rows only where the columns they use are missing (or infinite). Charts involving categories show at most 15 categories (10 per column for grouped bars) and state how many are hidden.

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
│   ├── data_quality.py # Data-quality checks (diagnostic only)
│   ├── eda.py          # EDA calculations and chart data preparation
│   ├── ai_insights.py  # LLM explanations and recommendations
│   ├── cleaner.py      # Cleaning operations
│   ├── utils.py        # Shared helpers
│   └── ui/             # Streamlit page rendering
│       ├── session.py            # Dataset session state and upload handling
│       ├── upload_overview.py    # Upload & Overview page
│       ├── data_quality_page.py  # Data Quality page
│       ├── eda_page.py           # Exploratory Analysis page
│       └── charts.py             # Plotly chart builders
├── assets/             # Images and static files
├── sample_data/
│   └── sample_customers.csv  # Synthetic demo dataset
└── tests/
    ├── test_data_loader.py
    ├── test_profiler.py
    ├── test_data_quality.py
    ├── test_eda.py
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

`sample_data/sample_customers.csv` is a small synthetic dataset created for this project (80 rows, 9 columns: customer ID, age, gender, city, membership tier, annual income, total purchases, satisfaction score and signup date). It contains no real personal data. It deliberately includes a few realistic imperfections (missing values, one duplicated record and three inconsistently formatted labels such as `male` and `Karachi ` with a trailing space) so the profiling and data-quality features have something to show.

## Running Tests

With the virtual environment activated:

```powershell
pytest
```

## Current Status

**Step 4: Exploratory Data Analysis**

Implemented:

- Dataset upload (CSV and Excel `.xlsx`)
- Dataset profiling (preview, overview metrics, column profile, summary statistics)
- Missing-value analysis with severity levels
- Duplicate detection
- Constant and near-constant column detection
- Potential identifier detection
- Basic categorical-format inconsistency detection
- IQR-based potential outlier detection
- Infinite-value detection
- Optional class-balance analysis
- Numeric distributions (summary, histogram, box plot)
- Categorical distributions (top-N bar charts)
- Relationship exploration (scatter, box-by-category, grouped bars)
- Correlation analysis (Pearson / Spearman heatmap and strongest pairs)
- Automated, deterministic EDA snapshot

Planned (not implemented yet): data cleaning, AI recommendations, LLM integration, natural-language querying and export. Their pages are placeholders.
