# DataSense AI

**AI-Powered Data Cleaning and Exploratory Data Analysis Assistant**

> 🚧 **Development in progress.** Dataset upload, profiling, data-quality analysis, exploratory analysis, AI insights and user-controlled data cleaning work today. Export is planned and not implemented yet.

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
| AI insights & recommendations | LLM-generated explanations and preprocessing suggestions, based only on the computed analysis | ✅ Implemented |
| Data cleaning | User-selected cleaning of a working copy, with preview, history, Undo and Reset | ✅ Implemented |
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

### AI Insights (implemented)

A large language model (Groq, default model `openai/gpt-oss-20b`) **interprets** the analysis computed on the previous pages; it does not calculate statistics itself. The app builds a compact JSON summary (dimensions, column types, aggregate statistics, data-quality and EDA findings), and the model writes a short report with five sections: **Dataset Overview**, **Key Data Quality Findings**, **Exploratory Findings**, **Recommended Preprocessing** and **Cautions**.

- The model is instructed to use only the supplied figures, never invent statistics, treat correlation as association, describe IQR outliers as *potential* outliers, be cautious with possible identifiers and never claim that data has been cleaned.
- Groq is called only when you press **Generate AI Insights** (temperature 0.2, no tools or web access). The report stays available while you navigate and is discarded when the dataset is removed or replaced.
- An expander on the page shows exactly what is sent.
- Recommendations are advisory only: nothing in the dataset is changed.

### Data Cleaning (implemented)

Cleaning is **user-controlled and deterministic**: you choose each operation, see a preview, and press **Apply**. Changing an option never alters the data. The AI never modifies the dataset, and there is no "fix everything" button.

- **Original vs working data**: the uploaded file is kept unchanged in memory as the *original*; cleaning replaces only the *working* copy, which every page (Overview, Data Quality, EDA, AI Insights) analyses.
- **Missing values**: numeric → median, mean, or drop rows; text/categorical/boolean → mode, a custom value you type, or drop rows; datetime → drop rows.
- **Duplicate rows**: remove exact duplicates (first occurrence kept).
- **Category formatting**: trim whitespace, lower / upper / title case, or trim + a chosen case. Only spacing and letter case change; no semantic merging (such as `M` → `Male`).
- **Data types**: text → datetime, text → numeric, numeric → text. A conversion is refused if any value cannot be converted, so nothing is silently turned into a missing value.
- **Potential outliers**: for columns flagged by the IQR rule, review only (default), remove rows outside the bounds, or cap values to the bounds. Bounded scales such as 1–5 ratings show a warning first.
- **History, Undo, Reset**: every applied step is listed; **Undo Last Action** can be repeated back to the upload, and **Reset to Original** (with confirmation) restores the uploaded data while keeping the file loaded.
- Any applied step, Undo or Reset clears a previously generated AI report, which you can regenerate for the cleaned data.

## Data Privacy

- Uploaded files are processed **in memory only**: not written to disk and not stored in a database. The original upload, the cleaned working copy and the cleaning history are discarded when the browser session ends.
- All statistics and all cleaning operations are calculated locally.
- Only when you press **Generate AI Insights** is a compact analysis summary sent to Groq over the internet. It contains dimensions, column names and types, aggregate statistics (counts, percentages, mean, median, quartiles, min/max) and quality/EDA findings, including a few short category labels (for example, the most frequent value of a low-cardinality column).
- **Data rows are not sent.** Values from identifier-like and other high-cardinality columns are never included.
- The summary is processed by Groq under its own terms of service; avoid using AI Insights on data you are not permitted to share in summary form.

## Technology Stack

- **Python 3.13**
- **Streamlit**: user interface
- **pandas / NumPy**: data handling
- **Plotly**: interactive visualizations
- **SciPy / scikit-learn**: statistical analysis where needed
- **openpyxl**: Excel support
- **python-dotenv**: configuration via `.env`
- **Groq API** (`groq` SDK): LLM interpretation for AI Insights

## Project Structure

```text
datasense-ai/
├── app.py              # Streamlit entry point
├── README.md
├── requirements.txt
├── .gitignore
├── .env.example        # Template for GROQ_API_KEY / GROQ_MODEL
├── pytest.ini          # Test configuration
├── src/
│   ├── __init__.py
│   ├── data_loader.py  # CSV / Excel loading and validation
│   ├── profiler.py     # Overview, column profile and statistics
│   ├── data_quality.py # Data-quality checks (diagnostic only)
│   ├── eda.py          # EDA calculations and chart data preparation
│   ├── ai_insights.py  # Analysis context, prompt and Groq call
│   ├── cleaner.py      # Deterministic cleaning operations
│   ├── utils.py        # Shared helpers
│   └── ui/             # Streamlit page rendering
│       ├── session.py            # Original/working datasets, history, upload handling
│       ├── upload_overview.py    # Upload & Overview page
│       ├── data_quality_page.py  # Data Quality page
│       ├── eda_page.py           # Exploratory Analysis page
│       ├── ai_insights_page.py   # AI Insights page
│       ├── data_cleaning_page.py # Data Cleaning page
│       └── charts.py             # Plotly chart builders
├── assets/             # Images and static files
├── sample_data/
│   └── sample_customers.csv  # Synthetic demo dataset
└── tests/
    ├── conftest.py           # Blocks real API calls during tests
    ├── test_data_loader.py
    ├── test_profiler.py
    ├── test_data_quality.py
    ├── test_eda.py
    ├── test_ai_insights.py
    ├── test_cleaner.py
    ├── test_session.py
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

### AI Insights configuration

AI Insights needs a Groq API key (create one at <https://console.groq.com/keys>) and an internet connection. Copy the template and edit your own copy:

```powershell
Copy-Item .env.example .env
notepad .env
```

```text
GROQ_API_KEY=<your Groq API key>
GROQ_MODEL=openai/gpt-oss-20b
```

`.env` is ignored by Git; never commit it or put your key anywhere else. Restart the app after editing `.env`. Without a key, every other page works and AI Insights shows a configuration message.

## Sample Data

`sample_data/sample_customers.csv` is a small synthetic dataset created for this project (80 rows, 9 columns: customer ID, age, gender, city, membership tier, annual income, total purchases, satisfaction score and signup date). It contains no real personal data. It deliberately includes a few realistic imperfections (missing values, one duplicated record and three inconsistently formatted labels such as `male` and `Karachi ` with a trailing space) so the profiling and data-quality features have something to show.

## Running Tests

With the virtual environment activated:

```powershell
pytest
```

Tests never call the real Groq API: the API client is replaced by a mock, and the local `.env` file is not read during tests.

## Current Status

**Step 6: User-Controlled Data Cleaning**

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
- AI interpretation of the computed analysis (Groq)
- AI preprocessing recommendations (advisory only)
- User-controlled data cleaning of a working copy (missing values, duplicates, category formatting, type conversion, potential outliers) with preview, history, Undo and Reset

Planned (not implemented yet): export, and optional natural-language data querying. The Export page is a placeholder.
