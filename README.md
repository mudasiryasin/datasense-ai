# DataSense AI

**AI-Powered Data Cleaning and Exploratory Data Analysis Assistant**

## Overview

DataSense AI is a Streamlit web application that helps analysts and students understand and prepare tabular datasets. You upload a CSV or Excel file and the application profiles its structure, diagnoses common data-quality problems, and lets you explore it with interactive charts.

A large language model then explains the findings in plain language and suggests preprocessing steps. The statistics themselves are always calculated by Python: the model only **interprets** a compact summary of results the application has already computed. You decide which cleaning operations to apply to a working copy of the data, with preview, Undo and Reset, and finally export the cleaned dataset together with an analysis report.

## Features

| Area | What you get |
|---|---|
| **Upload** | CSV and Excel (`.xlsx`) files, with validation and clear error messages for empty, corrupt or unsupported files |
| **Profiling** | Dataset preview, row/column counts, a per-column profile (type, missing %, unique values), data-type summary and descriptive statistics |
| **Data quality** | Missing values with severity levels, duplicate rows, constant and near-constant columns, possible identifier columns, inconsistent category labels, IQR-based potential outliers, infinite values and optional class balance for a chosen target |
| **Exploratory analysis** | Interactive Plotly charts: histograms, box plots, category bar charts, scatter plots, box plots by category, grouped bars, date line charts and a Pearson/Spearman correlation heatmap, plus a computed *EDA Snapshot* |
| **AI Insights** | A report from a Groq-hosted LLM (default `openai/gpt-oss-20b`) with five sections: Dataset Overview, Key Data Quality Findings, Exploratory Findings, Recommended Preprocessing and Cautions |
| **Data cleaning** | User-selected operations on a working copy: missing-value handling, duplicate removal, category formatting, type conversion and potential-outlier treatment, with preview, history, Undo and Reset |
| **Export** | The working dataset as CSV or Excel (with a cleaning-history sheet) and a Markdown analysis and cleaning report |

## How It Works

```text
Upload → Profile → Inspect Quality → Explore → Get AI Insights → Clean → Export
```

1. **Upload & Overview**: load a file and review its structure and statistics.
2. **Data Quality**: see what may need attention and how serious it is.
3. **Exploratory Analysis**: explore distributions, relationships and correlations.
4. **AI Insights**: get an explanation of the computed findings and preprocessing suggestions.
5. **Data Cleaning**: apply the operations you choose to the working copy.
6. **Export**: download the cleaned data and a report.

After cleaning, Data Quality, Exploratory Analysis and AI Insights analyse the cleaned working dataset, so you can diagnose, clean and re-check in a loop.

## Technology Stack

- **Python 3.12+** (developed on 3.13)
- **Streamlit**: web interface
- **pandas** and **NumPy**: data handling and all statistics
- **Plotly**: interactive charts
- **openpyxl**: Excel reading and writing
- **Groq API** (`groq` SDK) with **GPT-OSS 20B**: AI interpretation
- **python-dotenv**: local configuration through `.env`
- **pytest**: automated tests

SciPy and scikit-learn are listed in `requirements.txt` as part of the original technology plan; the current features do not depend on them.

## Project Structure

```text
datasense-ai/
├── app.py                      # Streamlit entry point: navigation and Home page
├── requirements.txt
├── pytest.ini
├── .env.example                # Template for GROQ_API_KEY / GROQ_MODEL
├── .gitignore
├── README.md
├── src/
│   ├── data_loader.py          # CSV / Excel loading and validation
│   ├── profiler.py             # Overview, column profile and statistics
│   ├── data_quality.py         # Data-quality checks (diagnostic only)
│   ├── eda.py                  # EDA calculations and chart data preparation
│   ├── ai_insights.py          # Analysis context, prompt and Groq call
│   ├── cleaner.py              # Deterministic cleaning operations
│   ├── exporter.py             # CSV, Excel and Markdown report generation
│   ├── utils.py
│   └── ui/                     # One module per page
│       ├── session.py          # Original/working datasets, history, upload handling
│       ├── upload_overview.py
│       ├── data_quality_page.py
│       ├── eda_page.py
│       ├── charts.py           # Plotly chart builders
│       ├── ai_insights_page.py
│       ├── data_cleaning_page.py
│       └── export_page.py
├── sample_data/
│   └── sample_customers.csv    # Synthetic demo dataset
├── assets/
└── tests/                      # pytest suite (no real API calls)
    ├── conftest.py
    ├── test_data_loader.py
    ├── test_profiler.py
    ├── test_data_quality.py
    ├── test_eda.py
    ├── test_ai_insights.py
    ├── test_cleaner.py
    ├── test_session.py
    ├── test_exporter.py
    └── test_app.py             # Streamlit interface tests
```

## Installation

Requires Git and Python 3.12 or newer. In Windows PowerShell:

```powershell
git clone https://github.com/mudasiryasin/datasense-ai.git
cd datasense-ai
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell refuses to run the activation script, allow local scripts for your user account once and activate again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

## Configuration

AI Insights needs a Groq API key (create one at <https://console.groq.com/keys>) and an internet connection. Every other feature works without it.

```powershell
Copy-Item .env.example .env
notepad .env
```

```text
GROQ_API_KEY=<your Groq API key>
GROQ_MODEL=openai/gpt-oss-20b
```

`.env` is ignored by Git. Never commit it or put your key anywhere else. Restart the app after editing `.env`.

## Running the Application

```powershell
streamlit run app.py
```

The app opens in your browser at <http://localhost:8501>.

## Using DataSense AI

1. Open **Upload & Overview** and upload a file. To try the tool, use `sample_data/sample_customers.csv`, a small **synthetic** customer dataset created for this project (80 rows, 9 columns, no real personal data) that deliberately contains a few missing values, one duplicate row, inconsistent labels such as `male` and `Karachi ` (trailing space), and a date stored as text.
2. Review **Data Quality** and **Exploratory Analysis**.
3. In **AI Insights**, press **Generate AI Insights**. Expand *What information is sent to the AI?* to see exactly what is shared.
4. In **Data Cleaning**, choose an operation, check the preview and press **Apply**. For example: remove the duplicate row, median-impute `annual_income`, standardise `gender` and `city`, and convert `signup_date` to a date.
5. Return to Data Quality, Exploratory Analysis or AI Insights to see the effect of cleaning.
6. In **Export**, download the cleaned CSV or Excel file and the analysis report.

### Cleaning operations

| Operation | Options |
|---|---|
| Missing values | Numeric: median, mean or drop rows. Text/categorical/boolean: mode, a custom value or drop rows. Datetime: drop rows |
| Duplicate rows | Remove exact duplicates (first occurrence kept) |
| Category formatting | Trim whitespace, lower / upper / title case, or trim + a chosen case (no semantic merging such as `M` → `Male`) |
| Data types | Text → datetime, text → numeric, numeric → text; refused if any value cannot be converted |
| Potential outliers | Review only (default), remove rows outside the IQR bounds, or cap values to the bounds; bounded scales such as 1–5 ratings show a warning first |

The original upload is kept unchanged in memory; cleaning only replaces the working copy. **Undo Last Action** can be repeated, and **Reset to Original** (with confirmation) restores the upload. Applying, undoing or resetting clears any earlier AI report, which you can regenerate.

### Export files

- `<name>_cleaned.csv`: UTF-8, no index column; dates written as text such as `2023-09-03`.
- `<name>_cleaned.xlsx`: a *Cleaned Data* sheet (dates stored as Excel dates) and a *Cleaning History* sheet.
- `<name>_analysis_report.md`: Dataset, Current Dataset Overview, Data Quality Summary, Exploratory Analysis Summary, Cleaning History and AI Insights. The AI section contains the report generated for the current dataset, if any; exporting never calls the AI service.

## Data Privacy

- Uploaded files are processed **in memory only**: they are not written to disk or stored in a database. The original upload, the working copy and the cleaning history are discarded when the browser session ends. Export files are generated in memory and downloaded by your browser.
- All statistics and all cleaning operations are calculated locally.
- Only when you press **Generate AI Insights** is a compact analysis summary sent to Groq over the internet. It contains dimensions, column names and types, aggregate statistics (counts, percentages, mean, median, quartiles, min/max) and quality/EDA findings, including a few short category labels (for example, the most frequent value of a low-cardinality column).
- **Data rows are not sent.** Values from identifier-like and other high-cardinality columns are never included.
- The summary is processed by Groq under its own terms of service; do not use AI Insights on data you are not permitted to share in summary form.

## AI Architecture

```text
Dataset → Python analysis (profiling, data quality, EDA) → structured summary → LLM → AI Insights
```

Python computes; the LLM interprets. The model receives only the computed summary, with instructions to use no figures that are not in it, never claim to have seen rows, treat correlation as association, call IQR flags *potential* outliers, treat identifier flags as heuristics, and never claim that data has been cleaned. It has no tools, browsing or code execution, it is called only when you press the button (temperature 0.2), and it never modifies the data: all cleaning is deterministic and chosen by you.

## Testing

```powershell
pytest
```

The suite covers loading, profiling, data-quality checks, EDA, the AI context and prompt, cleaning, session state, export and the Streamlit pages. Tests never call the real Groq API: the client is replaced by a mock and the local `.env` file is not read.

## Limitations

- Designed for project-scale datasets that fit comfortably in memory; very large files will be slow.
- Data-quality checks are deterministic heuristics with documented thresholds (for example, missing-value severity bands and the 1.5×IQR rule). They flag issues for review and can produce false positives, such as possible identifiers.
- IQR outliers are potential outliers, not confirmed errors; bounded scales such as ratings can be flagged while valid.
- AI recommendations are advisory and depend on the computed summary; they require domain judgement before acting on them.
- Category standardisation fixes formatting only (spaces and letter case), not different spellings or abbreviations.
- Excel support covers `.xlsx` (first worksheet); legacy `.xls` is not supported.
- The application does not train predictive models.
