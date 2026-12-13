# DataSense AI

**AI-Powered Data Cleaning and Exploratory Data Analysis Assistant**

> 🚧 **Development in progress.** Only the application skeleton exists so far. The features below are planned and are not implemented yet.

## Overview

DataSense AI is a Streamlit web application that helps analysts and students prepare tabular datasets for analysis. The user uploads a CSV or Excel file. The app then profiles its structure, detects common data-quality problems (missing values, duplicates, inconsistent types, suspicious values, outliers and class imbalance) and presents exploratory analysis with interactive charts.

On top of these computed statistics, a large language model will explain the findings in plain language and recommend preprocessing steps. The user decides which cleaning operations to apply, then exports the cleaned dataset. The AI only interprets statistics the application has calculated; it does not edit the data itself.

## Planned Features

| Module | Description |
|---|---|
| Dataset upload | Load CSV and Excel (`.xlsx`) files |
| Profiling | Shape, column types, memory usage, descriptive statistics |
| Data quality | Missing values, duplicates, type issues, suspicious values, outliers, class imbalance |
| Exploratory analysis | Distributions, correlations and relationships with interactive Plotly charts |
| AI recommendations | LLM-generated explanations and preprocessing suggestions |
| Data cleaning | User-selected cleaning operations |
| Export | Download the cleaned dataset and an analysis summary |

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
├── src/
│   ├── __init__.py
│   ├── data_loader.py  # CSV / Excel loading
│   ├── profiler.py     # Structure and descriptive statistics
│   ├── data_quality.py # Data-quality checks
│   ├── eda.py          # Exploratory analysis and charts
│   ├── ai_insights.py  # LLM explanations and recommendations
│   ├── cleaner.py      # Cleaning operations
│   └── utils.py        # Shared helpers
├── assets/             # Images and static files
├── sample_data/        # Example datasets
└── tests/              # Automated tests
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

The app opens in your browser at <http://localhost:8501>.

## Current Status

**Step 1: Project foundation and interface skeleton**

- Project structure, dependencies and configuration are in place.
- The Streamlit interface runs, with sidebar navigation and a Home page that describes the planned workflow.
- All other pages are placeholders. No data processing, analysis or AI features are implemented yet.
