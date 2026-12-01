# Energy Analytics – Energy Consumption Forecasting

A production-style university big-data project that processes the complete UCI Individual Household Electric Power Consumption dataset with Apache Spark, enriches it with a France calendar join, engineers chronological forecasting features, trains Spark MLlib regressors, and serves a premium Streamlit + Plotly dashboard.

## Project structure

```text
energy-forecasting/
├── data/raw/                 # downloaded UCI file
├── data/processed/           # Spark Parquet outputs and CSV exports
├── notebooks/                # runnable stage wrappers
├── src/pipeline.py           # end-to-end PySpark pipeline
├── dashboard/app.py          # Streamlit dashboard
├── models/                   # saved Spark ML pipelines
├── reports/                  # report, presentation, screenshots
└── requirements.txt
```

## Data sources and attribution

The primary dataset is the UCI Individual Household Electric Power Consumption dataset, collected in Sceaux, France, from December 2006 through November 2010. It contains 2,075,259 minute-level observations after the header and is downloaded programmatically from the UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption. The dataset is distributed for research and educational use under the repository's stated terms; retain the UCI citation in derivative work.

The enrichment table is a generated France calendar dimension covering 2006–2010. It supplies date, weekend, and fixed public-holiday context and is joined in Spark on `date`. The public-holiday names follow the French national calendar convention; this choice is intentionally documented because the UCI data has no weather columns. No synthetic consumption values are used.

## Environment

Use Python 3.12, Java 21, and local Spark. Install the pinned dependencies with:

```bash
python3 -m pip install --user -r requirements.txt
```

## Run the complete pipeline

From the project root:

```bash
python3 src/pipeline.py
```

The pipeline loads every raw record, prints the full row count before and after cleaning, prints the schema and null diagnostics, applies time-ordered forward fill with median fallback, clips physical-channel outliers using IQR bounds, performs minute→hour→day→week→month Spark aggregations, joins the calendar dimension, engineers leakage-free lag and rolling-window features, uses an 80/20 chronological split, trains the naive lag-7d baseline plus Linear Regression, Random Forest, and GBT Regressor through Spark MLlib Pipelines, and saves all outputs under `data/processed/`. Same-day aggregates are deliberately excluded from model features because they are derived from the target day and would leak the label.

## Run the dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard reads pre-computed Parquet/CSV outputs, so it does not start Spark at load time. It includes Overview, Patterns, Sub-meters & Weather, Forecasting, and Insights tabs with date, season, day-type, and aggregation filters.

## Spark feature map

| Requirement | Location |
|---|---|
| DataFrame API | `src/pipeline.py` load and transforms |
| Spark SQL | `raw_power` temp view and year-quality query |
| filter/select/withColumn | cleaning, timestamps, season, flags |
| groupBy/agg | hourly, daily, weekly, monthly datasets |
| join | calendar enrichment on `date` |
| Window functions | forward fill, lag features, rolling mean/std |
| Spark MLlib | VectorAssembler, Pipeline, Linear Regression, Random Forest, GBT, evaluators |

## Reproducibility and troubleshooting

The raw dataset is never downsampled. Aggregations reduce dimensionality only after all rows are loaded. If Spark runs out of memory, use a machine with at least 8 GB RAM or change the local driver memory setting while retaining the full input. If Java access errors occur, confirm `java -version` is compatible with the pinned PySpark release. If a Parquet path is stale after a rerun, remove only `data/processed/` and `models/` and rerun the pipeline. For dashboard issues, run `python3 -m streamlit run dashboard/app.py` and confirm the pipeline has completed first.

## Expected run outputs

- `data/processed/clean_minute`, `hourly`, `daily`, `weekly`, `monthly`
- `data/processed/model_predictions`, `model_metrics`, `feature_importance`
- `data/processed/run_summary.json`
- `models/linear_regression`, `random_forest`, `gbt_regressor`
- `reports/energy_analytics_report.pdf`
- `reports/energy_analytics_presentation.pptx`
- `reports/energy_analytics_presentation` (Slides resource)

## Team contribution template

| Student | Contribution area | Evidence / deliverable |
|---|---|---|
| Student 1 | Data collection and provenance | Dataset download, attribution |
| Student 2 | PySpark preprocessing | Schema, cleaning, quality checks |
| Student 3 | EDA and visualization | Aggregates, plots, dashboard patterns |
| Student 4 | Feature engineering | Window features, split design |
| Student 5 | Modeling and evaluation | Spark MLlib models, metrics |
| Student 6 | Dashboard and presentation | Streamlit UX, screenshots, demo |
| Student 7 | Report and QA | Reproducibility, testing, editing |
