# Verified project facts (source of truth)

- Project root: /home/ubuntu/energy-forecasting
- Dataset: UCI Individual Household Electric Power Consumption, https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption
- Raw rows: 2,075,259. Cleaned rows: 2,075,259. Missing active-power rows: 25,979 (forward fill + median fallback).
- Calendar join: generated France calendar 2006-2010 (weekend + fixed public holidays), joined on date in Spark.
- Features (leakage-free): lag_1d, lag_7d, rolling_mean_7d, rolling_std_7d, day_of_week, month, is_weekend, is_holiday. Same-day aggregates are excluded because consumption_kwh = 24 x avg_kw would leak the label.
- Chronological split: cutoff 2010-02-12, train 1148 days, test 287 days.
- Final metrics (held-out tail):
  - Naive lag-7d: RMSE 8.1452, MAE 5.9812, R2 -0.3400, MAPE 32.62%
  - Linear Regression: RMSE 5.5630, MAE 4.1126, R2 0.3749, MAPE 23.57%
  - Random Forest (BEST): RMSE 5.2608, MAE 3.8385, R2 0.4410, MAPE 21.44%
  - GBT Regressor: RMSE 6.3166, MAE 4.5573, R2 0.1941, MAPE 24.79%
- Feature importance source: Random Forest. rolling_mean_7d 0.337, lag_1d 0.251, lag_7d 0.156, month 0.098, rolling_std_7d 0.078, day_of_week 0.042, is_weekend 0.032, is_holiday 0.006.
- Dashboard: 5 tabs (Overview, Patterns, Sub-meters & Weather, Forecasting, Insights). Peak hour 21:00; winter daily consumption 87.9% above summer.
- Dashboard live URL: https://8501-ib6c1dtlynotrxern7h8l-5a380d77.sg2.manus.computer
- Deliverables: reports/energy_analytics_report.pdf, .docx, reports/energy_analytics_presentation.pptx, src/pipeline.py, dashboard/app.py, README.md, requirements.txt, data/README_data.md
- Slides deck: project_id energy-analytics-energy-consumpt-mx40d60h-b84a38f0, 10 slides, pptx mode.
