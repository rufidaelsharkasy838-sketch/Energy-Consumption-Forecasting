from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/'data/processed'; OUT=ROOT/'reports'; SHOTS=OUT/'screenshots'; SHOTS.mkdir(exist_ok=True)
summary=json.loads((DATA/'run_summary.json').read_text())
daily=pd.read_parquet(DATA/'daily'); hourly=pd.read_parquet(DATA/'hourly'); metrics=pd.read_csv(next((DATA/'model_metrics').glob('part-*.csv'))); imp=pd.read_csv(next((DATA/'feature_importance').glob('part-*.csv')))
plt.style.use('dark_background')
fig,ax=plt.subplots(figsize=(12,4)); daily['date']=pd.to_datetime(daily['date']); ax.plot(daily.date,daily.consumption_kwh,color='#54d9ff',lw=.8); ax.set_title('Daily household electricity consumption'); ax.set_ylabel('kWh'); fig.tight_layout(); fig.savefig(SHOTS/'daily_trend.png',dpi=180); plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4)); h=hourly.groupby('hour').consumption_kwh.mean(); ax.plot(h.index,h.values,color='#e05dff',lw=2); ax.fill_between(h.index,h.values,alpha=.2,color='#e05dff'); ax.set_title('Average hourly consumption profile'); ax.set_xlabel('Hour'); ax.set_ylabel('kWh'); fig.tight_layout(); fig.savefig(SHOTS/'hourly_profile.png',dpi=180); plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4)); m=metrics.set_index('model')[['rmse','mae']]; m.plot.bar(ax=ax,color=['#54d9ff','#e05dff']); ax.set_title('Model comparison'); ax.set_ylabel('Error'); ax.tick_params(axis='x',rotation=25); fig.tight_layout(); fig.savefig(SHOTS/'model_comparison.png',dpi=180); plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4)); imp.sort_values('importance').tail(10).plot.barh(x='feature',y='importance',ax=ax,color='#72f4d5',legend=False); ax.set_title('Top feature importance'); fig.tight_layout(); fig.savefig(SHOTS/'feature_importance.png',dpi=180); plt.close(fig)

def add_table(doc, df):
    table=doc.add_table(rows=1, cols=len(df.columns)); table.style='Light Shading Accent 1'
    for i,c in enumerate(df.columns): table.rows[0].cells[i].text=str(c)
    for _,row in df.iterrows():
        cells=table.add_row().cells
        for i,v in enumerate(row): cells[i].text=f'{v:.3f}' if isinstance(v,float) else str(v)

doc=Document(); sec=doc.sections[0]; sec.top_margin=Inches(.6); sec.bottom_margin=Inches(.6)
t=doc.add_heading('Energy Analytics – Energy Consumption Forecasting',0); t.alignment=WD_ALIGN_PARAGRAPH.CENTER
p=doc.add_paragraph('Production-style PySpark big-data project report'); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
doc.add_paragraph('Author: Manus AI | Dataset: UCI Individual Household Electric Power Consumption | Date: December 2026').alignment=WD_ALIGN_PARAGRAPH.CENTER

doc.add_heading('1. Problem statement',1); doc.add_paragraph('This project analyzes minute-level household electricity demand, discovers temporal and sub-meter patterns, and forecasts daily consumption using Spark MLlib. The design keeps Spark responsible for the complete raw-data load and all large-scale transformations; the dashboard consumes compact pre-computed Parquet outputs for fast interaction.')
doc.add_heading('2. Dataset and provenance',1); doc.add_paragraph(f"The UCI dataset contains {summary['raw_rows']:,} raw observations. The complete file was loaded with an explicit nine-column schema. A generated France calendar dimension for 2006–2010 was joined on date to add holiday and weekend context. Source: https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption.")
doc.add_paragraph(f"Quality results: the cleaned layer retains {summary['clean_rows']:,} rows. {summary['missing_active_power_rows']:,} rows contained missing numeric measurements. Missing values were forward-filled in timestamp order and any remaining leading gaps were filled with a column median. Physical channels were clipped at IQR bounds to limit extreme sensor artifacts without dropping observations.")
doc.add_heading('3. Methodology and Spark usage',1); doc.add_picture(str(OUT/'architecture.png'), width=Inches(7.1)); doc.add_paragraph('The pipeline uses DataFrame transformations, Spark SQL through a temporary view, groupBy/agg resampling, a calendar join, window functions for forward filling and lag/rolling features, and Spark MLlib Pipelines for regression.')
add_table(doc,pd.DataFrame({'Spark feature':['DataFrame API','Spark SQL','filter/select/withColumn','groupBy/agg','join','window functions','Spark MLlib'],'Where used':['load and transforms','raw_power year query','clean timestamp/flags','hourly/daily/monthly','calendar on date','fill, lag, rolling','VectorAssembler + regressors']}))
doc.add_heading('4. Exploratory findings',1); doc.add_picture(str(SHOTS/'daily_trend.png'), width=Inches(6.9)); doc.add_paragraph('The daily series preserves the long-run shape of the complete source data while making seasonal and exceptional days visible. The dashboard adds interactive date and season filters.')
doc.add_picture(str(SHOTS/'hourly_profile.png'), width=Inches(5.8)); doc.add_paragraph('Average hourly demand is concentrated in evening hours, which motivates lagged daily features and the dashboard heatmap/polar profile.')
doc.add_heading('5. Feature engineering and forecasting',1); doc.add_paragraph(f"Daily features include lag_1d, lag_7d, 7-day rolling mean and standard deviation, hour/calendar fields, electrical channels, sub-meter signals, weekend and holiday flags. The split is chronological with cutoff {summary['cutoff']}; no random split or future leakage is used.")
doc.add_picture(str(SHOTS/'model_comparison.png'), width=Inches(6.3)); doc.add_paragraph('The naive lag-7d baseline is compared with Linear Regression, Random Forest, and GBT Regressor. Metrics use RMSE, MAE, R², and MAPE on the held-out tail.')
add_table(doc,metrics)
doc.add_paragraph(f"Best non-baseline model: {summary['best_model']['model']}. RMSE={summary['best_model']['rmse']:.3f}, MAE={summary['best_model']['mae']:.3f}, R²={summary['best_model']['r2']:.3f}, MAPE={summary['best_model']['mape']:.3f}%.")
doc.add_picture(str(SHOTS/'feature_importance.png'), width=Inches(5.8))
doc.add_heading('6. Dashboard',1); doc.add_paragraph('The Streamlit + Plotly control center uses a dark premium visual system with neon cyan, purple, amber, and lime accents. Tabs cover Overview, Patterns, Sub-meters & Weather, Forecasting, and Insights. Filters update the selected aggregation, season, date range, and day type. The app uses st.cache_data and reads only processed outputs.')
for shot, caption in [('dashboard_overview.png','Overview'),('dashboard_patterns.png','Patterns'),('dashboard_submeters.png','Sub-meters & Weather'),('dashboard_forecasting.png','Forecasting'),('dashboard_insights.png','Insights')]:
    doc.add_paragraph(caption, style='Heading 2')
    doc.add_picture(str(SHOTS/shot), width=Inches(6.9))
doc.add_heading('7. Conclusion and future work',1); doc.add_paragraph('The project demonstrates an end-to-end Spark workflow over more than two million raw rows, with transparent quality treatment, explicit calendar enrichment, chronological validation, and a usable analytics interface. Future work could add hourly weather from Meteostat/Open-Meteo, probabilistic intervals, multi-meter hierarchical forecasts, and scheduled model refreshes.')
doc.add_heading('8. Team contribution template',1); add_table(doc,pd.DataFrame({'Student':['Student 1','Student 2','Student 3','Student 4','Student 5','Student 6','Student 7'],'Contribution':['Data collection and provenance','PySpark preprocessing','EDA and visualization','Feature engineering','Modeling and evaluation','Dashboard and presentation','Report and QA'],'Evidence':['','','','','','','']}))
doc.add_heading('References',1); doc.add_paragraph('[1] UCI Machine Learning Repository, Individual Household Electric Power Consumption, https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption')
doc.save(OUT/'energy_analytics_report.docx')
print(OUT/'energy_analytics_report.docx')
