from pathlib import Path
import json
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
PLOTLY = dict(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(9,15,32,.7)", font=dict(color="#d8e7ff"))

st.set_page_config(page_title="Energy Analytics Control Center", page_icon="⚡", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
.stApp { background: radial-gradient(circle at 15% 0%, #142b57 0%, #080c18 42%, #05070e 100%); color:#e8f3ff; }
section[data-testid="stSidebar"] { background: linear-gradient(180deg,#0e1730,#080b16); border-right:1px solid #18305d; }
.hero { padding: 2rem 2.4rem; border:1px solid #1b4d85; border-radius:24px; background: linear-gradient(120deg,rgba(24,71,130,.85),rgba(57,20,107,.8) 55%,rgba(9,118,128,.7)); box-shadow:0 0 45px rgba(37,205,255,.16); margin-bottom:1.2rem; }
.hero h1 { font-size:3rem; margin:0; letter-spacing:-.04em; background:linear-gradient(90deg,#fff,#61e7ff,#d58cff); -webkit-background-clip:text; color:transparent; }
.hero p { font-size:1.05rem; color:#c8daf8; max-width:850px; }
.kpi { padding:1rem 1.1rem; border-radius:18px; border:1px solid rgba(95,218,255,.25); background:linear-gradient(145deg,rgba(16,41,79,.9),rgba(15,11,45,.8)); box-shadow:inset 0 1px 0 rgba(255,255,255,.06),0 0 22px rgba(50,170,255,.08); min-height:122px; display:flex; flex-direction:column; justify-content:center; }
.kpi-label { font-size:.72rem; color:#89b7e8; text-transform:uppercase; letter-spacing:.11em; line-height:1.3; }
.kpi-value { font-size:clamp(1.05rem,1.3vw,1.55rem); font-weight:750; color:#f3fbff; margin-top:.35rem; line-height:1.15; }
.kpi-sub { font-size:.74rem; color:#6fe3ff; margin-top:.28rem; line-height:1.25; }
.insight { padding:1rem 1.2rem; border-radius:14px; background:linear-gradient(90deg,rgba(41,19,83,.8),rgba(11,62,74,.65)); border-left:4px solid #57e7ff; margin:.45rem 0; }
div[data-testid="stMetric"] { background:#0c1730; border:1px solid #1b4d85; border-radius:14px; padding:.7rem; }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    hourly = pd.read_parquet(DATA / "hourly")
    daily = pd.read_parquet(DATA / "daily")
    monthly = pd.read_parquet(DATA / "monthly")
    pred = pd.read_parquet(DATA / "model_predictions")
    metrics = pd.read_csv(next((DATA / "model_metrics").glob("part-*.csv")))
    importance = pd.read_csv(next((DATA / "feature_importance").glob("part-*.csv")))
    summary = json.loads((DATA / "run_summary.json").read_text())
    for df in [hourly, daily, monthly, pred]:
        for c in ["timestamp", "date", "month_start"]:
            if c in df.columns: df[c] = pd.to_datetime(df[c])
    return hourly, daily, monthly, pred, metrics, importance, summary

hourly, daily, monthly, pred, metrics, importance, summary = load_data()

st.markdown("<div class='hero'><h1>⚡ Energy Analytics</h1><p>Energy Consumption Forecasting · Spark-powered intelligence for household demand, patterns, anomalies, and model-led planning.</p><span style='color:#72f4d5'>● LIVE ANALYTICS LAYER</span></div>", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## CONTROL PANEL")
    min_date, max_date = daily.date.min().date(), daily.date.max().date()
    date_range = st.date_input("Date window", (min_date, max_date), min_value=min_date, max_value=max_date)
    seasons = st.multiselect("Season", sorted(daily.season.dropna().unique()), default=sorted(daily.season.dropna().unique()))
    day_filter = st.selectbox("Day type", ["All", "Weekdays", "Weekends"])
    level = st.selectbox("Aggregation", ["Hourly", "Daily", "Monthly"])
    st.caption("All views read pre-computed Spark Parquet outputs. No Spark session is required at dashboard time.")

start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[-1])
filtered_daily = daily[(daily.date >= start) & (daily.date <= end) & (daily.season.isin(seasons))].copy()
if day_filter == "Weekdays": filtered_daily = filtered_daily[filtered_daily.is_weekend == 0]
elif day_filter == "Weekends": filtered_daily = filtered_daily[filtered_daily.is_weekend == 1]
filtered_hourly = hourly[(hourly.timestamp >= start) & (hourly.timestamp < end + pd.Timedelta(days=1)) & (hourly.season.isin(seasons))].copy()
filtered_hourly["weekday_name"] = filtered_hourly["timestamp"].dt.day_name().str[:3]

peak_day = filtered_daily.loc[filtered_daily.consumption_kwh.idxmax()] if len(filtered_daily) else daily.iloc[0]
peak_hour = filtered_hourly.groupby("hour", as_index=False).consumption_kwh.mean().sort_values("consumption_kwh", ascending=False).iloc[0] if len(filtered_hourly) else pd.Series({"hour":0})
best = min(summary["metrics"][1:], key=lambda x: x["rmse"])

kpis = st.columns(6)
# Each card carries a headline value plus a short context line so long values
# (model names, dates) never overflow the card at narrow viewport widths.
vals = [
    ("Total consumption", f"{filtered_daily.consumption_kwh.sum():,.0f} kWh", "filtered window"),
    ("Avg daily load", f"{filtered_daily.consumption_kwh.mean():,.1f} kWh", "per calendar day"),
    ("Peak hour", f"{int(peak_hour.hour):02d}:00", "highest average demand"),
    ("Peak day", str(pd.to_datetime(peak_day.date).date()), "largest daily total"),
    ("Max demand", f"{filtered_daily.max_kw.max():,.2f} kW", "instantaneous peak"),
    ("Best model", best["model"], f"RMSE {best['rmse']:.2f} · R² {best['r2']:.3f}"),
]
for col, (lab, val, sub) in zip(kpis, vals):
    col.markdown(f"<div class='kpi'><div class='kpi-label'>{lab}</div><div class='kpi-value'>{val}</div><div class='kpi-sub'>{sub}</div></div>", unsafe_allow_html=True)

tabs = st.tabs(["Overview", "Patterns", "Sub-meters & Weather", "Forecasting", "Insights"])
with tabs[0]:
    st.subheader("Demand signal across the selected window")
    agg = filtered_hourly if level == "Hourly" else (filtered_daily if level == "Daily" else monthly[(monthly.month_start >= start) & (monthly.month_start <= end)])
    x = "timestamp" if level == "Hourly" else ("date" if level == "Daily" else "month_start")
    fig = px.area(agg.sort_values(x), x=x, y="consumption_kwh", color_discrete_sequence=["#53d6ff"], labels={"consumption_kwh":"Consumption (kWh)"})
    fig.update_layout(**PLOTLY, height=430, xaxis_rangeslider_visible=True)
    st.plotly_chart(fig, use_container_width=True)
    c1,c2 = st.columns(2)
    with c1:
        dow = filtered_hourly.groupby(["weekday_name","hour"], as_index=False).consumption_kwh.mean()
        order = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
        fig2 = px.density_heatmap(dow, x="hour", y="weekday_name", z="consumption_kwh", category_orders={"weekday_name":order}, color_continuous_scale="Turbo", labels={"consumption_kwh":"kWh"})
        fig2.update_layout(**PLOTLY, height=360); st.plotly_chart(fig2, use_container_width=True)
    with c2:
        profile = filtered_hourly.groupby("hour", as_index=False).consumption_kwh.mean()
        fig3 = go.Figure(go.Scatterpolar(r=profile.consumption_kwh, theta=profile.hour, fill="toself", line_color="#e05dff", fillcolor="rgba(224,93,255,.25)"))
        fig3.update_layout(**PLOTLY, height=360, polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(gridcolor="#214269")))
        st.plotly_chart(fig3, use_container_width=True)
with tabs[1]:
    st.subheader("Rhythm, seasonality, and anomalies")
    c1,c2 = st.columns(2)
    with c1:
        season = filtered_daily.groupby("season", as_index=False).consumption_kwh.mean()
        fig = px.bar(season, x="season", y="consumption_kwh", color="season", color_discrete_sequence=["#55e7ff","#a36cff","#ffbf5a","#65e6a5"])
        fig.update_layout(**PLOTLY, height=360); st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.box(filtered_daily, x="season", y="consumption_kwh", color="season", color_discrete_sequence=["#55e7ff","#a36cff","#ffbf5a","#65e6a5"])
        fig.update_layout(**PLOTLY, height=360); st.plotly_chart(fig, use_container_width=True)
    q1, q3 = filtered_daily.consumption_kwh.quantile([.25,.75]); iqr=q3-q1
    anomalies = filtered_daily[(filtered_daily.consumption_kwh < q1-1.5*iqr) | (filtered_daily.consumption_kwh > q3+1.5*iqr)].sort_values("consumption_kwh", ascending=False).head(12)
    st.markdown("### Highest-deviation days")
    st.dataframe(anomalies[["date","season","consumption_kwh","max_kw"]], use_container_width=True, hide_index=True)
with tabs[2]:
    st.subheader("Sub-meter mix and electrical context")
    c1,c2 = st.columns(2)
    with c1:
        latest = filtered_daily[["sub1","sub2","sub3"]].sum().reset_index(); latest.columns=["meter","kwh"]
        fig = px.treemap(latest, path=["meter"], values="kwh", color="kwh", color_continuous_scale="Mint")
        fig.update_layout(**PLOTLY, height=390); st.plotly_chart(fig, use_container_width=True)
    with c2:
        scatter = filtered_hourly.sample(min(8000,len(filtered_hourly)), random_state=42) if len(filtered_hourly)>8000 else filtered_hourly
        fig = px.scatter(scatter, x="avg_voltage", y="consumption_kwh", color="avg_intensity", color_continuous_scale="Turbo", labels={"avg_voltage":"Voltage","consumption_kwh":"kWh"})
        fig.update_layout(**PLOTLY, height=390); st.plotly_chart(fig, use_container_width=True)
    st.info("The source dataset does not include weather. The Spark pipeline enriches every row with a France calendar join (holiday and weekend context); voltage and intensity provide the electrical-context scatter shown here.")
with tabs[3]:
    st.subheader("Forecast quality and forward signal")
    st.dataframe(metrics.style.format({"rmse":"{:.2f}","mae":"{:.2f}","r2":"{:.3f}","mape":"{:.2f}%"}), use_container_width=True, hide_index=True)
    model_choice = st.selectbox("Prediction series", pred.model.unique(), index=list(pred.model.unique()).index(best["model"]) if best["model"] in pred.model.unique() else 0)
    p = pred[pred.model == model_choice].sort_values("date")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=p.date, y=p.consumption_kwh, name="Actual", line=dict(color="#61e7ff", width=2)))
    fig.add_trace(go.Scatter(x=p.date, y=p.prediction, name="Predicted", line=dict(color="#e05dff", width=2, dash="dot")))
    fig.update_layout(**PLOTLY, height=440, hovermode="x unified"); st.plotly_chart(fig, use_container_width=True)
    imp = importance.sort_values("importance", ascending=True).tail(12)
    fig = px.bar(imp, x="importance", y="feature", orientation="h", color="importance", color_continuous_scale="Turbo")
    fig.update_layout(**PLOTLY, height=380); st.plotly_chart(fig, use_container_width=True)
with tabs[4]:
    st.subheader("Key findings")
    winter = filtered_daily[filtered_daily.season=="Winter"].consumption_kwh.mean(); summer = filtered_daily[filtered_daily.season=="Summer"].consumption_kwh.mean()
    delta = (winter/summer-1)*100 if summer else 0
    findings = [f"Peak demand concentrates around {int(peak_hour.hour):02d}:00, the highest average hourly consumption in the selected window.", f"Winter daily consumption is {delta:.1f}% {'higher' if delta >= 0 else 'lower'} than summer in the filtered data.", f"{best['model']} is the strongest non-baseline model by RMSE ({best['rmse']:.2f}) with MAE {best['mae']:.2f} and R² {best['r2']:.3f}.", f"The data quality treatment retained all {summary['clean_rows']:,} rows; {summary['missing_active_power_rows']:,} rows had missing active-power values and were forward-filled with a median fallback."]
    for f in findings: st.markdown(f"<div class='insight'>{f}</div>", unsafe_allow_html=True)
    st.markdown("### Spark feature coverage")
    st.table(pd.DataFrame({"Spark capability":["DataFrame API","Spark SQL","filter/select/withColumn","groupBy/agg","Join","Window functions","Spark MLlib"],"Implementation location":["src/pipeline.py: load and transforms","src/pipeline.py: raw_power temp view query","src/pipeline.py: clean transforms","src/pipeline.py: hourly/daily/monthly aggregations","src/pipeline.py: calendar join","src/pipeline.py: lags and rolling features","src/pipeline.py: Pipeline + VectorAssembler + regressors"]}))
