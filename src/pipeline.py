from __future__ import annotations

import json
import os
from pathlib import Path
from datetime import date, timedelta

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression, RandomForestRegressor, GBTRegressor
from pyspark.ml.evaluation import RegressionEvaluator

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/household_power_consumption.txt"
PROCESSED = ROOT / "data/processed"
MODELS = ROOT / "models"
PROCESSED.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

spark = (SparkSession.builder.appName("EnergyAnalyticsForecasting")
         .master("local[*]")
         .config("spark.driver.memory", "4g")
         .config("spark.sql.shuffle.partitions", "16")
         .config("spark.sql.legacy.timeParserPolicy", "LEGACY")
         .getOrCreate())
spark.sparkContext.setLogLevel("WARN")

schema = StructType([StructField(c, StringType(), True) for c in [
    "Date", "Time", "Global_active_power", "Global_reactive_power", "Voltage",
    "Global_intensity", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]])

raw = (spark.read.option("header", True).option("sep", ";").option("nullValue", "?")
       .schema(schema).csv(str(RAW)))
raw_count = raw.count()
print(f"FULL RAW ROW COUNT: {raw_count}")
raw.createOrReplaceTempView("raw_power")

clean = (raw.withColumn("timestamp", F.to_timestamp(F.concat_ws(" ", "Date", "Time"), "dd/MM/yyyy HH:mm:ss"))
    .withColumn("date", F.to_date("timestamp"))
    .withColumn("hour", F.hour("timestamp"))
    .withColumn("day_of_week", F.dayofweek("timestamp"))
    .withColumn("weekday_name", F.date_format("timestamp", "E"))
    .withColumn("year", F.year("timestamp"))
    .withColumn("month", F.month("timestamp"))
    .withColumn("minute", F.minute("timestamp")))
for c in ["Global_active_power", "Global_reactive_power", "Voltage", "Global_intensity", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]:
    clean = clean.withColumn(c, F.col(c).cast("double"))

numeric = ["Global_active_power", "Global_reactive_power", "Voltage", "Global_intensity", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]
nulls_before = clean.select(*[F.sum(F.col(c).isNull().cast("int")).alias(c) for c in numeric]).first().asDict()
missing_rows = clean.filter(F.col("Global_active_power").isNull()).count()
# Forward fill within the time-ordered series, followed by a conservative median fallback.
order_w = Window.orderBy("timestamp").rowsBetween(Window.unboundedPreceding, 0)
for c in numeric:
    clean = clean.withColumn(c, F.last(c, ignorenulls=True).over(order_w))
medians = clean.select(*[F.percentile_approx(c, 0.5).alias(c) for c in numeric]).collect()[0].asDict()
for c in numeric:
    clean = clean.fillna({c: float(medians[c]) if medians[c] is not None else 0.0})

# IQR clipping is applied only to the continuous physical channels, preserving row count.
for c in ["Global_active_power", "Voltage", "Global_intensity"]:
    q1, q3 = clean.approxQuantile(c, [0.25, 0.75], 0.01)
    iqr = q3 - q1
    lo, hi = max(0.0, q1 - 1.5 * iqr), q3 + 1.5 * iqr
    clean = clean.withColumn(c, F.when(F.col(c) < lo, lo).when(F.col(c) > hi, hi).otherwise(F.col(c)))

# A compact calendar dataset provides holiday/weekend context for a real Spark join.
cal_path = PROCESSED / "calendar_france.csv"
with open(cal_path, "w", encoding="utf-8") as f:
    f.write("date,holiday_name\n")
    d = date(2006, 1, 1)
    end = date(2010, 12, 31)
    fixed = {(1,1): "New Year", (5,1): "Labour Day", (5,8): "Victory in Europe", (7,14): "Bastille Day", (8,15): "Assumption", (11,1): "All Saints", (11,11): "Armistice", (12,25): "Christmas"}
    while d <= end:
        f.write(f"{d.isoformat()},{fixed.get((d.month,d.day),'')}\n")
        d += timedelta(days=1)
calendar = spark.read.option("header", True).csv(str(cal_path)).withColumn("date", F.to_date("date"))
clean = (clean.join(calendar, "date", "left")
    .withColumn("is_weekend", F.col("day_of_week").isin([1, 7]).cast("int"))
    .withColumn("is_holiday", (F.length(F.coalesce(F.col("holiday_name"), F.lit(""))) > 0).cast("int"))
    .withColumn("season", F.when(F.col("month").isin([12,1,2]), "Winter").when(F.col("month").isin([3,4,5]), "Spring").when(F.col("month").isin([6,7,8]), "Summer").otherwise("Autumn"))
    .withColumn("energy_kwh_minute", F.col("Global_active_power") / F.lit(60.0)))
clean_count = clean.count()
print(f"FULL CLEANED ROW COUNT: {clean_count}")
print("SCHEMA:")
clean.printSchema()
print("NULLS BEFORE CLEANING:", json.dumps(nulls_before))
print("MISSING ACTIVE-POWER ROWS AFFECTED:", missing_rows)

# Spark SQL is intentionally used for an independent quality/aggregation query.
spark.sql("""SELECT substring(Date, 7, 4) AS year, COUNT(*) AS rows,
             AVG(CAST(Global_active_power AS DOUBLE)) AS avg_kw
             FROM raw_power GROUP BY substring(Date, 7, 4) ORDER BY year""").show()

hourly = (clean.groupBy(F.window("timestamp", "1 hour").alias("window"), "date", "hour", "year", "month", "season", "is_weekend", "is_holiday")
    .agg(F.sum("energy_kwh_minute").alias("consumption_kwh"), F.avg("Global_active_power").alias("avg_kw"), F.max("Global_active_power").alias("max_kw"), F.avg("Voltage").alias("avg_voltage"), F.avg("Global_intensity").alias("avg_intensity"), F.avg("Sub_metering_1").alias("sub1"), F.avg("Sub_metering_2").alias("sub2"), F.avg("Sub_metering_3").alias("sub3"))
    .withColumn("timestamp", F.col("window.start")).drop("window"))
daily = (clean.groupBy("date", "year", "month", "season", "is_weekend", "is_holiday")
    .agg(F.sum("energy_kwh_minute").alias("consumption_kwh"), F.avg("Global_active_power").alias("avg_kw"), F.max("Global_active_power").alias("max_kw"), F.avg("Voltage").alias("avg_voltage"), F.avg("Global_intensity").alias("avg_intensity"), F.avg("Sub_metering_1").alias("sub1"), F.avg("Sub_metering_2").alias("sub2"), F.avg("Sub_metering_3").alias("sub3"))
    .withColumn("timestamp", F.to_timestamp("date")))
weekly = daily.groupBy(F.date_trunc("week", "timestamp").alias("week")).agg(F.sum("consumption_kwh").alias("consumption_kwh"), F.avg("avg_kw").alias("avg_kw"))
monthly = daily.groupBy(F.date_trunc("month", "timestamp").alias("month_start")).agg(F.sum("consumption_kwh").alias("consumption_kwh"), F.avg("avg_kw").alias("avg_kw"))

# Window features and chronological train/test split on daily data.
daily = daily.withColumn("day_index", F.row_number().over(Window.orderBy("date")))
win = Window.orderBy("date")
daily = (daily.withColumn("lag_1d", F.lag("consumption_kwh", 1).over(win))
    .withColumn("lag_7d", F.lag("consumption_kwh", 7).over(win))
    .withColumn("rolling_mean_7d", F.avg("consumption_kwh").over(win.rowsBetween(-7, -1)))
    .withColumn("rolling_std_7d", F.stddev("consumption_kwh").over(win.rowsBetween(-7, -1)))
    .withColumn("day_of_week", F.dayofweek("date"))
    .withColumn("is_weekend", F.col("is_weekend").cast("double"))
    .dropna(subset=["lag_1d", "lag_7d", "rolling_mean_7d", "rolling_std_7d"]))
# Leakage guard: same-day aggregates (avg_kw, max_kw, avg_voltage, avg_intensity and
# the sub-meter averages) are computed from the very minutes that make up the label
# (consumption_kwh = 24 x avg_kw), so using them would let the model reconstruct the
# answer instead of forecasting it. Only information available before the target day
# is allowed: lagged demand, trailing rolling statistics, and calendar context.
feature_cols = ["lag_1d", "lag_7d", "rolling_mean_7d", "rolling_std_7d", "day_of_week", "month", "is_weekend", "is_holiday"]
assembler = VectorAssembler(inputCols=feature_cols, outputCol="features", handleInvalid="skip")
model_input = daily.select("date", "timestamp", "consumption_kwh", *feature_cols)
min_model_date, max_model_date = model_input.agg(F.min("date"), F.max("date")).first()
cutoff = min_model_date + timedelta(days=int((max_model_date - min_model_date).days * 0.8))
train = model_input.filter(F.col("date") <= F.lit(cutoff))
test = model_input.filter(F.col("date") > F.lit(cutoff))
print(f"CHRONOLOGICAL SPLIT: train={train.count()}, test={test.count()}, cutoff={cutoff}")

models = {
    "Linear Regression": LinearRegression(featuresCol="features", labelCol="consumption_kwh", predictionCol="prediction", maxIter=50, regParam=0.05, elasticNetParam=0.1),
    "Random Forest": RandomForestRegressor(featuresCol="features", labelCol="consumption_kwh", predictionCol="prediction", numTrees=80, maxDepth=8, seed=42),
    "GBT Regressor": GBTRegressor(featuresCol="features", labelCol="consumption_kwh", predictionCol="prediction", maxIter=50, maxDepth=5, seed=42),
}
rmse_eval = RegressionEvaluator(labelCol="consumption_kwh", predictionCol="prediction", metricName="rmse")
mae_eval = RegressionEvaluator(labelCol="consumption_kwh", predictionCol="prediction", metricName="mae")
r2_eval = RegressionEvaluator(labelCol="consumption_kwh", predictionCol="prediction", metricName="r2")
metrics = []
predictions = {}
fitted_models = {}
for name, estimator in models.items():
    pipe = Pipeline(stages=[assembler, estimator])
    fitted = pipe.fit(train)
    fitted_models[name] = fitted
    pred = fitted.transform(test).cache()
    rmse, mae, r2 = [float(e.evaluate(pred)) for e in [rmse_eval, mae_eval, r2_eval]]
    mape = float(pred.select(F.avg(F.abs((F.col("consumption_kwh") - F.col("prediction")) / F.when(F.col("consumption_kwh") == 0, 1.0).otherwise(F.col("consumption_kwh"))) * 100).alias("mape")).first()[0])
    metrics.append({"model": name, "rmse": rmse, "mae": mae, "r2": r2, "mape": mape})
    predictions[name] = pred.select("date", "consumption_kwh", "prediction").withColumn("model", F.lit(name))
    fitted.write().overwrite().save(str(MODELS / name.lower().replace(" ", "_")))

# Baseline: same weekday one week earlier.
base = test.select("date", "consumption_kwh", F.col("lag_7d").alias("prediction")).withColumn("model", F.lit("Naive lag-7d"))
rmse, mae, r2 = [float(e.evaluate(base)) for e in [rmse_eval, mae_eval, r2_eval]]
mape = float(base.select(F.avg(F.abs((F.col("consumption_kwh") - F.col("prediction")) / F.when(F.col("consumption_kwh") == 0, 1.0).otherwise(F.col("consumption_kwh"))) * 100).alias("mape")).first()[0])
metrics.insert(0, {"model": "Naive lag-7d", "rmse": rmse, "mae": mae, "r2": r2, "mape": mape})
all_predictions = base.unionByName(predictions["Linear Regression"]).unionByName(predictions["Random Forest"]).unionByName(predictions["GBT Regressor"])

best = min(metrics[1:], key=lambda x: x["rmse"])
# Feature importance always comes from a fitted tree ensemble. LinearRegression
# exposes no featureImportances, so reading it from the winning linear model would
# produce an all-zero chart. We report the better tree model's impurity-based
# importance and record which model supplied it.
tree_metrics = [m for m in metrics if m["model"] in ("Random Forest", "GBT Regressor")]
importance = []
importance_source = None
if tree_metrics:
    importance_source = min(tree_metrics, key=lambda m: m["rmse"])["model"]
    vec = fitted_models[importance_source].stages[-1].featureImportances
    importance = sorted(
        ({"feature": f, "importance": float(v)} for f, v in zip(feature_cols, vec)),
        key=lambda row: row["importance"],
        reverse=True,
    )
else:  # defensive fallback keeps the output schema stable
    importance = [{"feature": f, "importance": 0.0} for f in feature_cols]

for name, df in [("clean_minute", clean), ("hourly", hourly), ("daily", daily), ("weekly", weekly), ("monthly", monthly), ("model_predictions", all_predictions)]:
    df.write.mode("overwrite").parquet(str(PROCESSED / name))

spark.createDataFrame(metrics).coalesce(1).write.mode("overwrite").option("header", True).csv(str(PROCESSED / "model_metrics"))
spark.createDataFrame(importance).coalesce(1).write.mode("overwrite").option("header", True).csv(str(PROCESSED / "feature_importance"))
clean.select("date", "holiday_name", "is_holiday").distinct().coalesce(1).write.mode("overwrite").option("header", True).csv(str(PROCESSED / "calendar_joined"))
with open(PROCESSED / "run_summary.json", "w", encoding="utf-8") as f:
    json.dump({"raw_rows": raw_count, "clean_rows": clean_count, "missing_active_power_rows": missing_rows, "cutoff": str(cutoff), "metrics": metrics, "best_model": best, "feature_importance": importance, "feature_importance_source": importance_source, "feature_cols": feature_cols}, f, indent=2)
print("MODEL METRICS:", json.dumps(metrics, indent=2))
print("BEST MODEL:", best)
spark.stop()
