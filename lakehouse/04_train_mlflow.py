# Databricks notebook source
# MAGIC %md
# MAGIC # 04 · Train and log to MLflow
# MAGIC The project's TF-IDF + logistic regression classifier (same settings as `train.py`), trained on
# MAGIC the gold table. The run records the exact Delta table version it trained on, so the model can be
# MAGIC traced back to the data.

# COMMAND ----------

import os
import sys

import mlflow
import sklearn

sys.path.insert(0, os.path.abspath(".."))
from lakehouse.training import build_pipeline, evaluate  # noqa: E402

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "maude")
catalog, schema = dbutils.widgets.get("catalog"), dbutils.widgets.get("schema")
gold_table = f"{catalog}.{schema}.gold_maude_training"

version = spark.sql(f"DESCRIBE HISTORY {gold_table} LIMIT 1").first()["version"]
data = spark.read.option("versionAsOf", version).table(gold_table).select("narrative", "label", "split").toPandas()
parts = {name: data[data["split"] == name] for name in ("train", "val", "test")}
print({name: len(frame) for name, frame in parts.items()}, f"from {gold_table} version {version}")

# COMMAND ----------

user = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{user}/maude-severity-tfidf")
pipeline = build_pipeline()

with mlflow.start_run(run_name="tfidf-logreg-on-delta") as run:
    mlflow.set_tags({"data_source": "openFDA MAUDE, raw -> bronze -> silver -> gold (Delta)",
                     "pipeline_code": "lakehouse/maude_spark.py, lakehouse/training.py"})
    mlflow.log_params({
        "training_table": gold_table,
        "training_table_version": version,
        "rows_train": len(parts["train"]), "rows_val": len(parts["val"]), "rows_test": len(parts["test"]),
        "sklearn_version": sklearn.__version__,
        **{k: str(v) for k, v in pipeline.get_params().items()
           if k.startswith(("tfidf__ngram_range", "tfidf__max_features", "tfidf__min_df", "tfidf__sublinear_tf",
                            "clf__C", "clf__class_weight", "clf__max_iter", "clf__solver"))},
    })
    try:
        mlflow.log_input(mlflow.data.load_delta(table_name=gold_table, version=version), context="training")
    except Exception as err:  # dataset tracking is a nicety; the table and version are logged as params anyway
        print(f"Dataset lineage not logged: {err}")

    pipeline.fit(parts["train"]["narrative"], parts["train"]["label"])
    for name in ("val", "test"):
        metrics, details = evaluate(pipeline, parts[name]["narrative"], parts[name]["label"], name)
        mlflow.log_metrics(metrics)
        mlflow.log_dict(details, f"{name}_report.json")
        print(name, {k: v for k, v in metrics.items() if k.endswith(("accuracy", "macro_f1"))})

    try:
        mlflow.sklearn.log_model(pipeline, name="model")
    except TypeError:  # MLflow 2.x
        mlflow.sklearn.log_model(pipeline, artifact_path="model")

print(f"Run {run.info.run_id} in experiment /Users/{user}/maude-severity-tfidf")
