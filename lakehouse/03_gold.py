# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Gold: training splits and label distribution
# MAGIC An exact stratified 80/10/10 split: within each label, rows are ordered by a seeded hash of the
# MAGIC report and cut at 80% and 90%, so every split has the same label mix and reruns give the same rows.

# COMMAND ----------

import os
import sys

sys.path.insert(0, os.path.abspath(".."))
from lakehouse.maude_spark import assign_splits, label_distribution  # noqa: E402

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "maude")
dbutils.widgets.text("seed", "42")
catalog, schema = dbutils.widgets.get("catalog"), dbutils.widgets.get("schema")
seed = int(dbutils.widgets.get("seed"))
silver_table = f"{catalog}.{schema}.silver_maude_events"
gold_table = f"{catalog}.{schema}.gold_maude_training"
distribution_table = f"{catalog}.{schema}.gold_label_distribution"

# COMMAND ----------

gold = assign_splits(spark.table(silver_table), seed=seed).select("report_number", "label", "narrative", "split")
gold.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(gold_table)
spark.sql(f"COMMENT ON TABLE {gold_table} IS 'Silver reports with a stratified train/val/test split (seed {seed})'")

distribution = label_distribution(spark.table(gold_table))
distribution.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(distribution_table)
display(spark.table(distribution_table))
