# Databricks notebook source
# MAGIC %md
# MAGIC # 00 · Setup
# MAGIC Creates the schema and the Unity Catalog volume that the raw MAUDE export is uploaded to.
# MAGIC Run once. Free Edition workspaces come with a catalog called `workspace`.

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "maude")
dbutils.widgets.text("volume", "raw")
catalog, schema, volume = (dbutils.widgets.get(k) for k in ("catalog", "schema", "volume"))

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema} COMMENT 'FDA MAUDE adverse event reports: bronze, silver and gold layers'")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {catalog}.{schema}.{volume} COMMENT 'Raw openFDA exports, as downloaded'")

raw_path = f"/Volumes/{catalog}/{schema}/{volume}/"
print(f"Upload maude_raw_<year>_<n>.jsonl.gz and maude_raw_<year>_<n>.reference.json to:\n  {raw_path}")

# COMMAND ----------

display(dbutils.fs.ls(raw_path))
