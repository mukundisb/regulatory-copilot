# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Bronze: raw openFDA reports as Delta
# MAGIC Every field of every report, unchanged, plus the file it came from and when it was loaded.
# MAGIC Nothing is filtered here, so later layers can always be rebuilt from this table.

# COMMAND ----------

from pyspark.sql import functions as F

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "maude")
dbutils.widgets.text("volume", "raw")
catalog, schema, volume = (dbutils.widgets.get(k) for k in ("catalog", "schema", "volume"))
raw_path = f"/Volumes/{catalog}/{schema}/{volume}/"
bronze_table = f"{catalog}.{schema}.bronze_maude_events"

# COMMAND ----------

raw = (
    spark.read.option("mode", "PERMISSIVE").option("columnNameOfCorruptRecord", "_corrupt_record")
    .json(f"{raw_path}*.jsonl.gz")
    .withColumn("_source_file", F.col("_metadata.file_path"))
    .withColumn("_ingested_at", F.current_timestamp())
)
raw.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(bronze_table)
spark.sql(f"COMMENT ON TABLE {bronze_table} IS 'Raw openFDA device event reports, unchanged, one row per report'")

# COMMAND ----------

bronze = spark.table(bronze_table)
corrupt = bronze.where(F.col("_corrupt_record").isNotNull()).count() if "_corrupt_record" in bronze.columns else 0
version = spark.sql(f"DESCRIBE HISTORY {bronze_table} LIMIT 1").first()["version"]
print(f"{bronze_table}: {bronze.count():,} reports, {len(bronze.columns)} columns, "
      f"{corrupt} unreadable lines, Delta version {version}")
display(bronze.groupBy("_source_file").count())
