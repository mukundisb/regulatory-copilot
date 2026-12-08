# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Silver: cleaned, labelled, de-duplicated reports
# MAGIC The same steps as the project's pandas pipeline, in PySpark (`lakehouse/maude_spark.py`):
# MAGIC narrative from `mdr_text`, severity label (Death > Injury > Malfunction > Other), `clean_text`,
# MAGIC at least 20 characters, one row per distinct narrative.
# MAGIC
# MAGIC Then three integrity checks: Delta CHECK constraints on the table, a uniqueness check, and a
# MAGIC reconciliation of every count against what the pandas pipeline computed from the same raw file.
# MAGIC Any mismatch stops the notebook.

# COMMAND ----------

import json
import os
import sys
from glob import glob

from pyspark.sql import functions as F

sys.path.insert(0, os.path.abspath(".."))  # repository root, for lakehouse/ and maude_classifier/
from lakehouse.maude_spark import build_silver, flatten_events  # noqa: E402

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "maude")
dbutils.widgets.text("volume", "raw")
catalog, schema, volume = (dbutils.widgets.get(k) for k in ("catalog", "schema", "volume"))
bronze_table = f"{catalog}.{schema}.bronze_maude_events"
silver_table = f"{catalog}.{schema}.silver_maude_events"
runs_table = f"{catalog}.{schema}.pipeline_runs"

# COMMAND ----------

bronze = spark.table(bronze_table)
raw_count = bronze.count()
silver, metrics = build_silver(flatten_events(bronze))
metrics = {"raw_records_loaded": raw_count, **metrics}
silver.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(silver_table)
print(json.dumps(metrics, indent=2))

# COMMAND ----------

# MAGIC %md ### Table constraints and documentation

# COMMAND ----------

constraints = {
    "valid_label": "label IN ('D', 'I', 'M', 'O')",
    "narrative_min_length": "length(narrative) >= 20",
    "report_number_present": "report_number IS NOT NULL",
}
for name, rule in constraints.items():
    spark.sql(f"ALTER TABLE {silver_table} DROP CONSTRAINT IF EXISTS {name}")
    spark.sql(f"ALTER TABLE {silver_table} ADD CONSTRAINT {name} CHECK ({rule})")

column_comments = {
    "report_number": "MAUDE report number",
    "date_received_date": "Date FDA received the report",
    "device_name": "First device's brand name, else its generic name",
    "event_type": "Most severe event type in the report",
    "label": "Severity label: D death, I injury, M malfunction, O other",
    "narrative": "Event narrative cleaned with maude_classifier.text_cleaner rules; unique in this table",
}
for column, comment in column_comments.items():
    spark.sql(f"ALTER TABLE {silver_table} ALTER COLUMN {column} COMMENT '{comment}'")
spark.sql(f"COMMENT ON TABLE {silver_table} IS 'One row per distinct cleaned narrative, labelled by severity'")

# COMMAND ----------

# The constraints are enforced: a row with an invalid label is refused and nothing is written.
try:
    spark.sql(f"INSERT INTO {silver_table} (report_number, label, narrative) "
              "VALUES ('TEST-ONLY', 'X', 'this row must be rejected by the valid_label constraint')")
    raise AssertionError("A row with label 'X' was accepted: the CHECK constraint is not enforced")
except Exception as err:
    if isinstance(err, AssertionError):
        raise
    print(f"Refused as expected: {type(err).__name__}")

duplicates = spark.table(silver_table).groupBy("narrative").count().where("count > 1").count()
assert duplicates == 0, f"{duplicates} narratives appear more than once"

# COMMAND ----------

# MAGIC %md ### Reconciliation against the pandas pipeline

# COMMAND ----------

references = glob(f"/Volumes/{catalog}/{schema}/{volume}/*.reference.json")
source_files = [r["_source_file"] for r in bronze.select("_source_file").distinct().collect()]
silver_labels = {r["label"]: r["count"] for r in spark.table(silver_table).groupBy("label").count().collect()}

reconciled = None
if len(references) == 1 and len(source_files) == 1:
    reference = json.load(open(references[0], encoding="utf-8"))
    assert source_files[0].endswith(reference["file"]), f"Reference is for {reference['file']}, bronze holds {source_files[0]}"
    checks = {key: (metrics[key], reference[key]) for key in metrics}
    checks["label_counts"] = (dict(sorted(silver_labels.items())), reference["label_counts"])
    differences = {key: values for key, values in checks.items() if values[0] != values[1]}
    for key, (spark_value, pandas_value) in checks.items():
        print(f"{key:<32} spark {spark_value}   pandas {pandas_value}   {'OK' if spark_value == pandas_value else 'MISMATCH'}")
    reconciled = not differences
    assert reconciled, f"Spark and pandas pipelines disagree: {differences}"
else:
    print(f"[SKIPPED] Reconciliation needs exactly one raw file and one reference file; "
          f"found {len(source_files)} and {len(references)}.")

# COMMAND ----------

def latest_version(table):
    return spark.sql(f"DESCRIBE HISTORY {table} LIMIT 1").first()["version"]

run = spark.createDataFrame(
    [(json.dumps(metrics), reconciled, latest_version(bronze_table), latest_version(silver_table),
      ",".join(os.path.basename(f) for f in source_files))],
    "metrics string, reconciled boolean, bronze_version long, silver_version long, source_files string",
).withColumn("run_at", F.current_timestamp())
run.write.mode("append").option("mergeSchema", "true").saveAsTable(runs_table)
display(spark.table(runs_table).orderBy(F.desc("run_at")))
