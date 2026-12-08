"""
PySpark version of the MAUDE preparation pipeline, for the Databricks notebooks in this folder.

It reproduces, step for step, what the pandas pipeline does:
  ingestion/fetch_maude_events.py  _parse_record      raw openFDA record -> narrative, label (bronze -> flat)
  maude_classifier/text_cleaner.py clean_text         narrative cleaning
  ingestion/transform_and_split.py process_csv_dataset length filter, de-duplication, stratified split

The cleaning rules are imported from text_cleaner.py, so there is one definition of them. The label
mapping is copied here because fetch_maude_events.py imports google-cloud-storage, which Databricks
does not need; tests/test_maude_spark.py fails if the two copies ever differ, and checks that this
module and the pandas pipeline produce the same records from the same raw input.
"""

from pyspark.sql import Column, DataFrame, Window
from pyspark.sql import functions as F
from pyspark.sql import types as T

from maude_classifier.text_cleaner import ABBREVIATION_MAP, BOILERPLATE_PATTERNS

# Same mapping and escalation order as ingestion/fetch_maude_events.py (Death > Injury > Malfunction > Other).
EVENT_TYPE_SEVERITY = {
    "Death": "D", "D": "D",
    "Injury": "I", "I": "I",
    "Malfunction": "M", "M": "M",
    "Other": "O", "O": "O",
    "No Answer Provided": "UNKNOWN", "*": "UNKNOWN",
}
SEVERITY_RANK = {"D": 4, "I": 3, "M": 2, "O": 1, "UNKNOWN": 0}
LABEL_TO_EVENT_TYPE = {"D": "Death", "I": "Injury", "M": "Malfunction", "O": "Other"}
VALID_LABELS = ("D", "I", "M", "O")
MIN_NARRATIVE_CHARS = 20

# Python's \s and str.strip() treat all of these as whitespace; Java's \s (used by Spark) knows only
# the six ASCII ones. Written with Java regex escapes, so it is a raw string.
_WS = r"\s\u001c-\u001f\u0085   -     　"


def _strip(col: Column) -> Column:
    """Python str.strip(): F.trim removes spaces only."""
    return F.regexp_replace(col, f"^[{_WS}]+|[{_WS}]+$", "")


# --------------------------------------------------------------------------- bronze -> flat

def _event_type_array(df: DataFrame) -> Column:
    """
    openFDA sends event_type as a string, occasionally as a list. Spark's JSON reader infers a string
    column when the types are mixed, with lists kept as their JSON text, so both cases are handled.
    """
    field = df.schema["event_type"].dataType if "event_type" in df.columns else None
    if field is None:
        return F.lit(None).cast("array<string>")
    if isinstance(field, T.ArrayType):
        return F.col("event_type").cast("array<string>")
    raw = F.col("event_type").cast("string")
    return (
        F.when(raw.isNull(), F.lit(None).cast("array<string>"))
        .when(_strip(raw).startswith("["), F.from_json(raw, "array<string>"))
        .otherwise(F.array(raw))
    )


def severity_label(event_types: Column) -> Column:
    """Most severe label among the event types; null when none maps to D, I, M or O."""
    label_of = F.create_map(*[x for k, v in EVENT_TYPE_SEVERITY.items() for x in (F.lit(k), F.lit(v))])
    rank_of = F.create_map(*[x for k, v in SEVERITY_RANK.items() for x in (F.lit(k), F.lit(v))])
    label_by_rank = F.create_map(*[x for k, v in SEVERITY_RANK.items() if k != "UNKNOWN" for x in (F.lit(v), F.lit(k))])
    ranks = F.transform(event_types, lambda t: F.coalesce(rank_of[F.coalesce(label_of[_strip(t)], F.lit("UNKNOWN"))], F.lit(0)))
    best = F.array_max(ranks)
    return F.when(best > 0, label_by_rank[best])


def flatten_events(bronze: DataFrame) -> DataFrame:
    """
    One row per usable report, as _parse_record builds it: narrative = all mdr_text entries joined
    with spaces; device name = first device's brand name, else generic name; label = most severe
    event type. Reports with no narrative or no valid label are dropped.
    """
    texts = F.transform(F.coalesce(F.col("mdr_text"), F.array()), lambda m: F.coalesce(m["text"], F.lit("")))
    first_device = F.try_element_at(F.coalesce(F.col("device"), F.array()), F.lit(1))  # empty list -> null (ANSI mode)
    brand = F.coalesce(first_device["brand_name"], F.lit(""))
    device_name = F.when(brand != "", brand).otherwise(F.coalesce(first_device["generic_name"], F.lit("")))
    label = severity_label(_event_type_array(bronze))
    event_type_map = F.create_map(*[x for k, v in LABEL_TO_EVENT_TYPE.items() for x in (F.lit(k), F.lit(v))])

    flat = bronze.select(
        F.coalesce(F.col("report_number").cast("string"), F.lit("")).alias("report_number"),
        F.coalesce(F.col("date_received").cast("string"), F.lit("")).alias("date_received"),
        label.alias("severity_label"),
        device_name.alias("device_name"),
        _strip(F.array_join(texts, " ")).alias("narrative_text"),
    )
    return (
        flat.where((F.col("narrative_text") != "") & F.col("severity_label").isNotNull())
        .withColumn("event_type", event_type_map[F.col("severity_label")])
        .withColumn("date_received_date", F.to_date("date_received", "yyyyMMdd"))
    )


# --------------------------------------------------------------------------- cleaning

def clean_narrative(col: Column) -> Column:
    """clean_text() from maude_classifier/text_cleaner.py, as Spark column expressions."""
    text = _strip(col)
    for pattern in BOILERPLATE_PATTERNS:
        text = F.regexp_replace(text, "(?i)" + pattern, " ")
    for pattern, replacement in ABBREVIATION_MAP.items():
        text = F.regexp_replace(text, "(?i)" + pattern, replacement)
    text = F.regexp_replace(text, f"[^a-zA-Z{_WS}]", " ")
    text = F.regexp_replace(text, f"[{_WS}]+", " ")
    return F.lower(_strip(text))


def build_silver(flat: DataFrame) -> tuple[DataFrame, dict]:
    """
    Clean narratives, keep those of at least 20 characters, and remove duplicate narratives
    (keeping the earliest report, by date received then report number, so reruns give the same rows).
    Returns the silver frame and the same hygiene counts transform_and_split.py reports.
    """
    valid = flat.where(F.col("severity_label").isin(*VALID_LABELS))
    cleaned = valid.withColumn("narrative", clean_narrative(F.col("narrative_text")))
    sufficient = cleaned.where(F.length("narrative") >= MIN_NARRATIVE_CHARS)
    first_seen = Window.partitionBy("narrative").orderBy(F.col("date_received"), F.col("report_number"))
    silver = (
        sufficient.withColumn("_n", F.row_number().over(first_seen))
        .where(F.col("_n") == 1)
        .drop("_n")
        .withColumnRenamed("severity_label", "label")
        .select("report_number", "date_received_date", "device_name", "event_type", "label", "narrative")
    )
    valid_n, sufficient_n, unique_n = valid.count(), sufficient.count(), silver.count()
    metrics = {
        "valid_statutory_labels": valid_n,
        "sufficient_text_retained": sufficient_n,
        "duplicate_narratives_removed": sufficient_n - unique_n,
        "clean_unique_records_retained": unique_n,
    }
    return silver, metrics


# --------------------------------------------------------------------------- gold

def assign_splits(silver: DataFrame, seed: int = 42, train: float = 0.8, val: float = 0.1) -> DataFrame:
    """
    Exact stratified 80/10/10 split. Within each label, rows are ordered by a seeded hash of the report
    number and cut at 80% and 90%, so every split has the same label proportions, and a rerun on the
    same data gives the same rows. (scikit-learn's split picks different rows, with the same proportions.)
    """
    order = Window.partitionBy("label").orderBy(F.xxhash64(F.col("report_number"), F.col("narrative"), F.lit(seed)))
    size = Window.partitionBy("label")
    position = (F.row_number().over(order) - 1) / F.count(F.lit(1)).over(size)
    return silver.withColumn(
        "split",
        F.when(position < train, "train").when(position < train + val, "val").otherwise("test"),
    )


def label_distribution(gold: DataFrame) -> DataFrame:
    """Rows and share per label within each split."""
    per_split = Window.partitionBy("split")
    return (
        gold.groupBy("split", "label").count()
        .withColumn("share", F.round(F.col("count") / F.sum("count").over(per_split), 6))
        .orderBy("split", "label")
    )
