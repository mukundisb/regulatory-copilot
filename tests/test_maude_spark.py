"""
The PySpark pipeline (lakehouse/maude_spark.py) must produce exactly what the pandas pipeline produces
from the same raw input: same records kept, same labels, same cleaned narratives, same counts.
Runs Spark locally; skipped when pyspark is not installed.
"""

import json
from pathlib import Path

import pytest

pytest.importorskip("pyspark")

from pyspark.sql import SparkSession  # noqa: E402

from ingestion import fetch_maude_events as fetcher  # noqa: E402
from lakehouse import maude_spark as ms  # noqa: E402
from lakehouse.reference import reference_counts  # noqa: E402
from maude_classifier.text_cleaner import clean_text  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_OPENFDA = sorted((REPO_ROOT / "data" / "raw" / "incremental").glob("maude_delta_*.json"))
FLAT_SAMPLE = REPO_ROOT / "data" / "raw" / "maude_raw.csv"   # JSON Lines of flattened records


@pytest.fixture(scope="module")
def spark():
    session = (
        SparkSession.builder.master("local[2]").appName("maude-spark-tests")
        .config("spark.ui.enabled", "false").config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )
    yield session
    session.stop()


def spark_clean(spark, texts: list[str]) -> list[str]:
    df = spark.createDataFrame([(i, t) for i, t in enumerate(texts)], "i int, t string")
    rows = df.select("i", ms.clean_narrative(df["t"]).alias("c")).orderBy("i").collect()
    return [r["c"] for r in rows]


def raw_frame(spark, tmp_path, records: list[dict], name="raw.jsonl"):
    path = tmp_path / name
    path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    return spark.read.json(str(path))


def python_flat(records: list[dict]) -> dict:
    """The pandas pipeline's flattening: _parse_record, keyed by report number."""
    out = {}
    for r in records:
        parsed = fetcher._parse_record(r)
        if parsed:
            out[parsed["report_number"]] = (parsed["severity_label"], parsed["narrative_text"])
    return out


def spark_flat(df) -> dict:
    return {r["report_number"]: (r["severity_label"], r["narrative_text"])
            for r in ms.flatten_events(df).collect()}


# --------------------------------------------------------------------------- one definition of the rules

def test_label_mapping_matches_the_fetcher():
    assert ms.EVENT_TYPE_SEVERITY == fetcher.EVENT_TYPE_SEVERITY
    assert ms.SEVERITY_RANK == fetcher.SEVERITY_RANK
    assert ms.LABEL_TO_EVENT_TYPE == {k: v for k, v in fetcher.LABEL_TO_EVENT_TYPE.items() if k != "UNKNOWN"}


# --------------------------------------------------------------------------- cleaning parity

EDGE_TEXTS = [
    "Pt c/o SOB; it was reported that the pump stopped.",
    "IT WAS REPORTED THAT pt s/p CABG w/ h/o n/v. Follow-up is requested.",
    "Follow up will be requested. No further information was available.",
    "The reporter stated: device E-402 failed at 10:30!!  Tx given; Rx changed.",
    "Dx unknown (UNK). pts adm to hosp; dr and md informed.",
    "Tabs\tand\nnewlines\r\nand non-breaking thin　ideographic spaces",
    "Café naïve résumé — em dash, ‘quotes’ and digits 12345",
    "   ",
    "",
    "wpt mdx s/pxyz",                       # abbreviations only on word boundaries
    "THIS IS A REPORT per the report according to the report",
]


def test_cleaning_matches_clean_text_on_edge_cases(spark):
    assert spark_clean(spark, EDGE_TEXTS) == [clean_text(t) for t in EDGE_TEXTS]


@pytest.mark.skipif(not FLAT_SAMPLE.exists(), reason="local MAUDE sample not present")
def test_cleaning_matches_clean_text_on_real_narratives(spark):
    texts = [json.loads(line)["narrative_text"] for line in FLAT_SAMPLE.read_text(encoding="utf-8").splitlines() if line.strip()]
    expected = [clean_text(t) for t in texts]
    actual = spark_clean(spark, texts)
    mismatches = [(i, texts[i][:80]) for i, (a, e) in enumerate(zip(actual, expected)) if a != e]
    assert len(texts) > 1000 and not mismatches, mismatches[:5]


# --------------------------------------------------------------------------- flattening parity

SYNTHETIC = [
    {"report_number": "R1", "date_received": "20240105", "event_type": "Malfunction",
     "mdr_text": [{"text": "Pump alarm failed."}, {"text": "No injury."}], "device": [{"brand_name": "PumpX", "generic_name": "pump"}]},
    {"report_number": "R2", "date_received": "20240106", "event_type": ["Malfunction", "Death"],
     "mdr_text": [{"text": "Patient died."}], "device": [{"brand_name": "", "generic_name": "ICD"}]},
    {"report_number": "R3", "date_received": "20240107", "event_type": "No Answer Provided",
     "mdr_text": [{"text": "Unclear event."}]},                                   # no valid label: dropped
    {"report_number": "R4", "date_received": "20240108", "event_type": "Injury", "mdr_text": []},  # no narrative
    {"report_number": "R5", "date_received": "20240109", "event_type": "Injury",
     "mdr_text": [{"text": "    "}]},                                          # whitespace only: dropped
    {"report_number": "R6", "date_received": "20240110", "event_type": " Injury ",
     "mdr_text": [{"text": "Burn under electrode."}]},                             # padded event type still maps
    {"report_number": "R7", "date_received": "20240111", "event_type": ["*", "Other"],
     "mdr_text": [{"text": "Label printed in wrong language."}]},
    {"report_number": "R8", "date_received": "20240112", "event_type": [],
     "mdr_text": [{"text": "Empty event type list."}]},                            # dropped
    {"report_number": "R9", "date_received": "20240113",
     "mdr_text": [{"text": "No event type at all."}]},                             # dropped
]


def test_flattening_matches_parse_record_on_edge_cases(spark, tmp_path):
    expected = python_flat(SYNTHETIC)
    assert spark_flat(raw_frame(spark, tmp_path, SYNTHETIC)) == expected
    assert set(expected) == {"R1", "R2", "R6", "R7"} and expected["R2"][0] == "D"


def test_event_type_column_read_as_a_list(spark, tmp_path):
    records = [{**r, "event_type": [r["event_type"]] if isinstance(r.get("event_type"), str) else r.get("event_type", [])}
               for r in SYNTHETIC]
    df = raw_frame(spark, tmp_path, records, "lists.jsonl")
    assert df.schema["event_type"].dataType.typeName() == "array"
    assert spark_flat(df) == python_flat(records)


def test_device_name_prefers_brand_then_generic(spark, tmp_path):
    rows = {r["report_number"]: r["device_name"] for r in ms.flatten_events(raw_frame(spark, tmp_path, SYNTHETIC)).collect()}
    assert rows["R1"] == "PumpX" and rows["R2"] == "ICD"


@pytest.mark.skipif(not RAW_OPENFDA, reason="raw openFDA files not present")
def test_flattening_matches_parse_record_on_real_openfda_records(spark, tmp_path):
    records = [r for f in RAW_OPENFDA for r in json.loads(f.read_text(encoding="utf-8"))]
    df = raw_frame(spark, tmp_path, records, "openfda.jsonl")
    assert spark_flat(df) == python_flat(records)


# --------------------------------------------------------------------------- silver counts parity

def pandas_pipeline_counts(records: list[dict]) -> dict:
    """The reference counts, without the raw total (the silver step never sees unparsed records)."""
    ref = reference_counts(records)
    return {k: ref[k] for k in ("valid_statutory_labels", "sufficient_text_retained",
                                "duplicate_narratives_removed", "clean_unique_records_retained")}


def spark_label_counts(silver) -> dict:
    return dict(sorted((r["label"], r["count"]) for r in silver.groupBy("label").count().collect()))


def test_silver_counts_match_the_pandas_pipeline(spark, tmp_path):
    records = SYNTHETIC + [
        {**SYNTHETIC[0], "report_number": "R1-dup", "date_received": "20240201"},   # duplicate narrative, later
        {"report_number": "R10", "date_received": "20240114", "event_type": "Injury", "mdr_text": [{"text": "Too short."}]},
    ]
    silver, metrics = ms.build_silver(ms.flatten_events(raw_frame(spark, tmp_path, records)))
    assert metrics == pandas_pipeline_counts(records)
    assert spark_label_counts(silver) == reference_counts(records)["label_counts"]
    kept = {r["report_number"] for r in silver.collect()}
    assert "R1" in kept and "R1-dup" not in kept and "R10" not in kept   # earliest duplicate kept


@pytest.mark.skipif(not RAW_OPENFDA, reason="raw openFDA files not present")
def test_silver_counts_match_on_real_openfda_records(spark, tmp_path):
    records = [r for f in RAW_OPENFDA for r in json.loads(f.read_text(encoding="utf-8"))]
    silver, metrics = ms.build_silver(ms.flatten_events(raw_frame(spark, tmp_path, records, "openfda.jsonl")))
    assert metrics == pandas_pipeline_counts(records)
    assert spark_label_counts(silver) == reference_counts(records)["label_counts"]


def test_duplicates_with_different_labels_keep_the_same_copy_in_both(spark, tmp_path):
    later_death = {**SYNTHETIC[0], "report_number": "R0", "date_received": "20240301", "event_type": "Death"}
    earlier_malfunction = {**SYNTHETIC[0], "report_number": "R9", "date_received": "20240102"}
    records = [later_death, earlier_malfunction]          # file order differs from date order
    silver, _ = ms.build_silver(ms.flatten_events(raw_frame(spark, tmp_path, records)))
    assert spark_label_counts(silver) == reference_counts(records)["label_counts"] == {"M": 1}


# --------------------------------------------------------------------------- gold

@pytest.fixture
def silver_sample(spark):
    rows = [(f"{label}{i}", None, "", "x", label, f"narrative number {i} for label {label}")
            for label, n in (("M", 400), ("I", 300), ("O", 60), ("D", 40)) for i in range(n)]
    return spark.createDataFrame(rows, "report_number string, date_received_date date, device_name string, "
                                       "event_type string, label string, narrative string")


def test_splits_are_exactly_stratified_and_complete(silver_sample):
    gold = ms.assign_splits(silver_sample)
    counts = {(r["split"], r["label"]): r["count"] for r in gold.groupBy("split", "label").count().collect()}
    for label, n in (("M", 400), ("I", 300), ("O", 60), ("D", 40)):
        assert counts[("train", label)] == int(n * 0.8)
        assert counts[("val", label)] == int(n * 0.1)
        assert counts[("test", label)] == n - int(n * 0.8) - int(n * 0.1)
    assert gold.count() == silver_sample.count() == gold.select("report_number").distinct().count()


def test_splits_are_reproducible_and_change_with_the_seed(silver_sample):
    def split_of(seed):
        return {r["report_number"]: r["split"] for r in ms.assign_splits(silver_sample, seed=seed).collect()}
    assert split_of(42) == split_of(42)
    assert split_of(42) != split_of(7)


def test_label_distribution_shares_sum_to_one(silver_sample):
    dist = ms.label_distribution(ms.assign_splits(silver_sample)).collect()
    for split in ("train", "val", "test"):
        assert abs(sum(r["share"] for r in dist if r["split"] == split) - 1.0) < 1e-5


@pytest.mark.skipif(not RAW_OPENFDA, reason="raw openFDA files not present")
def test_end_to_end_on_real_records_as_the_notebooks_run_it(spark, tmp_path):
    """bronze -> silver -> gold -> pandas -> train and evaluate, the same calls the notebooks make."""
    pytest.importorskip("sklearn")
    from lakehouse.training import build_pipeline, evaluate

    records = [r for f in RAW_OPENFDA for r in json.loads(f.read_text(encoding="utf-8"))]
    silver, metrics = ms.build_silver(ms.flatten_events(raw_frame(spark, tmp_path, records, "openfda.jsonl")))
    gold = ms.assign_splits(silver).select("report_number", "label", "narrative", "split")
    rows = gold.collect()
    assert len(rows) == metrics["clean_unique_records_retained"]
    train = [(r["narrative"], r["label"]) for r in rows if r["split"] == "train"]
    test = [(r["narrative"], r["label"]) for r in rows if r["split"] == "test"]
    pipeline = build_pipeline().set_params(tfidf__min_df=1)   # tiny sample; the notebook keeps min_df=2
    pipeline.fit([t for t, _ in train], [label for _, label in train])
    scores, _ = evaluate(pipeline, [t for t, _ in test], [label for _, label in test], "test")
    assert 0.0 <= scores["test_accuracy"] <= 1.0 and "test_macro_f1" in scores
