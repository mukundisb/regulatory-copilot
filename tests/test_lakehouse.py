"""
The plain-Python parts of the Databricks work: the training pipeline's parity with train.py, the
evaluation output, the raw openFDA export and its reference counts. No Spark, no network.
"""

import gzip
import json
from types import SimpleNamespace

import pytest

from lakehouse import export_raw_openfda as export
from lakehouse import training
from lakehouse.reference import reference_counts


# --------------------------------------------------------------------------- training

def test_pipeline_is_the_same_as_train_py():
    train = pytest.importorskip("train")
    ours, theirs = training.build_pipeline().get_params(), train.build_pipeline().get_params()
    comparable = lambda params: {k: v for k, v in params.items() if k not in ("memory", "steps", "tfidf", "clf")}  # noqa: E731
    assert comparable(ours) == comparable(theirs)
    assert [name for name, _ in training.build_pipeline().steps] == ["tfidf", "clf"]


def test_evaluate_returns_flat_metrics_and_a_report():
    texts = ["patient died after device failure"] * 6 + ["patient injured burn"] * 6 + \
            ["device alarm malfunction no harm"] * 6 + ["label printed wrong language"] * 6
    labels = ["D"] * 6 + ["I"] * 6 + ["M"] * 6 + ["O"] * 6
    pipeline = training.build_pipeline()
    pipeline.set_params(tfidf__min_df=1).fit(texts, labels)
    metrics, details = training.evaluate(pipeline, texts, labels, "test")
    assert metrics["test_accuracy"] == 1.0 and metrics["test_macro_f1"] == 1.0
    assert {f"test_f1_{l}" for l in training.LABELS} <= set(metrics)
    assert details["confusion_matrix"]["rows_true_cols_predicted"][0] == [6, 0, 0, 0]
    json.dumps(details)  # must be loggable as a JSON artifact


# --------------------------------------------------------------------------- export

def test_month_windows_cover_the_year_including_leap_day():
    windows = export.month_windows(2024)
    assert len(windows) == 12 and windows[0] == ("20240101", "20240131")
    assert windows[1] == ("20240201", "20240229") and windows[11] == ("20241201", "20241231")


WORDS = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet", "kilo", "lima"]


def record(n: int, month: str, event="Malfunction", text=None):
    # clean_text drops digits, so narratives must differ in words to stay distinct
    words = f"{WORDS[int(month) - 1]} {WORDS[n % 12]}"
    return {"report_number": f"R{month}-{n}", "date_received": f"2024{month}05", "event_type": event,
            "mdr_text": [{"text": text or f"Device {words} stopped working during use."}],
            "device": [{"brand_name": "X"}], "other_field": {"kept": True}}


def test_export_writes_raw_records_and_matching_reference(monkeypatch, tmp_path):
    pages = {}   # month -> list of pages, each page a list of records

    def fake_get(url, params=None, timeout=None):
        if params is not None:                       # first page of a month window
            month = params["search"].split("[2024")[1][:2]
            pages[month] = [[record(i, month) for i in range(3)], [record(i, month) for i in range(3, 5)]]
            page, next_page = pages[month][0], f"https://next/{month}/1"
        else:
            month, index = url.split("/")[-2], int(url.split("/")[-1])
            page, next_page = pages[month][index], None
        headers = {"Link": f'<{next_page}>; rel="next"'} if next_page else {}
        return SimpleNamespace(status_code=200, headers=headers, json=lambda: {"results": page},
                               raise_for_status=lambda: None)

    monkeypatch.setattr(export.requests, "get", fake_get)
    monkeypatch.setattr(export.time, "sleep", lambda s: None)
    monkeypatch.setattr("sys.argv", ["export", "--year", "2024", "--target", "48", "--out-dir", str(tmp_path)])
    monkeypatch.delenv("OPENFDA_API_KEY", raising=False)
    assert export.main() == 0

    with gzip.open(tmp_path / "maude_raw_2024_48.jsonl.gz", "rt", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    assert len(records) == 48                                  # 4 per month: the second page is cut to fit
    assert records[0]["other_field"] == {"kept": True}         # raw fields survive
    reference = json.loads((tmp_path / "maude_raw_2024_48.reference.json").read_text())
    assert {k: reference[k] for k in reference_counts(records)} == reference_counts(records)
    assert len(reference["sha256"]) == 64


def test_reference_counts_follow_the_pandas_steps():
    records = [
        record(1, "01"), record(2, "01"),
        record(3, "02", text="Device alpha bravo stopped working during use."),    # duplicate of the first
        record(4, "02", text="Too short."),                                       # under 20 characters
        record(5, "03", event="No Answer Provided"),                              # no valid label
    ]
    counts = reference_counts(records)
    assert counts["raw_records_loaded"] == 5 and counts["valid_statutory_labels"] == 4
    assert counts["sufficient_text_retained"] == 3 and counts["clean_unique_records_retained"] == 2
    assert counts["label_counts"] == {"M": 2}


def test_absent_label_does_not_pull_the_macro_average_down():
    # 2024 MAUDE has no 'Other' reports: the macro F1 must average over D, I and M only.
    texts = ["patient died after device failure"] * 6 + ["patient injured burn"] * 6 + ["device alarm malfunction no harm"] * 6
    labels = ["D"] * 6 + ["I"] * 6 + ["M"] * 6
    pipeline = training.build_pipeline().set_params(tfidf__min_df=1).fit(texts, labels)
    metrics, details = training.evaluate(pipeline, texts, labels, "test")
    assert metrics["test_macro_f1"] == 1.0
    assert "test_f1_O" not in metrics and details["labels_absent"] == ["O"]
