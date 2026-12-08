"""
The pandas/Python pipeline's counts for a set of raw openFDA records, used to reconcile the Databricks
silver table against it.

It applies the project's own functions in transform_and_split.py's order: _parse_record (narrative and
label), clean_text, the 20-character minimum, then de-duplication on the cleaned narrative. The export
script writes the result next to the raw file; the silver notebook fails if its own counts differ.
"""

from collections import Counter
from typing import Iterable

from ingestion.fetch_maude_events import _parse_record
from maude_classifier.text_cleaner import clean_text

VALID_LABELS = ("D", "I", "M", "O")
MIN_NARRATIVE_CHARS = 20


class ReferenceCounter:
    """Streaming version, so a large export never has to sit in memory."""

    def __init__(self):
        self.raw = 0
        self.valid = 0
        self.sufficient = 0
        # cleaned narrative -> (date_received, report_number, label) of the copy that is kept: the
        # earliest by date received, then report number, exactly as the silver notebook chooses.
        self.unique: dict[str, tuple[str, str, str]] = {}

    def add(self, record: dict) -> None:
        self.raw += 1
        parsed = _parse_record(record)
        if not parsed or parsed["severity_label"] not in VALID_LABELS:
            return
        self.valid += 1
        narrative = clean_text(parsed["narrative_text"])
        if len(narrative) < MIN_NARRATIVE_CHARS:
            return
        self.sufficient += 1
        candidate = (str(parsed["date_received"] or ""), str(parsed["report_number"] or ""), parsed["severity_label"])
        kept = self.unique.get(narrative)
        if kept is None or candidate[:2] < kept[:2]:
            self.unique[narrative] = candidate

    def result(self) -> dict:
        return {
            "raw_records_loaded": self.raw,
            "valid_statutory_labels": self.valid,
            "sufficient_text_retained": self.sufficient,
            "duplicate_narratives_removed": self.sufficient - len(self.unique),
            "clean_unique_records_retained": len(self.unique),
            "label_counts": dict(sorted(Counter(label for _, _, label in self.unique.values()).items())),
        }


def reference_counts(records: Iterable[dict]) -> dict:
    counter = ReferenceCounter()
    for record in records:
        counter.add(record)
    return counter.result()
