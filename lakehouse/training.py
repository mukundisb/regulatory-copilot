"""
The TF-IDF + logistic regression classifier from train.py, for the Databricks training notebook.

The settings are copied rather than imported because train.py pulls in the local MLflow store and
.env handling; tests/test_lakehouse.py fails if the two pipelines ever differ.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline

LABELS = ["D", "I", "M", "O"]


def build_pipeline(random_state: int = 42) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=10000, sublinear_tf=True, min_df=2)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0, solver="lbfgs",
                                   random_state=random_state)),
    ])


def evaluate(pipeline: Pipeline, texts, labels, prefix: str) -> tuple[dict, dict]:
    """Flat metrics for MLflow (prefixed, e.g. 'test_macro_f1') and the full report for an artifact."""
    predicted = pipeline.predict(texts)
    report = classification_report(labels, predicted, labels=LABELS, output_dict=True, zero_division=0)
    metrics = {
        f"{prefix}_accuracy": accuracy_score(labels, predicted),
        f"{prefix}_balanced_accuracy": balanced_accuracy_score(labels, predicted),
        f"{prefix}_macro_f1": f1_score(labels, predicted, labels=LABELS, average="macro", zero_division=0),
        f"{prefix}_weighted_f1": f1_score(labels, predicted, labels=LABELS, average="weighted", zero_division=0),
    }
    for label in LABELS:
        metrics[f"{prefix}_f1_{label}"] = report[label]["f1-score"]
        metrics[f"{prefix}_recall_{label}"] = report[label]["recall"]
    details = {
        "classification_report": report,
        "confusion_matrix": {"labels": LABELS, "rows_true_cols_predicted":
                             confusion_matrix(labels, predicted, labels=LABELS).tolist()},
    }
    return {k: round(float(v), 6) for k, v in metrics.items()}, details
