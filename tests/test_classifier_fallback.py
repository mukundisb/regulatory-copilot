"""
The switch from ClinicalBERT on Vertex AI to the TF-IDF fallback (app._classify_narrative).
Added by the week 7 validation (requirement URS-02): earlier tests checked that a fallback is
reported, not that the switch happens. No network and no model file: Vertex and TF-IDF are stand-ins.
"""

import pytest

import app
from maude_classifier.vertex_client import VertexColdStartException

NARRATIVE = "Patient died after the defibrillator failed to deliver therapy."


class FakeVertex:
    def __init__(self, error=None):
        self.error = error

    def predict_with_backoff(self, text):
        if self.error:
            raise self.error
        return {"predicted_label": "D", "backend_used": "clinicalbert_vertex"}


@pytest.fixture
def vertex_backend(monkeypatch):
    monkeypatch.setattr(app.settings, "classifier_backend", "clinicalbert_vertex")
    monkeypatch.setattr(app, "get_maude_pipeline", lambda: "tfidf-pipeline")
    monkeypatch.setattr(app, "predict_tfidf", lambda pipeline, text: {"predicted_label": "M", "probabilities": {"M": 0.6}})
    saved = app.ml_models.get("vertex_client")
    yield monkeypatch
    app.ml_models["vertex_client"] = saved


def test_vertex_answers_when_available(vertex_backend):
    app.ml_models["vertex_client"] = FakeVertex()
    result = app._classify_narrative(NARRATIVE)
    assert result["predicted_label"] == "D" and result["backend_used"] == "clinicalbert_vertex"


@pytest.mark.parametrize("error, reason", [
    (VertexColdStartException("endpoint still starting after 210 s"), "cold start timeout"),
    (RuntimeError("503 from Vertex AI"), "inference error"),
])
def test_vertex_failure_switches_to_tfidf_with_a_warning(vertex_backend, error, reason):
    app.ml_models["vertex_client"] = FakeVertex(error)
    result = app._classify_narrative(NARRATIVE)
    assert result["predicted_label"] == "M"
    assert result["backend_used"] == "tfidf_fallback"
    assert result["warning"].startswith("Degraded to TF-IDF fallback") and reason in result["warning"]


def test_unavailable_vertex_client_switches_to_tfidf(vertex_backend):
    app.ml_models["vertex_client"] = None
    vertex_backend.setattr(app.settings, "vertex_endpoint_id", "")   # cannot be created on demand either
    result = app._classify_narrative(NARRATIVE)
    assert result["backend_used"] == "tfidf_fallback" and "unavailable" in result["warning"]


def test_tfidf_only_mode_names_its_backend(monkeypatch):
    monkeypatch.setattr(app.settings, "classifier_backend", "tfidf")
    monkeypatch.setattr(app, "get_maude_pipeline", lambda: "tfidf-pipeline")
    monkeypatch.setattr(app, "predict_tfidf", lambda pipeline, text: {"predicted_label": "I"})
    assert app._classify_narrative(NARRATIVE) == {"predicted_label": "I", "backend_used": "tfidf"}
