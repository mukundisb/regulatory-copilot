# Regulatory Mapping: QMS Software Validation

## 1. Classification

The Regulatory Copilot helps a medical device manufacturer's vigilance staff triage adverse event narratives under the EU MDR: it suggests a severity, retrieves the EU MDR provisions that apply, and drafts a recommendation for a person to approve.

* **Not a medical device.** Under EU MDR Article 2(1), software is a medical device when it is intended for a medical purpose for human beings, such as diagnosis, prevention, monitoring or treatment. The Copilot processes reports *about* devices so that a manufacturer can meet its own vigilance obligations, and informs no decision about an individual patient. IEC 62304, MDR Annex VIII Rule 11 and FDA's Predetermined Change Control Plan framework therefore do not apply.
* **Software used in the quality management system.** Vigilance reporting is a regulated process in the manufacturer's QMS, so the Copilot is validated for its intended use under **ISO 13485:2016 clause 4.1.6**, proportionately to risk. In the United States the Quality Management System Regulation (21 CFR Part 820, in force since 2 February 2026) incorporates ISO 13485:2016 by reference.
* **Method:** GAMP 5 (second edition), the ISPE GAMP Guide: Artificial Intelligence (2025), and FDA's Computer Software Assurance guidance (2026).

An earlier version of this document classified the Copilot as medical device software (Rule 11, IEC 62304 Class B). That classification was withdrawn on 8 December 2026 for the reason above.

## 2. Where the evidence is

The validation pack in [`docs/validation/`](validation/VALIDATION_SUMMARY.md) is the record:

| Requirement of the method | Document |
|---|---|
| Intended use, classification, conclusion on fitness | [VAL-001 Validation summary](validation/VALIDATION_SUMMARY.md) |
| Risk-based approach (ICH Q9-style quality risk management) | [VAL-002 Risk assessment](validation/RISK_ASSESSMENT.md) |
| Acceptance criteria, results, traceability from risks to tests | [VAL-003 Requirements and traceability](validation/REQUIREMENTS_TRACEABILITY.md) |
| Change management for code, models, data and prompts | [VAL-004 Change control](validation/CHANGE_CONTROL.md) |

## 3. Test levels

The automated tests are organised in three levels, which the validation pack draws on:

| Level | Examples | What it isolates |
|---|---|---|
| Unit | `test_assess_decision_branch_reformulation`, `test_assess_triggers_fallback_when_steered_query_scores_low`, `test_assess_fallback_bypassed_on_strong_primary_score` | Query steering and threshold branches, with classifier predictions and retrieval scores fixed by `monkeypatch` |
| Integration | `test_classify_valid_input`, `test_retrieve_valid_query_mocked`, `test_missing_model_file_fails_startup` | Request validation, start-up checks, error handling between modules |
| End to end | `test_retrieve_e2e_real_store`, `test_assess_e2e_real_pipeline`, `test_assess_e2e_malfunction_branch_real_pipeline`, `test_assess_e2e_real_fallback_evaluation` | The real classifier, embeddings and ChromaDB retrieval together |

## 4. Design requirements traced to code and tests

* **SR-01 Severity classification.** The system classifies a narrative as D, I, M or O. Implemented in `app.py::classify()` and `_classify_narrative()`; verified by `tests/test_classifier.py::test_classify_valid_input`, `tests/test_classifier_fallback.py`, and the test-set evaluation in `reports/test_classification_report.json` (validation requirements URS-01 and URS-02).
* **SR-02 Vigilance steering.** D and I classifications add serious-incident reporting terms to the retrieval query. Implemented in `app.py::build_retrieval_query()`; verified by `tests/test_classifier.py::test_assess_decision_branch_reformulation`.
* **SR-03 Retrieval fallback.** If the steered query's best similarity is below 0.55, the plain narrative is also searched and the better result kept. Implemented in `app.py::retrieve_with_fallback()`; verified by `tests/test_classifier.py::test_assess_triggers_fallback_when_steered_query_scores_low`.

## 5. Gaps against a full regulated deployment

| Area | Expected in a regulated company | This project |
|---|---|---|
| Approval | Validation plan and report approved by Quality Assurance | Written by one person; not approved under a QMS |
| Acceptance criteria | Fixed before testing | One criterion fixed in advance (the CI retrieval gate); the rest written afterwards and fixed from now on (VAL-003) |
| Records | Controlled documents in a document management system | Markdown in git; commits and CI runs as the record of change |
| Supplier assessment | Assessment of Google, Microsoft and Databricks as suppliers | Not done |
| Data protection | Assessment for any processing of patient data | Only public, de-identified MAUDE data is used (condition C-4) |
