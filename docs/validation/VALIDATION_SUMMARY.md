# Validation Summary: Regulatory Copilot

| | |
|---|---|
| Document | VAL-001 |
| Version / date | 1.1, 30 December 2026 (1.0, 8 December 2026) |
| System version validated | commit `69fb4aa` (main), deployed on Google Cloud Run |
| Testing period | 13 November to 8 December 2026 |
| Performed and written by | Mukund Padmanabha |
| Status | Portfolio record. Not approved under a quality management system: in a regulated company this record would need review and approval by Quality Assurance before release. |

**Conclusion:** the Regulatory Copilot is fit for its intended use as decision support for trained vigilance staff, under five conditions of use. It is not fit to make or replace reporting decisions. Details under [Conclusion](#conclusion).

## Contents of the pack

| Document | Contents |
|---|---|
| VAL-001 (this document) | Intended use, classification and approach, system description, results, issues found, conclusion |
| [VAL-002 Risk assessment](RISK_ASSESSMENT.md) | 14 risks with severity, probability, controls and residual risk |
| [VAL-003 Requirements and traceability](REQUIREMENTS_TRACEABILITY.md) | 13 requirements with acceptance criteria, results and evidence; risk-to-requirement trace; test inventory |
| [VAL-004 Change control](CHANGE_CONTROL.md) | Change categories, required evidence, periodic review, change log |

## 1. Intended use

**Purpose.** To help vigilance and post-market surveillance staff at a medical device manufacturer triage adverse event narratives under the EU MDR. For each narrative the Copilot suggests a severity (death, injury, malfunction or other), retrieves the EU MDR provisions that apply, and drafts a recommendation that cites them. The agent can also look up comparable reports in the FDA MAUDE database and waits for the reviewer's approval before anything is final.

**Users.** Trained regulatory or vigilance professionals who make the reporting decision themselves.

**Out of scope.** Deciding on its own whether an event is a serious incident or must be reported; closing, filtering or deprioritising reports without human review; any clinical decision about a patient; processing narratives that contain direct patient identifiers.

## 2. Classification and approach

**Not a medical device.** Under EU MDR Article 2(1), software is a medical device when its manufacturer intends it for a medical purpose for human beings, such as diagnosis, prevention, monitoring or treatment of disease. The Copilot processes reports *about* devices so that a manufacturer can meet its own vigilance obligations; it informs no decision about an individual patient. It is therefore not medical device software, and IEC 62304 and MDR Annex VIII Rule 11 do not apply. An earlier project document said otherwise; it is corrected in this change (finding F-2).

**Software used in the quality management system.** Vigilance reporting is a regulated process inside the manufacturer's quality management system, so the Copilot falls under ISO 13485:2016 clause 4.1.6: software used in the QMS is validated for its intended use before first use and after changes, proportionately to the risk of that use. In the United States the Quality Management System Regulation, in force since 2 February 2026, incorporates ISO 13485:2016 into 21 CFR Part 820.

**Method.**

* **GAMP 5, second edition:** risk-based validation; the Copilot is a custom application (Category 5) with AI components.
* **ISPE GAMP Guide: Artificial Intelligence** (July 2025):
  * quality risk management first;
  * fit-for-purpose data, kept separate from test data;
  * testing against performance measures with acceptance criteria;
  * human oversight;
  * ongoing monitoring;
  * change management for models.
  
  The models are static: they do not learn in operation.
* **FDA Computer Software Assurance guidance** (February 2026): assurance activities scaled to risk, a mix of scripted and unscripted testing, and a record that states:
  * the intended use;
  * the risk determination;
  * the testing performed;
  * the issues found and how they were resolved;
  * a conclusion on fitness;
  * who did the work, and when.
  
  This document is structured to give that record.

**Retrospective elements.** Most testing was done during development, before this pack existed. Only the retrieval criterion (URS-03) was fixed before the results it is judged against; the others were written afterwards and are marked as such in [VAL-003](REQUIREMENTS_TRACEABILITY.md). They are fixed from this version on.

## 3. System validated

| Component | What it is | Version |
|---|---|---|
| API | FastAPI service, `POST /assess` and others, on Cloud Run (asia-south1); image built and deployed by CI | commit `69fb4aa` |
| Severity classifier | ClinicalBERT on a Vertex AI endpoint that scales to zero; TF-IDF + logistic regression fallback in the image | Models frozen; test report of September 2026 |
| Retrieval | EU MDR (Regulation 2017/745) text in 412 chunks; all-MiniLM-L6-v2 embeddings; ChromaDB, exhaustive search; top 3, minimum similarity 0.45; label-steered queries | As committed |
| Recommendation | Gemini 3.8 Flash with structured output; citations checked against retrieved sections. Azure OpenAI GPT-5.4 mini tested as a second provider | Model name in configuration and on every request |
| Agent | LangGraph agent: classifier, retrieval and MAUDE tools; Gemini planner with guardrails; human approval step; command line | `agent/` |
| MCP server | Read-only MAUDE lookup for MCP clients | `mcp_server/` |
| Training data pipeline | Databricks bronze, silver and gold Delta tables; MLflow training run | `lakehouse/` |
| Monitoring | One structured log event per request; log-based metrics; Cloud Monitoring dashboard | `telemetry.py`, `ops/monitoring/` |

## 4. Risk assessment

14 risks were assessed ([VAL-002](RISK_ASSESSMENT.md)). After controls, nine are Low and five remain Medium:

* **R-01**: a death or injury misclassified. ClinicalBERT's death recall is 0.846.
* **R-02**: the wrong provisions retrieved. Retrieval misses 16% of the golden set, and 37.5% of narratives.
* **R-10**: drift in reporting patterns.
* **R-11**: patient data sent to a third-party LLM.
* **R-14**: the reviewer accepts a wrong label instead of judging independently (automation bias). Not yet measured.

These five are accepted only with conditions C-1 to C-4 below; R-14 also with action A-6.

## 5. Results

12 of 13 requirements pass and one fails ([VAL-003](REQUIREMENTS_TRACEABILITY.md)). Main results:

| Area | Result |
|---|---|
| Classification (URS-01) | Macro F1 0.735; death recall 0.846 on 12,943 test reports |
| Retrieval (URS-03) | Expected section in the top 3 for 84% of the 50-item golden set; gate enforced in CI |
| Citations and faithfulness (URS-04 to URS-06) | Citation accuracy 0.84; every citation from retrieved text; faithfulness 0.963, judge agreeing 93.7% with 63 hand-labelled claims |
| Operations (URS-07, URS-08) | Median 6.6 s, p95 10.4 s on Cloud Run; 49 of 50 live requests answered fully; every request logged |
| Agent (URS-09, URS-10) | Human approval enforced; tool selection correct in 30 of 30 scenarios, including three with planted instructions |
| Second provider (URS-11) | **Fail**: Azure OpenAI faithfulness 0.935, below 0.95. Not released as primary (condition C-5) |
| Training data (URS-12) | Databricks pipeline reconciled count for count with the pandas pipeline on 50,000 reports |
| Reproducibility (URS-13) | Retrieval gate passed on two runs of the fixed commit; Cloud Run redeployed with it |

Automated tests: 138 test functions, run in CI on every push.

## 6. Issues found and their resolution

**During development and testing.** Each was found by a test, the monitoring or a review, fixed, and verified.

| ID | Date | Issue | Root cause | Resolution | Evidence |
|---|---|---|---|---|---|
| DEV-01 | 15 Nov | Live `/assess` served the template answer: Gemini was never called | Cloud Run secret mounted as `gemini-api-key` instead of `GEMINI_API_KEY` | Configuration corrected; `llm_status` added to telemetry to tell "no context" from "LLM failed" | `b392c20`; live run after the fix |
| DEV-02 | 14 Nov | Judge agreed with only 73% of hand labels | Five claims had been labelled against truncated source text | Labels revised against the full text; agreement 93.7% | `eval/faithfulness_review.md` |
| DEV-03 | 20 Nov | First agent evaluation ran on the TF-IDF fallback without anyone knowing (label accuracy 0.73) | A shell setting overrode the configured classifier; that mode did not report its name | Classifier name always reported; rerun on ClinicalBERT (0.90) | `5eecf22` |
| DEV-04 | 20 Nov | 9 of 30 agent runs retrieved no regulation text | Narratives scored below the similarity cut-off, six with the correct label | One retry with a planner-written regulatory query; task success 0.43 → 0.70 | `5eecf22` |
| DEV-05 | 24 Nov | 30 of 50 Azure answers failed with HTTP 429 | Deployment capacity 10K tokens/min; no retry | Retries honouring `Retry-After`; capacity 100K | `ee4fbef` |
| DEV-06 | 24 Nov | Citation check rejected two correct Azure citations | Exact title matching; the model dropped the " - " separator | Titles matched ignoring case, punctuation and spacing; other sections still rejected (tested) | `ee4fbef` |
| DEV-07 | 24 Nov | An Azure OpenAI API key appeared in console output shared during set-up | Key printed by the set-up script and pasted into a working transcript | Key regenerated the same day | Azure key rotation |
| DEV-08 | 8 Dec | Databricks macro F1 understated by about a quarter | 2024 sample had no "Other" reports, which counted as F1 0 | Averages over labels present; sample year 2011, with all four classes | `a45e6b6` |
| DEV-09 | 8 Dec | Spark CI job failed to start | Shared test fixtures import the RAG stack that job does not install | Spark tests run without those fixtures | `89c8d2c` |
| DEV-10 | 8 Dec | Retrieval gate failed on a documentation-only commit; the same commit passed on re-run | Retrieval varied between builds; Q29's only passage above the cut-off scores 0.47 | Exhaustive, single-threaded index search; golden-set results unchanged; gate passed on two runs of the fix | `69fb4aa`; CI run #59, attempts 1 and 2 |

**Found by this validation.**

| ID | Finding | Resolution |
|---|---|---|
| F-1 | The switch from ClinicalBERT to the TF-IDF fallback had no test; only its reporting was tested | Five tests added (`tests/test_classifier_fallback.py`) |
| F-2 | `docs/REGULATORY_MAPPING.md` classified the Copilot as a medical device and said no validation set existed | Corrected to the QMS-software classification; points to this pack |
| F-3 | No acceptance criterion for the agent's task success | Action A-2 |
| F-4 | A retrieval-only rerun during this validation overwrote `reports/rag_eval.json`, the committed report holding the Gemini answers that the hand labels and the faithfulness result refer to | Restored from git before any commit; action A-5 |
| F-5 | Human review is the main control for R-01 to R-03, but it was never tested. The reviewer sees the AI's label from the start, and neither how often reviewers catch the AI's errors nor whether a wrong label sways them was measured. Raised by readers of the published validation (December 2026) | Risk R-14 added; human-in-the-loop verification written up in [VAL-003](REQUIREMENTS_TRACEABILITY.md#human-in-the-loop-verification); action A-6 |

## Conclusion

On the evidence in this pack, the Regulatory Copilot at commit `69fb4aa` is **fit for its intended use as decision support for trained vigilance staff**, subject to these conditions:

| ID | Condition of use | Risks |
|---|---|---|
| C-1 | The severity label is advice. Every report is reviewed by a trained person whatever its label; the label is never used to filter, close or deprioritise reports. | R-01 |
| C-2 | The reviewer checks the cited provisions before relying on them, especially for narratives, where retrieval is weakest (hit@3 0.625). | R-02 |
| C-3 | Performance is re-evaluated every three months, or sooner on the triggers in [VAL-004](CHANGE_CONTROL.md#periodic-review). | R-10 |
| C-4 | Only de-identified narratives are processed; no direct patient identifiers are sent to an LLM provider. | R-11 |
| C-5 | Gemini is the released LLM provider. Azure OpenAI may not be used in production until it meets URS-06. | R-03, R-12 |

It is **not fit** to decide on its own whether an event is reportable, or to replace review by a qualified person.

Finding F-5 (version 1.1) does not change this conclusion, but it weakens the evidence for condition C-1: the review it relies on is required, not yet shown to work. Action A-6 closes that gap.

**Actions.**

| ID | Action | Closes |
|---|---|---|
| A-1 | Confirm the retrieval gate passes on a repeat CI run of the same commit, and that Cloud Run runs commit `69fb4aa` or later. **Closed 8 Dec 2026**: CI run #59 green on attempts 1 and 2; its deploy is the latest | URS-13 |
| A-2 | Set an acceptance criterion for agent task success before the next agent change | F-3 |
| A-3 | Add detection and removal of patient identifiers before any non-public narrative is processed | C-4 |
| A-4 | Automate drift monitoring: label mix and degraded-request rate, with alerts | C-3 |
| A-5 | Make retrieval-only evaluation runs write to their own file, so they cannot replace the report the hand labels belong to | F-4 |
| A-6 | Test the person and the tool together: a blinded-first review mode, an acceptance criterion on deaths still missed after review (fixed before the study), and a reviewer study with deliberately wrong labels mixed in; log every reviewer override of a label | F-5, R-14 |

## Sources

* [ISPE GAMP® Guide: Artificial Intelligence](https://ispe.org/publications/guidance-documents/gamp-guide-artificial-intelligence) and [its introduction in Pharmaceutical Engineering](https://ispe.org/pharmaceutical-engineering/september-october-2025/new-gampr-guide-addresses-challenges-posed-ai)
* [FDA: Computer Software Assurance for Production and Quality Management System Software](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/computer-software-assurance-production-and-quality-system-software)
* [FDA: Quality Management System Regulation](https://www.fda.gov/medical-devices/postmarket-requirements-devices/quality-system-qs-regulationmedical-device-good-manufacturing-practices)
* Regulation (EU) 2017/745, Articles 2 and 87 (text in `eu_mdr_text.txt`)
