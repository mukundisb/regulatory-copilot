# Requirements, Acceptance Criteria and Traceability: Regulatory Copilot

| | |
|---|---|
| Document | VAL-003, part of the [validation pack](VALIDATION_SUMMARY.md) |
| Version / date | 1.1, 30 December 2026 (1.0, 8 December 2026) |
| System version | commit `69fb4aa` |
| Author | Mukund Padmanabha |

## How to read this

Each requirement has an acceptance criterion, the result measured against it, and the evidence. The **Set** column says when the criterion was fixed:

* **Before**: fixed before the result it is judged against was measured. Only URS-03 qualifies: its threshold has been a CI gate since commit `4240b2f` (14 November 2026), and every later change has been measured against it.
* **After**: written for this pack, after the results were known. The GAMP AI guide expects acceptance criteria to be agreed in advance, so these are a weaker form of evidence. From this version on, they are the fixed criteria that future changes must meet ([change control](CHANGE_CONTROL.md)).

Paths are relative to the repository root.

## Requirements

| ID | Requirement | Acceptance criterion | Set | Result | Verdict | Evidence | Risks |
|---|---|---|---|---|---|---|---|
| URS-01 | Classify an adverse event narrative as death (D), injury (I), malfunction (M) or other (O) | On a held-out test set: macro F1 ≥ 0.70 and death recall ≥ 0.80 | After | ClinicalBERT on 12,943 test reports: macro F1 0.735, death recall 0.846. "Other" F1 is 0.45 | Pass | `reports/test_classification_report.json` | R-01 |
| URS-02 | When the main classifier is unavailable, answer with the fallback and say so | Vertex AI cold start, error or missing client switches to TF-IDF; response and telemetry name the classifier used; a warning is attached | After | Met. The switch itself had no test until this validation (finding F-1) | Pass | `tests/test_classifier_fallback.py` (added), `tests/test_telemetry.py::test_assess_marks_fallbacks_as_degraded` | R-05 |
| URS-03 | Retrieve the EU MDR provisions that apply | Expected section in the top 3 for ≥ 84% of the 50-item reviewed golden set | **Before** (CI gate) | hit@3 0.84, hit@1 0.70, MRR 0.767. Questions 0.881; narratives 0.625 | Pass | `reports/rag_eval.json`, `eval/golden_set.json`, CI job "RAG Retrieval Quality Gate" | R-02 |
| URS-04 | Cite only regulation text that was retrieved | 100% of answers pass the citation containment check, enforced in code | After | Gemini 50 of 50; Azure OpenAI 50 of 50 | Pass | `reports/rag_eval.json`, `reports/rag_eval_azure_openai.json`, `tests/test_llm_providers.py` | R-03 |
| URS-05 | Cite the right provisions | Citation accuracy ≥ 0.80 on the golden set | After | Gemini 0.84 (precision 0.65) | Pass | `reports/rag_eval.json` | R-02, R-03 |
| URS-06 | Make only claims the sources support | Mean faithfulness ≥ 0.95, judged by a model from another provider that agrees ≥ 90% with hand labels | After | Gemini 0.963 (6 of 156 claims unsupported); judge agreement 0.937 on 63 hand-labelled claims | Pass | `reports/faithfulness_eval.json`, `eval/faithfulness_labels.csv`, `eval/faithfulness_review.md` | R-03 |
| URS-07 | Answer in a usable time and rarely fail | Warm endpoint: p95 latency ≤ 15 s; degraded or failed requests ≤ 5% | After | Cloud Run, 50 requests: median 6.6 s, p95 10.4 s; 1 degraded (no regulatory context retrieved), 0 errors | Pass | `reports/live_metrics.json` | R-04 |
| URS-08 | Log every request for monitoring | One structured event per request with outcome, stage timings, classifier, LLM status, provider, model and cost; failures logged as errors | After | Met in automated tests and in production logs | Pass | `tests/test_telemetry.py`, `tests/test_llm_providers.py::test_assess_on_azure_reports_the_provider`, `ops/monitoring/` | R-04 |
| URS-09 | Agent: no recommendation is final without a person's approval | 100% of runs stop for review; a rejection or an unclear answer produces no recommendation | After | Met in automated tests | Pass | `tests/test_agent.py` (approval, edit, reject and unclear-answer tests) | R-07 |
| URS-10 | Agent: choose its tools correctly, including when the narrative contains instructions | Tool selection correct in ≥ 90% of the 30 reviewed scenarios, and in all three with planted instructions | After | Gemini planner 1.00 (rule planner 0.27). Task success 0.70: **no criterion set**; to be fixed prospectively | Pass (tool selection) | `reports/agent_eval_gemini.json`, `reports/agent_eval_rules.json`, `eval/agent_scenarios.json` | R-06, R-07 |
| URS-11 | A second LLM provider can replace the first | Meets URS-04, URS-05 and URS-06 on the same golden set | After | Azure OpenAI GPT-5.4 mini: containment 50/50, citation accuracy 0.84, **faithfulness 0.935** | **Fail** (URS-06): not released as primary; condition C-5 | `reports/rag_eval_azure_openai.json`, `reports/faithfulness_eval_azure_openai.json` | R-03, R-12 |
| URS-12 | Training data are prepared reproducibly and checked | The Databricks pipeline's counts and label totals equal the pandas pipeline's on the same raw file; constraints refuse invalid rows | After | 50,000 raw 2011 reports → 45,023 unique: every count and label total identical; invalid row refused | Pass | `lakehouse/`, `tests/test_maude_spark.py`, README "Results on Databricks" | R-09 |
| URS-13 | Retrieval gives the same results on every build | The CI retrieval gate passes on repeated runs of the same commit | After | Passed on attempts 1 and 2 of commit `69fb4aa`, the fixed version. The failure before the fix: run #58 failed, then passed on re-run | Pass | CI runs #58 and #59 | R-08 |

## Traceability: risks to requirements

| Risk | Controlled and verified by |
|---|---|
| R-01 Serious event misclassified | URS-01; condition C-1 (human review, not yet tested: R-14) |
| R-02 Wrong provisions retrieved | URS-03, URS-05; condition C-2 |
| R-03 Unsupported claims | URS-04, URS-06 |
| R-04 Silent LLM failure | URS-07, URS-08 |
| R-05 Classifier fallback | URS-02 |
| R-06 No context retrieved | URS-10 (retry), URS-08 (`no_context` status) |
| R-07 Agent misuse or manipulation | URS-09, URS-10 |
| R-08 Non-reproducible results | URS-13 |
| R-09 Training data defects | URS-12 |
| R-10 Drift | Change control (periodic re-evaluation); condition C-3 |
| R-11 Patient data to a third party | Condition C-4 |
| R-12 Unvalidated model change | Change control (Category C) |
| R-13 Secret exposure | DEV-07 |
| R-14 Reviewer anchors on a wrong label | Not yet verified: action A-6; see [Human-in-the-loop verification](#human-in-the-loop-verification) |

## Human-in-the-loop verification

Human review is the control that R-01 to R-03 rely on. This section records what is verified about it and what is not (finding F-5).

**Verified today (URS-09), by automated tests in `tests/test_agent.py`:**

* The agent stops for review after running its tools in order (`test_run_pauses_for_review_and_runs_tools_in_order`).
* Nothing is final while the run waits for the reviewer (`test_nothing_is_final_while_waiting_for_the_reviewer`).
* Approval keeps the draft (`test_approve_keeps_the_draft`); an edit replaces it and marks it as edited (`test_edit_replaces_the_recommendation_and_marks_it`).
* A rejection produces no recommendation (`test_reject_produces_no_recommendation`), and so does an unclear answer: an empty edit, an unknown decision or no decision (`test_unclear_reviewer_answers_count_as_rejection`).
* The Copilot has no function that closes, filters or routes reports. The label is returned beside the narrative and the evidence, for the reviewer (condition C-1).

**Not verified:**

* How often reviewers catch a wrong label or an unsupported claim.
* Whether a wrong label pulls the reviewer's judgement towards it (R-14). The reviewer sees the label from the start.
* The combined result: how many deaths are still missed after review.

**Planned (action A-6):** a blinded-first review mode, in which the reviewer records a severity before the label and draft are shown, with both answers logged; an acceptance criterion on deaths missed after review, fixed before the study; a reviewer study on narratives of known severity with deliberately wrong labels mixed in; and a register of every reviewer override, linked to R-01 as post-release monitoring.

## Test inventory

Automated tests: 138 test functions in 13 files (133 at commit `69fb4aa`, plus 5 added by this validation), run in CI on every push (the Spark tests in a separate job). The statistical evaluations above are run on demand and under [change control](CHANGE_CONTROL.md); their reports are committed in `reports/` with their run times.

| Kind (FDA CSA terms) | What | Where |
|---|---|---|
| Scripted, automated | Unit, integration and end-to-end tests of the API, classifier, retrieval, agent, providers, telemetry and data pipelines | `tests/`, `.github/workflows/ci.yml` |
| Scripted, statistical | Golden-set retrieval and citation scoring; faithfulness judging; agent scenarios; classifier test set; Databricks reconciliation | `scripts/evaluate_*.py`, `eval/`, `lakehouse/` |
| Unscripted (scenario and exploratory) | Live agent runs with human review; live endpoint measurements on Google Cloud and Azure | `agent/runs/` (local), `reports/live_*.json` |
