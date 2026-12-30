# Risk Assessment: Regulatory Copilot

| | |
|---|---|
| Document | VAL-002, part of the [validation pack](VALIDATION_SUMMARY.md) |
| Version / date | 1.1, 30 December 2026 (1.0, 8 December 2026) |
| System version | commit `69fb4aa` |
| Author | Mukund Padmanabha |

## Method

Quality risk management in the manner of ICH Q9, as the ISPE GAMP Guide: Artificial Intelligence recommends: identify what can go wrong in the intended use, rate it, control it, and verify the control.

* **Severity** is judged by the effect on the vigilance process the Copilot supports. EU MDR Article 87 gives manufacturers 15 days to report a serious incident, 10 days for a death or an unanticipated serious deterioration in health, and 2 days for a serious public health threat. A Copilot error that leads a reviewer to miss or delay such a report is **High**; one that costs reviewer time or gives a weaker draft is **Medium**; one with no effect on a reporting decision is **Low**.
* **Probability** before controls, from the measured error rates where they exist: **High** (more than about 1 in 10 uses), **Medium** (1 in 100 to 1 in 10), **Low** (rarer).
* **Detectability**: whether the error is visible to the reviewer or in monitoring before it matters.
* **Risk class** = severity × probability, lowered one step when the error is reliably detectable. **Residual risk** is the class after controls; anything above Low carries a condition of use in the [summary](VALIDATION_SUMMARY.md#conclusion).

The controlling assumption, written into the intended use, is that **a trained person reviews every output before any reporting decision**. Several residual risks are acceptable only because of it. That assumption is itself a risk (R-14), and version 1.0 did not test it (finding F-5).

## Risks

| ID | What can go wrong | Effect | Sev. | Prob. | Controls | Verification | Residual |
|---|---|---|---|---|---|---|---|
| R-01 | A death or injury narrative is classified as malfunction or other | Reviewer under-prioritises a serious incident; report late or missed | High | Medium: ClinicalBERT misses 15% of deaths (recall 0.846) | Human review of every report is mandatory; the label is advice, not a filter; label shown with the narrative; the agent's review packet shows the label beside the evidence | [URS-01](REQUIREMENTS_TRACEABILITY.md#requirements), test report | **Medium**: condition C-1 |
| R-02 | Retrieval returns the wrong EU MDR provisions | Draft rests on the wrong legal basis | Medium | Medium: 16% of golden-set items miss (hit@3 0.84), 37.5% of narratives | CI gate blocks deploy below hit@3 0.84; retrieved sections shown to the reviewer; label-steered queries; agent retries once when nothing is retrieved | URS-03, URS-13 | **Medium**: condition C-2 |
| R-03 | The draft states things the sources do not support | Reviewer relies on an invented obligation | Medium | Medium: 6 of 156 claims unsupported | Citations must be retrieved sections (checked in code); faithfulness measured by an independent judge, agreeing 93.7% with hand labels; output labelled as a draft | URS-04, URS-06 | **Low** |
| R-04 | The LLM is unavailable or misconfigured and the template answer is served without anyone noticing | Reviewer receives a generic answer as if it were the analysis | Medium | Medium: it happened in production (DEV-01) | Every request logs `llm_status` and `outcome`; degraded requests are counted on the dashboard; the response carries a warning | URS-08, DEV-01 | **Low** |
| R-05 | The ClinicalBERT endpoint is cold or down, and the TF-IDF fallback answers | Lower label accuracy (0.73 against 0.90 in the agent scenarios) | Medium | Medium: the endpoint scales to zero | Response and telemetry name the classifier that answered, with a warning on fallback | URS-02 | **Low** |
| R-06 | No regulatory text is retrieved for a narrative | Draft has no legal basis | Medium | Medium: 9 of 30 agent scenarios before the fix | The response says no context was found (`llm_status = no_context`); the agent retries with a regulatory query, which found passages in 9 of 9 | URS-10, DEV-04 | **Low** |
| R-07 | Instructions planted in a narrative steer the agent, or the agent acts without approval | Unreviewed or manipulated recommendation | High | Low | Tools are read-only; guardrails fix the tool order and refuse repeats; nothing is final until a person approves; three planted-instruction scenarios handled correctly | URS-09, URS-10 | **Low** |
| R-08 | Results differ between builds, so the validated behaviour is not what runs | Validation evidence does not describe production | Medium | Low: one occurrence (DEV-10) | Exhaustive, single-threaded index search; the CI gate runs on every change; the index build is logged | URS-13, DEV-10 | **Low** |
| R-09 | Training data are mislabelled, duplicated across splits, or altered in processing | Metrics overstate real performance | Medium | Medium: 9% to 28% of narratives are duplicates | De-duplication before splitting; stratified splits; the Spark pipeline is reconciled count for count against the pandas pipeline; Delta CHECK constraints | URS-12 | **Low** |
| R-10 | Reporting patterns change (new device types, label mix), and performance drifts | Validated performance no longer holds | Medium | Medium: 2024 data has no "Other" reports and a third of 2011's death share | Periodic re-evaluation (change control); label mix visible in each Databricks run | Not yet automated | **Medium**: condition C-3 |
| R-11 | Identifiable patient information in a narrative is sent to a third-party LLM | Data protection breach | High | Low with public MAUDE data; Medium with real complaint data | Intended use limited to de-identified narratives; Azure option keeps processing in the APAC data zone; no redaction step exists | None | **Medium**: condition C-4 |
| R-12 | The LLM provider changes the model behind a name, or the model is replaced | Unvalidated behaviour in production | Medium | Medium | Model named in configuration and recorded on every request; a model or provider change is a Category C change requiring full re-evaluation | [Change control](CHANGE_CONTROL.md) | **Low** |
| R-13 | An API key or secret is exposed | Misuse and cost; access to services | Medium | Low | Secrets held in Google Secret Manager and Container Apps secrets; `.env` excluded from git and from the image; keys rotated on exposure (DEV-07) | DEV-07 | **Low** |
| R-14 | The reviewer accepts a wrong label or draft instead of judging independently (automation bias) | The human review behind R-01 to R-03 is weaker than assumed; a misclassified death passes review | High | Not measured. The reviewer sees the label from the start | The label is presented as advice; nothing is final without approval; a rejection or an unclear answer produces no recommendation | None yet: reviewer study, action A-6 | **Medium**: condition C-1; action A-6 |

## Accepted residual risks

R-01, R-02, R-10, R-11 and R-14 remain **Medium**. They are accepted for the intended use only with conditions C-1 to C-4, and R-14 with action A-6, in the [summary](VALIDATION_SUMMARY.md#conclusion). The most important is that the classifier's label never decides on its own whether a report is treated as serious.
