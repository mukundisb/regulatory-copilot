# Change Control: Regulatory Copilot

| | |
|---|---|
| Document | VAL-004, part of the [validation pack](VALIDATION_SUMMARY.md) |
| Version / date | 1.1, 30 December 2026 (1.0, 8 December 2026) |
| Author | Mukund Padmanabha |

## Principles

* Every change is a git commit on `main` with a message that states what changed and why. The commit is the change record; this document classifies it and sets the evidence it needs.
* CI runs the automated tests and the retrieval gate on every push, and deploys to Cloud Run only when the tests and the gate pass.
* The models are **static**: nothing learns in production. A model changes only through a new training run, which is a Category C change.
* Acceptance criteria in [VAL-003](REQUIREMENTS_TRACEABILITY.md) are fixed from version 1.0 of this pack. Lowering one is itself a Category C change and needs a written reason.

## Categories

| Category | What it covers | Evidence required before release |
|---|---|---|
| **A**: no functional change | Documentation, comments, CI configuration that does not change what is tested | CI green |
| **B**: code change, same models and data | API, agent, telemetry, retry and fallback logic, deployment scripts, pipeline code | CI green; new or changed behaviour covered by a test; the evaluation the change touches rerun if results could move (for example agent code → agent scenarios) |
| **C**: model, data, prompt or retrieval change | Retrained or replaced classifier; embedding model; chunking or index settings; regulation text; recommendation prompt; LLM model or provider; similarity thresholds; golden set or scenario changes; any change to an acceptance criterion | Everything for B, plus the full re-evaluation: golden-set retrieval and citations, faithfulness with the independent judge, agent scenarios, live measurement; results compared with every criterion in VAL-003; this pack updated |
| **Emergency** | A fix needed to restore a validated state in production | Deploy with CI green; complete the category's evidence within 5 working days and record it below |

## Periodic review

Every three months, or sooner if the dashboard shows degraded requests above 5% or the MAUDE label mix moves by more than 5 percentage points: rerun the golden set, the faithfulness judge and the agent scenarios on the current deployment, and compare with VAL-003. This is the control for drift (R-10) until automated monitoring of model quality exists.

## Change log since evaluation began

| Date | Commit | Change | Cat. | Evidence |
|---|---|---|---|---|
| 13 Nov 2026 | `d13ffe3` | Golden set (50 items, reviewed) and retrieval evaluation | C | Baseline: hit@3 0.84 |
| 14 Nov 2026 | `c0a3177` | Faithfulness evaluation with an independent judge | C | 0.963; judge agreement 0.937 |
| 14 Nov 2026 | `4240b2f` | Retrieval gate in CI before deploy (hit@3 ≥ 0.84) | B | CI |
| 14–15 Nov 2026 | `fc51f7f`, `b392c20`, `dcfdc4a` | Per-request telemetry, monitoring dashboard, live measurement | B | Tests; live run of 50 requests |
| 15 Nov 2026 | none (configuration) | Cloud Run secret reference corrected (DEV-01) | Emergency | Telemetry shows `ok` outcomes after the fix |
| 20 Nov 2026 | `56fc651` | Agent with three tools and human approval | B | 32 tests; live run with approval |
| 23 Nov 2026 | `5eecf22` | Agent evaluation, retrieval retry, MCP server | C | Agent scenarios: task success 0.43 → 0.70 |
| 23 Nov 2026 | `3147af9` | Azure OpenAI as second provider | C | Golden set and judge on Azure (URS-11) |
| 24 Nov 2026 | `ee4fbef` | Azure retries; citation title matching; judge retry (DEV-05, DEV-06) | B | Tests; Azure rerun 50 of 50 answered |
| 8 Dec 2026 | `e3e5e79`, `a45e6b6` | Databricks training-data pipeline; metric averaging fix (DEV-08) | C | Reconciliation; MLflow run |
| 8 Dec 2026 | `89c8d2c` | CI: Spark tests without the RAG fixtures (DEV-09) | A | CI |
| 8 Dec 2026 | `69fb4aa` | Exhaustive, single-threaded index search (DEV-10) | C | Golden set unchanged (hit@3 0.84); retrieval gate passed on two CI runs |
| 8 Dec 2026 | `7a726ff` | Validation pack; classifier fallback tests (F-1); regulatory mapping corrected | B | 5 new tests |
| 30 Dec 2026 | this commit | Validation pack 1.1: risk R-14, finding F-5, action A-6, human-in-the-loop verification section (from reader feedback) | A | CI |
