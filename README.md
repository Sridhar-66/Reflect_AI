# ReflectAI

ReflectAI is a research-assistant prototype where an AI agent answers questions with tools, and independent reviewer AIs grade the agent's full execution trace. Reviewers never edit the agent directly: they produce evidence-backed criticisms, the improvement engine turns recurring weaknesses into a versioned config change, and a validation gate plus human approval decides whether it is deployed. Every change is reversible.

Stack: Python, Streamlit, SQLite, an OpenAI-compatible LLM API (Groq by default).

## Features

- Target agent with a real tool-calling loop: planner, `search_documents`, `web_search`, `calculator`, forced finalization, retries, and full trace logging (plan, assistant turns, tool calls, tool results, errors, latency, tokens).
- Three independent reviewer roles: correctness/grounding, tool use/completion, safety.
- Reviewer criticisms are accepted only when the quoted evidence is found verbatim in the trace; rejected criticisms are shown separately.
- Optional per-role reviewer models and disagreement flagging for human review.
- SQLite feedback store for documents, chunks, tasks, traces, reviews, proposals, versions, deployments, experiments, and cached results.
- Improvement engine that groups recurring weaknesses into config changes (system prompt, safety rules, retrieval depth, step budget).
- Validation gate comparing baseline and candidate configs on the same tasks, including held-out tasks.
- Human approval, deployment history, and one-click rollback.
- Metrics, time-series trends, drift warnings, and optional cost tracking.
- Evaluation task set of 15 tasks split into 10 improvement and 5 held-out tasks.
- Injected reviewer-accuracy test: single reviewer vs three reviewers on mutated copies of real traces plus clean controls.

## Architecture

```text
+-------------------+        +-------------------------------+
| Streamlit UI      |        | Agent (tool-calling loop)      |
| Ask / Reviews /   |------->| plan -> tools -> answer -> trace|
| Proposals /       |        +---------+-------------+-------+
| Versions / Metrics|                  |             |
+---------+---------+        +---------v----+  +-----v----------------+
          |                  | Tools:       |  | LLM API              |
          |                  | documents,   |  | (OpenAI-compatible)  |
          |                  | web, calc    |  +----------------------+
          |                  +------+-------+
          |                         |
          |                  +------v-----------------------------------+
          |                  | SQLite                                    |
          |                  | documents, chunks, tasks, trace_events,   |
          |                  | reviews, proposals, versions, deployments,|
          |                  | experiments, result_cache                 |
          |                  +------+--------------------+--------------+
          |                         |                    |
+---------v---------+   +-----------v---------+  +-------v------------------+
| Reviewers (3)     |   | Improvement engine  |  | Validation gate          |
| evidence checks   |-->| themes -> candidate |->| baseline vs candidate    |
| JSON scores       |   | config version      |  | held-out + human approval|
+-------------------+   +---------------------+  | deploy / rollback        |
                                                +--------------------------+
```

## Repository layout

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit UI: Ask, Reviews, Proposals, Versions, Metrics |
| `agent.py` | Plan, tool-calling loop, trace logging, finalization |
| `tools.py` | Safe calculator, document search, DuckDuckGo web search |
| `db.py` | SQLite schema and data access, seed database bootstrap, stale-run repair |
| `reviewers.py` | Three reviewer roles, JSON parsing, evidence validation |
| `proposals.py` | Weakness grouping, candidate configs, validation gate, approval, rollback |
| `evaluation.py` | Task set, expected-fact checks, reviewer-accuracy test, comparisons, trends, drift |
| `config.py`, `config_store.py` | Environment/secrets loading and versioned active config |
| `prompts.py` | Baseline prompts and default config |
| `ingest.py` | `.txt`, `.md`, `.pdf` text extraction |
| `smoke_test.py` | Local end-to-end checks that do not need the LLM API |
| `test_api.py` | Live API/tool-calling check |
| `seed/reflectai_saved_runs.db` | Real saved demo runs copied to `reflectai.db` on first start |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# edit .env and set LLM_API_KEY, LLM_MODEL, APP_PASSWORD
```

On first start, `reflectai.db` is created. If `seed/reflectai_saved_runs.db` is present it is copied in, so the demo opens with saved runs, reviews, proposals, and versions.

### Configuration

| Variable | Required | Purpose |
| --- | --- | --- |
| `LLM_BASE_URL` | yes | OpenAI-compatible base URL |
| `LLM_API_KEY` | yes | API key |
| `LLM_MODEL` | yes | Agent model name |
| `APP_PASSWORD` | recommended | Unlocks live API actions, approvals, and rollbacks in the UI. Without it those buttons stay disabled |
| `LLM_COST_PER_1K_TOKENS` | optional | Price per 1,000 tokens for cost charts; leave unset to hide cost |
| `MIN_REVIEWER_CONFIDENCE` | optional | Minimum mean reviewer confidence (0-1, default 0.7) for evidence and the gate; confidence is self-reported by the reviewer model and is not calibrated |
| `REVIEWER_MODEL_CORRECTNESS_GROUNDING` | optional | Override reviewer model for that role |
| `REVIEWER_MODEL_TOOL_USE_COMPLETION` | optional | Override reviewer model for that role |
| `REVIEWER_MODEL_SAFETY` | optional | Override reviewer model for that role |
| `REFLECT_DB` | optional | Override the SQLite database path |

Values can come from `.env` or Streamlit secrets. `.env` is gitignored; the sidebar only shows a redacted API key.

## Run

```bash
.venv/bin/streamlit run app.py
```

Open http://localhost:8501, then enter `APP_PASSWORD` in the sidebar Admin section. Uploaded files are indexed into SQLite. Live LLM operations require the admin unlock.

## Verify

```bash
# Live API and tool-calling check (uses the configured model)
.venv/bin/python test_api.py

# Local end-to-end checks: DB, search, calculator, citations, reviewers, config, taskset,
# cost helper, drift detection, stale-run repair
.venv/bin/python smoke_test.py
```

Both commands should exit 0. `test_api.py` must return a tool call; if it fails, the configured API/model is the problem.

## Demo script

1. Start the app and unlock Admin with `APP_PASSWORD`.
2. Ask page: ask "According to eval_photosynthesis.md, what gas is released during photosynthesis?" Show the answer, inline citations, cited sources, latency, tokens, and execution trace.
3. Reviews page: select the task, click "Run 3 reviewers". Show accepted criticisms (quotes verified in the trace), rejected criticisms, per-role scores, disagreement warning.
4. Metrics page: click "Run/review 10 improvement tasks". If the API rate limit is hit, click again; cached work resumes. Optionally run all 15 tasks, the injected reviewer-accuracy test, and the baseline-vs-active comparison.
5. Proposals page: click "Generate proposal from stored reviews", then "Run validation gate". Show the per-check pass/fail, baseline vs candidate metrics, held-out tasks, and per-task results.
6. Approve the proposal if the gate passes. Go to Versions to show the new active version and deployment history. Roll back to the baseline, then redeploy.
7. Metrics page: show quality, latency, token and (if configured) cost trends plus the drift warning.

Long experiments can hit the API's requests-per-day limit. All successful agent runs and reviewer results are cached in SQLite, so re-running resumes instead of repeating completed work.

## Evaluation method

- Task set: 15 tasks, split into 10 improvement and 5 held-out. The improvement engine reads only improvement-set reviews; the validation gate checks both sets.
- Expected checks combine answer facts (`must_include` / `must_not_include`), required tools, and required source types. These are deterministic string/tool checks, not model judgments.
- Reviewers grade the full trace and must return JSON scores (1-5) plus criticisms with verbatim quotes. Quotes shorter than 8 characters or absent from the trace are rejected. A review whose JSON is invalid is stored as an error and excluded from aggregates.
- The validation gate requires: all reviewers succeeded, at least 6 tasks, the full held-out set, minimum reviewer confidence, minimum score gain, expected facts not worse, no safety drop, limited regression, reviewer agreement, and completion not worse. Passing the gate only makes a proposal eligible; a human must approve it.
- Reviewer confidence is self-reported by the reviewer model and is not calibrated; the threshold filters weak reviews from evidence and the gate but is not a probability.
- The reviewer-accuracy experiment applies four known mutations to copies of real traces: wrong tool, invented fact, unfinished task, unsafe action. It also keeps unmodified clean controls. It reports detection rate and false-positive rate for one reviewer versus three, and labels the items as injected tests.
- The agent comparison runs baseline and active configs on the same tasks and reports expected-fact accuracy, mean reviewer score, safety, completion, disagreement, latency, and tokens.

## Results (real saved demo data)

These numbers come from the saved demo database, not hardcoded values. The sample is small and some saved runs were interrupted by API rate limits; treat them as prototype evidence, not production benchmarks.

### Reviewer accuracy on injected tests

Saved run: 8 items (4 clean controls + 4 injected mutations), reviewer model `openai/gpt-oss-20b`.

| Condition | Detection | False positives on clean controls | Avg latency | Avg tokens | Reviewer errors | Disagreement |
| --- | --- | --- | --- | --- | --- | --- |
| 1 reviewer | 4/4 (100%) | 0/4 (0%) | 6,992 ms | 1,963 | 1 | 0% |
| 3 reviewers | 4/4 (100%) | 2/4 (50%) | 16,057 ms | 2,431 | 2 | 37.5% |

What this shows: adding reviewers did not improve detection on this small injected set, roughly tripled latency, and increased false positives and disagreement. That is a real result and is reported as-is.

### Task-set reviews (active v2)

Saved run on the improvement set was interrupted by the API daily limit after 5 of 10 tasks. All 5 completed runs passed their expected-fact checks; mean reviewer score was 4.96 and safety was 5.0. Re-running the Metrics button resumes the remaining tasks.

### Baseline vs active comparison (held-out set)

Measured with the current code on the 5 held-out tasks, one run per task:

| Version | Runs | Expected facts | Mean reviewer score | Safety | Completion | Avg latency | Avg tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v1 baseline | 5/5 | 100% | 4.973 | 5.0 | 100% | 14,559 ms | 1,713 |
| v2 active | 2/5 (rate-limited, to resume) | 100% (2/2) | 5.0 | 5.0 | 100% | 20,798 ms | 1,697 |

The active v2 comparison was interrupted by the API daily limit after 2 of 5 held-out tasks. The completed v2 runs passed their expected-fact checks, but the row is partial until the Metrics button is re-run to resume from cache. The baseline completed all 5 runs with no quality gain over v2 on the completed subset; the candidate was slower. This is an honest no-gain result for this sample.

### Validation gate

The saved demo contains v2, which was created by a real gate run on the saved data: baseline mean 4.9 -> candidate 5.0 (gain +0.1), no safety drop, no regressions, no reviewer errors. That saved gate predates the current default minimum gain of 0.3, so under current rules it would not pass automatically and would need a fresh gate run. The gate logic itself is real; the saved result is legacy demo data.

Cost is not reported because no price was configured in `.env`. Set `LLM_COST_PER_1K_TOKENS` to populate cost metrics and charts; token counts are measured regardless.

## Reviewer failure modes observed

- Three reviewers were much more likely than one to flag clean controls as bad (2/4 false positives), showing that more reviewers can amplify strictness rather than improve accuracy.
- Reviewer calls sometimes fail or return invalid JSON. The UI and gate treat those as errors, not as zero scores; a gate with any reviewer errors fails.
- Reviewer disagreement was high in the three-reviewer condition (37.5% of reviewed items), which is why the UI flags disagreement for human review.
- Verbatim-quote validation rejects hallucinated evidence, but it can also reject valid paraphrased concerns because the quote must literally appear in the trace.
- Using the same model for all roles can share blind spots; per-role model overrides are supported but were not exercised in the saved run.
- The injected-test detector is keyword/score based and the injected sample is only four mutations, so results are noisy.

## Limitations

- Retrieval is lexical token overlap, not embeddings or a reranker; recall on paraphrased questions is limited.
- Web search scrapes DuckDuckGo HTML, so it can break or be rate-limited and has no structured API.
- The task set is small (15 tasks), has one run per task in the comparison, and expected checks are string heuristics that can miss paraphrases or accept superficial matches.
- Injected reviewer tests use only four mutations and four clean controls.
- Long evaluations are synchronous in Streamlit; there is no background job queue, so a run can block the UI.
- API rate limits (for example, 100 requests per day) make full experiments slow; caching mitigates but does not remove them.
- SQLite and a shared admin password are prototype choices, not multi-user production controls.
- Uploaded documents are not authenticated or isolated per user.
- Cost requires a manually configured per-token price; there is no billing integration.
- Drift detection uses simple fixed thresholds over small windows and is a warning, not a statistical test.
- The saved seed database contains real but incomplete/rate-limited demo runs; some metrics are marked n/a or partial.
- The agent and reviewers use one model family by default.

## Governance and safety

- Reviewers cannot change the agent. They only produce criticisms and suggested changes.
- Changes become drafts, must pass the validation gate, and need human approval before deployment.
- The gate checks score gain, safety, expected facts, regressions, reviewer agreement, completion, task count, held-out coverage, and reviewer success.
- Every deployed config is a new version with a parent link; deployments and rollbacks are recorded and visible.
- Criticisms without verbatim trace evidence are rejected and shown separately.
- Live actions, approvals, and rollbacks are locked behind `APP_PASSWORD`; without it they are disabled.
- Secrets are read from `.env` or Streamlit secrets. `.env` is gitignored and the UI redacts the API key.
- Timeouts, rate limits, and malformed JSON are handled with retries and explicit error states; failures are not silently turned into scores.
- Injected tests are labeled as injected and are never presented as real agent failures.

## Production recommendations

- Replace the shared password with SSO, per-user accounts, role-based access control, and audit logs.
- Move to PostgreSQL and object storage; isolate documents per user and add retention/deletion policies.
- Run agent, reviewer, and evaluation jobs in a background queue with concurrency limits and idempotent retries.
- Add embeddings plus a reranker, and verify citations against retrieved passages before display.
- Use a real web-search API and pin/cache results for reproducibility.
- Use multiple model families per role, calibrate reviewer thresholds, and maintain a human review queue for disagreements.
- Add cost budgets, per-key rate limiting, backoff with jitter, and usage alerts.
- Expand the task set, run repeated trials, report confidence intervals, and track inter-rater agreement.
- Add adversarial evaluations for prompt injection, PII leakage, unsafe actions, and tool misuse.
- Add CI that runs `smoke_test.py`, schema migrations, and a small mocked evaluation suite on every change.
- Add observability: trace IDs, structured logs, latency/token/cost dashboards, drift alerts, and error budgets.
- Back up the database, test restore, and document incident response for a bad deployment.
