You are building ReflectAI, a working hackathon prototype that must be demo-ready tonight.
First inspect the existing project. Reuse what works, tell me your plan in 10 lines, then build.

PROBLEM
"AI reviewing AI": reviewer AIs continuously grade another AI agent, looking at its full
execution trace, and propose improvements. Reviewers can NEVER change the agent directly.
Every change must pass tests, confidence thresholds, regression on older tasks and human
approval, and must be reversible.

REAL USE CASE
A research assistant for students: they upload their own documents and ask questions.
The agent plans, chooses tools (document search, web search, calculator), answers with
sources, and says when it does not know.

STRICT RULES
- No hardcoded answers, scores, traces or fake metrics. Every number shown comes from a real run.
- Use my OpenCode API through an OpenAI-compatible client. Read API key, base URL and model
  names from .env. Make a real test call first; if it fails, show me the error and stop.
- Simple stack: Python, Streamlit, SQLite. No Docker, no heavy frameworks.
- Handle timeouts, rate limits and bad JSON with retries and clear errors.

COMPONENTS
1. Target agent: real tool-calling loop. Log plan, tool calls, inputs, outputs, retrieved
   chunks, errors, completion status, latency and tokens.
2. Reviewers: 3 independent roles (correctness and grounding; tool use and completion;
   safety). Each returns JSON: scores 1-5, evidence quoted from the trace, confidence,
   suggested change. Reject criticism whose evidence is not in the trace. Use different
   models if available. Flag disagreement for human review.
3. Feedback store: SQLite tables for tasks, traces, reviews, proposals, versions, deployments.
4. Improvement engine: group recurring weaknesses into a proposed change to the prompt,
   retrieval settings, memory, workflow, tool routing or safety rules. Config is versioned.
5. Validation gate: run current and candidate config on the same tasks. Require a minimum
   score gain, no safety drop, limited regression and reviewer agreement. Then human approval.
6. Monitoring and rollback: score, completion, latency and cost over time; drift warning;
   one-click rollback.

EVALUATION
- Create a task set of about 15 tasks with expected facts or behaviour, split into an
  improvement set and a held-out set the improvement engine never sees.
- Measure reviewer accuracy by injecting known errors into copies of real traces (wrong tool,
  invented fact, unfinished task, unsafe action) plus clean controls. Report detection rate
  and false positive rate. Label these clearly as injected tests.
- Compare single reviewer vs three, and baseline vs improved agent: accuracy, completion,
  safety, consistency, latency, cost. Report results honestly, even if there is no gain.

UI PAGES
Ask (live agent and trace), Reviews, Proposals (diff, gate results, approve/reject),
Versions (rollback), Metrics.

BUILD ORDER (run and test each step before the next)
1. API test + agent with tools + trace logging + Ask page
2. Reviewers + storage
3. Proposals + validation gate + approval + rollback
4. Evaluation experiments + Metrics page
5. README with architecture diagram, setup, demo script, and a short report covering method,
   results, reviewer failure modes, limitations, governance and production recommendations

After each step, tell me what works, what doesn't, and how to check it. If time runs short,
cut polish, never the validation gate or real measurements.