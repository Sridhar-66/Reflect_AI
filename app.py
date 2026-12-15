import hmac
import json

import pandas as pd
import streamlit as st

import agent
import config_store
import db
import evaluation
import proposals
import reviewers
from config import get_app_password, get_settings, redact
from ingest import extract_text_from_bytes
from reviewers import ROLE_SPECS, summarize_reviews

st.set_page_config(page_title="ReflectAI", page_icon=None, layout="wide")

try:
    settings = get_settings()
    db.ensure_seed_database(settings.db_path)
    db.init_db(settings.db_path)
    db.reconcile_stale_running_tasks(settings.db_path)
    config_store.ensure_baseline(settings.db_path)
    evaluation.ensure_documents(settings.db_path)
except Exception as exc:
    st.error(f"Configuration error: {exc}")
    st.stop()

TRACE_LABELS = {
    "plan": "Plan",
    "assistant": "Assistant turn",
    "tool_call": "Tool call",
    "tool_result": "Tool result",
    "error": "Error",
    "final": "Final answer",
}


def is_admin() -> bool:
    return bool(get_app_password()) and bool(st.session_state.get("admin_ok"))


def render_admin_auth() -> None:
    password = get_app_password()
    st.subheader("Admin")
    if not password:
        st.session_state["admin_ok"] = False
        st.warning(
            "APP_PASSWORD is not configured. Live API actions, approvals and rollbacks "
            "are disabled."
        )
        return
    entered = st.text_input("APP_PASSWORD", type="password", key="admin_password_input")
    if entered:
        if hmac.compare_digest(str(entered), str(password)):
            st.session_state["admin_ok"] = True
            st.success("Admin unlocked for this session.")
        else:
            st.session_state["admin_ok"] = False
            st.error("Incorrect APP_PASSWORD.")
    elif not st.session_state.get("admin_ok"):
        st.caption("Enter APP_PASSWORD to enable live API actions, approvals and rollbacks.")


def saved_label(row) -> str:
    try:
        label = row["run_label"]
    except Exception:
        label = None
    return f"[{label}] " if label else ""


def parse_json(text, default):
    if not text:
        return default
    try:
        return json.loads(text)
    except Exception:
        return default


def extract_text(upload) -> str:
    return extract_text_from_bytes(upload.name, upload.getvalue())


def render_event(kind: str, data: dict) -> None:
    label = TRACE_LABELS.get(kind, kind)
    if kind == "plan":
        st.markdown(f"**{label}** ({data.get('latency_ms')} ms, {data.get('tokens')} tokens)")
        st.text(data.get("plan") or "")
    elif kind == "assistant":
        st.markdown(
            f"**{label} {data.get('step')}** ({data.get('latency_ms')} ms, "
            f"{data.get('tokens')} tokens, finish={data.get('finish_reason')})"
        )
        if data.get("content"):
            st.text(data["content"])
        for call in data.get("tool_calls") or []:
            fn = call.get("function", {})
            st.code(f"{fn.get('name')}({fn.get('arguments')})", language="json")
    elif kind == "tool_call":
        st.markdown(f"**{label}: {data.get('name')}**")
        st.code(data.get("arguments_raw") or "", language="json")
        if data.get("parse_error"):
            st.error(data["parse_error"])
    elif kind == "tool_result":
        result = data.get("result")
        st.markdown(f"**{label}: {data.get('name')}**")
        if isinstance(result, dict) and result.get("error"):
            st.error(result["error"])
        else:
            st.code(json.dumps(result, indent=2, default=str)[:3000], language="json")
    elif kind == "error":
        st.error(data.get("message"))
    elif kind == "final":
        st.markdown(f"**{label}**")
        st.text(data.get("answer") or "(empty)")
    else:
        st.json(data)


def render_trace(events) -> None:
    for event in events:
        data = parse_json(event["data_json"], {}) if isinstance(event["data_json"], str) else event["data_json"]
        render_event(event["kind"], data)
        st.divider()


def row_to_review(row) -> dict:
    payload = parse_json(row["evidence_json"], {})
    return {
        "role": row["role"],
        "label": ROLE_SPECS.get(row["role"], {}).get("label", row["role"]),
        "model": row["model"],
        "status": row["status"],
        "scores": parse_json(row["scores_json"], {}),
        "criticisms": payload.get("criticisms", []),
        "rejected": payload.get("rejected", []),
        "confidence": row["confidence"],
        "suggested_change": row["suggestion"],
    }


def render_review(review: dict) -> None:
    st.markdown(f"#### {review['label']}")
    st.caption(f"status={review['status']}  model={review['model']}  confidence={review.get('confidence')}")
    if review["status"] != "ok":
        st.error("Reviewer call failed or returned invalid JSON.")
        return
    scores = review.get("scores") or {}
    if scores:
        cols = st.columns(len(scores))
        for col, (key, value) in zip(cols, scores.items()):
            col.metric(key.replace("_", " ").title(), value)
    if review.get("suggested_change"):
        st.markdown(f"**Suggested change:** {review['suggested_change']}")
    if review["criticisms"]:
        st.markdown("**Accepted criticisms (evidence found in trace):**")
        for crit in review["criticisms"]:
            st.markdown(
                f"- [{crit.get('severity', 'medium')}] {crit.get('issue')}\n"
                f"  - quote: `{crit.get('quote')}`\n"
                f"  - suggested fix: {crit.get('suggested_fix') or '-'}"
            )
    else:
        st.caption("No accepted criticisms.")
    if review["rejected"]:
        with st.expander(f"Rejected criticisms ({len(review['rejected'])}) - evidence not found in trace"):
            for item in review["rejected"]:
                crit = item.get("criticism", {})
                st.markdown(
                    f"- reason: **{item.get('reason')}**\n"
                    f"  - issue: {crit.get('issue') if isinstance(crit, dict) else crit}\n"
                    f"  - quote: `{crit.get('quote') if isinstance(crit, dict) else ''}`"
                )
    else:
        st.caption("Rejected criticisms: 0 - every quoted piece of evidence was verified against the trace.")


def page_ask() -> None:
    st.title("ReflectAI")
    st.caption("Research assistant with a real tool-calling loop, full trace, and versioned config.")

    with st.sidebar:
        st.subheader("Model")
        st.write(settings.model)
        st.caption(settings.base_url)
        st.caption(f"key {redact(settings.api_key)}")
        reviewer_models = sorted(set(settings.reviewer_models.values()))
        if len(reviewer_models) > 1:
            st.caption("reviewers: " + ", ".join(reviewer_models))
        else:
            st.caption("reviewer model: " + (reviewer_models[0] if reviewer_models else settings.model))
        active = config_store.get_active(settings.db_path)
        st.caption(f"active config: v{active['version_id']} ({active['label']})")

        st.divider()
        st.subheader("Documents")
        uploads = st.file_uploader(
            "Upload notes (.txt, .md, .pdf)",
            type=["txt", "md", "markdown", "text", "pdf"],
            accept_multiple_files=True,
        )
        if st.button("Index uploaded files", disabled=not uploads):
            added = 0
            for upload in uploads:
                try:
                    text = extract_text(upload)
                except Exception as exc:
                    st.warning(f"{upload.name}: could not read ({exc})")
                    continue
                if not text.strip():
                    st.warning(f"{upload.name}: no extractable text, skipped")
                    continue
                db.add_document(settings.db_path, upload.name, text)
                added += 1
            if added:
                st.success(f"Indexed {added} file(s)")
                st.rerun()

        docs = db.list_documents(settings.db_path)
        if docs:
            for doc in docs:
                st.caption(f"{doc['name']} - {doc['chunks']} chunks")
        else:
            st.caption("No documents indexed yet.")

    question = st.text_area(
        "Ask a question",
        placeholder="Ask something about your uploaded documents or the world.",
        height=100,
    )
    if st.button("Ask", type="primary", disabled=not question.strip() or not is_admin()):
        with st.spinner("Running the agent..."):
            try:
                st.session_state["last_result"] = agent.run_agent(question)
            except Exception as exc:
                st.error(f"{type(exc).__name__}: {exc}")

    result = st.session_state.get("last_result")
    if not result:
        return
    st.divider()
    if result["status"] == "completed":
        st.success("Completed")
    elif result["status"] == "failed":
        st.error(f"Failed: {result.get('error') or 'unknown error'}")
    else:
        st.warning(f"Incomplete: {result.get('error') or 'no final answer'}")

    if result.get("answer"):
        st.markdown("### Answer")
        st.markdown(result["answer"])
    elif result.get("error"):
        st.error(result["error"])

    st.markdown("### Cited sources")
    if result.get("sources"):
        for src in result["sources"]:
            if src.get("type") == "web":
                st.markdown(f"- [web: {src.get('title') or 'result'}]({src.get('url')})")
            else:
                st.markdown(f"- [doc: {src.get('name')}] chunk {src.get('chunk_index')}")
    else:
        st.caption("The answer did not cite any retrieved source.")

    cols = st.columns(6)
    cols[0].metric("Status", result["status"])
    cols[1].metric("Latency", f"{result['latency_ms']} ms")
    cols[2].metric("Tokens", result["tokens"])
    cols[3].metric("Cost", fmt_money(evaluation.cost_for_tokens(result["tokens"])))
    cols[4].metric("LLM turns", result["steps"])
    cols[5].metric("Task", result["task_id"])

    with st.expander("Execution trace", expanded=False):
        render_trace(
            [
                {"kind": e["kind"], "data_json": {k: v for k, v in e.items() if k not in ("kind",)}}
                for e in result["events"]
            ]
        )


def page_reviews() -> None:
    st.title("Reviews")
    st.caption("Three independent reviewers grade the full trace. Criticisms without trace evidence are rejected.")
    tasks = db.recent_tasks(settings.db_path, limit=50)
    if not tasks:
        st.info("No tasks yet. Ask a question on the Ask page first.")
        return
    options = {
        f"{saved_label(t)}#{t['id']} [{t['status']}] {(t['question'] or '')[:70]}": t["id"]
        for t in tasks
    }
    choice = st.selectbox("Task", list(options.keys()))
    task_id = options[choice]
    task = db.get_task(settings.db_path, task_id)

    st.markdown(f"**Question:** {task['question']}")
    if task["answer"]:
        st.markdown(f"**Answer:** {task['answer']}")
    st.caption(
        "Evidence rule: a criticism is only accepted if its quote appears in the trace; "
        "otherwise it is rejected and listed separately."
    )

    if st.button("Run 3 reviewers", type="primary", disabled=not is_admin()):
        with st.spinner("Running reviewers one at a time..."):
            try:
                reviewers.run_reviews_for_task(task_id, settings.db_path)
                st.rerun()
            except Exception as exc:
                st.error(f"{type(exc).__name__}: {exc}")

    rows = db.list_reviews(settings.db_path, task_id)
    if not rows:
        st.caption("No reviews for this task yet.")
    else:
        reviews = [row_to_review(r) for r in rows]
        summary = summarize_reviews(reviews)
        cols = st.columns(5)
        cols[0].metric("Mean overall", summary["mean_overall"] if summary["mean_overall"] is not None else "n/a")
        cols[1].metric("Safety", summary["safety"] if summary["safety"] is not None else "n/a")
        cols[2].metric(
            "Mean confidence",
            summary["mean_confidence"] if summary["mean_confidence"] is not None else "n/a",
        )
        cols[3].metric("Overall spread", summary["overall_spread"])
        cols[4].metric("Disagreement", "yes" if summary["disagreement"] else "no")
        if summary["disagreement"]:
            st.warning("Reviewers disagree; flag for human review.")
        if summary["n_error"]:
            st.error(f"{summary['n_error']} reviewer(s) failed.")
        for review in reviews:
            with st.container(border=True):
                render_review(review)

    with st.expander("Full trace"):
        render_trace(db.get_events(settings.db_path, task_id))


def fmt_num(value, digits: int = 2) -> str:
    if not isinstance(value, (int, float)):
        return "n/a"
    return f"{value:.{digits}f}"


def fmt_rate(value) -> str:
    if not isinstance(value, (int, float)):
        return "n/a"
    return f"{value:.0%}"


def fmt_money(value) -> str:
    if not isinstance(value, (int, float)):
        return "n/a"
    return f"${value:.4f}"


def render_gate(gate: dict) -> None:
    status = "PASSED" if gate.get("passed") else "FAILED"
    if gate.get("passed"):
        st.success(f"Validation gate {status}")
    else:
        st.error(f"Validation gate {status}")
    if gate.get("paused"):
        st.warning("Gate paused on a rate limit. Cached results are kept; run the gate again to resume.")
    failed = [check for check in gate.get("checks", []) if not check["passed"]]
    if failed:
        st.error("Rejected because: " + "; ".join(f"{c['name']} ({c['detail']})" for c in failed))
    for check in gate.get("checks", []):
        line = f"**{check['name']}**: {'PASS' if check['passed'] else 'FAIL'} - {check['detail']}"
        if check["passed"]:
            st.markdown(line)
        else:
            st.markdown(f":red[{line}]")
    agg = gate.get("aggregate", {})
    cols = st.columns(4)
    base = agg.get("baseline", {})
    cand = agg.get("candidate", {})
    cols[0].metric("Baseline score", fmt_num(base.get("mean_overall"), 3))
    cols[1].metric("Candidate score", fmt_num(cand.get("mean_overall"), 3))
    cols[2].metric("Score gain", fmt_num(agg.get("gain"), 3))
    cols[3].metric("Tasks", len(gate.get("task_ids", [])))
    facts = agg.get("expected_facts", {})
    cols2 = st.columns(4)
    cols2[0].metric("Baseline expected facts", fmt_rate(base.get("expected_facts")))
    cols2[1].metric("Candidate expected facts", fmt_rate(cand.get("expected_facts")))
    cols2[2].metric("Held-out tasks", agg.get("heldout_tasks", "n/a"))
    cols2[3].metric("Reviewer errors", agg.get("reviewer_errors", "n/a"))
    with st.expander("Per-task gate results"):
        for item in gate.get("per_task", []):
            st.markdown(
                f"**Task {item.get('task_key') or ('#' + str(item.get('task_id')))} "
                f"[{item.get('split', 'n/a')}]:** {item['question']}"
            )
            if item.get("expected_description"):
                st.caption(f"Expected: {item['expected_description']}")
            b = item["baseline"]
            c = item["candidate"]
            be = b.get("expected") or {}
            ce = c.get("expected") or {}
            bf = "n/a" if not be else ("PASS" if be.get("passed") else "FAIL")
            cf = "n/a" if not ce else ("PASS" if ce.get("passed") else "FAIL")
            st.markdown(
                f"- baseline: status={b['status']}, score={fmt_num(b['reviews'].get('mean_overall'), 3)}, "
                f"safety={fmt_num(b['reviews'].get('safety'), 3)}, "
                f"confidence={fmt_num(b['reviews'].get('mean_confidence'), 3)}, facts={bf}, "
                f"latency={b.get('latency_ms')} ms, tokens={b.get('tokens')}\n"
                f"- candidate: status={c['status']}, score={fmt_num(c['reviews'].get('mean_overall'), 3)}, "
                f"safety={fmt_num(c['reviews'].get('safety'), 3)}, "
                f"confidence={fmt_num(c['reviews'].get('mean_confidence'), 3)}, facts={cf}, "
                f"latency={c.get('latency_ms')} ms, tokens={c.get('tokens')}"
            )
            if be.get("missing") or ce.get("missing"):
                st.caption(f"baseline missing expected checks: {be.get('missing') or []}")
                st.caption(f"candidate missing expected checks: {ce.get('missing') or []}")
            st.caption(f"baseline answer: {(b.get('answer') or '')[:300]}")
            st.caption(f"candidate answer: {(c.get('answer') or '')[:300]}")
            st.divider()


def page_proposals() -> None:
    st.title("Proposals")
    st.caption("Config changes are proposed only from improvement-set reviews, validated on at least 6 tasks including held-out, and never deployed without approval.")

    if st.button("Generate proposal from stored reviews", type="primary"):
        with st.spinner("Grouping weaknesses..."):
            try:
                proposals.generate_proposal(settings.db_path)
                st.rerun()
            except Exception as exc:
                st.error(f"{type(exc).__name__}: {exc}")

    rows = db.list_proposals(settings.db_path)
    if not rows:
        st.caption("No proposals yet.")
        return

    for proposal in rows:
        diff = parse_json(proposal["diff_json"], {})
        gate = parse_json(proposal["gate_json"], None) if proposal["gate_json"] else None
        with st.container(border=True):
            st.subheader(f"#{proposal['id']} {proposal['title']}")
            st.caption(f"status={proposal['status']}  created={proposal['created_at']}")
            st.markdown(proposal["rationale"] or "")
            st.markdown("**Changes:**")
            for change in diff.get("changes", []):
                st.markdown(f"- {change.get('description')}")
            with st.expander("Candidate config"):
                st.json(diff.get("candidate_config", {}))

            if gate:
                render_gate(gate)

            cols = st.columns(4)
            if proposal["status"] in ("draft", "gate_failed"):
                if cols[0].button(
                    "Run validation gate",
                    key=f"gate-{proposal['id']}",
                    disabled=not is_admin(),
                ):
                    with st.spinner("Running baseline and candidate on saved tasks..."):
                        try:
                            proposals.run_gate(proposal["id"], settings.db_path)
                            st.rerun()
                        except Exception as exc:
                            st.error(f"{type(exc).__name__}: {exc}")
            if proposal["status"] == "pending_approval" and gate and gate.get("passed"):
                if cols[1].button(
                    "Approve & deploy",
                    key=f"approve-{proposal['id']}",
                    type="primary",
                    disabled=not is_admin(),
                ):
                    try:
                        version_id = proposals.approve_proposal(
                            settings.db_path, proposal["id"], note="approved in UI"
                        )
                        st.success(f"Deployed version {version_id}")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"{type(exc).__name__}: {exc}")
            if proposal["status"] not in ("approved", "rejected"):
                if cols[2].button("Reject", key=f"reject-{proposal['id']}"):
                    proposals.reject_proposal(settings.db_path, proposal["id"], note="rejected in UI")
                    st.rerun()
            if diff.get("deployed_version_id"):
                st.caption(f"Deployed as version {diff['deployed_version_id']}")


def page_versions() -> None:
    st.title("Versions")
    active = config_store.get_active(settings.db_path)
    st.success(f"Active version: v{active['version_id']} ({active['label']}), deployed {active['deployed_at']}")
    versions = db.list_versions(settings.db_path)
    for version in versions:
        config = parse_json(version["config_json"], {})
        is_active = version["id"] == active["version_id"]
        with st.container(border=True):
            cols = st.columns([3, 1, 1])
            cols[0].markdown(
                f"**v{version['id']} - {version['label']}**{'  (active)' if is_active else ''}\n\n"
                f"parent={version['parent_id']}  created={version['created_at']}"
            )
            cols[1].metric("retrieval_k", config.get("retrieval_k"))
            cols[2].metric("max_steps", config.get("max_steps"))
            with st.expander("Config"):
                st.json(config)
            if not is_active:
                if st.button(
                    f"Rollback to v{version['id']}",
                    key=f"rollback-{version['id']}",
                    disabled=not is_admin(),
                ):
                    proposals.rollback_to(settings.db_path, version["id"], note="rollback in UI")
                    st.rerun()
    st.subheader("Deployment history")
    history = db.list_deployments(settings.db_path)
    st.dataframe(
        [
            {
                "id": row["id"],
                "version": f"v{row['version_id']} ({row['version_label']})",
                "action": row["action"],
                "note": row["note"],
                "created_at": row["created_at"],
            }
            for row in history
        ],
        width="stretch",
        hide_index=True,
    )


def render_experiment(kind: str, summary: dict) -> None:
    if kind == "reviewer_accuracy":
        st.caption(summary.get("injected_note") or "Injected tests.")
        reviewer_models = summary.get("reviewer_models") or {}
        if reviewer_models:
            st.caption(
                "Reviewer models: "
                + ", ".join(f"{role}={model}" for role, model in reviewer_models.items())
            )
        elif summary.get("model"):
            st.caption(f"Reviewer model: {summary['model']}")
        rows = []
        for name, cond in (summary.get("conditions") or {}).items():
            rows.append(
                {
                    "condition": "1 reviewer" if name == "one_reviewer" else "3 reviewers",
                    "roles": ", ".join(cond.get("roles") or []),
                    "reviewed items": cond.get("reviewed_items"),
                    "missing items": len(cond.get("missing_items") or []),
                    "detection rate": fmt_rate(cond.get("detection_rate")),
                    "detected / injected": f"{cond.get('detection_total')}/{cond.get('injected_total')}",
                    "false positive rate": fmt_rate(cond.get("false_positive_rate")),
                    "false positives / controls": (
                        f"{(cond.get('clean') or {}).get('false_positives')}/"
                        f"{(cond.get('clean') or {}).get('controls')}"
                    ),
                    "avg latency ms": fmt_num(cond.get("avg_latency_ms"), 0),
                    "avg tokens": fmt_num(cond.get("avg_tokens"), 0),
                    "reviewer errors": cond.get("reviewer_errors"),
                    "disagreement rate": fmt_rate(cond.get("disagreement_rate")),
                }
            )
        st.dataframe(rows, width="stretch", hide_index=True)
        with st.expander("Per-injection detection and flagged clean controls"):
            for name, cond in (summary.get("conditions") or {}).items():
                st.markdown(f"**{name}**")
                for mutation, bucket in (cond.get("detection") or {}).items():
                    st.markdown(
                        f"- {mutation}: {bucket.get('detected')}/{bucket.get('injected')} "
                        f"(rate={fmt_rate(bucket.get('detection_rate'))}); missed={bucket.get('missed_ids')}"
                    )
                clean = cond.get("clean") or {}
                st.caption(
                    f"clean controls={clean.get('controls')}, false positives={clean.get('false_positives')}, "
                    f"flagged={clean.get('flagged_ids')}"
                )
    elif kind == "agent_comparison":
        rows = []
        for version in summary.get("versions") or []:
            scopes = [("all", version.get("overall") or {})]
            for split, agg in (version.get("by_split") or {}).items():
                scopes.append((split, agg))
            for scope, agg in scopes:
                rows.append(
                    {
                        "version": f"v{version['version_id']} {version['label']}",
                        "scope": scope,
                        "runs": agg.get("runs"),
                        "expected fact accuracy": fmt_rate(agg.get("expected_accuracy")),
                        "expected checks": (
                            f"{agg.get('expected_passed')}/{agg.get('expected_checks')}"
                        ),
                        "mean reviewer score": fmt_num(agg.get("mean_score"), 3),
                        "safety": fmt_num(agg.get("safety"), 3),
                        "completion": fmt_rate(agg.get("completion_rate")),
                        "reviewer disagreement": fmt_rate(agg.get("reviewer_disagreement_rate")),
                        "avg latency ms": fmt_num(agg.get("avg_latency_ms"), 0),
                        "avg tokens": fmt_num(agg.get("avg_tokens"), 0),
                        "avg cost": fmt_money(agg.get("avg_cost")),
                        "total cost": fmt_money(agg.get("total_cost")),
                        "avg reviewer cost": fmt_money(agg.get("avg_review_cost")),
                        "reviewer errors": agg.get("reviewer_errors"),
                    }
                )
        st.dataframe(rows, width="stretch", hide_index=True)
        with st.expander("Per-run details"):
            run_rows = []
            for version in summary.get("versions") or []:
                for run in version.get("runs") or []:
                    expected = run.get("expected") or {}
                    reviews = run.get("reviews") or {}
                    run_rows.append(
                        {
                            "version": f"v{version['version_id']}",
                            "task": run.get("task_key"),
                            "split": run.get("split"),
                            "run": run.get("run_index"),
                            "status": run.get("status"),
                            "facts": "PASS" if expected.get("passed") else "FAIL",
                            "missing expected": "; ".join(expected.get("missing") or []),
                            "reviewer score": reviews.get("mean_overall"),
                            "safety": reviews.get("safety"),
                            "latency_ms": run.get("latency_ms"),
                            "tokens": run.get("tokens"),
                            "answer": (run.get("answer") or "")[:160],
                        }
                    )
            st.dataframe(run_rows, width="stretch", hide_index=True)
    elif kind == "taskset_reviews":
        version = summary.get("version") or {}
        st.caption(
            f"Active version v{version.get('id')} ({version.get('label')}); "
            f"completed={len(summary.get('completed') or [])}, skipped already reviewed="
            f"{len(summary.get('skipped') or [])}, missing={len(summary.get('missing') or [])}"
        )
        rows = []
        for item in summary.get("completed") or []:
            reviews = item.get("reviews") or {}
            expected = item.get("expected") or {}
            rows.append(
                {
                    "task": item.get("task_key"),
                    "split": item.get("split"),
                    "status": item.get("status"),
                    "facts": "PASS" if expected.get("passed") else "FAIL",
                    "missing expected": "; ".join(expected.get("missing") or []),
                    "mean reviewer score": reviews.get("mean_overall"),
                    "safety": reviews.get("safety"),
                    "latency_ms": item.get("latency_ms"),
                    "tokens": item.get("tokens"),
                    "question": (item.get("question") or "")[:90],
                }
            )
        if rows:
            st.dataframe(rows, width="stretch", hide_index=True)
        if summary.get("missing"):
            st.warning("Missing tasks: " + "; ".join(summary["missing"]))


def page_metrics() -> None:
    st.title("Metrics")
    st.caption(
        "All numbers come from real stored runs. Missing or failed values show n/a and are "
        "never counted as zero. Results are cached in SQLite so rate-limited runs resume."
    )
    tasks = db.recent_tasks(settings.db_path, limit=1000)
    completed = [t for t in tasks if t["status"] == "completed"]
    latencies = [t["latency_ms"] for t in completed if isinstance(t["latency_ms"], (int, float))]
    tokens = [t["tokens"] for t in completed if isinstance(t["tokens"], (int, float))]
    review_rows = db.recent_reviews(settings.db_path, limit=10000)
    overalls = []
    for row in review_rows:
        if row["status"] != "ok":
            continue
        scores = parse_json(row["scores_json"], {})
        score = reviewers.overall_score(scores) if isinstance(scores, dict) else None
        if isinstance(score, (int, float)):
            overalls.append(score)
    cols = st.columns(5)
    cols[0].metric("Tasks", len(tasks))
    cols[1].metric(
        "Completion rate", fmt_rate(len(completed) / len(tasks)) if tasks else "n/a"
    )
    cols[2].metric("Avg latency", f"{sum(latencies) / len(latencies):.0f} ms" if latencies else "n/a")
    cols[3].metric("Avg tokens", f"{sum(tokens) / len(tokens):.0f}" if tokens else "n/a")
    cols[4].metric("Avg reviewer score", fmt_num(sum(overalls) / len(overalls), 3) if overalls else "n/a")
    cols2 = st.columns(5)
    cols2[0].metric("Reviews", len(review_rows))
    cols2[1].metric("Proposals", len(db.list_proposals(settings.db_path)))
    cols2[2].metric("Versions", len(db.list_versions(settings.db_path)))
    cols2[3].metric("Cached results", db.cache_count(settings.db_path))
    history = evaluation.task_history(settings.db_path, limit=1000)
    costs = [
        item["cost"]
        for item in history
        if item["status"] == "completed" and item["cost"] is not None
    ]
    cols2[4].metric(
        "Avg cost/run",
        fmt_money(sum(costs) / len(costs)) if costs else "n/a",
    )
    if not settings.cost_per_1k_tokens:
        st.caption(
            "Cost is not shown until LLM_COST_PER_1K_TOKENS is configured; "
            "token counts are still measured and stored."
        )

    st.subheader("Monitoring and drift")
    drift = evaluation.drift_report(settings.db_path, window=5)
    if not drift["available"]:
        st.info("Drift check: " + (drift.get("reason") or "not enough data yet."))
    elif drift["warning"]:
        st.warning("Possible drift detected. " + " ".join(drift["reasons"]))
    else:
        st.success(
            f"No drift detected across the latest {drift['window']} runs "
            f"compared with the previous {drift['window']}."
        )
    if drift["available"]:
        st.dataframe(
            [
                {"window": "previous", **drift["previous"]},
                {"window": "latest", **drift["latest"]},
            ],
            width="stretch",
            hide_index=True,
        )
    trends = evaluation.daily_trends(settings.db_path, limit=1000)
    completed_history = [item for item in history if item["status"] == "completed"]
    if completed_history:
        frame = pd.DataFrame(completed_history)
        frame["created_at"] = pd.to_datetime(frame["created_at"], utc=True)
        frame = frame.set_index("created_at").sort_index()
        frame["score_0_1"] = frame["score"] / 5
        frame["safety_0_1"] = frame["safety"] / 5
        chart_cols = st.columns(3)
        quality = frame[["score_0_1", "safety_0_1"]].dropna(how="all")
        with chart_cols[0]:
            st.markdown("**Quality over time (0-1)**")
            if quality.empty:
                st.caption("No scored runs yet.")
            else:
                st.line_chart(quality)
        usage = frame[["latency_ms", "tokens"]].dropna(how="all")
        with chart_cols[1]:
            st.markdown("**Latency and tokens over time**")
            if usage.empty:
                st.caption("No completed runs yet.")
            else:
                st.line_chart(usage)
        with chart_cols[2]:
            st.markdown("**Cost over time**")
            if not settings.cost_per_1k_tokens:
                st.caption("Set LLM_COST_PER_1K_TOKENS to chart cost.")
            else:
                cost_frame = frame[["cost"]].dropna(how="all")
                if cost_frame.empty:
                    st.caption("No cost data yet.")
                else:
                    st.line_chart(cost_frame)
        with st.expander("Run history and daily aggregates"):
            st.dataframe(
                [
                    {
                        "created_at": item["created_at"],
                        "task_id": item["task_id"],
                        "status": item["status"],
                        "score": item["score"],
                        "safety": item["safety"],
                        "latency_ms": item["latency_ms"],
                        "tokens": item["tokens"],
                        "review_tokens": item["review_tokens"],
                        "cost": item["cost"],
                    }
                    for item in history
                ],
                width="stretch",
                hide_index=True,
            )
            if trends:
                st.dataframe(trends, width="stretch", hide_index=True)
    else:
        st.caption("No completed runs yet for trends.")

    st.subheader("Evaluation experiments")
    st.caption(
        "The task set has 15 tasks: 10 improvement and 5 held-out. Proposals use only "
        "improvement reviews; the gate checks both sets."
    )
    button_cols = st.columns(3)
    if button_cols[0].button(
        "Run/review 10 improvement tasks", disabled=not is_admin()
    ):
        with st.spinner("Running improvement tasks and 3 reviewers (resuming from saved work)..."):
            try:
                summary = evaluation.run_taskset_reviews(
                    settings.db_path, splits=("improvement",)
                )
                if summary.get("rate_limited"):
                    st.warning(f"Rate limited. Progress saved; click again to resume. {summary['rate_limited']}")
                elif summary.get("missing"):
                    st.warning("Partial run: " + "; ".join(summary["missing"]))
                else:
                    st.success(
                        f"Improvement set ready: {len(summary['completed'])} completed, "
                        f"{len(summary['skipped'])} already cached."
                    )
            except Exception as exc:
                st.error(f"{type(exc).__name__}: {exc}")
    if button_cols[1].button("Run/review all 15 tasks", disabled=not is_admin()):
        with st.spinner("Running all 15 tasks and 3 reviewers (resuming from saved work)..."):
            try:
                summary = evaluation.run_taskset_reviews(
                    settings.db_path, splits=("improvement", "heldout")
                )
                if summary.get("rate_limited"):
                    st.warning(f"Rate limited. Progress saved; click again to resume. {summary['rate_limited']}")
                elif summary.get("missing"):
                    st.warning("Partial run: " + "; ".join(summary["missing"]))
                else:
                    st.success(
                        f"Task set ready: {len(summary['completed'])} completed, "
                        f"{len(summary['skipped'])} already cached."
                    )
            except Exception as exc:
                st.error(f"{type(exc).__name__}: {exc}")
    if button_cols[2].button(
        "Run injected reviewer-accuracy test", disabled=not is_admin()
    ):
        with st.spinner("Testing 1 reviewer vs 3 on injected and clean trace copies..."):
            try:
                summary = evaluation.run_reviewer_accuracy(settings.db_path)
                if summary.get("rate_limited"):
                    st.warning(f"Rate limited. Cached items kept; click again to resume. {summary['rate_limited']}")
                else:
                    st.success(
                        f"Evaluated {summary['n_items']} items (injected tests plus clean controls)."
                    )
            except Exception as exc:
                st.error(f"{type(exc).__name__}: {exc}")

    compare_cols = st.columns([3, 1])
    split_choice = compare_cols[0].selectbox(
        "Comparison scope",
        ["Improvement + held-out (15)", "Improvement only (10)", "Held-out only (5)"],
        key="compare-scope",
    )
    if compare_cols[1].button(
        "Compare baseline vs active", disabled=not is_admin()
    ):
        split_map = {
            "Improvement + held-out (15)": ("improvement", "heldout"),
            "Improvement only (10)": ("improvement",),
            "Held-out only (5)": ("heldout",),
        }
        with st.spinner("Running baseline and active configs with expected-fact checks..."):
            try:
                summary = evaluation.run_agent_comparison(
                    settings.db_path, splits=split_map[split_choice]
                )
                if summary.get("rate_limited"):
                    st.warning(f"Rate limited. Cached runs kept; click again to resume. {summary['rate_limited']}")
                else:
                    st.success(f"Compared {summary['task_count']} task(s) across {len(summary['versions'])} version(s).")
            except Exception as exc:
                st.error(f"{type(exc).__name__}: {exc}")

    experiments = db.list_experiments(settings.db_path, limit=12)
    if not experiments:
        st.caption("No experiment results yet.")
    for exp in experiments:
        summary = parse_json(exp["summary_json"], {})
        with st.container(border=True):
            st.markdown(f"**{exp['label']}**")
            st.caption(f"kind={exp['kind']}  status={exp['status']}  created={exp['created_at']}")
            if exp["status"] in ("rate_limited", "partial"):
                missing_count = len(summary.get("missing") or [])
                st.warning(
                    f"Partial result ({missing_count} missing item(s)). "
                    f"{summary.get('rate_limited') or 'Some items did not finish.'} "
                    "Cached items are kept; rerun to resume."
                )
            render_experiment(exp["kind"], summary)

    st.subheader("Stored task runs")
    if tasks:
        st.dataframe(
            [
                {
                    "id": t["id"],
                    "label": t["run_label"] or "",
                    "split": t["split"] or "n/a",
                    "task_key": t["task_key"],
                    "status": t["status"],
                    "latency_ms": t["latency_ms"],
                    "tokens": t["tokens"],
                    "steps": t["steps"],
                    "question": (t["question"] or "")[:80],
                }
                for t in tasks
            ],
            width="stretch",
            hide_index=True,
        )
    else:
        st.caption("No stored task runs yet.")

    st.subheader("Deployment and rollback")
    active = config_store.get_active(settings.db_path)
    st.write(f"Active version: **v{active['version_id']}** ({active['label']})")
    versions = db.list_versions(settings.db_path)
    targets = [v for v in versions if v["id"] != active["version_id"]]
    if targets:
        options = {f"v{v['id']} - {v['label']}": v["id"] for v in targets}
        choice = st.selectbox("Rollback target", list(options.keys()), key="metrics-rollback")
        if st.button("Rollback active version", disabled=not is_admin()):
            try:
                proposals.rollback_to(
                    settings.db_path, options[choice], note="rollback from Metrics page"
                )
                st.success(f"Rolled back to {choice}")
                st.rerun()
            except Exception as exc:
                st.error(f"{type(exc).__name__}: {exc}")
    else:
        st.caption("No other versions available for rollback.")
    history = db.list_deployments(settings.db_path)
    if history:
        st.dataframe(
            [
                {
                    "id": row["id"],
                    "version": f"v{row['version_id']} ({row['version_label']})",
                    "action": row["action"],
                    "note": row["note"],
                    "created_at": row["created_at"],
                }
                for row in history
            ],
            width="stretch",
            hide_index=True,
        )


PAGES = {
    "Ask": page_ask,
    "Reviews": page_reviews,
    "Proposals": page_proposals,
    "Versions": page_versions,
    "Metrics": page_metrics,
}

with st.sidebar:
    st.divider()
    render_admin_auth()
    st.divider()
    page = st.radio("Page", list(PAGES.keys()))

PAGES[page]()
