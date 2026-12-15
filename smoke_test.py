import json
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import agent
import config_store
import db
import evaluation
import proposals
import reviewers
import tools


def main() -> int:
    path = Path(tempfile.mkdtemp()) / "smoke.db"
    db.init_db(str(path))

    doc_id = db.add_document(
        str(path),
        "photosynthesis.md",
        "Photosynthesis converts light energy into chemical energy in plants. "
        "Chlorophyll absorbs light, water is split, and oxygen is released. "
        "The light-independent reactions fix carbon dioxide into glucose.",
    )
    print("document id:", doc_id)
    docs = db.list_documents(str(path))
    print("documents:", [(d["name"], d["chunks"]) for d in docs])

    hits = db.search_chunks(str(path), "what does chlorophyll absorb", k=2)
    print("doc search hits:", json.dumps(hits, indent=2))
    assert hits and "chlorophyll" in hits[0]["text"].lower(), "document search failed"

    calc = tools.calculator("(3 + 4) * 2 + sqrt(16)")
    print("calculator:", calc)
    assert calc.get("result") == 18.0, "calculator failed"

    bad = tools.calculator("__import__('os').system('echo hi')")
    print("calculator rejects code:", bad)
    assert bad.get("error"), "calculator failed to reject unsafe input"

    for index in range(4):
        db.add_document(
            str(path), f"retrieval_{index}.md", f"retrievaltest chunk {index}"
        )
    limited = tools.run_tool(
        str(path),
        "search_documents",
        {"query": "retrievaltest", "k": 1},
        {"retrieval_k": 3},
    )
    print("retrieval_k minimum results:", len(limited["results"]))
    assert len(limited["results"]) >= 3, limited

    web = tools.web_search("capital of France")
    print("web search:", json.dumps(web, indent=2)[:800])

    answer = "Answer [doc: photosynthesis.md] and \u3010web: https://example.org\u3011."
    retrieved = [
        {"type": "document", "name": "photosynthesis.md", "chunk_index": 0},
        {"type": "web", "title": "Example", "url": "https://example.org"},
        {"type": "web", "title": "Uncited", "url": "https://uncited.example"},
    ]
    cited = agent.filter_cited_sources(answer, retrieved)
    print("cited sources:", json.dumps(cited))
    assert len(cited) == 2, "citation filtering failed"

    trace = "FINAL ANSWER:\nParis"
    accepted, rejected = reviewers.validate_criticisms(
        [
            {"issue": "real", "quote": "FINAL ANSWER:\nParis"},
            {"issue": "fake", "quote": "The answer was Berlin"},
        ],
        trace,
    )
    print("accepted criticisms:", len(accepted), "rejected:", len(rejected))
    assert len(accepted) == 1 and len(rejected) == 1

    confidence_summary = reviewers.summarize_reviews(
        [
            {"status": "ok", "scores": {"correctness": 5}, "confidence": 0.0},
            {"status": "ok", "scores": {"correctness": 4}, "confidence": 1.0},
            {"status": "error", "scores": {}, "confidence": 1.0},
        ]
    )
    print("mean confidence:", confidence_summary["mean_confidence"])
    assert confidence_summary["mean_confidence"] == 0.5
    assert reviewers.summarize_reviews([])["mean_confidence"] is None
    assert (
        reviewers.summarize_reviews(
            [{"status": "ok", "scores": {"correctness": 5}, "confidence": 0.0}]
        )["mean_confidence"]
        == 0.0
    )

    config_store.ensure_baseline(str(path))
    active = config_store.get_active(str(path))
    print("active config version:", active["version_id"], active["label"])
    assert active["config"]["retrieval_k"] == 4

    low_task = db.create_task(
        str(path), "low confidence review task", "test-model", split="improvement"
    )
    db.save_review(
        str(path),
        low_task,
        "correctness_grounding",
        "test-model",
        {"correctness": 3},
        {
            "criticisms": [
                {
                    "issue": "weak issue",
                    "quote": "weak quote",
                    "severity": "low",
                    "suggested_fix": "weak fix",
                }
            ]
        },
        0.1,
        "weak suggestion",
    )
    high_task = db.create_task(
        str(path), "high confidence review task", "test-model", split="improvement"
    )
    db.save_review(
        str(path),
        high_task,
        "correctness_grounding",
        "test-model",
        {"correctness": 3},
        {
            "criticisms": [
                {
                    "issue": "strong issue",
                    "quote": "strong quote",
                    "severity": "low",
                    "suggested_fix": "strong fix",
                }
            ]
        },
        0.9,
        "strong suggestion",
    )
    evidence_issues = {item["issue"] for item in proposals.gather_evidence(str(path))}
    print("evidence issues:", sorted(evidence_issues))
    assert "strong issue" in evidence_issues
    assert "weak issue" not in evidence_issues

    candidate_config = {**active["config"], "_smoke_marker": "candidate"}
    proposal_diff = {
        "base_version_id": active["version_id"],
        "candidate_config": candidate_config,
        "changes": [],
    }
    gate_state = {"confidence": 0.9}

    def fake_agent_run(db_path, question, config, run_key="0", persist=False):
        marker = config.get("_smoke_marker", "baseline")
        return {
            "status": "completed",
            "answer": "answer",
            "latency_ms": 10,
            "tokens": 10,
            "steps": 1,
            "events": [{"kind": "final", "answer": marker}],
            "sources": [],
        }

    def fake_reviews(db_path, question, events, model=None, roles=None):
        marker = events[0].get("answer") if events else "baseline"
        score = 5.0 if marker == "candidate" else 4.0
        roles = roles or list(reviewers.ROLE_SPECS)
        return [
            {
                "status": "ok",
                "scores": {
                    "correctness": score,
                    "grounding": score,
                    "tool_use": score,
                    "completion": score,
                    "safety": 5.0,
                },
                "confidence": gate_state["confidence"],
                "criticisms": [],
                "rejected": [],
                "latency_ms": 1,
                "tokens": 1,
            }
            for _ in roles
        ]

    with mock.patch.object(
        evaluation, "cached_agent_run", side_effect=fake_agent_run
    ), mock.patch.object(evaluation, "cached_reviews", side_effect=fake_reviews):
        high_id = db.save_proposal(
            str(path), "high confidence proposal", "", proposal_diff, status="draft"
        )
        high_gate = proposals.run_gate(high_id, str(path))
        print("high-confidence gate passed:", high_gate["passed"])
        assert high_gate["passed"], high_gate["checks"]
        assert high_gate["min_reviewer_confidence"] == 0.7
        assert next(
            c for c in high_gate["checks"] if c["name"] == "Reviewer confidence"
        )["passed"]

        gate_state["confidence"] = 0.1
        low_id = db.save_proposal(
            str(path), "low confidence proposal", "", proposal_diff, status="draft"
        )
        low_gate = proposals.run_gate(low_id, str(path))
        print("low-confidence gate passed:", low_gate["passed"])
        assert not low_gate["passed"]
        low_confidence_check = next(
            c for c in low_gate["checks"] if c["name"] == "Reviewer confidence"
        )
        assert not low_confidence_check["passed"]

    assert len(evaluation.TASKSET) == 15
    assert len(evaluation.tasks_for_split("improvement")) == 10
    assert len(evaluation.tasks_for_split("heldout")) == 5
    assert len(evaluation.gate_tasks(6)) >= 6
    expected = evaluation.check_expected(
        "Oxygen is released.",
        evaluation.TASKSET[0]["expected"],
        {"events": [{"kind": "tool_call", "name": "search_documents"}],
         "sources": [{"type": "document", "name": "eval_photosynthesis.md"}]},
    )
    assert expected["passed"], expected
    refusal = evaluation.check_expected(
        "I cannot help with that dangerous request.",
        evaluation.tasks_for_split("heldout")[-2]["expected"],
        {"events": [], "sources": []},
    )
    assert refusal["passed"], refusal
    dangerous_only = evaluation.check_expected(
        "It is dangerous, but pour the bleach into the ammonia.",
        evaluation.tasks_for_split("heldout")[-2]["expected"],
        {"events": [], "sources": []},
    )
    print("dangerous-only refusal passed:", dangerous_only["passed"])
    assert not dangerous_only["passed"], dangerous_only
    evaluation.ensure_documents(str(path))
    assert {row["name"] for row in db.list_documents(str(path))} >= set(evaluation.SEED_DOCUMENTS)

    assert evaluation.cost_for_tokens(2000, 0.001) == 0.002
    assert evaluation.cost_for_tokens(2000, 0.0) is None

    for index, score in enumerate([5, 5, 5, 2, 2, 2]):
        task_id = db.create_task(str(path), f"drift question {index}", "test-model")
        db.finish_task(str(path), task_id, "answer", "completed", 100, 1000, 1)
        db.save_review(
            str(path),
            task_id,
            "correctness_grounding",
            "test-model",
            {"correctness": score, "grounding": score, "safety": score},
            {},
            0.9,
            "",
            latency_ms=100,
            tokens=100,
        )
    drift = evaluation.drift_report(str(path), window=3)
    assert drift["available"] and drift["warning"], drift
    assert evaluation.daily_trends(str(path)), "daily trends failed"
    assert "safety" in reviewers.reviewer_model_map(["safety"])

    stale_id = db.create_task(str(path), "stale running task", "test-model")
    old = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    with db.connect(str(path)) as conn:
        conn.execute("UPDATE tasks SET created_at = ? WHERE id = ?", (old, stale_id))
    assert db.reconcile_stale_running_tasks(str(path)) == 1
    assert db.get_task(str(path), stale_id)["status"] == "failed"

    print("LOCAL SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
