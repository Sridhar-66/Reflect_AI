import json
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import agent
import config_store
import db
import evaluation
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

    config_store.ensure_baseline(str(path))
    active = config_store.get_active(str(path))
    print("active config version:", active["version_id"], active["label"])
    assert active["config"]["retrieval_k"] == 4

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
