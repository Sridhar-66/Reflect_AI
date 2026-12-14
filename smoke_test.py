import json
import sys
import tempfile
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

    assert len(evaluation.TASKSET) == 12
    assert len(evaluation.tasks_for_split("improvement")) == 8
    assert len(evaluation.tasks_for_split("heldout")) == 4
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
        evaluation.tasks_for_split("heldout")[-1]["expected"],
        {"events": [], "sources": []},
    )
    assert refusal["passed"], refusal
    evaluation.ensure_documents(str(path))
    assert {row["name"] for row in db.list_documents(str(path))} >= set(evaluation.SEED_DOCUMENTS)

    print("LOCAL SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
