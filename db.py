import json
import re
import shutil
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEED_DB = ROOT / "seed" / "reflectai_saved_runs.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question TEXT NOT NULL,
    answer TEXT,
    status TEXT NOT NULL,
    latency_ms INTEGER,
    tokens INTEGER,
    steps INTEGER,
    model TEXT,
    split TEXT,
    task_key TEXT,
    config_version_id INTEGER,
    run_label TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS trace_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id INTEGER NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    kind TEXT NOT NULL,
    data_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id INTEGER NOT NULL,
    role TEXT NOT NULL,
    model TEXT,
    scores_json TEXT,
    evidence_json TEXT,
    confidence REAL,
    suggestion TEXT,
    status TEXT NOT NULL DEFAULT 'ok',
    latency_ms INTEGER,
    tokens INTEGER,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS proposals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    rationale TEXT,
    diff_json TEXT NOT NULL,
    gate_json TEXT,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    label TEXT NOT NULL,
    config_json TEXT NOT NULL,
    parent_id INTEGER,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS deployments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    version_id INTEGER NOT NULL,
    action TEXT NOT NULL,
    note TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS result_cache (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    label TEXT,
    status TEXT NOT NULL,
    summary_json TEXT,
    created_at TEXT NOT NULL
);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def connect(db_path: str) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def ensure_seed_database(db_path: str) -> None:
    target = Path(db_path)
    if target.exists() or not SEED_DB.exists():
        return
    if SEED_DB.resolve() == target.resolve():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SEED_DB, target)


def init_db(db_path: str) -> None:
    with connect(db_path) as conn:
        conn.executescript(SCHEMA)
        cols = {row[1] for row in conn.execute("PRAGMA table_info(reviews)")}
        for column, kind in (("status", "TEXT NOT NULL DEFAULT 'ok'"), ("latency_ms", "INTEGER"), ("tokens", "INTEGER")):
            if column not in cols:
                conn.execute(f"ALTER TABLE reviews ADD COLUMN {column} {kind}")
        task_cols = {row[1] for row in conn.execute("PRAGMA table_info(tasks)")}
        for column, kind in (
            ("split", "TEXT"),
            ("task_key", "TEXT"),
            ("config_version_id", "INTEGER"),
            ("run_label", "TEXT"),
        ):
            if column not in task_cols:
                conn.execute(f"ALTER TABLE tasks ADD COLUMN {column} {kind}")


def reconcile_stale_running_tasks(db_path: str, max_age_seconds: int = 3600) -> int:
    cutoff = datetime.now(timezone.utc) - timedelta(seconds=max_age_seconds)
    stale: list[int] = []
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT id, created_at FROM tasks WHERE status = 'running'"
        ).fetchall()
        for row in rows:
            try:
                created = datetime.fromisoformat(str(row["created_at"]))
            except ValueError:
                stale.append(int(row["id"]))
                continue
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
            if created < cutoff:
                stale.append(int(row["id"]))
        if stale:
            conn.executemany(
                "UPDATE tasks SET status = 'failed' WHERE id = ?",
                [(task_id,) for task_id in stale],
            )
    return len(stale)


def _chunk_text(text: str, size: int = 1200, overlap: int = 200) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks


def add_document(db_path: str, name: str, content: str) -> int:
    chunks = _chunk_text(content)
    with connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO documents (name, content, created_at) VALUES (?, ?, ?)",
            (name, content, now()),
        )
        doc_id = int(cur.lastrowid)
        conn.executemany(
            "INSERT INTO chunks (document_id, chunk_index, text) VALUES (?, ?, ?)",
            [(doc_id, i, chunk) for i, chunk in enumerate(chunks)],
        )
        return doc_id


def list_documents(db_path: str) -> list[sqlite3.Row]:
    with connect(db_path) as conn:
        return conn.execute(
            "SELECT d.id, d.name, d.created_at, COUNT(c.id) AS chunks "
            "FROM documents d LEFT JOIN chunks c ON c.document_id = d.id "
            "GROUP BY d.id ORDER BY d.id DESC"
        ).fetchall()


_WORD = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def search_chunks(db_path: str, query: str, k: int = 4) -> list[dict]:
    q_terms = set(_tokens(query))
    if not q_terms:
        return []
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT c.text AS text, c.chunk_index AS chunk_index, d.name AS name "
            "FROM chunks c JOIN documents d ON d.id = c.document_id"
        ).fetchall()
    scored = []
    for row in rows:
        terms = _tokens(row["text"])
        if not terms:
            continue
        overlap = sum(1 for t in terms if t in q_terms)
        if overlap == 0:
            continue
        score = overlap / (len(terms) ** 0.5)
        scored.append(
            {
                "document": row["name"],
                "chunk_index": row["chunk_index"],
                "score": round(score, 4),
                "text": row["text"],
            }
        )
    scored.sort(key=lambda r: r["score"], reverse=True)
    return scored[:k]


def create_task(
    db_path: str,
    question: str,
    model: str,
    split: str | None = None,
    task_key: str | None = None,
    config_version_id: int | None = None,
) -> int:
    with connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO tasks (question, status, model, split, task_key, config_version_id, created_at) "
            "VALUES (?, 'running', ?, ?, ?, ?, ?)",
            (question, model, split, task_key, config_version_id, now()),
        )
        return int(cur.lastrowid)


def add_event(db_path: str, task_id: int, seq: int, kind: str, data: dict) -> None:
    with connect(db_path) as conn:
        conn.execute(
            "INSERT INTO trace_events (task_id, seq, kind, data_json, created_at) VALUES (?, ?, ?, ?, ?)",
            (task_id, seq, kind, json.dumps(data, default=str), now()),
        )


def finish_task(
    db_path: str,
    task_id: int,
    answer: str | None,
    status: str,
    latency_ms: int,
    tokens: int,
    steps: int,
) -> None:
    with connect(db_path) as conn:
        conn.execute(
            "UPDATE tasks SET answer = ?, status = ?, latency_ms = ?, tokens = ?, steps = ? WHERE id = ?",
            (answer, status, latency_ms, tokens, steps, task_id),
        )


def get_task(db_path: str, task_id: int) -> sqlite3.Row | None:
    with connect(db_path) as conn:
        return conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()


def get_events(db_path: str, task_id: int) -> list[sqlite3.Row]:
    with connect(db_path) as conn:
        return conn.execute(
            "SELECT * FROM trace_events WHERE task_id = ? ORDER BY seq", (task_id,)
        ).fetchall()


def recent_tasks(db_path: str, limit: int = 20) -> list[sqlite3.Row]:
    with connect(db_path) as conn:
        return conn.execute(
            "SELECT * FROM tasks ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()


def save_review(
    db_path: str,
    task_id: int,
    role: str,
    model: str,
    scores: dict,
    evidence: dict,
    confidence: float,
    suggestion: str,
    status: str = "ok",
    latency_ms: int | None = None,
    tokens: int | None = None,
) -> int:
    with connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO reviews (task_id, role, model, scores_json, evidence_json, confidence, "
            "suggestion, status, latency_ms, tokens, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                task_id,
                role,
                model,
                json.dumps(scores, default=str),
                json.dumps(evidence, default=str),
                confidence,
                suggestion,
                status,
                latency_ms,
                tokens,
                now(),
            ),
        )
        return int(cur.lastrowid)


def list_reviews(db_path: str, task_id: int) -> list[sqlite3.Row]:
    with connect(db_path) as conn:
        return conn.execute(
            "SELECT * FROM reviews WHERE task_id = ? ORDER BY id", (task_id,)
        ).fetchall()


def recent_reviews(db_path: str, limit: int = 50) -> list[sqlite3.Row]:
    with connect(db_path) as conn:
        return conn.execute(
            "SELECT * FROM reviews ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()


def all_reviews(db_path: str) -> list[sqlite3.Row]:
    with connect(db_path) as conn:
        return conn.execute("SELECT * FROM reviews ORDER BY id").fetchall()


def completed_tasks(db_path: str, limit: int = 20) -> list[sqlite3.Row]:
    with connect(db_path) as conn:
        return conn.execute(
            "SELECT * FROM tasks WHERE status = 'completed' AND answer IS NOT NULL "
            "ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()


def save_proposal(
    db_path: str, title: str, rationale: str, diff: dict, status: str = "draft"
) -> int:
    with connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO proposals (title, rationale, diff_json, status, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (title, rationale, json.dumps(diff, default=str), status, now()),
        )
        return int(cur.lastrowid)


def list_proposals(db_path: str) -> list[sqlite3.Row]:
    with connect(db_path) as conn:
        return conn.execute("SELECT * FROM proposals ORDER BY id DESC").fetchall()


def get_proposal(db_path: str, proposal_id: int) -> sqlite3.Row | None:
    with connect(db_path) as conn:
        return conn.execute("SELECT * FROM proposals WHERE id = ?", (proposal_id,)).fetchone()


def update_proposal(
    db_path: str,
    proposal_id: int,
    status: str | None = None,
    gate: dict | None = None,
    diff: dict | None = None,
) -> None:
    fields = []
    params = []
    if status is not None:
        fields.append("status = ?")
        params.append(status)
    if gate is not None:
        fields.append("gate_json = ?")
        params.append(json.dumps(gate, default=str))
    if diff is not None:
        fields.append("diff_json = ?")
        params.append(json.dumps(diff, default=str))
    if not fields:
        return
    params.append(proposal_id)
    with connect(db_path) as conn:
        conn.execute(f"UPDATE proposals SET {', '.join(fields)} WHERE id = ?", params)


def create_version(
    db_path: str, label: str, config: dict, parent_id: int | None = None
) -> int:
    with connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO versions (label, config_json, parent_id, created_at) VALUES (?, ?, ?, ?)",
            (label, json.dumps(config, default=str), parent_id, now()),
        )
        return int(cur.lastrowid)


def list_versions(db_path: str) -> list[sqlite3.Row]:
    with connect(db_path) as conn:
        return conn.execute("SELECT * FROM versions ORDER BY id").fetchall()


def get_version(db_path: str, version_id: int) -> sqlite3.Row | None:
    with connect(db_path) as conn:
        return conn.execute("SELECT * FROM versions WHERE id = ?", (version_id,)).fetchone()


def deploy_version(db_path: str, version_id: int, action: str, note: str = "") -> None:
    with connect(db_path) as conn:
        conn.execute(
            "INSERT INTO deployments (version_id, action, note, created_at) VALUES (?, ?, ?, ?)",
            (version_id, action, note, now()),
        )


def get_active_version(db_path: str) -> sqlite3.Row | None:
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT d.id AS deployment_id, d.action, d.note, d.created_at AS deployed_at, "
            "v.* FROM deployments d JOIN versions v ON v.id = d.version_id "
            "ORDER BY d.id DESC LIMIT 1"
        ).fetchone()
        return row


def list_deployments(db_path: str) -> list[sqlite3.Row]:
    with connect(db_path) as conn:
        return conn.execute(
            "SELECT d.*, v.label AS version_label FROM deployments d "
            "JOIN versions v ON v.id = d.version_id ORDER BY d.id DESC"
        ).fetchall()


def delete_reviews_for_task(db_path: str, task_id: int) -> None:
    with connect(db_path) as conn:
        conn.execute("DELETE FROM reviews WHERE task_id = ?", (task_id,))


def reviews_for_split(db_path: str, split: str) -> list[sqlite3.Row]:
    with connect(db_path) as conn:
        return conn.execute(
            "SELECT r.* FROM reviews r JOIN tasks t ON t.id = r.task_id "
            "WHERE t.split = ? AND r.status = 'ok' ORDER BY r.id",
            (split,),
        ).fetchall()


def find_eval_task(
    db_path: str, task_key: str, split: str, config_version_id: int | None
) -> sqlite3.Row | None:
    with connect(db_path) as conn:
        return conn.execute(
            "SELECT t.* FROM tasks t WHERE t.task_key = ? AND t.split = ? "
            "AND t.status = 'completed' "
            "AND (? IS NULL OR t.config_version_id = ?) "
            "AND (SELECT COUNT(*) FROM reviews r WHERE r.task_id = t.id AND r.status = 'ok') >= 3 "
            "ORDER BY t.id DESC LIMIT 1",
            (task_key, split, config_version_id, config_version_id),
        ).fetchone()


def get_cached(db_path: str, key: str):
    with connect(db_path) as conn:
        row = conn.execute("SELECT value_json FROM result_cache WHERE key = ?", (key,)).fetchone()
    if row is None:
        return None
    try:
        return json.loads(row["value_json"])
    except Exception:
        return None


def set_cached(db_path: str, key: str, value) -> None:
    with connect(db_path) as conn:
        conn.execute(
            "INSERT INTO result_cache (key, value_json, created_at) VALUES (?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, created_at = excluded.created_at",
            (key, json.dumps(value, default=str), now()),
        )


def cache_count(db_path: str) -> int:
    with connect(db_path) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM result_cache").fetchone()[0])


def save_experiment(
    db_path: str, kind: str, label: str, status: str, summary: dict
) -> int:
    with connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO experiments (kind, label, status, summary_json, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (kind, label, status, json.dumps(summary, default=str), now()),
        )
        return int(cur.lastrowid)


def list_experiments(db_path: str, limit: int = 20) -> list[sqlite3.Row]:
    with connect(db_path) as conn:
        return conn.execute(
            "SELECT * FROM experiments ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
