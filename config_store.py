import json

import db
from prompts import DEFAULT_CONFIG


def ensure_baseline(db_path: str) -> int:
    db.init_db(db_path)
    versions = db.list_versions(db_path)
    if not versions:
        version_id = db.create_version(db_path, "baseline", DEFAULT_CONFIG)
        db.deploy_version(db_path, version_id, "init", "baseline created")
        return version_id
    active = db.get_active_version(db_path)
    if active is None:
        version_id = versions[0]["id"]
        db.deploy_version(db_path, version_id, "init", "recovered missing deployment")
        return version_id
    return active["id"]


def get_active(db_path: str) -> dict:
    ensure_baseline(db_path)
    row = db.get_active_version(db_path)
    config = json.loads(row["config_json"])
    for key, value in DEFAULT_CONFIG.items():
        config.setdefault(key, value)
    return {
        "version_id": row["id"],
        "label": row["label"],
        "config": config,
        "deployed_at": row["deployed_at"],
        "action": row["action"],
    }


def get_active_config(db_path: str) -> dict:
    return get_active(db_path)["config"]
