import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_env(path: Path | None = None) -> None:
    env_path = Path(path) if path else ROOT / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _secret(key: str) -> str | None:
    try:
        import streamlit as st

        secrets = st.secrets
        if key in secrets:
            value = secrets[key]
            if value is not None and str(value).strip():
                return str(value).strip()
    except Exception:
        return None
    return None


def _config_value(key: str) -> str | None:
    value = _secret(key)
    if value:
        return value
    return os.environ.get(key)


REVIEWER_MODEL_KEYS = {
    "correctness_grounding": "REVIEWER_MODEL_CORRECTNESS_GROUNDING",
    "tool_use_completion": "REVIEWER_MODEL_TOOL_USE_COMPLETION",
    "safety": "REVIEWER_MODEL_SAFETY",
}


@dataclass(frozen=True)
class Settings:
    base_url: str
    api_key: str
    model: str
    db_path: str
    app_password: str = ""
    cost_per_1k_tokens: float = 0.0
    min_reviewer_confidence: float = 0.7
    reviewer_models: dict[str, str] = field(default_factory=dict)


def _cost_per_1k_tokens() -> float:
    raw = _config_value("LLM_COST_PER_1K_TOKENS")
    if raw is None or not str(raw).strip():
        return 0.0
    try:
        value = float(str(raw).strip())
    except ValueError as exc:
        raise RuntimeError(
            "LLM_COST_PER_1K_TOKENS must be a number (for example 0.0006)"
        ) from exc
    if value < 0:
        raise RuntimeError("LLM_COST_PER_1K_TOKENS must be zero or positive")
    return value


def _min_reviewer_confidence() -> float:
    raw = _config_value("MIN_REVIEWER_CONFIDENCE")
    if raw is None or not str(raw).strip():
        return 0.7
    try:
        value = float(str(raw).strip())
    except ValueError as exc:
        raise RuntimeError(
            "MIN_REVIEWER_CONFIDENCE must be a number between 0 and 1"
        ) from exc
    if not 0 <= value <= 1:
        raise RuntimeError("MIN_REVIEWER_CONFIDENCE must be between 0 and 1")
    return value


def get_settings() -> Settings:
    load_env()
    missing = [
        key
        for key in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL")
        if not _config_value(key)
    ]
    if missing:
        raise RuntimeError(
            f"Missing required config: {', '.join(missing)} (set Streamlit secrets or .env)"
        )
    model = str(_config_value("LLM_MODEL"))
    reviewer_models = {
        role: str(_config_value(key) or model)
        for role, key in REVIEWER_MODEL_KEYS.items()
    }
    return Settings(
        base_url=str(_config_value("LLM_BASE_URL")).rstrip("/"),
        api_key=str(_config_value("LLM_API_KEY")),
        model=model,
        db_path=str(_config_value("REFLECT_DB") or ROOT / "reflectai.db"),
        app_password=str(_config_value("APP_PASSWORD") or ""),
        cost_per_1k_tokens=_cost_per_1k_tokens(),
        min_reviewer_confidence=_min_reviewer_confidence(),
        reviewer_models=reviewer_models,
    )


def get_app_password() -> str:
    load_env()
    return str(_config_value("APP_PASSWORD") or "")


def redact(key: str) -> str:
    if not key:
        return "<empty>"
    return f"{key[:4]}...{key[-4:]} (len={len(key)})"
