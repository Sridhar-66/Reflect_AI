import os
from dataclasses import dataclass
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


@dataclass(frozen=True)
class Settings:
    base_url: str
    api_key: str
    model: str
    db_path: str
    app_password: str = ""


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
    return Settings(
        base_url=str(_config_value("LLM_BASE_URL")).rstrip("/"),
        api_key=str(_config_value("LLM_API_KEY")),
        model=str(_config_value("LLM_MODEL")),
        db_path=str(_config_value("REFLECT_DB") or ROOT / "reflectai.db"),
        app_password=str(_config_value("APP_PASSWORD") or ""),
    )


def get_app_password() -> str:
    load_env()
    return str(_config_value("APP_PASSWORD") or "")


def redact(key: str) -> str:
    if not key:
        return "<empty>"
    return f"{key[:4]}...{key[-4:]} (len={len(key)})"
