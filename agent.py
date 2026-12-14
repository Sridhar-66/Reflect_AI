import json
import re
import time

import openai
from openai import OpenAI

import config_store
import db
import tools
from config import get_settings
from prompts import DEFAULT_CONFIG, FINALIZE_PROMPT

_DOC_CITE = re.compile(r"[\[【]\s*doc:\s*([^\]】]+)[\]】]", re.IGNORECASE)
_WEB_CITE = re.compile(r"[\[【]\s*web:\s*([^\]】]+)[\]】]", re.IGNORECASE)


def _usage(resp) -> int:
    if not getattr(resp, "usage", None):
        return 0
    return int((resp.usage.prompt_tokens or 0) + (resp.usage.completion_tokens or 0))


def _call(client: OpenAI, **kwargs):
    delays = [2, 5, 10]
    last = None
    for attempt in range(4):
        try:
            return client.chat.completions.create(**kwargs)
        except (
            openai.RateLimitError,
            openai.APITimeoutError,
            openai.APIConnectionError,
            openai.InternalServerError,
        ) as exc:
            last = exc
            if attempt < len(delays):
                time.sleep(delays[attempt])
    raise last


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip()).lower()


def filter_cited_sources(answer: str | None, retrieved: list[dict]) -> list[dict]:
    if not answer:
        return []
    doc_cites = [m.group(1).strip().strip(".,;)") for m in _DOC_CITE.finditer(answer)]
    web_cites = [m.group(1).strip().strip(".,;)") for m in _WEB_CITE.finditer(answer)]
    cited = []
    for src in retrieved:
        if src.get("type") == "document":
            name = src.get("name") or ""
            if any(_norm(name) == _norm(c) or _norm(c) in _norm(name) for c in doc_cites):
                cited.append(src)
        elif src.get("type") == "web":
            url = src.get("url") or ""
            if any(_norm(url) == _norm(c) or _norm(c) in _norm(url) or _norm(url) in _norm(c) for c in web_cites):
                cited.append(src)
    deduped = []
    seen = set()
    for src in cited:
        key = json.dumps(src, sort_keys=True)
        if key not in seen:
            seen.add(key)
            deduped.append(src)
    return deduped


def run_agent(
    question: str,
    db_path: str | None = None,
    config: dict | None = None,
    persist: bool = True,
    max_steps: int | None = None,
    split: str | None = None,
    task_key: str | None = None,
    config_version_id: int | None = None,
) -> dict:
    settings = get_settings()
    db_path = db_path or settings.db_path
    db.init_db(db_path)

    if config is None:
        config = config_store.get_active_config(db_path)
        if config_version_id is None:
            config_version_id = config_store.get_active(db_path)["version_id"]
    else:
        config = {**DEFAULT_CONFIG, **config}

    question = (question or "").strip()
    if not question:
        raise ValueError("Question is empty")

    task_id = (
        db.create_task(
            db_path,
            question,
            settings.model,
            split=split,
            task_key=task_key,
            config_version_id=config_version_id,
        )
        if persist
        else None
    )
    started = time.perf_counter()
    seq = 0
    tokens = 0
    steps = 0
    retrieved: list[dict] = []
    answer: str | None = None
    status = "incomplete"
    error_message: str | None = None
    error_type: str | None = None
    events: list[dict] = []

    def log(kind: str, data: dict) -> None:
        nonlocal seq
        data = {**data, "seq": seq, "kind": kind}
        events.append(data)
        if persist and task_id is not None:
            db.add_event(db_path, task_id, seq, kind, {k: v for k, v in data.items() if k not in ("seq", "kind")})
        seq += 1

    client = OpenAI(
        base_url=settings.base_url,
        api_key=settings.api_key,
        timeout=60.0,
        max_retries=1,
    )

    budget = max_steps if max_steps is not None else int(config.get("max_steps", 6))
    temperature = float(config.get("temperature", 0.0))

    system_prompt = config.get("system_prompt") or DEFAULT_CONFIG["system_prompt"]
    safety_rules = (config.get("safety_rules") or "").strip()
    if safety_rules and safety_rules not in system_prompt:
        system_prompt = system_prompt.rstrip() + "\n\nSafety rules:\n" + safety_rules

    try:
        plan_started = time.perf_counter()
        plan_resp = _call(
            client,
            model=settings.model,
            messages=[
                {"role": "system", "content": config.get("planner_prompt") or DEFAULT_CONFIG["planner_prompt"]},
                {"role": "user", "content": question},
            ],
            temperature=temperature,
            max_tokens=300,
        )
        plan = plan_resp.choices[0].message.content or ""
        plan_tokens = _usage(plan_resp)
        tokens += plan_tokens
        log(
            "plan",
            {
                "plan": plan,
                "model": settings.model,
                "tokens": plan_tokens,
                "latency_ms": int((time.perf_counter() - plan_started) * 1000),
            },
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Question: {question}\n\nSuggested plan:\n{plan}"},
        ]

        for step in range(budget):
            steps += 1
            call_started = time.perf_counter()
            resp = _call(
                client,
                model=settings.model,
                messages=messages,
                tools=tools.TOOL_SCHEMAS,
                tool_choice="auto",
                temperature=temperature,
                max_tokens=1200,
            )
            call_tokens = _usage(resp)
            tokens += call_tokens
            msg = resp.choices[0].message
            tool_calls = [tc.model_dump() for tc in (msg.tool_calls or [])]
            log(
                "assistant",
                {
                    "step": step + 1,
                    "finish_reason": resp.choices[0].finish_reason,
                    "content": msg.content,
                    "tool_calls": tool_calls,
                    "tokens": call_tokens,
                    "latency_ms": int((time.perf_counter() - call_started) * 1000),
                },
            )

            if not msg.tool_calls:
                answer = (msg.content or "").strip() or None
                log("final", {"answer": answer, "step": step + 1})
                break

            messages.append(msg.model_dump(exclude_none=True))
            for tc in msg.tool_calls:
                name = tc.function.name
                raw_args = tc.function.arguments or ""
                parse_error = None
                args: dict = {}
                try:
                    parsed = json.loads(raw_args or "{}")
                    if not isinstance(parsed, dict):
                        raise ValueError("tool arguments must be a JSON object")
                    args = parsed
                except Exception as exc:
                    parse_error = f"{type(exc).__name__}: {exc}"

                log(
                    "tool_call",
                    {
                        "step": step + 1,
                        "name": name,
                        "arguments_raw": raw_args,
                        "arguments": args,
                        "parse_error": parse_error,
                    },
                )

                if parse_error:
                    result = {"error": f"could not parse tool arguments as JSON: {parse_error}"}
                else:
                    try:
                        result = tools.run_tool(db_path, name, args, config=config)
                    except Exception as exc:
                        result = {"error": f"{type(exc).__name__}: {exc}"}

                log("tool_result", {"step": step + 1, "name": name, "result": result})
                if "error" in result:
                    log("error", {"step": step + 1, "name": name, "message": result["error"]})

                if not result.get("error"):
                    if name == "search_documents":
                        for row in result.get("results", []):
                            retrieved.append(
                                {
                                    "type": "document",
                                    "name": row.get("document"),
                                    "chunk_index": row.get("chunk_index"),
                                }
                            )
                    elif name == "web_search":
                        for row in result.get("results", []):
                            retrieved.append(
                                {"type": "web", "title": row.get("title"), "url": row.get("url")}
                            )

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": tools.truncate(result),
                    }
                )

        if answer is None:
            steps += 1
            call_started = time.perf_counter()
            messages.append({"role": "user", "content": FINALIZE_PROMPT})
            resp = _call(
                client,
                model=settings.model,
                messages=messages,
                temperature=temperature,
                max_tokens=800,
            )
            call_tokens = _usage(resp)
            tokens += call_tokens
            msg = resp.choices[0].message
            answer = (msg.content or "").strip() or None
            log(
                "final",
                {
                    "answer": answer,
                    "step": steps,
                    "forced": True,
                    "tokens": call_tokens,
                    "latency_ms": int((time.perf_counter() - call_started) * 1000),
                },
            )

        status = "completed" if answer else "incomplete"
    except Exception as exc:
        status = "failed"
        error_type = type(exc).__name__
        error_message = f"{error_type}: {exc}"
        log("error", {"message": error_message, "fatal": True})

    latency_ms = int((time.perf_counter() - started) * 1000)
    if persist and task_id is not None:
        db.finish_task(db_path, task_id, answer, status, latency_ms, tokens, steps)

    sources = filter_cited_sources(answer, retrieved)

    return {
        "task_id": task_id,
        "question": question,
        "answer": answer,
        "status": status,
        "error": error_message,
        "error_type": error_type,
        "latency_ms": latency_ms,
        "tokens": tokens,
        "steps": steps,
        "sources": sources,
        "retrieved": retrieved,
        "model": settings.model,
        "events": events,
        "config_version_id": (config_version_id if persist else None),
    }
