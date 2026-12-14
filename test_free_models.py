import os
import json
import sys
from pathlib import Path

from openai import OpenAI

for raw in Path('.env').read_text().splitlines():
    if '=' in raw and not raw.strip().startswith('#'):
        k, v = raw.split('=', 1)
        os.environ.setdefault(k.strip(), v.strip())

base_url = os.environ['LLM_BASE_URL']
api_key = os.environ['LLM_API_KEY']

candidates = [
    'big-pickle',
    'mimo-v2.6-flash-free',
    'deepseek-v4.1-flash-free',
    'iceman-free',
    'nemotron-3.5-super-vl-free',
    'nemotron-3.5-lightning-free',
    'hy4-flash-free',
    'subq-savant-1.4-free',
    'muse-ember-1.1-free',
    'flint-v1.1-free',
]

tools = [{
    "type": "function",
    "function": {
        "name": "get_current_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
}]

messages = [
    {"role": "system", "content": "You must use the provided tool when asked about weather. Never guess."},
    {"role": "user", "content": "What is the current weather in Paris? Use the tool."},
]


def valid_tool_call(msg):
    if not msg.tool_calls:
        return False, "no tool_calls"
    tc = msg.tool_calls[0]
    if tc.function.name != "get_current_weather":
        return False, f"wrong function {tc.function.name!r}"
    try:
        args = json.loads(tc.function.arguments or "{}")
    except Exception as e:
        return False, f"bad arguments JSON: {e}"
    if not args.get("city"):
        return False, f"missing city in args: {args}"
    return True, json.dumps({"name": tc.function.name, "arguments": args})


winner = None
for model in candidates:
    client = OpenAI(base_url=base_url, api_key=api_key, timeout=45.0, max_retries=1)
    print(f"\n=== {model} ===", flush=True)
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            temperature=0,
            max_tokens=512,
        )
    except Exception as e:
        print(f"  ERROR {type(e).__name__}: {e}", flush=True)
        continue
    msg = resp.choices[0].message
    ok, detail = valid_tool_call(msg)
    print(f"  finish_reason={resp.choices[0].finish_reason}", flush=True)
    print(f"  content={(msg.content or '')[:200]!r}", flush=True)
    print(f"  tool_calls={json.dumps([tc.model_dump() for tc in (msg.tool_calls or [])])[:500]}", flush=True)
    print(f"  VALID={ok} ({detail})", flush=True)
    if ok:
        winner = model
        break

print("\nWINNER:", winner)
Path('/tmp/winner.txt').write_text(winner or '')
sys.exit(0 if winner else 1)
