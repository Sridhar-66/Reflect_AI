import os
import json
import sys
from pathlib import Path

from openai import OpenAI


def load_env(path=".env"):
    for raw in Path(path).read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_env()

base_url = os.environ["LLM_BASE_URL"]
api_key = os.environ["LLM_API_KEY"]
model = os.environ["LLM_MODEL"]

client = OpenAI(base_url=base_url, api_key=api_key, timeout=60.0, max_retries=2)

tools = [
    {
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
    }
]

print(f"base_url={base_url}")
print(f"model={model}")
print(f"api_key set={bool(api_key)} (len={len(api_key)})")

try:
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": "What is the current weather in Paris? Use the tool, do not guess.",
            }
        ],
        tools=tools,
        tool_choice="auto",
        temperature=0,
    )
except Exception as exc:
    print("ERROR TYPE:", type(exc).__name__)
    print("ERROR:", str(exc))
    sys.exit(1)

choice = resp.choices[0]
msg = choice.message
print("finish_reason:", choice.finish_reason)
print("message.content:", msg.content)
print("message.tool_calls:", json.dumps(
    [tc.model_dump() for tc in (msg.tool_calls or [])], indent=2
))
if resp.usage:
    print("usage:", resp.usage.model_dump())

if msg.tool_calls:
    print("RESULT: MODEL RETURNED A TOOL CALL")
else:
    print("RESULT: NO TOOL CALL RETURNED")
    sys.exit(2)
