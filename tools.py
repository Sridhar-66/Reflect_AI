import ast
import json
import math
import operator
import re
import urllib.parse
import urllib.request
from html.parser import HTMLParser

import db

MAX_WEB_RESULTS = 5


class CalculatorError(ValueError):
    pass


_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "floor": math.floor,
    "ceil": math.ceil,
}
_CONSTS = {"pi": math.pi, "e": math.e}


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise CalculatorError("Only numeric constants are allowed")
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return _BIN_OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        args = [_eval_node(a) for a in node.args]
        return _FUNCS[node.func.id](*args)
    raise CalculatorError("Unsupported expression")


def calculator(expression: str) -> dict:
    expression = (expression or "").strip()
    if not expression:
        return {"error": "empty expression"}
    if len(expression) > 300:
        return {"error": "expression too long"}
    try:
        tree = ast.parse(expression, mode="eval")
        value = _eval_node(tree)
    except ZeroDivisionError:
        return {"error": "division by zero"}
    except Exception as exc:
        return {"error": f"invalid expression: {exc}"}
    return {"expression": expression, "result": value}


class _DuckParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.results: list[dict] = []
        self._capture: str | None = None
        self._buf: list[str] = []
        self._href: str | None = None
        self._tag: str | None = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = (attrs.get("class") or "").split()
        if "result-link" in classes or "result__a" in classes:
            self._capture = "title"
            self._buf = []
            self._href = attrs.get("href")
            self._tag = tag
        elif "result-snippet" in classes or "result__snippet" in classes:
            self._capture = "snippet"
            self._buf = []
            self._tag = tag

    def handle_data(self, data):
        if self._capture:
            self._buf.append(data)

    def handle_endtag(self, tag):
        if not self._capture or tag != self._tag:
            return
        text = re.sub(r"\s+", " ", "".join(self._buf)).strip()
        if self._capture == "title" and text:
            self.results.append({"title": text, "url": _clean_url(self._href), "snippet": ""})
        elif self._capture == "snippet" and self.results and not self.results[-1]["snippet"]:
            self.results[-1]["snippet"] = text
        self._capture = None
        self._buf = []
        self._tag = None


def _clean_url(href: str | None) -> str:
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    parsed = urllib.parse.urlparse(href)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        qs = urllib.parse.parse_qs(parsed.query)
        if "uddg" in qs:
            return qs["uddg"][0]
    return href


def web_search(query: str) -> dict:
    query = (query or "").strip()
    if not query:
        return {"error": "empty query"}
    last_error = None
    for endpoint in ("https://lite.duckduckgo.com/lite/", "https://html.duckduckgo.com/html/"):
        url = endpoint + "?" + urllib.parse.urlencode({"q": query})
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) ReflectAI/0.1",
                "Accept": "text/html",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                html = resp.read().decode("utf-8", errors="replace")
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            continue
        parser = _DuckParser()
        parser.feed(html)
        results = [r for r in parser.results if r["url"]][:MAX_WEB_RESULTS]
        if results:
            return {"query": query, "results": results}
    if last_error:
        return {"error": f"web search failed: {last_error}"}
    return {"query": query, "results": [], "note": "no results parsed"}


def search_documents(db_path: str, query: str, k: int = 4) -> dict:
    try:
        k = int(k)
    except Exception:
        k = 4
    rows = db.search_chunks(db_path, query, k=max(1, min(k, 10)))
    if not rows:
        return {"query": query, "results": [], "note": "no matching chunks in uploaded documents"}
    return {"query": query, "results": rows}


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": "Search the user's uploaded documents and return the most relevant chunks with document names.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Keywords or question to search for"},
                    "k": {"type": "integer", "description": "Number of chunks to return (1-10)"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the public web with DuckDuckGo and return result titles, URLs and snippets.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Search query"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate a math expression safely. Use for arithmetic instead of mental math.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression, e.g. (3+4)*2 or sqrt(16)"}
                },
                "required": ["expression"],
            },
        },
    },
]


def run_tool(db_path: str, name: str, args: dict, config: dict | None = None) -> dict:
    if name == "calculator":
        return calculator(str(args.get("expression", "")))
    if name == "search_documents":
        k = args.get("k")
        min_k = int((config or {}).get("retrieval_k", 4))
        try:
            k = int(k)
        except (TypeError, ValueError):
            k = 0
        return search_documents(db_path, str(args.get("query", "")), max(min_k, k))
    if name == "web_search":
        return web_search(str(args.get("query", "")))
    return {"error": f"unknown tool: {name}"}


def truncate(obj, limit: int = 4000) -> str:
    text = json.dumps(obj, default=str)
    return text if len(text) <= limit else text[:limit] + "...[truncated]"
