import json
import time
import urllib.error
import urllib.request

from . import config


class LLMError(Exception):
    pass


RETRYABLE_HTTP = {408, 429, 500, 502, 503, 504}


def _post(path, payload):
    body = json.dumps(payload).encode()
    headers = {"Content-Type": "application/json"}
    last_error = None
    for attempt in range(config.LLM_MAX_RETRIES + 1):
        request = urllib.request.Request(config.OLLAMA_URL + path, data=body, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=config.LLM_TIMEOUT_S) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="ignore")[:200]
            last_error = LLMError(f"HTTP {error.code} from model server: {detail}")
            if error.code not in RETRYABLE_HTTP:
                raise last_error
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            last_error = LLMError(f"Model server unreachable or timed out: {error}")
        time.sleep(2 ** attempt)
    raise last_error


def embed(texts):
    result = _post("/api/embed", {"model": config.EMBED_MODEL, "input": texts})
    return result["embeddings"]


def chat(messages, tools=None, schema=None):
    payload = {
        "model": config.CHAT_MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0, "num_ctx": 8192},
    }
    if tools:
        payload["tools"] = tools
    if schema:
        payload["format"] = schema
    result = _post("/api/chat", payload)
    usage = {
        "prompt_tokens": result.get("prompt_eval_count", 0),
        "completion_tokens": result.get("eval_count", 0),
        "latency_ms": result.get("total_duration", 0) // 1_000_000,
    }
    return result["message"], usage
