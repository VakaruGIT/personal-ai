"""Chat model client: any Ollama server (same machine, or another one over LAN/Tailscale)."""

import json
from collections.abc import Iterator

import httpx


# Counts and durations (ns) Ollama reports at the end of a reply.
STATS = ("eval_count", "eval_duration", "prompt_eval_count", "prompt_eval_duration",
         "load_duration", "total_duration")


class LLMError(Exception):
    pass


class OllamaChat:
    def __init__(self, url: str):
        self.url = url.rstrip("/")

    def models(self) -> list[str] | None:
        """Installed model names, or None if Ollama is unreachable."""
        try:
            r = httpx.get(f"{self.url}/api/tags", timeout=3)
            r.raise_for_status()
            return sorted(m["name"] for m in r.json().get("models", []))
        except (httpx.HTTPError, ValueError, KeyError):
            return None

    def stream(self, model: str, messages: list[dict], options: dict,
               think: bool) -> Iterator[dict]:
        """Yield {"content": str} / {"thinking": str} pieces, then {"done": True, ...stats}."""
        body = {"model": model, "messages": messages, "stream": True,
                "think": think, "options": options}
        try:
            with httpx.stream("POST", f"{self.url}/api/chat", json=body,
                              timeout=httpx.Timeout(10, read=300)) as r:
                if r.status_code != 200:
                    r.read()
                    try:
                        detail = r.json().get("error", r.text)
                    except ValueError:
                        detail = r.text
                    raise LLMError(f"ollama {r.status_code}: {detail}")
                for line in r.iter_lines():
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except ValueError as e:
                        raise LLMError(f"bad response from Ollama: {line[:100]!r}") from e
                    if "error" in data:
                        raise LLMError(data["error"])
                    msg = data.get("message") or {}
                    if msg.get("thinking"):
                        yield {"thinking": msg["thinking"]}
                    if msg.get("content"):
                        yield {"content": msg["content"]}
                    if data.get("done"):
                        yield {"done": True, **{k: data.get(k, 0) for k in STATS}}
                        return
        except httpx.ConnectError as e:
            raise LLMError(f"model offline: cannot reach Ollama at {self.url}") from e
        except httpx.HTTPError as e:
            raise LLMError(f"ollama request failed: {type(e).__name__}: {e}") from e
