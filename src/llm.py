"""Claude client with a local cache, so a repeated request is never paid for twice."""

import hashlib
import json
from pathlib import Path

import anthropic
from dotenv import load_dotenv

MODEL = "claude-haiku-5-5"
MAX_TOKENS = 300
CACHE_PATH = Path("results/cache.jsonl")


class CachedClaude:
    def __init__(self, cache_path: Path = CACHE_PATH, client=None):
        load_dotenv()
        self.client = client or anthropic.Anthropic(max_retries=5)
        self.cache_path = cache_path
        self.cache = self._load_cache()

    def _load_cache(self) -> dict:
        """Load cached records from a JSON Lines file into a dictionary keyed by request hash."""
        if not self.cache_path.exists():
            return {}
        with self.cache_path.open(encoding="utf-8") as file:
            records = [json.loads(line) for line in file]
        return {record["key"]: record for record in records}

    def complete(self, system: str, messages: list[dict]) -> dict:
        """Send a completion request to Claude, returning the cached response if available."""
        # Assemble the full request payload with deterministic settings
        request = {
            "model": MODEL,
            "max_tokens": MAX_TOKENS,
            # Thinking is off so the strategies differ only in their prompts.
            "thinking": {"type": "disabled"},
            "system": system,
            "messages": messages,
        }
        # Generate a unique SHA-256 fingerprint for this exact request
        key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        # Return immediately from memory if this request was already executed previously
        if key in self.cache:
            return {**self.cache[key], "cached": True}

        # Cache miss: call the Anthropic API
        response = self.client.messages.create(**request)
        # Extract the text reply and token usage metrics
        record = {
            "key": key,
            "reply": "".join(b.text for b in response.content if b.type == "text"),
            "stop_reason": response.stop_reason,
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
        }
        # Ensure the parent directory exists and append the new record to disk immediately
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")
        # Update the in-memory cache and return the fresh result
        self.cache[key] = record
        return {**record, "cached": False}