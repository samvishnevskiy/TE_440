"""Response cache for chat queries to conserve provider tokens."""

from __future__ import annotations

import json
import re
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any


def normalize_query(text: str) -> str:
    """Normalize punctuation, casing, and whitespace for reliable cache matching."""
    cleaned = re.sub(r"[^\w\s]", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


class ChatResponseCache:
    """Thread-safe-enough single-process LRU + JSON-persisted TTL cache."""

    def __init__(self, cache_file: Path, ttl_seconds: int = 86400, max_entries: int = 200) -> None:
        self.cache_file = cache_file
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._entries: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._load()

    def _load(self) -> None:
        if not self.cache_file.exists():
            return
        try:
            raw = json.loads(self.cache_file.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                now = time.time()
                for key, item in raw.items():
                    if isinstance(item, dict) and (now - item.get("created_at", 0)) < self.ttl_seconds:
                        self._entries[key] = item
        except (OSError, json.JSONDecodeError):
            self._entries.clear()

    def _save(self) -> None:
        try:
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            self.cache_file.write_text(json.dumps(self._entries, indent=2), encoding="utf-8")
        except OSError:
            pass

    def make_key(self, message: str, dataset_signature: str) -> str:
        return f"{dataset_signature}::{normalize_query(message)}"

    def get(self, key: str) -> dict[str, Any] | None:
        item = self._entries.get(key)
        if not item:
            return None
        if (time.time() - item.get("created_at", 0)) >= self.ttl_seconds:
            self._entries.pop(key, None)
            self._save()
            return None
        self._entries.move_to_end(key)
        return item

    def set(self, key: str, reply: str, model: str) -> None:
        if not reply.strip():
            return
        self._entries[key] = {
            "reply": reply,
            "model": model,
            "created_at": time.time(),
        }
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
        self._save()

    def clear(self) -> int:
        count = len(self._entries)
        self._entries.clear()
        self._save()
        return count

    def size(self) -> int:
        return len(self._entries)
