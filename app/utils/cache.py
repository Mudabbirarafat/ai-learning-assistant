"""
Lightweight TTL cache used to avoid re-calling the LLM for identical inputs.

This is the "Response caching" product-thinking feature: generating a
roadmap or project recommendation is deterministic-ish for the same inputs
and costs real tokens/latency, so identical requests within the TTL window
are served from cache instead of hitting Grok again.
"""
import hashlib
import json
import logging
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)


class TTLCache:
    def __init__(self, ttl_seconds: int = 3600) -> None:
        self._ttl = ttl_seconds
        self._data: dict[str, tuple[float, Any]] = {}

    @staticmethod
    def make_key(*parts: Any) -> str:
        raw = json.dumps(parts, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Optional[Any]:
        entry = self._data.get(key)
        if not entry:
            return None
        expires_at, value = entry
        if time.time() > expires_at:
            self._data.pop(key, None)
            return None
        logger.info("Cache hit for key %s", key[:12])
        return value

    def set(self, key: str, value: Any) -> None:
        self._data[key] = (time.time() + self._ttl, value)


_cache: Optional[TTLCache] = None


def get_cache() -> TTLCache:
    global _cache
    if _cache is None:
        from app.config import get_settings
        _cache = TTLCache(ttl_seconds=get_settings().cache_ttl_seconds)
    return _cache
