"""
Simple in-process storage.

For this assignment an in-memory store is intentionally used instead of a
database — it keeps the project easy to run with zero infra, while the
access pattern (a thin repository object) means swapping in
Postgres/Redis later is a localized change, not a rewrite. See README for
the tradeoffs.
"""
import logging
import threading
from typing import Optional

from app.models.schemas import ChatTurn, RoadmapResponse

logger = logging.getLogger(__name__)


class InMemoryStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._roadmaps: dict[str, RoadmapResponse] = {}
        self._chat_history: dict[str, list[ChatTurn]] = {}

    # -- Roadmaps ----------------------------------------------------------
    def save_roadmap(self, roadmap: RoadmapResponse) -> None:
        with self._lock:
            self._roadmaps[roadmap.roadmap_id] = roadmap
        logger.info("Saved roadmap %s", roadmap.roadmap_id)

    def get_roadmap(self, roadmap_id: str) -> Optional[RoadmapResponse]:
        return self._roadmaps.get(roadmap_id)

    # -- Chat history --------------------------------------------------------
    def append_chat_turn(self, roadmap_id: str, turn: ChatTurn) -> None:
        with self._lock:
            self._chat_history.setdefault(roadmap_id, []).append(turn)

    def get_chat_history(self, roadmap_id: str, limit: int = 10) -> list[ChatTurn]:
        return self._chat_history.get(roadmap_id, [])[-limit:]


# Process-wide singleton. FastAPI dependency below wraps this so tests
# can override it easily.
_store = InMemoryStore()


def get_store() -> InMemoryStore:
    return _store
