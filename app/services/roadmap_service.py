"""
Business logic for POST /roadmap.
"""
import logging
from datetime import datetime, timezone
from uuid import uuid4

from app.core.exceptions import LLMGenerationError
from app.models.schemas import RoadmapRequest, RoadmapResponse, Subtask, Task
from app.services.llm_service import LLMService
from app.storage.store import InMemoryStore
from app.utils.cache import TTLCache

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are an expert technical curriculum designer. Given a learner's goal,
experience level, known skills, preferred learning style, and weekly time
budget, produce a realistic, personalized learning roadmap.

Rules:
- Do not include skills the learner already knows as standalone learning
  tasks, but you may reference them as prerequisites.
- estimated_hours per task must be realistic given the learner's stated
  weekly_hours and experience level.
- Order tasks in a sensible learning progression (fundamentals before
  advanced topics).
- Tailor the depth and style of tasks to the learner's learning_style
  (e.g. "Project Based" should favor hands-on build tasks over pure
  reading tasks).
- Produce between 4 and 10 top-level tasks, each with 2-5 subtasks.

Respond with ONLY a JSON object of this exact shape:
{
  "estimated_hours": <int, total for the whole roadmap>,
  "skills": [<string>, ...],
  "tasks": [
    {
      "title": <string>,
      "estimated_hours": <int>,
      "subtasks": [{"title": <string>}, ...]
    }
  ]
}
"""


class RoadmapService:
    def __init__(self, llm: LLMService, store: InMemoryStore, cache: TTLCache) -> None:
        self._llm = llm
        self._store = store
        self._cache = cache

    def generate(self, req: RoadmapRequest) -> RoadmapResponse:
        cache_key = self._cache.make_key("roadmap", req.model_dump())
        cached = self._cache.get(cache_key)
        if cached is not None:
            # Cache hit: still mint a fresh roadmap_id + persist it, so the
            # rest of the API (project/chat) works normally, while skipping
            # the expensive LLM call entirely.
            roadmap = cached.model_copy(update={
                "roadmap_id": str(uuid4()),
                "created_at": datetime.now(timezone.utc),
            })
            self._store.save_roadmap(roadmap)
            return roadmap

        user_prompt = self._build_user_prompt(req)
        data = self._llm.generate_json(SYSTEM_PROMPT, user_prompt)
        roadmap = self._parse_and_validate(data, req)

        self._store.save_roadmap(roadmap)
        self._cache.set(cache_key, roadmap)
        return roadmap

    @staticmethod
    def _build_user_prompt(req: RoadmapRequest) -> str:
        return (
            f"Goal: {req.goal_title}\n"
            f"Experience: {req.experience.value}\n"
            f"Known skills: {', '.join(req.known_skills) or 'none'}\n"
            f"Preferred learning style: {req.learning_style.value}\n"
            f"Weekly hours available: {req.weekly_hours}\n"
        )

    @staticmethod
    def _parse_and_validate(data: dict, req: RoadmapRequest) -> RoadmapResponse:
        try:
            tasks = [
                Task(
                    title=str(t["title"]),
                    estimated_hours=int(t.get("estimated_hours", 0)),
                    subtasks=[Subtask(title=str(s["title"])) for s in t.get("subtasks", [])],
                )
                for t in data["tasks"]
            ]
            skills = [str(s) for s in data.get("skills", [])] or list(req.known_skills)
            estimated_hours = int(data.get("estimated_hours") or sum(t.estimated_hours for t in tasks))
        except (KeyError, TypeError, ValueError) as exc:
            logger.error("Roadmap LLM output failed validation: %s | raw=%s", exc, data)
            raise LLMGenerationError(
                "The AI provider returned a roadmap in an unexpected shape."
            ) from exc

        if not tasks:
            raise LLMGenerationError("The AI provider returned a roadmap with no tasks.")

        return RoadmapResponse(
            roadmap_id=str(uuid4()),
            goal_title=req.goal_title,
            estimated_hours=estimated_hours,
            skills=skills,
            tasks=tasks,
            created_at=datetime.now(timezone.utc),
        )
