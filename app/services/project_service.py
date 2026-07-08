"""
Business logic for POST /project.
"""
import logging

from app.core.exceptions import LLMGenerationError, RoadmapNotFoundError
from app.models.schemas import Difficulty, ProjectRequest, ProjectResponse
from app.services.llm_service import LLMService
from app.storage.store import InMemoryStore
from app.utils.cache import TTLCache

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are a technical mentor who designs portfolio-worthy project ideas.
Given a learner's goal and current/target skills, recommend exactly ONE
project that:
- Is achievable given the listed skills (plus skills reasonably learnable
  along the way).
- Clearly reinforces the learner's stated goal.
- Has a realistic estimated_hours and a difficulty rating.

Respond with ONLY a JSON object of this exact shape:
{
  "title": <string>,
  "difficulty": <"Beginner" | "Intermediate" | "Advanced">,
  "estimated_hours": <int>,
  "tech_stack": [<string>, ...],
  "features": [<string>, ...],
  "why_this_project": <string, 1-2 sentences>
}
"""


class ProjectService:
    def __init__(self, llm: LLMService, store: InMemoryStore, cache: TTLCache) -> None:
        self._llm = llm
        self._store = store
        self._cache = cache

    def recommend(self, req: ProjectRequest) -> ProjectResponse:
        goal_title, skills = self._resolve_inputs(req)

        cache_key = self._cache.make_key("project", goal_title, sorted(skills))
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        user_prompt = f"Goal: {goal_title}\nSkills: {', '.join(skills)}\n"
        data = self._llm.generate_json(SYSTEM_PROMPT, user_prompt)
        project = self._parse_and_validate(data)

        self._cache.set(cache_key, project)
        return project

    def _resolve_inputs(self, req: ProjectRequest) -> tuple[str, list[str]]:
        if req.roadmap_id:
            roadmap = self._store.get_roadmap(req.roadmap_id)
            if roadmap is None:
                raise RoadmapNotFoundError(f"No roadmap found with id '{req.roadmap_id}'.")
            return roadmap.goal_title, roadmap.skills
        # model_validator already guarantees these are set in this branch
        return req.goal_title, req.skills  # type: ignore[return-value]

    @staticmethod
    def _parse_and_validate(data: dict) -> ProjectResponse:
        try:
            return ProjectResponse(
                title=str(data["title"]),
                difficulty=Difficulty(data.get("difficulty", "Intermediate")),
                estimated_hours=int(data.get("estimated_hours", 0)),
                tech_stack=[str(s) for s in data.get("tech_stack", [])],
                features=[str(f) for f in data.get("features", [])],
                why_this_project=str(data.get("why_this_project", "")),
            )
        except (KeyError, TypeError, ValueError) as exc:
            logger.error("Project LLM output failed validation: %s | raw=%s", exc, data)
            raise LLMGenerationError(
                "The AI provider returned a project recommendation in an unexpected shape."
            ) from exc
