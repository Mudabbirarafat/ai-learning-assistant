"""
AI Learning Assistant — FastAPI entrypoint.

Endpoints:
  POST /roadmap  — generate a personalized learning roadmap
  POST /project  — recommend a project based on a roadmap or manual inputs
  POST /chat     — RAG-backed Q&A over a previously generated roadmap
"""
import logging

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.exceptions import register_exception_handlers
from app.core.logging_config import configure_logging
from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    ProjectRequest,
    ProjectResponse,
    RoadmapRequest,
    RoadmapResponse,
)
from app.services.chat_service import ChatService
from app.services.llm_service import LLMService, get_llm_service
from app.services.project_service import ProjectService
from app.services.roadmap_service import RoadmapService
from app.storage.store import InMemoryStore, get_store
from app.utils.cache import TTLCache, get_cache

configure_logging()
logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI Learning Assistant",
    description="Generates personalized learning roadmaps, project recommendations, "
                 "and answers roadmap-grounded questions via RAG.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

register_exception_handlers(app)


# ---------------------------------------------------------------------------
# Dependency providers — thin factory functions so tests can override them
# via app.dependency_overrides instead of monkeypatching globals.
# ---------------------------------------------------------------------------

def get_roadmap_service(
    llm: LLMService = Depends(get_llm_service),
    store: InMemoryStore = Depends(get_store),
    cache: TTLCache = Depends(get_cache),
) -> RoadmapService:
    return RoadmapService(llm, store, cache)


def get_project_service(
    llm: LLMService = Depends(get_llm_service),
    store: InMemoryStore = Depends(get_store),
    cache: TTLCache = Depends(get_cache),
) -> ProjectService:
    return ProjectService(llm, store, cache)


def get_chat_service(
    llm: LLMService = Depends(get_llm_service),
    store: InMemoryStore = Depends(get_store),
) -> ChatService:
    return ChatService(llm, store)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health", tags=["meta"])
def health() -> dict:
    return {"status": "ok"}


@app.post("/roadmap", response_model=RoadmapResponse, tags=["roadmap"])
def create_roadmap(
    req: RoadmapRequest,
    service: RoadmapService = Depends(get_roadmap_service),
) -> RoadmapResponse:
    logger.info("Generating roadmap for goal=%r", req.goal_title)
    return service.generate(req)


@app.post("/project", response_model=ProjectResponse, tags=["project"])
def recommend_project(
    req: ProjectRequest,
    service: ProjectService = Depends(get_project_service),
) -> ProjectResponse:
    logger.info("Recommending project (roadmap_id=%s)", req.roadmap_id)
    return service.recommend(req)


@app.post("/chat", response_model=ChatResponse, tags=["chat"])
def chat(
    req: ChatRequest,
    service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    logger.info("Chat message for roadmap_id=%s", req.roadmap_id)
    return service.chat(req)
