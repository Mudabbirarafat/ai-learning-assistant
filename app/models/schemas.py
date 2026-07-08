"""
Pydantic schemas for request/response validation.

Naming convention: `*Request` for inbound payloads, everything else is a
response or an internal domain model shared between services.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Optional
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator


# --------------------------------------------------------------------------
# Shared enums
# --------------------------------------------------------------------------

class LearningStyle(str, Enum):
    PROJECT_BASED = "Project Based"
    THEORY_FIRST = "Theory First"
    VIDEO_BASED = "Video Based"
    READING_BASED = "Reading Based"
    MIXED = "Mixed"


class ExperienceLevel(str, Enum):
    LESS_THAN_1 = "Less than 1 year"
    ONE_TO_3 = "1-3 years"
    THREE_TO_5 = "3-5 years"
    FIVE_PLUS = "5+ years"


class Difficulty(str, Enum):
    BEGINNER = "Beginner"
    INTERMEDIATE = "Intermediate"
    ADVANCED = "Advanced"


# --------------------------------------------------------------------------
# /roadmap
# --------------------------------------------------------------------------

class RoadmapRequest(BaseModel):
    goal_title: str = Field(..., min_length=2, max_length=200, examples=["Backend Developer"])
    experience: ExperienceLevel
    known_skills: list[str] = Field(default_factory=list, max_length=50)
    learning_style: LearningStyle
    weekly_hours: int = Field(..., gt=0, le=80, description="Hours per week the user can dedicate")

    @field_validator("known_skills")
    @classmethod
    def dedupe_skills(cls, v: list[str]) -> list[str]:
        seen, out = set(), []
        for skill in v:
            s = skill.strip()
            if s and s.lower() not in seen:
                seen.add(s.lower())
                out.append(s)
        return out


class Subtask(BaseModel):
    title: str


class Task(BaseModel):
    title: str
    estimated_hours: int = Field(..., ge=0)
    subtasks: list[Subtask] = Field(default_factory=list)


class RoadmapResponse(BaseModel):
    roadmap_id: str
    goal_title: str
    estimated_hours: int
    skills: list[str]
    tasks: list[Task]
    created_at: datetime


# --------------------------------------------------------------------------
# /project
# --------------------------------------------------------------------------

class ProjectRequest(BaseModel):
    roadmap_id: Optional[str] = None
    goal_title: Optional[str] = Field(None, min_length=2, max_length=200)
    skills: Optional[list[str]] = None

    @model_validator(mode="after")
    def require_roadmap_or_manual_inputs(self) -> "ProjectRequest":
        if not self.roadmap_id and not (self.goal_title and self.skills):
            raise ValueError(
                "Provide either 'roadmap_id' OR both 'goal_title' and 'skills'."
            )
        return self


class ProjectResponse(BaseModel):
    title: str
    difficulty: Difficulty
    estimated_hours: int
    tech_stack: list[str]
    features: list[str]
    why_this_project: str


# --------------------------------------------------------------------------
# /chat
# --------------------------------------------------------------------------

class ChatRequest(BaseModel):
    roadmap_id: str
    message: str = Field(..., min_length=1, max_length=2000)


class RetrievedChunk(BaseModel):
    """Exposed for transparency/debugging of the RAG pipeline."""
    chunk_id: str
    text: str
    score: float


class ChatResponse(BaseModel):
    response: str
    follow_up_questions: list[str]
    retrieved_context: list[RetrievedChunk] = Field(default_factory=list)


# --------------------------------------------------------------------------
# Internal: chat history turn (used by conversation-history feature)
# --------------------------------------------------------------------------

class ChatTurn(BaseModel):
    turn_id: str = Field(default_factory=lambda: str(uuid4()))
    role: str  # "user" | "assistant"
    content: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
