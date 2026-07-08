"""
Basic end-to-end tests using FastAPI's TestClient with the LLM service
mocked out — these validate request/response contracts, validation, and
error handling without making real network calls to Grok.
"""
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app.main import app, get_chat_service, get_llm_service, get_project_service, get_roadmap_service
from app.services.chat_service import ChatService
from app.services.project_service import ProjectService
from app.services.roadmap_service import RoadmapService
from app.storage.store import InMemoryStore


@pytest.fixture
def mock_llm():
    llm = MagicMock()
    return llm


@pytest.fixture
def store():
    return InMemoryStore()


@pytest.fixture
def client(mock_llm, store):
    from app.utils.cache import TTLCache

    cache = TTLCache(ttl_seconds=3600)

    app.dependency_overrides[get_roadmap_service] = lambda: RoadmapService(mock_llm, store, cache)
    app.dependency_overrides[get_project_service] = lambda: ProjectService(mock_llm, store, cache)
    app.dependency_overrides[get_chat_service] = lambda: ChatService(mock_llm, store)
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200


def test_create_roadmap_success(client, mock_llm):
    mock_llm.generate_json.return_value = {
        "estimated_hours": 120,
        "skills": ["Python", "FastAPI", "PostgreSQL"],
        "tasks": [
            {
                "title": "Learn FastAPI",
                "estimated_hours": 12,
                "subtasks": [{"title": "Routing"}, {"title": "Dependency Injection"}],
            }
        ],
    }
    payload = {
        "goal_title": "Backend Developer",
        "experience": "Less than 1 year",
        "known_skills": ["Python", "SQL"],
        "learning_style": "Project Based",
        "weekly_hours": 15,
    }
    resp = client.post("/roadmap", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["roadmap_id"]
    assert body["skills"] == ["Python", "FastAPI", "PostgreSQL"]
    assert body["tasks"][0]["title"] == "Learn FastAPI"


def test_create_roadmap_invalid_weekly_hours(client):
    payload = {
        "goal_title": "Backend Developer",
        "experience": "Less than 1 year",
        "known_skills": [],
        "learning_style": "Project Based",
        "weekly_hours": -5,
    }
    resp = client.post("/roadmap", json=payload)
    assert resp.status_code == 422


def test_project_requires_roadmap_or_manual_inputs(client):
    resp = client.post("/project", json={})
    assert resp.status_code == 422


def test_project_from_manual_inputs(client, mock_llm):
    mock_llm.generate_json.return_value = {
        "title": "Task Management API",
        "difficulty": "Intermediate",
        "estimated_hours": 20,
        "tech_stack": ["FastAPI", "PostgreSQL"],
        "features": ["JWT Authentication", "CRUD APIs"],
        "why_this_project": "Helps practice REST API development.",
    }
    resp = client.post(
        "/project",
        json={"goal_title": "Backend Developer", "skills": ["Python", "FastAPI"]},
    )
    assert resp.status_code == 200
    assert resp.json()["title"] == "Task Management API"


def test_chat_unknown_roadmap_returns_404(client, mock_llm):
    resp = client.post("/chat", json={"roadmap_id": "does-not-exist", "message": "hi"})
    assert resp.status_code == 404


def test_chat_with_valid_roadmap(client, mock_llm):
    mock_llm.generate_json.side_effect = [
        {
            "estimated_hours": 100,
            "skills": ["Python", "FastAPI", "Docker", "PostgreSQL"],
            "tasks": [
                {"title": "Learn Docker", "estimated_hours": 10, "subtasks": [{"title": "Images"}]},
                {"title": "Learn PostgreSQL", "estimated_hours": 15, "subtasks": [{"title": "Joins"}]},
            ],
        },
        {
            "response": "Yes, you can learn Docker before PostgreSQL.",
            "follow_up_questions": ["Want a suggested order?", "Want project ideas combining both?"],
        },
    ]
    roadmap_resp = client.post(
        "/roadmap",
        json={
            "goal_title": "Backend Developer",
            "experience": "Less than 1 year",
            "known_skills": ["Python"],
            "learning_style": "Project Based",
            "weekly_hours": 15,
        },
    )
    roadmap_id = roadmap_resp.json()["roadmap_id"]

    chat_resp = client.post(
        "/chat", json={"roadmap_id": roadmap_id, "message": "Can I learn Docker before PostgreSQL?"}
    )
    assert chat_resp.status_code == 200
    body = chat_resp.json()
    assert "Docker" in body["response"]
    assert len(body["follow_up_questions"]) == 2
    assert len(body["retrieved_context"]) > 0


def test_llm_malformed_json_raises_502(client, mock_llm):
    from app.core.exceptions import LLMGenerationError

    mock_llm.generate_json.side_effect = LLMGenerationError()
    resp = client.post(
        "/roadmap",
        json={
            "goal_title": "Backend Developer",
            "experience": "Less than 1 year",
            "known_skills": [],
            "learning_style": "Project Based",
            "weekly_hours": 10,
        },
    )
    assert resp.status_code == 502
