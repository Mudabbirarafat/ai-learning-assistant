"""
Business logic for POST /chat — the RAG-backed assistant.
"""
import logging

from app.core.exceptions import LLMGenerationError, RoadmapNotFoundError
from app.models.schemas import ChatRequest, ChatResponse, ChatTurn
from app.services.llm_service import LLMService
from app.services.rag_service import retrieve_context
from app.storage.store import InMemoryStore

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are a friendly, knowledgeable learning assistant helping a user
navigate their personalized learning roadmap. Answer using ONLY the
provided roadmap context and conversation history — if the context doesn't
cover something, say so honestly rather than inventing details.

Also propose 2-3 relevant follow-up questions the user might naturally ask
next, based on their message and the roadmap context.

Respond with ONLY a JSON object of this exact shape:
{
  "response": <string, a helpful, direct answer>,
  "follow_up_questions": [<string>, ...]
}
"""


class ChatService:
    def __init__(self, llm: LLMService, store: InMemoryStore) -> None:
        self._llm = llm
        self._store = store

    def chat(self, req: ChatRequest) -> ChatResponse:
        roadmap = self._store.get_roadmap(req.roadmap_id)
        if roadmap is None:
            raise RoadmapNotFoundError(f"No roadmap found with id '{req.roadmap_id}'.")

        retrieved = retrieve_context(roadmap, req.message)
        history = self._store.get_chat_history(req.roadmap_id, limit=6)

        user_prompt = self._build_user_prompt(req.message, retrieved, history)
        data = self._llm.generate_json(SYSTEM_PROMPT, user_prompt, temperature=0.5)
        chat_response = self._parse_and_validate(data, retrieved)

        # Persist this turn for the "conversation history" feature, so
        # future turns in the same roadmap are answered with awareness of
        # what's already been discussed.
        self._store.append_chat_turn(req.roadmap_id, ChatTurn(role="user", content=req.message))
        self._store.append_chat_turn(
            req.roadmap_id, ChatTurn(role="assistant", content=chat_response.response)
        )
        return chat_response

    @staticmethod
    def _build_user_prompt(message: str, retrieved, history: list[ChatTurn]) -> str:
        context_block = "\n".join(f"- {c.text}" for c in retrieved)
        history_block = (
            "\n".join(f"{t.role}: {t.content}" for t in history) if history else "(no prior turns)"
        )
        return (
            f"Roadmap context (retrieved via RAG):\n{context_block}\n\n"
            f"Recent conversation history:\n{history_block}\n\n"
            f"User's new message: {message}\n"
        )

    @staticmethod
    def _parse_and_validate(data: dict, retrieved) -> ChatResponse:
        try:
            return ChatResponse(
                response=str(data["response"]),
                follow_up_questions=[str(q) for q in data.get("follow_up_questions", [])],
                retrieved_context=retrieved,
            )
        except (KeyError, TypeError, ValueError) as exc:
            logger.error("Chat LLM output failed validation: %s | raw=%s", exc, data)
            raise LLMGenerationError(
                "The AI provider returned a chat response in an unexpected shape."
            ) from exc
