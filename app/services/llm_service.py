"""
Thin wrapper around the Grok (xAI) API.

xAI exposes an OpenAI-compatible /chat/completions endpoint, so we reuse the
`openai` SDK pointed at Grok's base URL instead of writing a bespoke HTTP
client. All prompt engineering + structured-output parsing lives here so
services never talk to the LLM directly.
"""
import json
import logging
import re
from typing import Any, Optional

from openai import APIError, APITimeoutError, OpenAI
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from app.config import get_settings
from app.core.exceptions import LLMGenerationError

logger = logging.getLogger(__name__)

SYSTEM_JSON_INSTRUCTION = (
    "You are a precise API backend, not a chatbot. You MUST respond with a "
    "single valid JSON object and nothing else — no markdown code fences, "
    "no commentary, no leading or trailing text. If you cannot comply, "
    "respond with {{\"error\": \"reason\"}}."
)


class LLMService:
    def __init__(self) -> None:
        settings = get_settings()
        self._client = OpenAI(
            api_key=settings.grok_api_key,
            base_url=settings.grok_base_url,
            timeout=settings.llm_timeout_seconds,
        )
        self._model = settings.grok_model
        self._max_retries = settings.llm_max_retries

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.4,
    ) -> dict[str, Any]:
        """Call the LLM and return a parsed+validated JSON dict.

        Retries on transient API errors (network/timeout/5xx) via tenacity.
        Retries on malformed JSON separately, by re-prompting with the
        parsing error included, since that's a prompt-quality problem, not
        a transport problem.
        """
        full_system = f"{system_prompt}\n\n{SYSTEM_JSON_INSTRUCTION}"
        last_error: Optional[str] = None

        for attempt in range(1, self._max_retries + 1):
            prompt = user_prompt
            if last_error:
                prompt = (
                    f"{user_prompt}\n\n"
                    f"Your previous response was invalid JSON and raised this "
                    f"error: {last_error}\n"
                    f"Return ONLY corrected valid JSON this time."
                )
            try:
                raw = self._call_with_retry(full_system, prompt, temperature)
            except (APIError, APITimeoutError) as exc:
                logger.error("LLM transport error on attempt %d: %s", attempt, exc)
                last_error = str(exc)
                continue

            parsed = self._extract_json(raw)
            if parsed is not None:
                return parsed

            last_error = "Response was not valid JSON."
            logger.warning(
                "LLM returned non-JSON output on attempt %d/%d", attempt, self._max_retries
            )

        raise LLMGenerationError(
            "The AI provider did not return a valid, parseable JSON response "
            "after multiple attempts."
        )

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_random_exponential(multiplier=1, max=10),
        retry=retry_if_exception_type((APIError, APITimeoutError)),
    )
    def _call_with_retry(self, system_prompt: str, user_prompt: str, temperature: float) -> str:
        response = self._client.chat.completions.create(
            model=self._model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.choices[0].message.content or ""

    @staticmethod
    def _extract_json(raw: str) -> Optional[dict[str, Any]]:
        """Robustly pull a JSON object out of an LLM response.

        Handles: clean JSON, JSON wrapped in ```json fences, and JSON with
        stray leading/trailing prose (extracts the outermost {...} block).
        """
        if not raw:
            return None
        text = raw.strip()

        # Strip markdown code fences if present
        fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
        if fence_match:
            text = fence_match.group(1).strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Fallback: grab the largest {...} span and try again
        brace_match = re.search(r"\{.*\}", text, re.DOTALL)
        if brace_match:
            try:
                return json.loads(brace_match.group(0))
            except json.JSONDecodeError:
                return None
        return None


_llm_service: Optional[LLMService] = None


def get_llm_service() -> LLMService:
    global _llm_service
    if _llm_service is None:
        _llm_service = LLMService()
    return _llm_service
