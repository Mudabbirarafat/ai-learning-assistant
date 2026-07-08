# AI Learning Assistant

A FastAPI backend that generates personalized learning roadmaps, recommends
projects, and answers roadmap-grounded questions through a Retrieval-Augmented
Generation (RAG) chat endpoint — powered by the ** https://console.groq.com/keys **

## Endpoints

| Method | Path       | Purpose                                                   |
|--------|------------|------------------------------------------------------------|
| POST   | `/roadmap` | Generate a personalized learning roadmap                  |
| POST   | `/project` | Recommend one project based on a roadmap or manual inputs |
| POST   | `/chat`    | RAG-backed Q&A grounded in a previously generated roadmap |
| GET    | `/health`  | Liveness check                                             |

Interactive docs available at `/docs` (Swagger) and `/redoc` once running.

---

## Architecture Overview

```
app/
├── main.py                 # FastAPI app, routes, dependency wiring
├── config.py                # pydantic-settings — single source of env config
├── models/schemas.py        # All Pydantic request/response/domain models
├── services/
│   ├── llm_service.py        # Grok API client: prompting, JSON parsing, retries
│   ├── rag_service.py        # Chunking, TF-IDF embeddings, retrieval
│   ├── roadmap_service.py    # /roadmap business logic
│   ├── project_service.py    # /project business logic
│   └── chat_service.py       # /chat business logic (uses rag_service)
├── storage/store.py         # In-memory roadmap + chat history store
├── core/
│   ├── exceptions.py         # Typed errors + FastAPI exception handlers
│   └── logging_config.py     # Structured logging setup
└── utils/cache.py           # TTL cache (product-thinking feature)
tests/test_api.py            # Endpoint tests with the LLM mocked
```

**Request flow for `/chat`:** roadmap is fetched from the store → RAG service
retrieves the top-K most relevant chunks of that roadmap for the user's
message → those chunks + recent chat history are injected into the prompt →
Grok returns structured JSON (`response` + `follow_up_questions`) → validated
into `ChatResponse` → the turn is appended to conversation history.

### Why an in-memory store instead of a database

Roadmaps and chat history live in a thread-safe in-process dict
(`InMemoryStore`). This keeps the project runnable with zero infrastructure,
which suits the scope of this assignment. The store is accessed only through
a small repository-style interface (`save_roadmap`, `get_roadmap`,
`append_chat_turn`, `get_chat_history`), so swapping in Postgres/Redis later
is a localized change to one file, not a rewrite of the services.

---

## RAG Design (chat endpoint)

The assignment calls for a real retrieval pipeline rather than dumping the
whole roadmap into the prompt. Design choices, and why:

1. **Chunking** — each roadmap is decomposed into small, semantically
   coherent chunks: one per task (with its subtasks folded in), one for the
   skill list, and one summary chunk. This keeps retrieval precise instead of
   forcing the LLM to re-read the entire roadmap on every turn.

2. **Embeddings** — **TF-IDF vectors** (scikit-learn), not a hosted embedding
   API. A roadmap is a small document (a few dozen chunks), so a lexical
   vector space is fast, fully local, deterministic, and free — and it avoids
   a second external network dependency, since Grok's public API is not
   guaranteed to expose an embeddings endpoint the way OpenAI's does. This is
   a legitimate, explainable retrieval strategy at this corpus size. If the
   knowledge base were much larger (e.g. a shared corpus across many users,
   or long documents), the component to swap out is exactly this one — for a
   dense embedding model plus a real vector database (pgvector, FAISS,
   Pinecone, etc.). That boundary is intentionally isolated in
   `rag_service.py`.

3. **Vector storage** — a per-roadmap in-memory TF-IDF index, cached after
   first build. Each roadmap is its own isolated knowledge base, so a global
   shared index would add complexity without benefit here.

4. **Retrieval strategy** — cosine similarity, top-K (default 4, configurable
   via `RAG_TOP_K`), with a minimum-similarity floor so irrelevant chunks
   aren't forced into context when a question falls outside the roadmap's
   scope. If nothing clears the floor, the summary chunk is used as a
   fallback so the model still has basic grounding.

5. **Follow-up questions** — the same LLM call that answers the user's
   message is prompted to also propose 2–3 relevant follow-ups, conditioned
   on both the retrieved roadmap context and recent conversation history, so
   they feel like a natural continuation rather than generic prompts.

---

## AI / Prompt Engineering Notes

- All three LLM-backed endpoints use a strict **system instruction** telling
  the model to return one JSON object and nothing else (no markdown fences,
  no commentary), followed by an explicit JSON schema description in the
  prompt itself.
- **Structured output parsing** (`llm_service._extract_json`) is layered:
  try a clean `json.loads`, then strip ```` ```json ```` fences if present,
  then fall back to regex-extracting the outermost `{...}` block. This
  handles the common failure modes of LLMs that "almost" follow JSON-only
  instructions.
- **Malformed-JSON retries** are a separate path from **transport retries**:
  if the LLM responds with unparsable JSON, the next attempt's prompt
  includes the specific parsing error and asks for a corrected response —
  this is a prompt problem, not a network problem, so it's handled
  differently from `tenacity`-based retries on API timeouts/5xxs.
- After parsing, every service does **schema validation** on the resulting
  dict (required keys, type coercion, enum validation) before constructing
  the Pydantic response model. If validation fails even after retries, the
  API returns a `502 LLMGenerationError` rather than a malformed 200.

---

## Product-Thinking Feature: Response Caching + Conversation History

Two lightweight UX/cost improvements beyond the core requirements:

1. **Response caching** (`utils/cache.py`) — `/roadmap` and `/project`
   requests are hashed (all input fields) and cached with a TTL. Identical
   requests within the TTL window skip the LLM call entirely, cutting
   latency and token cost for repeat/testing traffic. (Roadmap generation
   still mints a fresh `roadmap_id` on a cache hit so downstream
   `/project` and `/chat` calls behave normally.)
2. **Conversation history** (`storage/store.py` + `chat_service.py`) — the
   last few turns of a roadmap's chat are persisted and included in every
   new `/chat` prompt, so follow-up questions like "what about the second
   one?" resolve correctly instead of the assistant treating every message
   as a cold start.

---

## Setup Instructions

### Requirements
- Python 3.11+
- A [Grok (xAI) API key](https://x.ai) — the assignment note mentions it has
  a free tier.

### Install & run

```bash
git clone <this-repo>
cd ai-learning-assistant
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# then edit .env and set GROK_API_KEY=<your key>

uvicorn app.main:app --reload
```

The API is now live at `http://127.0.0.1:8000`, with interactive docs at
`http://127.0.0.1:8000/docs`.

### Environment variables

| Variable               | Default                     | Description                                |
|-------------------------|------------------------------|----------------------------------------------|
| `GROK_API_KEY`           | —                            | Your xAI API key (required)                 |
| `GROK_BASE_URL`          | `https://api.x.ai/v1`        | Grok's OpenAI-compatible base URL           |
| `GROK_MODEL`             | `grok-2-latest`               | Model name                                   |
| `LOG_LEVEL`              | `INFO`                        | Logging verbosity                           |
| `CACHE_TTL_SECONDS`      | `3600`                        | TTL for the response cache                  |
| `LLM_MAX_RETRIES`        | `3`                            | Retries for transport + malformed-JSON errors |
| `LLM_TIMEOUT_SECONDS`    | `60`                           | Per-request timeout to Grok                 |
| `RAG_TOP_K`              | `4`                            | Number of chunks retrieved per chat turn    |

### Running tests

```bash
pip install pytest
pytest tests/ -v
```

Tests mock the LLM service entirely (no live API calls / API key needed) and
cover: request validation, success paths for all three endpoints, the
roadmap-not-found 404, and the malformed-LLM-output 502 path.

### Try it manually

```bash
curl -X POST http://127.0.0.1:8000/roadmap \
  -H "Content-Type: application/json" \
  -d '{
    "goal_title": "Backend Developer",
    "experience": "Less than 1 year",
    "known_skills": ["Python", "SQL"],
    "learning_style": "Project Based",
    "weekly_hours": 15
  }'
```

Take the returned `roadmap_id` and use it against `/project` and `/chat`.

---

## Assumptions Made

- "Any LLM" is satisfied with Grok (xAI), accessed via its OpenAI-compatible
  `/chat/completions` endpoint — the assignment explicitly allows any
  provider.
- The assignment's example responses don't include a `goal_title` in the
  `/roadmap` response, but it's included here since `/project`'s
  `roadmap_id`-only flow needs to look it up, and it's useful context for
  clients rendering the roadmap.
- No embeddings endpoint is assumed to be available from Grok, so TF-IDF is
  used for the RAG vector space (justified above) rather than a hosted
  embedding model.
- Authentication is out of scope per the assignment notes ("optional,
  considered a bonus") and was not implemented, to keep the focus on the
  core AI/backend requirements.
- Persistence is in-memory and resets on restart — acceptable for this
  assignment's scope; the storage layer is isolated so it's a small,
  contained change to swap in a real database.

## AI Tools Used

This implementation was built with **Claude** (Anthropic) as a pair-programming
assistant — used for scaffolding the FastAPI project structure, drafting the
RAG chunking/retrieval design, prompt engineering for structured JSON output,
writing the retry/validation logic, and generating the test suite. All code
was reviewed and run/tested locally (`pytest`) before being included.

## Approximate Time Spent

~6-8 hours (architecture + implementation + tests + README).
