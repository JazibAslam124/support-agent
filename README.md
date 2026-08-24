# Support Agent (LangGraph)

A supervisor-style multi-agent support system: classifies incoming
customer messages, routes to a tool-using specialist agent, escalates
to a human fallback on ambiguity or repeated failure, and requires
human approval before processing a refund.

Uses **Groq** for LLM inference (free API key, no credit card required).

## Architecture

```
START -> classify -> [billing_agent | technical_agent | refund_agent | fallback]
                            |               |               |
                       (retry/fallback) (retry/fallback)  interrupt()
                            |               |               |
                           END             END             END
```

- **classify** -- LLM call, one-word classification
- **billing_agent / technical_agent** -- tool-using specialists (see `tools.py`)
- **refund_agent** -- pauses via `interrupt()` for human approval
- **fallback** -- reached on ambiguous classification or repeated tool/LLM failure
- **error_count** in state drives the retry-vs-escalate decision after each specialist

## Setup

### Get a free Groq API key
1. Go to https://console.groq.com
2. Sign up (free, no credit card)
3. Copy your API key

### Install dependencies

```bash
pip install -r requirements.txt
```

### Configure

```bash
cp .env.example .env
```

Edit `.env` and paste your Groq API key:
```
GROQ_API_KEY=your_key_here
```

That's it. No credit card, no Anthropic subscription.

Postgres is optional. Without `DATABASE_URL` set, the graph uses
`InMemorySaver` (fine for local dev, state lost on restart). Set
`DATABASE_URL` to a real Postgres connection string to persist
conversations across restarts.

## Run it -- three ways (plus Docker)

### 1. Streamlit UI (recommended for demos)

```bash
streamlit run support_agent/app.py
```

Opens a browser window with a chat interface. Try:
- *"My app keeps crashing"* → routes to technical agent, calls look_up_order tool
- *"I want a refund"* → routes to refund agent, pauses for approval, shows buttons

### 2. CLI (terminal-based)

```bash
python -m support_agent.main
```

Prompts you in the terminal for messages. Same routing logic as Streamlit,
but with terminal `input()` instead of buttons.

### 3. HTTP API

```bash
uvicorn support_agent.api:app --reload
```

Exposes `/chat` and `/approve` endpoints. Use curl:

```bash
curl -X POST localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"customer_id": "demo-customer-1", "message": "I want a refund"}'

# -> {"status": "pending_approval", "detail": {...}}

curl -X POST localhost:8000/approve \
  -H "Content-Type: application/json" \
  -d '{"customer_id": "demo-customer-1", "decision": "approve"}'
```

### 4. Docker (containerized)

Runs the Streamlit app inside an isolated container -- same behavior as
running it directly, but with the entire Python environment and every
dependency baked into the image, so it runs identically on any machine
with Docker installed.

```bash
docker build -t support-agent .
docker run -p 8501:8501 --env-file .env support-agent
```

Then open `http://localhost:8501`. `--env-file .env` passes your
`GROQ_API_KEY` into the container as an environment variable -- secrets
are never baked into the image itself, since `.env` is excluded via
`.dockerignore`.

## Tests

```bash
pytest tests/ -v
```

10-case eval suite for the classifier. Requires `GROQ_API_KEY` to be set
since these are real LLM calls, not mocks.

## Project structure

| File | Purpose |
|------|---------|
| `state.py` | Shared memory schema (messages, customer_id, issue_type, resolution, etc.) |
| `db.py` | SQLite database setup, schema, seeding, and query functions |
| `tools.py` | Tools the agents can call: look_up_order, check_account_status (query db.py) |
| `nodes.py` | Six nodes: classify, billing_agent, technical_agent, refund_agent, fallback, routing logic |
| `graph.py` | Graph assembly: nodes + edges + checkpointer |
| `main.py` | CLI entry point |
| `api.py` | FastAPI HTTP wrapper |
| `app.py` | Streamlit UI |
| `tests/test_classification.py` | Eval suite |
| `Dockerfile` | Container image definition -- Python base image, dependencies, Streamlit entrypoint |
| `.dockerignore` | Excludes venv, .env, .git, and other non-essential files from the image |

## Design notes

- **Classification** uses a Pydantic schema (`IssueClassification`, with
  `Literal["billing", "technical", "refund"]`) via
  `llm.with_structured_output(...)`, constraining the model's output at
  the schema level rather than parsing free text.
- **Tool calls** are given the real `customer_id` explicitly in the system
  prompt, rather than relying on the model to infer it from conversation
  context.
- **Retry logic**: `route_after_specialist` distinguishes three outcomes
  after a specialist agent runs -- done, retry the same node, or escalate
  to `fallback` -- based on `error_count` in state.
- **Data layer**: `tools.py` queries a real SQLite database (`db.py`) --
  actual schema, actual `SELECT` queries, three seeded customers. No
  external server required; the database file is created and seeded
  automatically on first import and is git-ignored.

## Roadmap

- Turn on LangSmith tracing (keys in `.env.example`) to get full execution
  traces, including the pause/resume cycle on refund approvals.
- Auth on the FastAPI endpoints.
- Postgres-backed checkpointing for multi-instance deployments.