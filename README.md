# Enterprise Agentic AI Platform

**Document intelligence, cited answers, and approved analytics for a shared knowledge workspace.**

An operations team can upload policies and handbooks, locate the passage behind a decision, and request a read-only analysis of a separate synthetic sales database. The application records which workflow steps ran and whether a human approved the SQL action. It runs locally on CPU without a paid API key.

## Live demonstration

[Open the public Streamlit demo](https://joseph-enterprise-ai.streamlit.app/). It runs the original BM25 retrieval and LangGraph workflow over the fictional operations handbook, with source citations, abstention and benchmark results. This lightweight read-only deployment does not enable uploads, dense retrieval, SQL execution or LLM generation. The [deployment source](https://github.com/Joseph9464/faq-chatbot/tree/render-demo/streamlit_demo) is maintained separately from the full local platform.

## Run locally

Use Python 3.11 or 3.12. The commands below target Bash on Linux. On another operating system, use the CPU PyTorch wheel supported by your platform.

```bash
git clone https://github.com/Joseph9464/faq-chatbot.git
cd faq-chatbot
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.8.0'
python -m pip install -e '.[dev]'
uvicorn src.api:app --host 127.0.0.1 --port 8009
```

Open [the workspace](http://127.0.0.1:8009/) or [the API documentation](http://127.0.0.1:8009/docs). In **Document Workspace**, upload [the fictional operations handbook](demo/operations-handbook.md). In **AI Assistant**, ask “How soon must a suspected security incident be reported?” Open its citation to inspect the exact passage and position. Ask “What was total revenue by region in 2025?” to inspect and approve the isolated SQL action.

The initial application uses BM25 and exact excerpts. Dense search, hybrid search, and reranking load CPU models on demand. The default pretrained identifiers are `sentence-transformers/all-MiniLM-L6-v2` and `cross-encoder/ms-marco-MiniLM-L6-v2`. For locally trained weights and an offline run after download, use the [local model guide](docs/local-models.md).

```bash
python -m scripts.train_local_models
EAI_EMBEDDING_MODEL=work/models/dense \
EAI_RERANKER_MODEL=work/models/reranker \
EAI_MODEL_LOCAL_ONLY=true \
uvicorn src.api:app --host 127.0.0.1 --port 8009
```

Docker Compose runs FastAPI alongside a persistent Qdrant service. The [deployment guide](docs/deployment.md) covers the optional local Ollama profile, a single-container configuration for free CPU hosting, access tokens, and persistent volumes.

```bash
docker compose up --build -d
curl -fsS http://127.0.0.1:8009/api/health
```

## Architecture

```mermaid
flowchart LR
    UI[Workspace UI] --> API[FastAPI and workspace access]
    Upload[PDF, TXT, CSV, Markdown] --> API
    API --> Parse[Extract, clean, and chunk]
    Parse --> Metadata[(SQLite documents and spans)]
    API --> Router[Query Router]
    Router --> Retrieve[Document Retrieval Agent]
    Metadata --> Retrieve
    Retrieve <--> Qdrant[(Qdrant vectors)]
    Retrieve --> Synthesis[Reasoning and Synthesis Agent]
    Synthesis -. optional .-> Ollama[Local Ollama]
    Synthesis --> Verify[Answer Verification Agent]
    Router --> Approval[Human approval ledger]
    Approval --> SQL[SQL Analysis Agent]
    SQL --> Data[(Read-only synthetic SQLite)]
    SQL --> Verify
    Verify --> UI
    API --> Ledger[(Workflow trace ledger)]
    Experiment[SQuAD experiment artifacts] --> API
```

Retrieval supports BM25, normalized Sentence Transformer vectors in Qdrant, Reciprocal Rank Fusion, and a cross-encoder. Each citation identifies its source file, cleaned page, line or row range, chunk, and quote offsets. A bounded LangGraph workflow routes requests, selects evidence, optionally generates with local Ollama, then verifies citation provenance. SQL uses a separate database and an explicit, one-time approval for a constrained analytical intent. See the [technical notes](docs/architecture.md) for algorithm choices and operational boundaries.

## API examples

The default loopback workspace uses the `demo` scope. Authenticated deployments send `Authorization: Bearer <workspace-token>` and select a configured scope with `X-Workspace`.

```bash
curl -fsS -F 'file=@demo/operations-handbook.md' \
  http://127.0.0.1:8009/api/documents

curl -fsS http://127.0.0.1:8009/api/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"incident reporting window","method":"bm25","k":5}'

curl -fsS http://127.0.0.1:8009/api/qa \
  -H 'Content-Type: application/json' \
  -d '{"question":"How soon must a suspected security incident be reported?","mode":"extractive"}'

curl -fsS http://127.0.0.1:8009/api/agents/run \
  -H 'Content-Type: application/json' \
  -d '{"question":"What was total revenue by region in 2025?","route":"sql"}'

# Use the run_id returned by the preceding command.
curl -fsS http://127.0.0.1:8009/api/agents/RUN_ID/approval \
  -H 'Content-Type: application/json' \
  -d '{"approve":true}'

curl -fsS http://127.0.0.1:8009/api/evaluation
```

## Scientific evaluation

The benchmark uses a documented SQuAD 2.0 sample. It indexes 607 paragraphs from 16 held-out Wikipedia articles and evaluates 108 queries, including 48 answerable questions, 48 SQuAD unanswerable questions, and 12 fictional out-of-scope questions. Model fitting, threshold tuning, and test evaluation use disjoint articles. The [benchmark protocol](docs/benchmark.md) defines the split, metrics, and limits of automatic citation and answer scoring.

| Retrieval | Recall@5 | MRR@5 | nDCG@5 | Citation accuracy | p95 latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 93.75% | 0.859 | 0.880 | 35.62% | 1.31 ms |
| Dense | 43.75% | 0.301 | 0.335 | 25.45% | 5.48 ms |
| Hybrid | 91.67% | 0.672 | 0.733 | 35.21% | 6.10 ms |
| Hybrid with reranking | 25.00% | 0.136 | 0.165 | 16.36% | 25.73 ms |

BM25 ranked the gold paragraphs highest with these compact CPU-trained models. The reranker substantially lowered retrieval quality on the held-out sample. The answer selector returned complete sentences and scored zero answerable exact matches against SQuAD's short spans. All emitted answers preserved their source quotes. The best answerable token F1 was 0.126, and citation accuracy peaked at 35.62%. Every method abstained on the 12 fictional queries. The SQuAD unanswerable subset exposed substantially weaker abstention.

```bash
python -m scripts.train_local_models
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 \
  python -m scripts.benchmark \
  --embedding-model work/models/dense \
  --reranker-model work/models/reranker \
  --local-models-only --threads 2
```

The runner produces [aggregate JSON](evaluation/summary.json), [per-query CSV](evaluation/per_query.csv), and an [automatically generated figure](evaluation/benchmark.png). The summaries include dataset and model fingerprints, the threshold selection grid, software versions, and warm per-query timings.

## Application screens

![Overview with document, workflow, and evaluation data](docs/screenshots/overview.png)

[Assistant and citation](docs/screenshots/assistant.png) · [Evaluation dashboard](docs/screenshots/evaluation.png)

## Security and operational limits

- Keep tokenless access on loopback. Provision unique tokens per workspace and use HTTPS when exposing the service. Document metadata, sources, retrieval indexes, and agent run records are workspace-scoped.
- Documents and user questions are untrusted. The workflow filters common injection patterns, gives the optional generator bounded evidence with no tools or redirects, and rechecks quotes against server-side offsets. A verified quote can still support an incorrect interpretation, so review important answers against the source.
- SQL uses parameterized, allowlisted templates, SQLite read-only and authorization controls, and a synthetic database. Expiring one-time approvals are bound to the workspace and saved request. Approval authority belongs to the authenticated workspace.
- The system targets a small CPU deployment with one application worker. Text and indexes are stored on disk. OCR, enterprise SSO, per-document permissions, centralized telemetry, and semantic verification of generated claims are outside the current implementation.
- The legacy FAQ CLI is still available through `python -m src.main`. It retains the original TF-IDF matching and its FAQ dataset.

```bash
python -m pytest
python -m ruff check .
docker compose config --quiet
```
