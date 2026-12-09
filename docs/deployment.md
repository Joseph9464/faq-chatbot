# Deployment

## Local Docker Compose

Docker with the Compose plugin and enough disk space for the CPU PyTorch wheel and model cache are required.

```sh
docker compose up --build --wait
docker compose ps
curl -fsS http://127.0.0.1:8009/api/health
```

Open `http://127.0.0.1:8009/` for the workspace. The default stack publishes the application on loopback. Set `EAI_HOST_PORT` to choose another host port. Use `docker compose logs -f app qdrant` to follow startup and request errors.

The application stores document metadata, extracted text, and workflow state in its data volume. Qdrant runs as a separate HTTP service on the Compose network with its own volume. The Hugging Face cache has a third volume. `docker compose down` stops the stack and keeps these volumes.

Upload [the sample handbook](../demo/operations-handbook.md) in Document Workspace. Try the BM25 method first, then ask “How soon must a suspected security incident be reported?” in the assistant. The document says to report within 30 minutes. Try “What is the total demo sales revenue by region in 2025?” to inspect the separate human approval and read-only SQL route.

## Retrieval models

BM25 supports an offline extractive demo immediately after installation. Dense, hybrid, and reranked search require model weights. On an installation with approved access to Hugging Face, make the first model downloads into the Compose cache with:

```sh
docker compose run --rm --no-deps app python -c '
import os
from sentence_transformers import CrossEncoder, SentenceTransformer
SentenceTransformer(os.environ["EAI_EMBEDDING_MODEL"], device="cpu")
CrossEncoder(os.environ["EAI_RERANKER_MODEL"], device="cpu")
'
EAI_MODEL_LOCAL_ONLY=true docker compose up -d
```

For standalone model directories, point both model settings at the paths where the application can read them. The repository's local training guide produces a dense model and a reranker under `work/models`. Stage a copy readable by the container's service user. [Local model training guide](local-models.md)

```sh
mkdir -p .runtime/models
cp -R work/models/dense work/models/reranker .runtime/models/
chmod -R a+rX .runtime/models
```

Create a file named `compose.models.yaml` to mount those copies in Compose:

```yaml
services:
  app:
    environment:
      EAI_MODEL_LOCAL_ONLY: "true"
      EAI_EMBEDDING_MODEL: /opt/eai-models/dense
      EAI_RERANKER_MODEL: /opt/eai-models/reranker
    volumes:
      - ./.runtime/models:/opt/eai-models:ro
```

```sh
docker compose -f compose.yaml -f compose.models.yaml up --build --wait
```

## Optional on-device generation

The extractive mode requires no language-model service or paid key. For generative mode, the additional Compose profile runs Ollama on the same host. Pulling a model requires network access to the Ollama model registry. The selected model may require additional RAM and compute.

```sh
export EAI_OLLAMA_URL=http://ollama:11434
export EAI_OLLAMA_MODEL=qwen2.5:1.5b
docker compose --profile generative up --build -d
docker compose exec ollama ollama pull qwen2.5:1.5b
```

Select **Generative** in the assistant after the model pull. The workflow reports the mode used for each answer.

## Single-container hosting

The Dockerfile also supports a single-container deployment using embedded Qdrant and SQLite. A Hugging Face Docker Space on its free CPU tier is a candidate for a low-traffic demonstration. Check the current resource limits, build policy, and sleep behavior when selecting a host. Set the Space metadata fields `sdk: docker` and `app_port: 7860`. Set `PORT=7860` and `EAI_ALLOWED_HOSTS` to the Space's hostname plus `127.0.0.1` for the container health check. Set `EAI_API_TOKEN` as a secret. Leave `EAI_QDRANT_URL` unset for embedded Qdrant. Use one Uvicorn process and a writable `EAI_DATA_DIR`. With ephemeral storage, a rebuild or restart can remove uploaded documents and cached weights. [Hugging Face Docker Spaces](https://huggingface.co/docs/hub/spaces-sdks-docker)

Use the platform's HTTPS ingress, choose a random access token with at least 24 ASCII characters, and upload the fictional demonstration material. Set `EAI_WORKSPACE_TOKENS` for explicitly provisioned workspaces. In Compose, `EAI_QDRANT_API_KEY` sets the same credential for the app and Qdrant when supplied. Supply secrets through the process environment or host's secret store and keep Docker volumes private.
