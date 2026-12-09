"""FastAPI entry point for document intelligence and controlled agent execution."""

import hashlib
import json
import logging
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal
from urllib.parse import urlsplit
from uuid import UUID, uuid4

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError, ResponseValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.types import ASGIApp, Receive, Scope, Send

from src.documents import DocumentStore
from src.retrieval import RetrievalUnavailable, Retriever
from src.runs import RunLedger
from src.settings import Settings
from src.sql_analysis import DemoSQL
from src.workflow import Workflow

VERSION = "0.1.0"
WEB = Path(__file__).with_name("web")
logger = logging.getLogger("uvicorn.error.enterprise_ai.api")

Method = Literal["bm25", "dense", "hybrid", "rerank"]
Mode = Literal["extractive", "generative"]
Route = Literal["auto", "documents", "sql"]
Query = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchInput(Input):
    query: Query
    method: Method = "bm25"
    k: int = Field(default=5, ge=1, le=50)


class QuestionInput(Input):
    question: Query
    mode: Mode = "extractive"
    method: Method = "bm25"
    route: Route = "auto"


class ApprovalInput(Input):
    approve: bool = Field(strict=True)


class Document(BaseModel):
    id: str
    filename: str
    media_type: str
    size_bytes: int
    checksum: str
    chunk_count: int
    created_at: str


class DocumentList(BaseModel):
    documents: list[Document]


class IngestionResult(BaseModel):
    document: Document


class ChunkResult(BaseModel):
    id: str
    document_id: str
    filename: str
    locator: dict
    text: str


class SearchHit(ChunkResult):
    score: float


class SearchResult(BaseModel):
    method: Method
    hits: list[SearchHit]


class ChunkList(BaseModel):
    chunks: list[ChunkResult]


class TraceEntry(BaseModel):
    agent: str
    status: str
    duration_ms: float


class RunResult(BaseModel):
    run_id: UUID
    status: str
    route: Literal["documents", "sql"]
    mode: Literal["extractive", "generative", "structured"]
    requested_mode: Mode | None = None
    answer: str = ""
    citations: list[dict] = Field(default_factory=list)
    trace: list[TraceEntry] = Field(default_factory=list)
    approval_required: bool = False
    approval_summary: str | None = None
    sql: dict | None = None
    message: str | None = None
    model: str | None = None


class Metrics:
    def __init__(self) -> None:
        self.started = time.monotonic()
        self.lock = Lock()
        self.requests = 0
        self.errors = 0
        self.total_latency_ms = 0.0

    def observe(self, status: int, elapsed: float) -> None:
        with self.lock:
            self.requests += 1
            self.errors += int(status >= 400)
            self.total_latency_ms += elapsed

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "uptime_seconds": int(time.monotonic() - self.started),
                "request_count": self.requests,
                "error_count": self.errors,
                "mean_latency_ms": round(self.total_latency_ms / max(self.requests, 1), 2),
            }


class APIGuard:
    """Authenticate before parsing and bound even streamed request bodies."""

    def __init__(self, app: ASGIApp, settings: Settings, metrics: Metrics):
        self.app = app
        self.upload_limit = settings.max_upload_bytes + 64 * 1024
        self.metrics = metrics
        self.digests = {
            workspace: self._hash(token) for workspace, token in settings.workspace_tokens.items()
        }

    @staticmethod
    def _hash(value: str) -> bytes:
        return hashlib.sha256(value.encode()).digest()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope["path"]
        root_path = scope.get("root_path", "").rstrip("/")
        if root_path and path.startswith(root_path + "/"):
            path = path[len(root_path) :]
        if not path.startswith("/api/"):
            await self.app(scope, receive, send)
            return
        request = Request(scope)
        error = self._authorize(request) if path != "/api/health" else None
        limit = self.upload_limit if path == "/api/documents" else 32 * 1024
        try:
            length = int(request.headers.get("content-length", "0"))
        except ValueError:
            length = -1
        if error is None and (length < 0 or length > limit):
            error = (413, "Request body exceeds the allowed size.")
        received = 0
        status = 500
        request_id = str(uuid4())
        started = time.monotonic()

        async def limited_receive():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > limit:
                raise HTTPException(413, "Request body exceeds the allowed size.")
            return message

        async def measured_send(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                message["headers"].extend(
                    [
                        (b"x-request-id", request_id.encode()),
                        (b"cache-control", b"no-store"),
                        (b"x-content-type-options", b"nosniff"),
                    ]
                )
            await send(message)

        try:
            if error is not None:
                code, detail = error
                headers = {"WWW-Authenticate": "Bearer"} if code == 401 else None
                await JSONResponse({"detail": detail}, code, headers)(scope, receive, measured_send)
            else:
                await self.app(scope, limited_receive, measured_send)
        finally:
            elapsed = (time.monotonic() - started) * 1000
            self.metrics.observe(status, elapsed)
            logger.info(
                "request method=%s route=%s status=%s duration_ms=%.2f request_id=%s",
                request.method,
                getattr(scope.get("route"), "path", "unmatched"),
                status,
                elapsed,
                request_id,
            )

    def _authorize(self, request: Request) -> tuple[int, str] | None:
        origin = request.headers.get("origin")
        if origin and request.method not in {"GET", "HEAD", "OPTIONS"}:
            try:
                parsed_origin = urlsplit(origin)
                allowed = (
                    parsed_origin.scheme in {"http", "https"}
                    and parsed_origin.netloc.lower() == request.headers["host"].lower()
                )
            except (KeyError, ValueError):
                allowed = False
            if not allowed:
                return 403, "Cross-origin actions are disabled."
        workspace = request.headers.get("x-workspace", "demo")
        if self.digests:
            scheme, _, credential = request.headers.get("authorization", "").partition(" ")
            expected = self.digests.get(workspace, b"\0" * 32)
            matches = secrets.compare_digest(expected, self._hash(credential))
            if scheme.lower() != "bearer" or not matches or workspace not in self.digests:
                return 401, "A valid workspace bearer token is required."
        elif workspace != "demo":
            return 404, "Workspace not found."
        request.state.workspace = workspace
        return None


def _wire_result(run_id: str, result: dict) -> dict:
    return {
        "run_id": run_id,
        **result,
        "approval_required": result["status"] == "approval_required",
    }


def create_app(settings: Settings | None = None) -> FastAPI:
    config = settings or Settings.from_env()
    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        config.data_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        store = DocumentStore(
            config.data_dir / "documents.sqlite3",
            max_upload_bytes=config.max_upload_bytes,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )
        retriever = Retriever(
            store,
            embedding_model=config.embedding_model,
            reranker_model=config.reranker_model,
            qdrant_url=config.qdrant_url,
            qdrant_path=None if config.qdrant_url else config.data_dir / "qdrant",
            qdrant_api_key=config.qdrant_api_key,
            model_local_only=config.model_local_only,
            candidate_k=config.candidate_k,
        )
        try:
            app.state.store = store
            app.state.retriever = retriever
            app.state.workflow = Workflow(
                retriever,
                DemoSQL(config.data_dir / "demo-analytics.sqlite3"),
                ollama_url=config.ollama_url,
                ollama_model=config.ollama_model,
            )
            app.state.runs = RunLedger(
                config.data_dir / "runs.sqlite3", config.approval_ttl_seconds
            )
            yield
        finally:
            retriever.close()
            store.close()

    app = FastAPI(
        title="Enterprise Agentic AI Platform",
        version=VERSION,
        description="Workspace-scoped document retrieval, grounded answers, and approved analytics.",
        lifespan=lifespan,
    )
    app.add_middleware(APIGuard, settings=config, metrics=metrics)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(config.allowed_hosts))
    bearer = HTTPBearer(
        auto_error=False,
        description="Required when workspace authentication is configured. Select the workspace using X-Workspace.",
    )
    secured = [Depends(bearer)]
    mode = "extractive + generative" if config.ollama_model else "extractive"
    vector_store = "server" if config.qdrant_url else "embedded"

    @app.exception_handler(RequestValidationError)
    async def invalid_input(_request: Request, error: RequestValidationError):
        return JSONResponse(
            {
                "detail": [
                    {"loc": item["loc"], "msg": item["msg"], "type": item["type"]}
                    for item in error.errors()
                ]
            },
            status_code=422,
        )

    @app.exception_handler(ResponseValidationError)
    async def invalid_output(_request: Request, _error: ResponseValidationError):
        logger.error("response did not match the API schema")
        return JSONResponse({"detail": "The request could not be completed."}, status_code=500)

    @app.get("/api/health", tags=["System"])
    def health():
        """Report process readiness and the authentication configuration."""
        return {"status": "ok", "version": VERSION, "auth_required": bool(config.workspace_tokens)}

    @app.get("/api/overview", dependencies=secured, tags=["System"])
    def overview(request: Request):
        workspace = request.state.workspace
        docs = request.app.state.store.documents(workspace)
        runs, pending = request.app.state.runs.counts(workspace)
        return {
            "workspace": workspace,
            "documents": len(docs),
            "chunks": sum(doc["chunk_count"] for doc in docs),
            "runs": runs,
            "pending_approvals": pending,
            "uptime_seconds": metrics.snapshot()["uptime_seconds"],
            "mode": mode,
            "vector_store": vector_store,
            "generation_available": bool(config.ollama_model),
        }

    @app.get("/api/monitoring", dependencies=secured, tags=["System"])
    def monitoring():
        return {
            "status": "ok",
            "version": VERSION,
            "vector_store": vector_store,
            "generation_available": bool(config.ollama_model),
            **metrics.snapshot(),
        }

    @app.get(
        "/api/documents", dependencies=secured, response_model=DocumentList, tags=["Documents"]
    )
    def list_documents(request: Request):
        return {"documents": request.app.state.store.documents(request.state.workspace)}

    @app.post(
        "/api/documents",
        dependencies=secured,
        response_model=IngestionResult,
        tags=["Documents"],
    )
    def ingest(request: Request, file: Annotated[UploadFile, File()]):
        """Ingest one PDF, UTF-8 text file, CSV, or Markdown document."""
        data = file.file.read(config.max_upload_bytes + 1)
        if len(data) > config.max_upload_bytes:
            raise HTTPException(413, "File exceeds the upload limit.")
        try:
            document = request.app.state.store.ingest(
                request.state.workspace, file.filename or "", data
            )
        except ValueError as error:
            raise HTTPException(422, str(error)) from None
        return {"document": document}

    @app.get(
        "/api/documents/{document_id}/chunks",
        dependencies=secured,
        response_model=ChunkList,
        tags=["Documents"],
    )
    def list_chunks(request: Request, document_id: str):
        store = request.app.state.store
        chunks = [
            chunk.as_dict()
            for chunk in store.chunks(request.state.workspace, document_id=document_id)
        ]
        if not chunks:
            raise HTTPException(404, "Document not found.")
        return {"chunks": chunks}

    @app.post("/api/search", dependencies=secured, response_model=SearchResult, tags=["Documents"])
    def search(request: Request, payload: SearchInput):
        """Rank source passages using the selected retrieval strategy."""
        try:
            hits = request.app.state.retriever.search(
                request.state.workspace, payload.query, payload.method, payload.k
            )
        except RetrievalUnavailable:
            raise HTTPException(503, "This retrieval method is currently unavailable.") from None
        return {"method": payload.method, "hits": hits}

    @app.post(
        "/api/qa",
        dependencies=secured,
        response_model=RunResult,
        response_model_exclude_none=True,
        tags=["Agents"],
    )
    @app.post(
        "/api/agents/run",
        dependencies=secured,
        response_model=RunResult,
        response_model_exclude_none=True,
        tags=["Agents"],
    )
    def run_agent(request: Request, payload: QuestionInput):
        """Run the bounded graph. SQL waits for a separate approval request."""
        workspace = request.state.workspace
        arguments = payload.model_dump()
        result = request.app.state.workflow.run(workspace, **arguments)
        run_id = request.app.state.runs.save(workspace, result, arguments)
        return _wire_result(run_id, result)

    @app.get("/api/agents", dependencies=secured, tags=["Agents"])
    def agent_runs(request: Request):
        return {"runs": request.app.state.runs.list(request.state.workspace)}

    @app.post(
        "/api/agents/{run_id}/approval",
        dependencies=secured,
        response_model=RunResult,
        response_model_exclude_none=True,
        tags=["Agents"],
    )
    def approve(request: Request, run_id: UUID, payload: ApprovalInput):
        """Approve or deny the stored analysis once, within its original workspace."""
        state = request.app.state
        workspace = request.state.workspace
        identifier = str(run_id)
        status, details = state.runs.claim(workspace, identifier, payload.approve)
        if status == "missing":
            raise HTTPException(404, "Run not found.")
        if status == "conflict":
            raise HTTPException(409, "This run is no longer awaiting approval.")
        if status == "denied":
            return _wire_result(
                identifier,
                {
                    "status": "denied",
                    "route": details["route"],
                    "mode": details["mode"],
                    "message": "The human operator denied this action.",
                    "trace": details["trace"],
                },
            )
        try:
            result = state.workflow.run(workspace, approved=True, **details["arguments"])
        except Exception:
            logger.error("approved run failed run_id=%s", identifier)
            result = {
                "status": "failed",
                "route": details["route"],
                "mode": details["mode"],
                "trace": [],
                "message": "The approved action could not be completed.",
            }
        result["trace"] = [*details["trace"], *result["trace"]]
        state.runs.finish(workspace, identifier, result)
        return _wire_result(identifier, result)

    @app.get("/api/evaluation", dependencies=secured, tags=["Evaluation"])
    def evaluation():
        """Return the committed benchmark summary when an experiment is available."""
        summary = config.evaluation_dir / "summary.json"
        if not summary.is_file():
            raise HTTPException(404, "A measured benchmark is not available.")
        return json.loads(summary.read_text(encoding="utf-8"))

    @app.get("/api/evaluation/figures/{filename}", dependencies=secured, tags=["Evaluation"])
    def evaluation_figure(filename: str):
        if Path(filename).name != filename or not filename.endswith(".png"):
            raise HTTPException(404, "Figure not found.")
        for directory in (config.evaluation_dir / "figures", config.evaluation_dir):
            figure = directory / filename
            if figure.is_file() and not figure.is_symlink():
                return FileResponse(figure, media_type="image/png")
        raise HTTPException(404, "Figure not found.")

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(
            WEB / "index.html",
            headers={
                "Content-Security-Policy": (
                    "default-src 'self'; img-src 'self' blob: data:; style-src 'self'; "
                    "base-uri 'none'; form-action 'self'; object-src 'none'; frame-ancestors 'none'"
                ),
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
            },
        )

    app.mount("/assets", StaticFiles(directory=WEB), name="assets")
    return app


app = create_app()
