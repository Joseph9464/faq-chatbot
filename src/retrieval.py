"""Sparse and vector retrieval, reciprocal rank fusion, and reranking."""

import hashlib
import math
import re
from collections import Counter, OrderedDict, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock
from uuid import NAMESPACE_URL, uuid5

from src.documents import Chunk, DocumentStore

METHODS = ("bm25", "dense", "hybrid", "rerank")
_WORDS = re.compile(r"[^\W_]+")
_VECTOR_BATCH_SIZE = 64
_RRF_CONSTANT = 60
_MAX_CACHED_SCOPES = 8
_MODEL_ARTIFACT_SUFFIXES = {".safetensors", ".bin", ".json", ".txt", ".model", ".vocab", ".spm"}


class RetrievalUnavailable(RuntimeError):
    """The configured vector store or a retrieval model is unavailable."""


def tokenize(text: str) -> list[str]:
    return _WORDS.findall(text.casefold())


def _embedding_identity(model: str) -> str:
    local_path = Path(model)
    if not local_path.is_dir():
        return model
    digest = hashlib.sha256()
    for path in sorted(local_path.rglob("*")):
        if path.suffix not in _MODEL_ARTIFACT_SUFFIXES or not path.is_file():
            continue
        digest.update(path.relative_to(local_path).as_posix().encode())
        digest.update(b"\0")
        with path.open("rb") as artifact:
            digest.update(hashlib.file_digest(artifact, "sha256").digest())
    return f"{model}:{digest.hexdigest()}"


class BM25:
    """BM25 Okapi with positive smoothed IDF and sparse postings."""

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.2, b: float = 0.75) -> None:
        lengths = {}
        postings = defaultdict(list)
        for chunk in chunks:
            frequencies = Counter(tokenize(chunk.text))
            lengths[chunk.id] = sum(frequencies.values())
            for term, frequency in frequencies.items():
                postings[term].append((chunk.id, frequency))
        average_length = sum(lengths.values()) / max(1, len(lengths)) or 1.0
        normalizers = {
            key: k1 * (1 - b + b * length / average_length) for key, length in lengths.items()
        }
        self._weighted_postings = {}
        for term, entries in postings.items():
            document_frequency = len(entries)
            idf = math.log1p((len(lengths) - document_frequency + 0.5) / (document_frequency + 0.5))
            self._weighted_postings[term] = [
                (key, idf * frequency * (k1 + 1) / (frequency + normalizers[key]))
                for key, frequency in entries
            ]

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        scores: dict[str, float] = defaultdict(float)
        for term in dict.fromkeys(tokenize(query)):
            for key, score in self._weighted_postings.get(term, ()):
                scores[key] += score
        return _sorted_scores(scores, k)


def _sorted_scores(scores: dict[str, float], k: int) -> list[tuple[str, float]]:
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]


def reciprocal_rank_fusion(*rankings: list[tuple[str, float]], k: int) -> list[tuple[str, float]]:
    """Fuse ranked lists without assuming their scores use comparable scales."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, (key, _score) in enumerate(ranking, start=1):
            scores[key] += 1 / (_RRF_CONSTANT + rank)
    return _sorted_scores(scores, k)


@dataclass(slots=True)
class _ScopeIndex:
    signature: tuple[tuple[str, str], ...]
    chunks: dict[str, Chunk]
    lexical: BM25 | None = None
    vector_collection: str | None = None
    vector_ids: dict[str, str] = field(default_factory=dict)
    filter_vector_ids: bool = False


class Retriever:
    """Rank chunks in a single workspace or an explicitly supplied corpus."""

    def __init__(
        self,
        store: DocumentStore | None = None,
        *,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2",
        qdrant_url: str | None = None,
        qdrant_path: str | Path | None = None,
        qdrant_api_key: str | None = None,
        model_local_only: bool = False,
        candidate_k: int = 30,
    ) -> None:
        if qdrant_url and qdrant_path:
            raise ValueError("Configure a Qdrant URL or local path, not both.")
        if candidate_k < 1:
            raise ValueError("The candidate count must be positive.")
        self.store = store
        self.embedding_model = embedding_model
        self.reranker_model = reranker_model
        self.qdrant_url = qdrant_url
        self.qdrant_path = qdrant_path
        self.qdrant_api_key = qdrant_api_key
        self.model_local_only = model_local_only
        self.candidate_k = candidate_k
        self._embedding_identity = None
        self._embedder = None
        self._reranker = None
        self._client = None
        self._scopes: OrderedDict[str, _ScopeIndex] = OrderedDict()
        self._lock = RLock()

    def close(self) -> None:
        with self._lock:
            if self._client is not None:
                self._client.close()
                self._client = None
            self._scopes.clear()

    def search(self, workspace: str, query: str, method: str = "hybrid", k: int = 5) -> list[dict]:
        if self.store is None:
            raise ValueError("Workspace search requires a document store.")
        with self._lock:
            return self.rank(
                query, self.store.chunks(workspace), method, k, scope=f"workspace:{workspace}"
            )

    def rank(
        self,
        query: str,
        chunks: Sequence[Chunk],
        method: str = "hybrid",
        k: int = 5,
        *,
        scope: str = "benchmark",
    ) -> list[dict]:
        if method not in METHODS:
            raise ValueError(f"Unknown retrieval method. Choose from {', '.join(METHODS)}.")
        if k < 1:
            raise ValueError("The result count must be positive.")
        if not query.strip() or not chunks:
            return []

        with self._lock:
            index = self._scope(scope, chunks)
            candidate_count = max(k, self.candidate_k) if method in {"hybrid", "rerank"} else k
            lexical = self._lexical(index, query, candidate_count) if method != "dense" else []
            dense = self._dense(scope, index, query, candidate_count) if method != "bm25" else []
            rerank_scores = {}
            if method == "bm25":
                ranking = lexical
            elif method == "dense":
                ranking = dense
            else:
                ranking = reciprocal_rank_fusion(lexical, dense, k=candidate_count)
                if method == "rerank":
                    ranking = self._rerank(index, query, ranking)
                    rerank_scores = dict(ranking)
            dense_scores, lexical_scores = dict(dense), dict(lexical)
            return [
                {
                    **index.chunks[key].as_dict(),
                    "score": score,
                    "dense_score": dense_scores.get(key),
                    "lexical_score": lexical_scores.get(key),
                    "rerank_score": rerank_scores.get(key),
                }
                for key, score in ranking[:k]
            ]

    def _scope(self, scope: str, chunks: Sequence[Chunk]) -> _ScopeIndex:
        signature = tuple((chunk.id, chunk.fingerprint) for chunk in chunks)
        index = self._scopes.get(scope)
        by_id = {chunk.id: chunk for chunk in chunks}
        if len(by_id) != len(chunks):
            raise ValueError("Chunk identifiers must be unique within a search scope.")
        if index is None or index.signature != signature:
            index = _ScopeIndex(signature, by_id)
            self._scopes[scope] = index
        else:
            index.chunks = by_id
        self._scopes.move_to_end(scope)
        if len(self._scopes) > _MAX_CACHED_SCOPES:
            self._scopes.popitem(last=False)
        return index

    @staticmethod
    def _lexical(index: _ScopeIndex, query: str, k: int) -> list[tuple[str, float]]:
        if index.lexical is None:
            index.lexical = BM25(tuple(index.chunks.values()))
        return index.lexical.search(query, k)

    def _load_embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(
                self.embedding_model,
                device="cpu",
                local_files_only=self.model_local_only,
                trust_remote_code=False,
            )
        return self._embedder

    def _qdrant(self):
        if self._client is None:
            from qdrant_client import QdrantClient

            if self.qdrant_url:
                self._client = QdrantClient(
                    url=self.qdrant_url, api_key=self.qdrant_api_key, timeout=15
                )
            elif self.qdrant_path:
                # The retriever serializes calls while API worker threads share this client.
                self._client = QdrantClient(
                    path=str(self.qdrant_path), force_disable_check_same_thread=True
                )
            else:
                self._client = QdrantClient(location=":memory:")
        return self._client

    def _ensure_vector_index(self, scope: str, index: _ScopeIndex) -> None:
        if index.vector_collection is not None:
            return
        from qdrant_client import models

        if self._embedding_identity is None:
            self._embedding_identity = _embedding_identity(self.embedding_model)
        embedder = self._load_embedder()
        client = self._qdrant()
        dimension = getattr(embedder, "get_embedding_dimension", None)
        dimensions = (
            dimension() if dimension is not None else embedder.get_sentence_embedding_dimension()
        )
        if dimensions is None:
            raise RetrievalUnavailable("The embedding model did not report a vector dimension.")
        scope_version = f"enterprise-agentic-ai:v1:{self._embedding_identity}:{dimensions}:{scope}"
        if not scope.startswith("workspace:"):
            corpus_digest = hashlib.sha256(repr(index.signature).encode()).hexdigest()
            scope_version += f":{corpus_digest}"
        collection = "eaip_" + hashlib.sha256(scope_version.encode()).hexdigest()[:32]
        if not client.collection_exists(collection):
            try:
                client.create_collection(
                    collection,
                    vectors_config=models.VectorParams(
                        size=dimensions, distance=models.Distance.COSINE
                    ),
                )
            except Exception:
                if not client.collection_exists(collection):
                    raise
        expected = {
            str(uuid5(NAMESPACE_URL, f"{scope_version}:{chunk.id}:{chunk.fingerprint}")): chunk.id
            for chunk in index.chunks.values()
        }
        existing = self._point_ids(client, collection)
        missing = [key for key in expected if key not in existing]
        for offset in range(0, len(missing), _VECTOR_BATCH_SIZE):
            batch = missing[offset : offset + _VECTOR_BATCH_SIZE]
            texts = [index.chunks[expected[key]].text for key in batch]
            vectors = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            client.upsert(
                collection,
                points=[
                    models.PointStruct(id=key, vector=vector.tolist())
                    for key, vector in zip(batch, vectors, strict=True)
                ],
                wait=True,
            )
        index.vector_collection = collection
        index.vector_ids = expected
        index.filter_vector_ids = bool(self.qdrant_url or existing - expected.keys())

    @staticmethod
    def _point_ids(client, collection: str) -> set[str]:
        existing = set()
        cursor = None
        while True:
            points, cursor = client.scroll(
                collection, limit=256, offset=cursor, with_payload=False, with_vectors=False
            )
            existing.update(str(point.id) for point in points)
            if cursor is None:
                return existing

    def _dense(self, scope: str, index: _ScopeIndex, query: str, k: int) -> list[tuple[str, float]]:
        try:
            self._ensure_vector_index(scope, index)
            vectors = self._load_embedder().encode(
                [query], normalize_embeddings=True, show_progress_bar=False
            )
            query_filter = None
            if index.filter_vector_ids:
                from qdrant_client import models

                query_filter = models.Filter(
                    must=[models.HasIdCondition(has_id=list(index.vector_ids))]
                )
            hits = (
                self._qdrant()
                .query_points(
                    index.vector_collection,
                    query=vectors[0].tolist(),
                    query_filter=query_filter,
                    limit=k,
                    with_payload=False,
                )
                .points
            )
        except Exception as exc:
            index.vector_collection = None
            raise RetrievalUnavailable(
                "Dense retrieval is unavailable. Check the embedding model and Qdrant configuration."
            ) from exc
        scores = {
            index.vector_ids[str(hit.id)]: float(hit.score)
            for hit in hits
            if str(hit.id) in index.vector_ids
        }
        return _sorted_scores(scores, k)

    def _rerank(
        self, index: _ScopeIndex, query: str, ranking: list[tuple[str, float]]
    ) -> list[tuple[str, float]]:
        if not ranking:
            return []
        try:
            if self._reranker is None:
                from sentence_transformers import CrossEncoder

                self._reranker = CrossEncoder(
                    self.reranker_model,
                    device="cpu",
                    local_files_only=self.model_local_only,
                    trust_remote_code=False,
                )
            pairs = [(query, index.chunks[key].text) for key, _score in ranking]
            scores = self._reranker.predict(pairs, show_progress_bar=False)
            ranked_scores = {
                key: float(score) for (key, _), score in zip(ranking, scores, strict=True)
            }
        except Exception as exc:
            raise RetrievalUnavailable(
                "Reranking is unavailable. Check the cross-encoder configuration."
            ) from exc
        return _sorted_scores(ranked_scores, len(ranking))
