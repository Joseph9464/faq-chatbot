import numpy as np
import pytest

from src.documents import Chunk, DocumentStore
from src.retrieval import BM25, RetrievalUnavailable, Retriever, reciprocal_rank_fusion


def _chunk(key: str, text: str) -> Chunk:
    return Chunk(key, key, key + ".txt", {"type": "lines", "start": 1, "end": 1}, text)


class _TestEmbedder:
    """Fixed vectors make Qdrant integration assertions independent of ML downloads."""

    def __init__(self) -> None:
        self.batches = []

    def get_sentence_embedding_dimension(self) -> int:
        return 2

    def encode(self, texts, **_kwargs):
        self.batches.append(list(texts))
        return np.array([[1.0, 0.0] if "latency" in text else [0.0, 1.0] for text in texts])


class _TestReranker:
    def predict(self, pairs, **_kwargs):
        return [1.0 if "support" in text else 0.0 for _query, text in pairs]


def test_bm25_returns_only_matching_chunks_and_keeps_frequent_query_terms_positive():
    bm25 = BM25(
        [
            _chunk("a", "latency network"),
            _chunk("b", "latency latency"),
            _chunk("c", "monitor network"),
        ]
    )
    results = bm25.search("latency", 10)
    assert [key for key, _score in results] == ["b", "a"]
    assert all(score > 0 for _key, score in results)
    assert bm25.search("unknown", 10) == []


def test_rrf_combines_ranking_positions_and_ignores_score_scales():
    fused = reciprocal_rank_fusion([("a", 100), ("b", 10)], [("c", 0.1), ("b", -2)], k=3)
    assert fused == [("b", 2 / 62), ("a", 1 / 61), ("c", 1 / 61)]


def test_qdrant_local_dense_hybrid_and_rerank_keep_source_metadata(tmp_path):
    store = DocumentStore(tmp_path / "documents.sqlite")
    first = store.ingest("team-a", "metrics.txt", b"latency is measured at the gateway")
    second = store.ingest("team-a", "policy.md", b"support is available Monday")
    store.ingest("team-b", "private.txt", b"latency for team-b")
    qdrant_path = tmp_path / "qdrant"
    retriever = Retriever(store, qdrant_path=qdrant_path, candidate_k=4)
    encoder = _TestEmbedder()
    retriever._embedder = encoder
    retriever._reranker = _TestReranker()

    dense = retriever.search("team-a", "latency", "dense")
    assert dense[0]["document_id"] == first["id"]
    assert dense[0]["dense_score"] == 1.0
    assert dense[0]["locator"]["start"] == 1
    assert {hit["document_id"] for hit in dense} == {first["id"], second["id"]}
    hybrid = retriever.search("team-a", "latency", "hybrid")
    assert hybrid[0]["document_id"] == first["id"]
    assert hybrid[0]["lexical_score"] > 0
    ranked = retriever.search("team-a", "latency", "rerank")
    assert ranked[0]["document_id"] == second["id"]
    assert ranked[0]["rerank_score"] == 1.0
    assert len(encoder.batches) == 4
    retriever.close()

    third = store.ingest("team-a", "fallback.txt", b"use regional monitors")
    reopened = Retriever(store, qdrant_path=qdrant_path)
    reopened._embedder = _TestEmbedder()
    results = reopened.search("team-a", "latency", "dense")
    assert {hit["document_id"] for hit in results} == {first["id"], second["id"], third["id"]}
    assert reopened._embedder.batches == [["use regional monitors"], ["latency"]]
    reopened.close()
    store.close()


def test_vector_failure_does_not_make_bm25_unavailable(monkeypatch):
    retriever = Retriever()
    chunks = [_chunk("a", "latency is forty milliseconds")]

    def unavailable():
        raise OSError("internal model storage unavailable")

    monkeypatch.setattr(retriever, "_load_embedder", unavailable)
    with pytest.raises(RetrievalUnavailable, match="Dense retrieval is unavailable"):
        retriever.rank("latency", chunks, "hybrid")
    assert retriever.rank("latency", chunks, "bm25")[0]["id"] == "a"


def test_replacing_local_model_artifacts_rebuilds_persisted_vectors(tmp_path):
    model_path = tmp_path / "model"
    model_path.mkdir()
    model_artifact = model_path / "model.safetensors"
    model_artifact.write_bytes(b"first checkpoint")
    qdrant_path = tmp_path / "qdrant"
    chunks = [_chunk("a", "latency records")]

    original = Retriever(embedding_model=str(model_path), qdrant_path=qdrant_path)
    original._embedder = _TestEmbedder()
    original.rank("latency", chunks, "dense")
    original.close()

    model_artifact.write_bytes(b"second checkpoint")
    updated = Retriever(embedding_model=str(model_path), qdrant_path=qdrant_path)
    updated._embedder = _TestEmbedder()
    updated.rank("latency", chunks, "dense")
    assert updated._embedder.batches == [["latency records"], ["latency"]]
    updated.close()


def test_empty_scope_does_not_load_models_and_bad_inputs_are_rejected():
    retriever = Retriever()
    assert retriever.rank("query", [], "rerank") == []
    assert retriever._embedder is None
    with pytest.raises(ValueError, match="Unknown retrieval method"):
        retriever.rank("query", [], "other")
    with pytest.raises(ValueError, match="identifiers must be unique"):
        retriever.rank("query", [_chunk("a", "query"), _chunk("a", "different query")], "bm25")
