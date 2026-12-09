import json

import pytest

from scripts.benchmark import Question, answer_scores, measure, training_identity


def test_answer_scores_normalize_and_use_best_alias():
    assert answer_scores("The Thames.", ("a river", "Thames")) == (1, 1)
    assert answer_scores("Thames river", ("Thames",)) == (0, 2 / 3)
    assert answer_scores("", ()) == (1, 1)


def test_quote_integrity_and_citation_accuracy_measure_different_properties():
    question = Question("q", "Where did she go?", "answerable", "gold", ("Rome",))
    hits = [{"id": "gold", "text": "She visited Rome. She left by train."}]
    cite = {"id": "gold", "quote_start": 18, "quote_end": 36, "quote": "She left by train."}
    result = {"status": "completed", "answer": cite["quote"], "citations": [cite]}
    measured = measure(question, hits, result, k=5, latency_ms=1)
    assert measured["recall_at_k"] == 1
    assert measured["precision_at_k"] == 0.2
    assert measured["faithful"]
    assert measured["citation_count"] == 1
    assert measured["correct_citations"] == 0


def test_unanswerable_questions_are_excluded_from_rank_metrics():
    question = Question("q", "Fictional query", "out_of_scope", "", ())
    result = {"status": "abstained", "answer": "", "citations": []}
    measured = measure(question, [], result, k=5, latency_ms=1)
    assert measured["mrr_at_k"] is None
    assert measured["faithful"] is None
    assert measured["abstention_correct"]
    assert measured["answer_exact_match"] == 1


def test_local_training_manifest_rejects_sampled_articles_seen_during_training(tmp_path):
    dense, reranker = tmp_path / "dense", tmp_path / "reranker"
    dense.mkdir()
    reranker.mkdir()
    manifest = {"excluded_titles": ["First"], "train_articles": ["Second"]}
    (tmp_path / "training.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="exclusions for both benchmark splits"):
        training_identity(str(dense), str(reranker), {"First", "Second"})
