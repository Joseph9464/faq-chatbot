"""Evaluate the production ranker and extractive answer selector on SQuAD 2.0."""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import re
import string
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from statistics import mean, quantiles
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.request import urlopen

from src.documents import Chunk
from src.retrieval import METHODS, Retriever
from src.synthesis import extract_answer

DATASET = "SQuAD 2.0"
DATA_REVISION = "eee5fdbf62f8613a7812b03419e6b29617b74fd1"
DATA_URL = f"https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/{DATA_REVISION}/dataset"
DATA_DIGESTS = {
    "train": "68dcfbb971bd3e96d5b46c7177b16c1a4e7d4bdef19fb204502738552dede002",
    "dev": "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8",
}
THRESHOLDS = (0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)
ARTICLE = re.compile(r"\b(a|an|the)\b")
TUNING_OOD = (
    "Where does the fictional Aster Textile project store its latest acceptance sign-off?",
    "What is the pickup window for parcel code MAPLE-007 at the fictional Oakgate depot?",
    "How many unused vouchers remain in the fictional Juniper tram campaign?",
    "What color ribbon did the fictional Orchard Guild select for its Saturday workshop?",
    "Which revision of the fictional Brooknote appliance manual was sent to distributors?",
    "When did the fictional Elm City cooperative hold its November budget vote?",
    "Who staffed the morning kiosk at the fictional Blue Lantern craft fair?",
    "What typeface is specified in the fictional Starcove studio brand guide?",
)
HOLDOUT_OOD = (
    "What is the maintenance window announced in the fictional Northstar workspace today?",
    "Which attachment was approved in the fictional Meadow Mills vendor case Q917?",
    "What is the reference code for the fictional Ember Trail conference room booking?",
    "Which exhibit stand did the fictional Silverleaf Book Club reserve yesterday?",
    "How many sample jars arrived for the fictional Moss Garden soap pilot last week?",
    "Where did the fictional Red Kite museum archive the staff rotation for this June?",
    "Which partner signed the fictional Clear Sound accessibility report last Thursday?",
    "What is the expiry date on the fictional Wren Food Co. coupon code B7F?",
    "Which palette did the fictional Ivory Lamp design team approve for campaign C83?",
    "What dates are listed in the fictional Amber Field maintenance calendar for gate J5?",
    "What is the latest count of unclaimed coats from the fictional Clover Hall reception?",
    "Which material did the fictional Snowbird Print Shop order for job AZ110?",
)


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    kind: str
    context_id: str
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class Sample:
    split: str
    articles: list[str]
    chunks: list[Chunk]
    questions: list[Question]


def corpus(cache: Path, split: str) -> list[dict]:
    """Fetch and verify the official release artifacts without publishing their content."""
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{split}-v2.0.json"
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(f"{DATA_URL}/{path.name}", timeout=60) as response:
            data = response.read(50_000_001)
    if hashlib.sha256(data).hexdigest() != DATA_DIGESTS[split]:
        raise ValueError(f"SQuAD data integrity check failed for {path.name}")
    if not path.exists():
        with TemporaryDirectory(dir=cache) as staging:
            temporary = Path(staging) / path.name
            temporary.write_bytes(data)
            temporary.replace(path)
    return json.loads(data)["data"]


def sample(cache: Path, split: str, seed: int) -> Sample:
    articles = corpus(cache, split)
    n_articles, n_per_label, ood = (
        (8, 24, TUNING_OOD) if split == "train" else (16, 48, HOLDOUT_OOD)
    )
    rng = random.Random(seed)
    indexes = sorted(rng.sample(range(len(articles)), n_articles))
    chunks, answerable, unanswerable = [], [], []
    for article_idx in indexes:
        article = articles[article_idx]
        for paragraph_idx, paragraph in enumerate(article["paragraphs"], start=1):
            chunk_id = f"squad-{split}-{article_idx}-{paragraph_idx}"
            chunks.append(
                Chunk(
                    id=chunk_id,
                    document_id=f"squad-{split}-{article_idx}",
                    filename=article["title"],
                    locator={"type": "paragraph", "paragraph": paragraph_idx},
                    text=paragraph["context"],
                )
            )
            for question in paragraph["qas"]:
                aliases = tuple(sorted({item["text"] for item in question["answers"]}))
                if question["is_impossible"]:
                    unanswerable.append(
                        Question(question["id"], question["question"], "squad_unanswerable", "", ())
                    )
                elif aliases:
                    answerable.append(
                        Question(
                            question["id"], question["question"], "answerable", chunk_id, aliases
                        )
                    )
    questions = rng.sample(answerable, n_per_label) + rng.sample(unanswerable, n_per_label)
    questions += [
        Question(f"ood-{split}-{i:02d}", text, "out_of_scope", "", ())
        for i, text in enumerate(ood, start=1)
    ]
    rng.shuffle(questions)
    return Sample(split, [articles[i]["title"] for i in indexes], chunks, questions)


def normalize(text: str) -> list[str]:
    punctuation_free = text.lower().translate(str.maketrans("", "", string.punctuation))
    return ARTICLE.sub(" ", punctuation_free).split()


def answer_scores(answer: str, aliases: tuple[str, ...]) -> tuple[float, float]:
    prediction = normalize(answer)
    f1 = 0.0
    for alias in aliases or ("",):
        gold = normalize(alias)
        if prediction == gold:
            return 1.0, 1.0
        overlap = sum((Counter(prediction) & Counter(gold)).values())
        if overlap:
            f1 = max(f1, 2 * overlap / (len(prediction) + len(gold)))
    return 0.0, f1


def contains_alias(quote: str, aliases: tuple[str, ...]) -> bool:
    tokens = normalize(quote)
    for alias in aliases:
        phrase = normalize(alias)
        if phrase and any(tokens[i : i + len(phrase)] == phrase for i in range(len(tokens))):
            return True
    return False


def measure(
    question: Question,
    hits: list[dict],
    result: dict,
    k: int,
    latency_ms: float,
) -> dict:
    ranked_ids = [hit["id"] for hit in hits[:k]]
    relevant = question.kind == "answerable"
    rank = ranked_ids.index(question.context_id) + 1 if question.context_id in ranked_ids else 0
    answered = result["status"] == "completed"
    answer = result["answer"] if answered else ""
    exact, f1 = answer_scores(answer, question.aliases)
    by_id = {hit["id"]: hit["text"] for hit in hits}
    citations = result["citations"] if answered else []
    valid_quotes = []
    correct_citations = 0
    for citation in citations:
        text = by_id.get(citation["id"], "")
        start, end = citation["quote_start"], citation["quote_end"]
        quote = citation["quote"]
        if 0 <= start < end <= len(text) and text[start:end] == quote:
            valid_quotes.append(quote)
            if citation["id"] == question.context_id and contains_alias(quote, question.aliases):
                correct_citations += 1
    faithful = bool(
        answer and len(valid_quotes) == len(citations) and answer == " ".join(valid_quotes)
    )
    return {
        "query_id": question.id,
        "kind": question.kind,
        "gold_context_id": question.context_id,
        "ranked_context_ids": " ".join(ranked_ids),
        "cited_context_ids": " ".join(citation["id"] for citation in citations),
        "first_relevant_rank": rank if relevant else None,
        "recall_at_k": int(rank > 0) if relevant else None,
        "precision_at_k": float(rank > 0) / k if relevant else None,
        "mrr_at_k": (1 / rank if rank else 0) if relevant else None,
        "ndcg_at_k": (1 / math.log2(rank + 1) if rank else 0) if relevant else None,
        "answer_exact_match": exact,
        "answer_token_f1": f1,
        "answered": answered,
        "citation_count": len(citations),
        "correct_citations": correct_citations,
        "faithful": faithful if answered else None,
        "abstention_correct": relevant == answered,
        "latency_ms": latency_ms,
    }


def average(rows: list[dict], key: str) -> float | None:
    values = [row[key] for row in rows if row[key] is not None]
    return round(mean(values), 6) if values else None


def aggregate(rows: list[dict]) -> dict:
    answerable = [row for row in rows if row["kind"] == "answerable"]
    unanswerable = [row for row in rows if row["kind"] == "squad_unanswerable"]
    ood = [row for row in rows if row["kind"] == "out_of_scope"]
    latency = [row["latency_ms"] for row in rows]
    percentiles = quantiles(latency, n=100, method="inclusive")
    citation_count = sum(row["citation_count"] for row in rows)
    correct_citations = sum(row["correct_citations"] for row in rows)
    return {
        "recall_at_k": average(rows, "recall_at_k"),
        "precision_at_k": average(rows, "precision_at_k"),
        "mrr_at_k": average(rows, "mrr_at_k"),
        "ndcg_at_k": average(rows, "ndcg_at_k"),
        "answer_exact_match": average(rows, "answer_exact_match"),
        "answer_token_f1": average(rows, "answer_token_f1"),
        "answerable_exact_match": average(answerable, "answer_exact_match"),
        "answerable_token_f1": average(answerable, "answer_token_f1"),
        "citation_accuracy": round(correct_citations / citation_count, 6)
        if citation_count
        else None,
        "faithfulness": average(rows, "faithful"),
        "coverage": average(rows, "answered"),
        "abstention_accuracy": average(rows, "abstention_correct"),
        "squad_unanswerable_abstention": average(unanswerable, "abstention_correct"),
        "out_of_scope_abstention": average(ood, "abstention_correct"),
        "latency_p50_ms": round(percentiles[49], 3),
        "latency_p95_ms": round(percentiles[94], 3),
    }


def warm_up(retriever: Retriever, data: Sample, method: str, k: int) -> None:
    retriever.rank(
        "Locate the introductory paragraph for this topic.",
        data.chunks,
        method,
        k,
        scope=data.split,
    )


def tune(retriever: Retriever, data: Sample, method: str, k: int) -> tuple[float, list[dict]]:
    rankings = [
        retriever.rank(question.text, data.chunks, method, k, scope=data.split)
        for question in data.questions
    ]
    measurements = []
    for threshold in THRESHOLDS:
        rows = [
            measure(
                question,
                hits,
                extract_answer(question.text, hits, min_evidence_overlap=threshold),
                k,
                0,
            )
            for question, hits in zip(data.questions, rankings, strict=True)
        ]
        positive = [row for row in rows if row["kind"] == "answerable"]
        negative = [row for row in rows if row["kind"] != "answerable"]
        balanced_accuracy = mean(
            [
                mean(row["answered"] for row in positive),
                1 - mean(row["answered"] for row in negative),
            ]
        )
        answer_f1 = mean(row["answer_token_f1"] for row in positive)
        measurements.append(
            {
                "threshold": threshold,
                "balanced_abstention_accuracy": balanced_accuracy,
                "answerable_token_f1": answer_f1,
            }
        )
    best = max(
        measurements,
        key=lambda item: (
            item["balanced_abstention_accuracy"],
            item["answerable_token_f1"],
            -item["threshold"],
        ),
    )
    return best["threshold"], measurements


def evaluate(
    retriever: Retriever, data: Sample, method: str, k: int, threshold: float
) -> list[dict]:
    warm_up(retriever, data, method, k)
    results = []
    for question in data.questions:
        start = perf_counter()
        hits = retriever.rank(question.text, data.chunks, method, k, scope=data.split)
        answer = extract_answer(question.text, hits, min_evidence_overlap=threshold)
        duration_ms = (perf_counter() - start) * 1000
        results.append({"method": method, **measure(question, hits, answer, k, duration_ms)})
    return results


def artifact_identity(model: str) -> dict:
    """Record the effective model filename hashes for either local or cached Hub models."""
    path = Path(model)
    if not path.is_dir():
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(model, "config.json")
        if not isinstance(cached, str):
            return {"id": model}
        path = Path(cached).parent
    file_names = (
        "config.json",
        "config_sentence_transformers.json",
        "model.safetensors",
        "modules.json",
        "pytorch_model.bin",
        "sentence_bert_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.txt",
        "1_Pooling/config.json",
    )
    identity = {"id": path.name if Path(model).is_dir() else model, "sha256": {}}
    for name in file_names:
        file = path / name
        if file.is_file():
            with file.open("rb") as handle:
                identity["sha256"][name] = hashlib.file_digest(handle, "sha256").hexdigest()
    if path.parent.name == "snapshots":
        identity["revision"] = path.name
    return identity


def training_identity(embedding: str, reranker: str, articles: set[str]) -> dict | None:
    """Check article exclusions when evaluating the project's paired local checkpoints."""
    dense, cross = Path(embedding).resolve(), Path(reranker).resolve()
    record = dense.parent / "training.json"
    if (
        dense.name != "dense"
        or cross.name != "reranker"
        or dense.parent != cross.parent
        or not dense.is_dir()
        or not cross.is_dir()
        or not record.is_file()
    ):
        return None
    content = record.read_bytes()
    training = json.loads(content)
    if articles - set(training["excluded_titles"]) or articles & set(training["train_articles"]):
        raise ValueError("Train the local checkpoints with exclusions for both benchmark splits")
    fields = (
        "examples",
        "epochs",
        "seed",
        "threads",
        "model",
        "layers",
        "hidden_size",
        "vocab_size",
        "dense_training_loss",
        "reranker_training_loss",
    )
    return {
        "manifest_sha256": hashlib.sha256(content).hexdigest(),
        "article_exclusions_verified": True,
        **{field: training[field] for field in fields},
    }


def figure(summary: dict, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    data = summary["methods"]
    labels = ["BM25", "Dense", "Hybrid", "Rerank"]
    colors = ["#6386A8", "#398D93", "#2E5488", "#B76538"]
    groups = (
        (
            "Retrieval relevance",
            ("recall_at_k", "mrr_at_k", "ndcg_at_k"),
            ("Recall", "MRR", "nDCG"),
        ),
        (
            "Extractive answer quality",
            ("answerable_token_f1", "citation_accuracy", "faithfulness"),
            ("Answer F1*", "Citation accuracy", "Quote integrity"),
        ),
        (
            "Decision behavior",
            ("coverage", "squad_unanswerable_abstention", "out_of_scope_abstention"),
            ("Coverage", "SQuAD abstention", "Out-of-scope abstention"),
        ),
        ("Warm query latency", ("latency_p50_ms", "latency_p95_ms"), ("p50", "p95")),
    )
    chart, axes = plt.subplots(2, 2, figsize=(11, 6.7), layout="constrained")
    for axis, (title, keys, ticks) in zip(axes.flat, groups, strict=True):
        for i, (method, label, color) in enumerate(zip(METHODS, labels, colors, strict=True)):
            positions = [number + 0.19 * (i - 1.5) for number in range(len(keys))]
            values = [math.nan if data[method][key] is None else data[method][key] for key in keys]
            axis.bar(positions, values, width=0.16, color=color, label=label)
        axis.set_title(title, loc="left", fontsize=12, weight="bold")
        axis.set_xticks(range(len(ticks)), ticks, fontsize=9)
        axis.spines[["right", "top"]].set_visible(False)
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
        if title == "Warm query latency":
            axis.set_ylabel("Milliseconds")
        else:
            axis.set_ylim(0, 1.05)
            axis.yaxis.set_major_formatter(PercentFormatter(1))
    handles, named_labels = axes[0, 0].get_legend_handles_labels()
    chart.legend(handles, named_labels, ncols=4, loc="outside lower center", frameon=False)
    chart.suptitle(
        f"SQuAD 2.0 held-out sample · {summary['test_queries']} queries · top {summary['k']}\n"
        "* Answerable queries only. Retrieval metrics include answerable queries only.",
        fontsize=13,
        weight="bold",
    )
    chart.savefig(output, dpi=145, facecolor="white")
    plt.close(chart)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("evaluation/cache"))
    parser.add_argument("--output", type=Path, default=Path("evaluation"))
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=12)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--reranker-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    parser.add_argument("--local-models-only", action="store_true")
    options = parser.parse_args()
    if not 1 <= options.k <= options.candidate_k <= 100 or options.threads < 1:
        parser.error("Require 1 <= k <= candidate-k <= 100 and positive threads")

    import torch

    torch.set_num_threads(options.threads)
    torch.set_num_interop_threads(1)
    tuning = sample(options.cache, "train", options.seed)
    holdout = sample(options.cache, "dev", options.seed)
    if set(tuning.articles) & set(holdout.articles):
        raise ValueError("An article occurs in both index splits")
    training = training_identity(
        options.embedding_model, options.reranker_model, set(tuning.articles + holdout.articles)
    )
    retriever = Retriever(
        embedding_model=options.embedding_model,
        reranker_model=options.reranker_model,
        model_local_only=options.local_models_only,
        candidate_k=options.candidate_k,
    )
    rows, tuning_record, methods = [], {}, {}
    try:
        for method in METHODS:
            print(f"Tuning {method} on {len(tuning.questions)} queries", flush=True)
            threshold, grid = tune(retriever, tuning, method, options.k)
            tuning_record[method] = {"selected_threshold": threshold, "grid": grid}
        for method in METHODS:
            threshold = tuning_record[method]["selected_threshold"]
            print(f"Evaluating {method} on {len(holdout.questions)} held-out queries", flush=True)
            method_rows = evaluate(retriever, holdout, method, options.k, threshold)
            rows.extend(method_rows)
            methods[method] = aggregate(method_rows)
    finally:
        retriever.close()
    summary = {
        "dataset": DATASET,
        "answer_mode": "extractive",
        "data_source": DATA_URL,
        "data_revision": DATA_REVISION,
        "data_sha256": DATA_DIGESTS,
        "run_at": datetime.now(UTC).isoformat(),
        "seed": options.seed,
        "k": options.k,
        "candidate_k": options.candidate_k,
        "tuning_split": "official train",
        "holdout_split": "official dev",
        "tuning_queries": len(tuning.questions),
        "test_queries": len(holdout.questions),
        "answerable_queries": sum(q.kind == "answerable" for q in holdout.questions),
        "unanswerable_queries": sum(q.kind != "answerable" for q in holdout.questions),
        "out_of_scope_queries": sum(q.kind == "out_of_scope" for q in holdout.questions),
        "tuning_corpus_documents": len(tuning.chunks),
        "corpus_documents": len(holdout.chunks),
        "corpus_unit": "Wikipedia paragraph",
        "tuning_articles": tuning.articles,
        "holdout_articles": holdout.articles,
        "models": {
            "embedding": artifact_identity(options.embedding_model),
            "reranker": artifact_identity(options.reranker_model),
        },
        "local_training": training,
        "environment": {
            "python": platform.python_version(),
            "machine": platform.machine(),
            "platform": platform.system(),
            "torch_threads": options.threads,
            "thread_environment": {
                name: os.getenv(name)
                for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
            },
            "packages": {
                name: version(name)
                for name in (
                    "torch",
                    "sentence-transformers",
                    "transformers",
                    "qdrant-client",
                    "matplotlib",
                )
            },
        },
        "tuning": tuning_record,
        "methods": methods,
        "figures": ["benchmark.png"],
    }
    options.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=options.output) as staging:
        temporary = Path(staging)
        with (temporary / "per_query.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        (temporary / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        figure(summary, temporary / "benchmark.png")
        for name in ("per_query.csv", "benchmark.png", "summary.json"):
            (temporary / name).replace(options.output / name)
    print(f"Wrote measured results to {options.output}", flush=True)


if __name__ == "__main__":
    main()
