"""Train compact local retrieval checkpoints from a fixed public QA split."""

import argparse
import hashlib
import json
import platform
import random
import tempfile
from collections import Counter
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from urllib.request import urlopen

import torch
from sentence_transformers import SentenceTransformer, models
from tokenizers import Tokenizer, decoders, normalizers, pre_tokenizers, processors
from tokenizers.models import WordPiece
from torch.nn import functional as F
from transformers import BertConfig, BertForSequenceClassification, BertModel, BertTokenizerFast

SOURCE = (
    "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/"
    "eee5fdbf62f8613a7812b03419e6b29617b74fd1/dataset/"
)
CHECKSUMS = {
    "train-v2.0.json": "68dcfbb971bd3e96d5b46c7177b16c1a4e7d4bdef19fb204502738552dede002",
    "dev-v2.0.json": "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8",
}
TUNING_TITLES = {
    "2008_Sichuan_earthquake",
    "Botany",
    "Catalan_language",
    "Chinese_characters",
    "Great_power",
    "Hunter-gatherer",
    "Memory",
    "Miami",
}
MAX_LENGTH = 128
QUERY_LENGTH = 40
DENSE_BATCH_SIZE = 24
CROSS_BATCH_SIZE = 32
SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]


@dataclass(frozen=True)
class Example:
    title: str
    question: str
    passage: str
    answers: tuple[str, ...]


def load_split(cache: Path, filename: str) -> list[dict]:
    path = cache / filename
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(SOURCE + filename, timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != CHECKSUMS[filename]:
        raise ValueError(f"SQuAD source checksum mismatch: {path}")
    if not path.exists():
        path.write_bytes(data)
    return json.loads(data)["data"]


def select_examples(
    train: list[dict], excluded: set[str], count: int, rng: random.Random
) -> tuple[list[Example], dict[str, list[str]]]:
    examples = []
    passages = {}
    seen = set()
    for article in train:
        title = article["title"]
        if title in excluded:
            continue
        passages[title] = []
        for paragraph in article["paragraphs"]:
            passage = paragraph["context"]
            if passage in seen:
                continue
            seen.add(passage)
            passages[title].append(passage)
            answerable = [
                qa for qa in paragraph["qas"] if not qa["is_impossible"] and qa["answers"]
            ]
            if answerable:
                qa = rng.choice(answerable)
                examples.append(
                    Example(
                        title,
                        qa["question"],
                        passage,
                        tuple(answer["text"].casefold() for answer in qa["answers"]),
                    )
                )
    if count > len(examples):
        raise ValueError(
            f"Only {len(examples)} distinct answerable training passages are available"
        )
    return rng.sample(examples, count), passages


def choose_negatives(
    examples: list[Example], passages: dict[str, list[str]], rng: random.Random
) -> list[str]:
    all_passages = [passage for article in passages.values() for passage in article]
    negatives = []
    for example in examples:
        question_words = set(example.question.casefold().split())
        article = passages[example.title]
        # Contexts from the same article are harder than unrelated random text.
        candidates = [
            text
            for text in rng.sample(article, k=min(16, len(article)))
            if text != example.passage
            and all(answer not in text.casefold() for answer in example.answers)
        ]
        if not candidates:
            candidates = [
                text
                for text in rng.sample(all_passages, k=32)
                if text != example.passage
                and all(answer not in text.casefold() for answer in example.answers)
            ]
        if not candidates:
            raise ValueError("No training negative found for a sampled question")
        negatives.append(
            max(
                candidates,
                key=lambda text: len(question_words.intersection(text.casefold().split())),
            )
        )
    return negatives


def build_tokenizer(examples: list[Example], negatives: list[str]) -> BertTokenizerFast:
    normalizer = normalizers.BertNormalizer(lowercase=True)
    pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    corpus = [text for example in examples for text in (example.question, example.passage)]
    counts = Counter(
        token
        for text in corpus + negatives
        for token, _offset in pre_tokenizer.pre_tokenize_str(normalizer.normalize_str(text))
        if len(token) <= 100
    )
    characters: Counter[str] = Counter()
    subwords: Counter[str] = Counter()
    for token, count in counts.items():
        for index, char in enumerate(token):
            prefix = "##" if index else ""
            characters[prefix + char] += count
            for size in range(2, min(6, len(token) - index) + 1):
                subwords[prefix + token[index : index + size]] += count

    # Break frequency ties by token text, independent of hash and traversal order.
    ranked_characters = sorted(characters, key=lambda token: (-characters[token], token))[:1400]
    ranked_words = sorted(counts, key=lambda token: (-counts[token], token))[:4500]
    ranked_subwords = sorted(subwords, key=lambda token: (-subwords[token], token))
    vocabulary = list(
        dict.fromkeys(SPECIAL_TOKENS + ranked_characters + ranked_words + ranked_subwords)
    )
    vocab = {token: index for index, token in enumerate(vocabulary[:10_000])}
    tokenizer = Tokenizer(WordPiece(vocab, unk_token="[UNK]"))
    tokenizer.normalizer = normalizer
    tokenizer.pre_tokenizer = pre_tokenizer
    tokenizer.decoder = decoders.WordPiece()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])],
    )
    return BertTokenizerFast(tokenizer_object=tokenizer, model_max_length=MAX_LENGTH)


def initialize_encoder(
    directory: Path, examples: list[Example], negatives: list[str]
) -> BertTokenizerFast:
    tokenizer = build_tokenizer(examples, negatives)
    config = BertConfig(
        vocab_size=len(tokenizer),
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        max_position_embeddings=MAX_LENGTH,
        pad_token_id=tokenizer.pad_token_id,
    )
    BertModel(config).save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    return tokenizer


def train_dense(
    encoder: SentenceTransformer,
    tokenizer: BertTokenizerFast,
    examples: list[Example],
    epochs: int,
    rng: random.Random,
) -> list[float]:
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=5e-4)
    losses = []
    for epoch in range(epochs):
        rng.shuffle(examples)
        total_loss = 0.0
        steps = 0
        encoder.train()
        for start in range(0, len(examples), DENSE_BATCH_SIZE):
            batch = examples[start : start + DENSE_BATCH_SIZE]
            if len(batch) < 2:
                break
            queries = tokenizer(
                [item.question for item in batch],
                padding=True,
                truncation=True,
                max_length=QUERY_LENGTH,
                return_tensors="pt",
            )
            documents = tokenizer(
                [item.passage for item in batch],
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )
            query_vectors = encoder(dict(queries))["sentence_embedding"]
            doc_vectors = encoder(dict(documents))["sentence_embedding"]
            scores = query_vectors @ doc_vectors.T / 0.05
            targets = torch.arange(len(batch))
            loss = (F.cross_entropy(scores, targets) + F.cross_entropy(scores.T, targets)) / 2
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            steps += 1
        losses.append(total_loss / steps)
        print(f"Dense epoch {epoch + 1}/{epochs}: loss={losses[-1]:.5f}", flush=True)
    return losses


def train_reranker(
    classifier: BertForSequenceClassification,
    tokenizer: BertTokenizerFast,
    examples: list[Example],
    negatives: list[str],
    epochs: int,
    rng: random.Random,
) -> list[float]:
    pairs = [
        pair
        for example, negative in zip(examples, negatives, strict=True)
        for pair in ((example.question, example.passage, 1.0), (example.question, negative, 0.0))
    ]
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=5e-4)
    losses = []
    for epoch in range(epochs):
        rng.shuffle(pairs)
        total_loss = 0.0
        steps = 0
        classifier.train()
        for start in range(0, len(pairs), CROSS_BATCH_SIZE):
            questions, passages, labels = zip(*pairs[start : start + CROSS_BATCH_SIZE], strict=True)
            features = tokenizer(
                list(questions),
                list(passages),
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )
            logits = classifier(**features).logits.flatten()
            loss = F.binary_cross_entropy_with_logits(logits, torch.tensor(labels))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            steps += 1
        losses.append(total_loss / steps)
        print(f"Reranker epoch {epoch + 1}/{epochs}: loss={losses[-1]:.5f}", flush=True)
    return losses


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("work/squad"))
    parser.add_argument("--output", type=Path, default=Path("work/models"))
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--examples", type=int, default=2400)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--exclude-title", action="append", default=[])
    args = parser.parse_args()
    if args.examples < 2 or args.epochs < 1 or args.threads < 1:
        parser.error("Use at least two examples, one epoch, and one CPU thread")
    if args.output.exists():
        parser.error("The output directory already exists. Select a new --output path.")

    args.cache.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    train = load_split(args.cache, "train-v2.0.json")
    dev_titles = {article["title"] for article in load_split(args.cache, "dev-v2.0.json")}
    excluded = TUNING_TITLES.union(dev_titles, args.exclude_title)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)

    examples, by_article = select_examples(train, excluded, args.examples, rng)
    negatives = choose_negatives(examples, by_article, rng)
    print(
        f"Selected {len(examples)} labeled training pairs from the official train set", flush=True
    )

    with tempfile.TemporaryDirectory(prefix=".eai-models-", dir=args.output.parent) as temp:
        staging = Path(temp)
        initial = staging / "initial"
        initial.mkdir()
        tokenizer = initialize_encoder(initial, examples, negatives)
        transformer = models.Transformer(str(initial), max_seq_length=MAX_LENGTH)
        pooling = models.Pooling(transformer.auto_model.config.hidden_size)
        encoder = SentenceTransformer(
            modules=[transformer, pooling, models.Normalize()], device="cpu"
        )
        dense_losses = train_dense(encoder, tokenizer, examples.copy(), args.epochs, rng)

        config = BertConfig.from_dict(transformer.auto_model.config.to_dict(), num_labels=1)
        classifier = BertForSequenceClassification(config)
        classifier.bert.load_state_dict(transformer.auto_model.state_dict())
        reranker_losses = train_reranker(
            classifier, tokenizer, examples, negatives, args.epochs, rng
        )
        output = staging / "checkpoints"
        encoder.save_pretrained(str(output / "dense"), create_model_card=False)
        classifier.save_pretrained(output / "reranker")
        tokenizer.save_pretrained(output / "reranker")
        metadata = {
            "source": SOURCE,
            "source_license": "CC BY-SA 4.0",
            "source_sha256": CHECKSUMS,
            "excluded_titles": sorted(excluded),
            "train_articles": sorted({example.title for example in examples}),
            "examples": len(examples),
            "epochs": args.epochs,
            "seed": args.seed,
            "threads": args.threads,
            "python": platform.python_version(),
            "dependencies": {
                package: version(package)
                for package in ("torch", "sentence-transformers", "transformers", "tokenizers")
            },
            "model": "Tiny BERT, trained from random initialization",
            "layers": config.num_hidden_layers,
            "hidden_size": config.hidden_size,
            "max_length": MAX_LENGTH,
            "vocab_size": len(tokenizer),
            "vocabulary": "Deterministic training-corpus frequencies with lexical tie-breaking",
            "dense_training_loss": dense_losses,
            "reranker_training_loss": reranker_losses,
        }
        (output / "training.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        output.rename(args.output)

    print(f"Saved dense encoder, reranker and training metadata to {args.output}", flush=True)


if __name__ == "__main__":
    main()
