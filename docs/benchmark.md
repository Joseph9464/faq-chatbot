# Scientific evaluation

The benchmark runs the application's production ranker and extractive answer selector against paragraph-level relevance and question-answer annotations from SQuAD 2.0. It compares BM25, dense retrieval, reciprocal rank fusion, and reciprocal rank fusion followed by cross-encoder reranking. All four methods receive the same query order, corpus, and downstream evidence selector.

## Data and protocol

SQuAD 2.0 combines Wikipedia passages and human-written questions. Some questions were written to appear answerable from their associated passage even though the passage does not support an answer. The dataset is distributed under CC BY-SA 4.0. The runner downloads the official train and development JSON files from a pinned repository revision and verifies their SHA-256 digests. The repository publishes measured scores, source identifiers, and methodology. The original passages and annotated answers are available from the dataset publishers. [Official release and license](https://rajpurkar.github.io/SQuAD-explorer/) · [Dataset paper](https://aclanthology.org/P18-2124/) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

| Split | Wikipedia articles | Indexed paragraphs | Answerable | SQuAD unanswerable | Out of scope |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tuning, sampled from official train | 8 | 396 | 24 | 24 | 8 |
| Holdout, sampled from official dev | 16 | 607 | 48 | 48 | 12 |

- The fixed seed `2027` selects articles and questions without replacement. The script indexes every paragraph in the selected articles and checks that no article title appears in both splits. The locally trained models exclude the eight tuning articles and all official development article titles. The runner checks these exclusions against the paired checkpoints’ training manifest. The public development split serves as this project's held-out set. The official SQuAD test split is private.
- An answerable question has one judged relevant paragraph, identified by its official question-to-paragraph association. Index entries represent original paragraphs, so the benchmark isolates retrieval and extraction from file parsing and production chunking. Other paragraphs may also contain useful evidence. The automatic relevance metric gives credit for the designated paragraph.
- SQuAD unanswerable labels describe the annotated paragraph. In a larger index, independently supported answers may exist, so false-answer estimates on these examples can include alternate valid sources. The separately reported out-of-scope set asks about explicitly fictional operational details absent from the source corpus. The tuning and holdout sets use distinct questions.
- Hybrid retrieval collects up to 12 candidates from each ranker. RRF uses `1 / (60 + rank)` per input list, and the cross encoder scores the fused candidates. Only the top five results reach the answer selector. The search algorithms, candidate size, and model weights are fixed across tuning and testing.
- The evidence selector requires keyword overlap. For each method, the script selects a threshold from `0.20` through `0.90` on the tuning set by maximizing balanced abstention accuracy, breaking ties on answerable token F1 and then lower threshold. The selected thresholds and full tuning grid are recorded. These thresholds describe the benchmark's configuration.

## Metrics and interpretation

| Measure | Definition |
| --- | --- |
| Recall@5 | Fraction of answerable questions whose gold paragraph appeared in the first five results. |
| Precision@5 | Relevant retrieved paragraphs divided by five, averaged over answerable questions. With one judged relevant paragraph, this equals Recall@5 divided by five. |
| MRR@5 | Mean reciprocal rank of the gold paragraph over answerable questions. A miss contributes zero. |
| nDCG@5 | Mean normalized discounted cumulative gain using binary relevance over answerable questions. One judged relevant paragraph gives `1 / log2(rank + 1)` when retrieved. |
| Answer exact match | Best normalized string match against the official answer aliases. An empty answer is the expected prediction for each negative example. |
| Answer token F1 | Best multiset token F1 against the official answer aliases, with the same normalization as exact match. The summary includes answerable-only scores to show how much correct abstentions affect all-query scores. |
| Citation accuracy | Fraction of emitted citations whose offsets reproduce a quote, point to the official paragraph, and contain a complete normalized answer alias. Unsupported citations on negative examples count as errors. |
| Faithfulness | Fraction of answered questions where the returned text exactly matches the ordered citation excerpts and every citation resolves to the stated source offsets. This measures quote integrity. |
| Abstention accuracy | Fraction of questions where the answer/abstain decision agrees with its label. Separate negative-set rates show behavior on SQuAD distractors and fictional requests. |
| Coverage | Fraction of all queries that received an answer. |
| Latency | Warm elapsed time from retrieval to answer extraction on CPU with in-memory Qdrant. Each method warms on one unscored request. The timer excludes data download, model initialization, index construction, metrics, and HTTP overhead. The runner records median and 95th percentile. |

The extractive selector emits a full sentence, while SQuAD usually expects a short answer span. Exact match is deliberately strict in this setting. Token F1 and answer-alias citation accuracy add context, but an intact quote can be unrelated or misleading. A low rate of abstention on SQuAD adversarial negatives indicates a risk of misleading answers despite correct provenance. The published results cover the extractive pipeline. Generative claims require separate entailment testing with model and human judgments.

The small, balanced sample provides a reproducible system comparison. It has insufficient domain coverage to estimate enterprise performance or establish overall superiority of one method. The CPU timing is specific to the measured environment and may vary with hardware, thread counts, and shared load.

## Measured holdout results

These runs used the compact locally trained BERT checkpoints documented in [Train local retrieval models](local-models.md). The experiment used 2,400 training examples and two epochs per checkpoint. The dense loss moved from 2.5815 to 0.4594. Cross-encoder binary cross-entropy moved from 0.6941 to 0.6931, close to the 0.6931 loss for a constant 50% prediction on balanced pairs.

| Method | Recall@5 | Precision@5 | MRR@5 | nDCG@5 | Answerable token F1 | Citation accuracy | p50 / p95 latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 93.75% | 18.75% | 0.859 | 0.880 | 0.126 | 35.62% | 0.994 / 1.305 ms |
| Dense | 43.75% | 8.75% | 0.301 | 0.335 | 0.079 | 25.45% | 2.698 / 5.482 ms |
| Hybrid | 91.67% | 18.33% | 0.672 | 0.733 | 0.126 | 35.21% | 3.548 / 6.095 ms |
| Hybrid with reranking | 25.00% | 5.00% | 0.136 | 0.165 | 0.055 | 16.36% | 16.658 / 25.733 ms |

BM25 returned the most gold paragraphs in its top five results and had the best average ranking on this sample. The compact reranker reduced Recall@5 by 66.67 percentage points relative to its hybrid input. Answerable exact match was zero for all four methods, and every emitted answer preserved its cited excerpt. Answer or abstain decisions agreed with the labels in 49.07–63.89% of questions. All methods abstained on the 12 fictional questions, while abstention on the 48 SQuAD unanswerable questions ranged from 25.00% to 52.08%.

A second execution with the same checkpoints reproduced every non-timing aggregate, tuning result, and per-query row.

## Reproduce the measured run

Install the development dependencies as shown in the README. Prepare the locally trained models, then run the benchmark from the repository root.

```bash
python -m scripts.train_local_models
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 \
  python -m scripts.benchmark \
  --embedding-model work/models/dense \
  --reranker-model work/models/reranker \
  --local-models-only
```

The measured run used two Torch and OpenMP threads and one OpenBLAS and MKL thread, as in the command above. Use `--threads` to record a different Torch setting and `--output` to keep independent runs. Dataset downloads default to `evaluation/cache`; `--cache` accepts another directory containing the verified JSON files. The model arguments also accept compatible Sentence Transformers Hub identifiers or directories. Changing models or the seed defines a new experiment. For a different seed, train against matching article exclusions before interpreting the tuning set as independent of model training.

| Artifact | Contents |
| --- | --- |
| [`summary.json`](../evaluation/summary.json) | Aggregated scores, dataset hashes, selected articles, tuning grid, model file hashes, local training configuration, and software versions. |
| [`per_query.csv`](../evaluation/per_query.csv) | One row per method and held-out question, including ranking and citation IDs, scoring decisions, and timing. |
| [`benchmark.png`](../evaluation/benchmark.png) | Automatically generated comparison figure. |
