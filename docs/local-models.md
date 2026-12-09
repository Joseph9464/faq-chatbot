# Train local retrieval models

The application can load the standard Sentence Transformers models from a populated cache. This experiment provides an alternative for environments that can fetch the public SQuAD data from GitHub and cannot reach the model registry. It trains two compact CPU checkpoints from random initialization. Their results describe these checkpoints and this benchmark configuration.

## Build the checkpoints

Install the project first, activate its Python environment, and run from the root of the repository.

```bash
python -m scripts.train_local_models
```

The script verifies the SHA-256 of both SQuAD 2.0 files at a fixed upstream commit. It uses official train passages for training. It excludes the eight articles selected for benchmark tuning and all titles listed in the official development split. The development file contributes exclusion titles only. The tokenizer and both checkpoints are fit using training records after those exclusions. The WordPiece vocabulary ranks characters, whole words, and subwords by frequency with lexical tie-breaking.

The run writes `work/models/dense`, `work/models/reranker`, and `work/models/training.json`. The metadata records the source checksums, train and excluded article titles, package versions, model shape, seed, and epoch losses. The source files and weights stay in the local `work/` directory. Run with `--output work/models-next` to keep a second experiment.

The measured configuration uses seed 2027, two CPU threads, 2,400 answerable training examples drawn from distinct passages, and two epochs for each model. Run `python -m scripts.train_local_models --help` for the experiment options. Keep article exclusions aligned if you change the benchmark tuning sample. For an environment with no dataset access, supply verified copies of `train-v2.0.json` and `dev-v2.0.json` through `--cache`.

## Training objectives

| Checkpoint | Model and objective |
| --- | --- |
| `dense` | A WordPiece BERT with two transformer layers, hidden dimension 64 and four attention heads. A Sentence Transformers pooling and normalization pipeline maps a passage or query to a 64-dimensional unit vector. Symmetric in-batch contrastive cross-entropy encourages the paired query and passage vectors to score higher than the other batch combinations. |
| `reranker` | A BERT cross-encoder initialized from the dense encoder. It sees the question and passage together and predicts a relevance score. Binary cross-entropy uses a positive passage and one lexically similar negative per question. Negative candidates come from other passages in the same article when the annotated answer text is absent, with a fallback sample from the broader training corpus. |

The tokenizer accepts up to 128 tokens per passage or question–passage pair. Training dense queries are capped at 40 tokens. Long contexts can lose evidence to truncation. Training negatives are weakly labeled and may contain alternate answers. These checkpoints use a small fraction of SQuAD and a short training schedule, so ranking effectiveness and transfer from Wikipedia to enterprise documents require separate measurement.

## Load the checkpoints

```bash
export EAI_EMBEDDING_MODEL="$PWD/work/models/dense"
export EAI_RERANKER_MODEL="$PWD/work/models/reranker"
export EAI_MODEL_LOCAL_ONLY=true
uvicorn src.api:app --host 127.0.0.1 --port 8009
```

Pass the same local paths to the benchmark to reproduce the experiment. Keep CPU thread counts consistent when comparing latencies. See the [benchmark methodology](benchmark.md) for run commands and metric definitions.

The training source is [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) by Pranav Rajpurkar, Robin Jia, and Percy Liang, released under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The checkpoints and cached data are generated locally.
