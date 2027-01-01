# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `python -m ragbench` runs the CLI, like the `ragbench` script, for environments where the script is not on `PATH` (#100).

### Fixed

- A dataset with no queries is rejected with `Dataset has no queries` (exit 1 on the command line) by `load_dataset_from_dict`, `load_dataset_from_json` and `load_dataset_from_directory`; before, `ragbench` exited 0 and printed a table with a blank metrics column (#98).
- `SentenceChunker` no longer emits an empty first chunk, or a chunk that starts with whitespace, when a document begins with whitespace; a first sentence longer than `chunk_size` used to be cut at the leading space (#96).
- Rerankers return no results for a `top_k` of zero or less, like the retrievers; before, a negative `top_k` such as `-1` silently dropped only the last candidate (#94).
- `RecursiveCharacterChunker` no longer emits a duplicate chunk made only of carried-over overlap when the text ends in whitespace, and maps a chunk to the earliest matching span in the source instead of a later exact match of its whitespace-collapsed text, so fewer chunks lose `start_char`/`end_char` (#90).
- `RecursiveCharacterChunker` no longer returns a chunk longer than `chunk_size` when the text contains runs of whitespace; an over-long verbatim span is cut at the last whitespace that fits, and `start_char`/`end_char` still index the source (#88).
- A chunker, retriever or vector model name that is repeated on the command line or in `BenchmarkConfig` (case-insensitively) is benchmarked once, so the report no longer has duplicate rows and the run does no repeated work (#82).
- A query with a missing or empty `relevant_doc_ids` is rejected with a `DatasetLoadError` naming the query IDs when a dataset or queries file is loaded; before, it scored 0 for every strategy and silently pulled all averages down (#80).
- `RecursiveCharacterChunker` no longer emits a duplicate tail chunk when it hard-splits a piece longer than `chunk_size` that has no finer separator left; the last window that already reaches the end of the piece is the final one (#78).
- Dataset and queries JSON files, and `.txt`/`.md` documents loaded from a directory, may start with a UTF-8 byte order mark; before, the JSON was rejected with `Unexpected UTF-8 BOM` and a document's first word kept a `\ufeff` prefix and did not match queries (#76).
- A `cross-encoder` reranker that cannot be used (no `--reranker-model`, or the model fails to load) no longer passes off lexical results as the model's: the CLI warns on stderr, `reranker_fallback` in the JSON report carries the reason and the HTML report marks the cell (#74).
- `BM25Retriever` always uses the built-in smoothed BM25, so a query term that occurs in half or more of the chunks still finds them; with `rank-bm25` installed such terms scored 0 and returned no results. The `bm25` extra is no longer used (#72).
- `RecursiveCharacterChunker` no longer maps a chunk onto an earlier occurrence of the same text inside the previous chunk; with `chunk_overlap=0` the `start_char`/`end_char` spans are now ordered and disjoint (#70).
- `RecursiveCharacterChunker` keeps the source whitespace in chunk text and always records `start_char`/`end_char`; text with repeated spaces or blank lines no longer loses its offsets (#68).
- `fold_case` also folds the Turkish dotless `ı` to `i`, so a query `ısparta` matches `ISPARTA` in BM25/TF-IDF retrieval, the lexical reranker and the answer evaluators; words that differ only in `ı`/`i` are no longer distinguished (#62).
- `FixedSizeChunker` reports `start_char`/`end_char` for the stripped chunk text, so `document.text[start_char:end_char]` equals the chunk text even when a window starts or ends with whitespace (#60).
- The BM25/TF-IDF tokenizer, the lexical reranker and the answer evaluators fold the Turkish dotted capital `İ` to `i`, so `İstanbul` is one token that matches `Istanbul` and `İSTANBUL` equals `istanbul` in exact-match scoring (#58).

### Added

- `SentenceChunker` and `--chunkers sentence` pack whole sentences up to `chunk_size`, overlap by whole trailing sentences, keep abbreviations such as `Dr.` and `vb.` inside a sentence, cut a sentence longer than `chunk_size` at whitespace and record `start_char`/`end_char` like the other chunkers (#92).
- `ragbench --docs-dir DIR --queries FILE` loads a directory of `.txt`/`.md` documents (file name without extension is the document ID) with a queries JSON file, instead of `--dataset`; exactly one of the two sources is required, and a report path that is the queries file is refused like one that is the dataset (#86).
- `ragbench --csv PATH` saves a flat table with one row per strategy combination and one column per metric and k (`recall@K`, `precision@K`, `ndcg@K`, `hit@K`, `mrr`, `avg_latency_ms`, `answer_score`); text cells that start with `=`, `+`, `-` or `@` are quoted so a spreadsheet does not run them, and the path is checked before the benchmark starts like `--output` and `--html` (#84).
- `RecursiveCharacterChunker` records `start_char`/`end_char` in chunk metadata, like `FixedSizeChunker`, so `document.text[start_char:end_char]` equals the chunk text (#66).
- The package ships a PEP 561 `py.typed` marker (included in the wheel), so type checkers use its annotations in downstream projects (#56).

### Changed

- CI also runs on Python 3.13 (#52).
- Dependabot proposes monthly, grouped updates for GitHub Actions and pip dependencies (#46).
- CI uses a read-only `contents` token, cancels superseded runs of the same ref and fails when branch coverage drops below 90% (#42).
- `mypy` runs in strict mode; the hybrid retriever and CLI output helpers gained the missing type annotations (#38).
- CI runs `mypy` on `src` (pydantic plugin, `check_untyped_defs`); `mypy` is part of the `dev` extras (#34).

### Fixed
- A repeated value in `--k-values` (or `k_values`) is counted once; before, `-k 3 3` reported Recall@3, nDCG@3 and Hit@3 of 2.0 (#54).
- `Recall@K` returns 0 for `k <= 0` instead of dropping the last results (a negative `k` could report 1.0), `evaluate_retrieval_batch` raises `ValueError` for a non-positive `k`, and `BenchmarkConfig.k_values` rejects them (#50).
- `--output` or `--html` that is the dataset file, or both pointing at one file, is rejected before the benchmark starts instead of overwriting the dataset or one report with the other (#48).
- A `vector` strategy whose embedding model cannot be loaded no longer passes off TF-IDF results as the model's: the CLI warns on stderr, `embedding_fallback` in the JSON report carries the reason and the HTML report marks the cell (#44).
- `RecursiveCharacterChunker` keeps sentence punctuation (`.`, `?`, `!`) in chunk text and no longer drops text that consists only of separators (#40).
- `evaluate_retrieval_batch` raises `ValueError` when `generated_answers` or `latencies_ms` does not have one entry per query, instead of silently dropping the answer score or averaging the wrong number of latencies (#36).
- `--output` and `--html` paths that cannot be written (a directory, or below a regular file) are rejected before the benchmark starts instead of after it has finished (#32).
- Precision@K counts each retrieved document once, so several top-K chunks of one relevant document no longer cap precision below 1.0 (#28).
- Answer evaluators (`ExactMatchAnswerEvaluator`, `TokenOverlapAnswerEvaluator`) apply NFKC normalization and case folding, so composed vs decomposed accents and `ß`/`SS` no longer score as different answers (#26).
- `RecursiveCharacterChunker` no longer emits chunks longer than `chunk_size` when `chunk_overlap` is large: carried-over overlap is trimmed so the next piece still fits (#24).
- Hybrid retrieval breaks equal RRF scores by chunk ID, keeping rankings and top-K benchmark metrics reproducible across runs.
- Dataset loaders raise `DatasetLoadError` when a query's `relevant_doc_ids` names a document that does not exist, and when a document directory contains no `.txt`/`.md` files, instead of silently scoring recall 0 (#16).
- `--json --output` no longer prints "Report saved to ..." on stdout, so the JSON can be piped; the notice goes to stderr (#14).
- Unknown chunking/retrieval strategies, invalid chunk settings and unwritable `--output` paths print `Error: ...` and exit 1 instead of a traceback; `--k-values`, `--chunk-size`, `--chunk-overlap` and `--rrf-k` are validated (#14).

### Added
- `ragbench --html report.html` writes a self-contained HTML comparison report (inline CSS, escaped text, best value per metric highlighted); it works together with `--json` and `--output` (#30).
- BM25 fallback tests verify exact Okapi scores, document-length normalization, repeated and unmatched query terms, and retrieval without the optional `rank-bm25` dependency.
- Dense vector retrieval tests verify normalized encoding, similarity scores, ranking and top-K limits without downloading embedding models.
- `calculate_ndcg_at_k` and `calculate_hit_at_k`; `EvaluationMetrics` now carries `ndcg_at_k` and `hit_at_k`, and the ASCII report shows an `nDCG@<max K>` column (#12).

## [0.5.0] - 2026-10-17

### Added
- `ruff format --check` and `ruff check` steps in CI, with the existing findings fixed (#7).

### Fixed
- `evaluate_retrieval_batch` raises `ValueError` when `query_results` and `queries` differ in length instead of silently truncating and deflating the metrics (#7).
- `k_values` default in `evaluate_retrieval_batch` is no longer a shared mutable list (#7).
- Dataset loaders now raise `DatasetLoadError` on duplicate document or query IDs instead of silently accepting them; the directory loader reports colliding file names such as `a/notes.md` and `b/notes.md` (#3).
- `load_dataset_from_dict` raises `DatasetLoadError` instead of leaking a pydantic `ValidationError` for an invalid dataset name or description (#5).

## [0.4.0] - 2026-09-02

### Added
- **Multi-Embedding Comparison**: Compare multiple dense embedding models across vector retrieval simultaneously.
- **Retriever Syntax**: Support for `vector:<model_name>` and `dense:<model_name>` notation in `get_retriever`.
- **BenchmarkConfig & Models**: Added `vector_model_names` to `BenchmarkConfig` and `embedding_model` to `StrategyResult`.
- **BenchmarkRunner**: Automatic expansion of vector retrieval strategies across configured embedding models.
- **CLI**: `--vector-models` flag supporting multiple model names with dynamic column widths in ASCII table.

## [0.3.0] - 2026-09-02

### Added
- **Reranking Engine**: `BaseReranker`, `NoOpReranker`, `LexicalReranker`, and `CrossEncoderReranker` in `src/ragbench/rerankers.py`.
- **BenchmarkConfig**: `reranking_strategy` and `reranker_model_name` fields.
- **BenchmarkRunner**: Automatic candidate pool retrieval and reranking pipeline.
- **CLI**: `--reranker` and `--reranker-model` flags with dynamic Reranker column in ASCII report.

## [0.2.0] - 2026-09-02

### Added
- **Hybrid Retrieval (RRF)**: `HybridRetriever` combining BM25 and TF-IDF via Reciprocal Rank Fusion (`rrf_k` default 60). Accessible as `hybrid`, `rrf`, `hybrid_rrf`.
- **BenchmarkConfig**: New `rrf_k` field for tuning RRF constant.
- **CLI**: `--rrf-k` flag and `hybrid` retriever option.

## [0.1.0] - 2026-09-01

### Added
- **Dataset Loader**: Support for loading documents and test queries from structured JSON files and directories.
- **Chunking Strategies**:
  - `FixedSizeChunker`: Character-level chunking with configurable overlap.
  - `RecursiveCharacterChunker`: Hierarchical splitting on natural structural boundaries (paragraphs, sentences, words).
- **Retrieval Strategies**:
  - `BM25Retriever`: Okapi BM25 implementation with pure Python fallback.
  - `TFIDFVectorRetriever`: Deterministic cosine-similarity vector retrieval with zero external dependencies.
  - `VectorRetriever`: Dense embedding retrieval using sentence-transformers with automatic fallback.
- **Evaluation Metrics**:
  - Recall@K and Precision@K for arbitrary K thresholds.
  - Mean Reciprocal Rank (MRR).
  - Retrieval latency tracking in milliseconds.
  - Answer evaluation hooks (`ExactMatchAnswerEvaluator`, `TokenOverlapAnswerEvaluator`).
- **CLI & Reporting**:
  - Command-line runner `ragbench` with configurable arguments.
  - Formatted ASCII comparison table and JSON export options.
  - Comprehensive unit and integration test suite with 90% test coverage.
