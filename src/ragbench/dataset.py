"""Dataset loading utilities for RAGBench."""

import json
from pathlib import Path
from typing import Any

from ragbench.models import BenchmarkDataset, Document, Query


class DatasetLoadError(Exception):
    """Raised when dataset loading fails."""

    pass


def _ensure_unique_ids(kind: str, ids: list[str]) -> None:
    """Raise DatasetLoadError if any ID occurs more than once."""
    seen = set()
    duplicates = []
    for item_id in ids:
        if item_id in seen and item_id not in duplicates:
            duplicates.append(item_id)
        seen.add(item_id)
    if duplicates:
        raise DatasetLoadError(
            f"Duplicate {kind} IDs: {', '.join(map(repr, duplicates))}"
        )


def _ensure_known_doc_ids(documents: list[Document], queries: list[Query]) -> None:
    """Raise DatasetLoadError if a query points at a document that does not exist."""
    known = {d.id for d in documents}
    problems = [
        f"query {q.id!r} -> {', '.join(map(repr, unknown))}"
        for q in queries
        if (unknown := [i for i in q.relevant_doc_ids if i not in known])
    ]
    if problems:
        raise DatasetLoadError(
            "Unknown relevant_doc_ids (no such document): " + "; ".join(problems)
        )


def _ensure_relevant_doc_ids(queries: list[Query]) -> None:
    """Raise DatasetLoadError if a query lists no relevant document.

    Such a query can never be a hit, so it would score 0 for every strategy and
    silently pull all averages down.
    """
    missing = [q.id for q in queries if not q.relevant_doc_ids]
    if missing:
        raise DatasetLoadError(
            "Queries without relevant_doc_ids: " + ", ".join(map(repr, missing))
        )


def _ensure_has_queries(dataset: BenchmarkDataset) -> BenchmarkDataset:
    """Fail on a dataset with nothing to score; the report would have no metrics."""
    if not dataset.queries:
        raise DatasetLoadError(
            "Dataset has no queries: add at least one query with relevant_doc_ids"
        )
    return dataset


def load_dataset_from_dict(data: dict[str, Any]) -> BenchmarkDataset:
    """Load a BenchmarkDataset from a raw Python dictionary with schema validation."""
    if not isinstance(data, dict):
        raise DatasetLoadError("Dataset root must be a JSON object (dictionary)")

    if "documents" not in data or not isinstance(data["documents"], list):
        raise DatasetLoadError("Dataset must contain a 'documents' list")

    if "queries" not in data or not isinstance(data["queries"], list):
        raise DatasetLoadError("Dataset must contain a 'queries' list")

    try:
        documents = [Document(**d) for d in data["documents"]]
        queries = [Query(**q) for q in data["queries"]]
    except Exception as e:
        raise DatasetLoadError(f"Failed to parse dataset records: {e}") from e

    _ensure_unique_ids("document", [d.id for d in documents])
    _ensure_unique_ids("query", [q.id for q in queries])
    _ensure_relevant_doc_ids(queries)
    _ensure_known_doc_ids(documents, queries)
    try:
        dataset = BenchmarkDataset(
            name=data.get("name", "unnamed_dataset"),
            description=data.get("description"),
            documents=documents,
            queries=queries,
        )
    except Exception as e:
        raise DatasetLoadError(f"Failed to parse dataset records: {e}") from e
    return _ensure_has_queries(dataset)


def load_dataset_from_json(file_path: str | Path) -> BenchmarkDataset:
    """Load a BenchmarkDataset from a JSON file."""
    path = Path(file_path)
    if not path.exists():
        raise DatasetLoadError(f"Dataset file not found: {path}")
    if not path.is_file():
        raise DatasetLoadError(f"Path is not a file: {path}")

    try:
        with open(path, encoding="utf-8-sig") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise DatasetLoadError(f"Invalid JSON in {path}: {e}") from e
    except Exception as e:
        raise DatasetLoadError(f"Error reading {path}: {e}") from e

    return load_dataset_from_dict(data)


def load_queries_from_json(file_path: str | Path) -> list[Query]:
    """Load queries list from a JSON file."""
    path = Path(file_path)
    if not path.exists():
        raise DatasetLoadError(f"Queries file not found: {path}")
    if not path.is_file():
        raise DatasetLoadError(f"Path is not a file: {path}")

    try:
        with open(path, encoding="utf-8-sig") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise DatasetLoadError(f"Invalid JSON in {path}: {e}") from e
    except Exception as e:
        raise DatasetLoadError(f"Error reading {path}: {e}") from e

    if isinstance(data, list):
        raw_queries = data
    elif isinstance(data, dict):
        if "queries" not in data or not isinstance(data["queries"], list):
            raise DatasetLoadError("Queries dictionary must contain a 'queries' list")
        raw_queries = data["queries"]
    else:
        raise DatasetLoadError(
            "Queries JSON must be a list or object with 'queries' key"
        )

    try:
        queries = [Query(**q) for q in raw_queries]
    except Exception as e:
        raise DatasetLoadError(f"Failed to parse queries list: {e}") from e
    _ensure_unique_ids("query", [q.id for q in queries])
    _ensure_relevant_doc_ids(queries)
    return queries


def load_dataset_from_directory(
    doc_dir: str | Path, queries_file: str | Path, dataset_name: str = "dir_dataset"
) -> BenchmarkDataset:
    """Load documents from individual text/markdown files and queries from a JSON file."""
    doc_path = Path(doc_dir)
    if not doc_path.exists() or not doc_path.is_dir():
        raise DatasetLoadError(f"Documents directory not found: {doc_path}")

    documents: list[Document] = []
    sources: dict[str, Path] = {}
    for file_p in sorted(doc_path.glob("**/*")):
        if file_p.is_file() and file_p.suffix.lower() in [".txt", ".md", ".json"]:
            if file_p.suffix.lower() == ".json":
                continue  # Skip JSON config files in doc dir
            doc_id = file_p.stem
            if doc_id in sources:
                raise DatasetLoadError(
                    f"Duplicate document ID {doc_id!r} (derived from the file name): "
                    f"{sources[doc_id]} and {file_p}"
                )
            sources[doc_id] = file_p
            try:
                content = file_p.read_text(encoding="utf-8-sig")
                documents.append(
                    Document(
                        id=doc_id, text=content, metadata={"source_path": str(file_p)}
                    )
                )
            except Exception as e:
                raise DatasetLoadError(f"Failed to read file {file_p}: {e}") from e

    if not documents:
        raise DatasetLoadError(f"No .txt or .md documents found in {doc_path}")

    queries = load_queries_from_json(queries_file)
    _ensure_known_doc_ids(documents, queries)
    return _ensure_has_queries(
        BenchmarkDataset(
            name=dataset_name,
            description=f"Loaded from {doc_dir}",
            documents=documents,
            queries=queries,
        )
    )
