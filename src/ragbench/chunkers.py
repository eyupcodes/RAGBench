"""Chunking strategies for RAGBench."""

import re
from abc import ABC, abstractmethod
from typing import Any

from ragbench.models import Chunk, Document


class BaseChunker(ABC):
    """Abstract base class for all chunking strategies."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        if chunk_overlap < 0:
            raise ValueError(f"chunk_overlap cannot be negative, got {chunk_overlap}")
        if chunk_overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({chunk_overlap}) must be strictly less than chunk_size ({chunk_size})"
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @abstractmethod
    def chunk_document(self, document: Document) -> list[Chunk]:
        """Split a document into chunks."""
        pass

    def chunk_documents(self, documents: list[Document]) -> list[Chunk]:
        """Split multiple documents into chunks."""
        all_chunks: list[Chunk] = []
        for doc in documents:
            all_chunks.extend(self.chunk_document(doc))
        return all_chunks


class FixedSizeChunker(BaseChunker):
    """Fixed-size character chunking with configurable overlap."""

    def chunk_document(self, document: Document) -> list[Chunk]:
        text = document.text
        if not text.strip():
            return []

        chunks: list[Chunk] = []
        start = 0
        text_len = len(text)
        step = self.chunk_size - self.chunk_overlap
        chunk_idx = 0

        while start < text_len:
            end = min(start + self.chunk_size, text_len)
            window = text[start:end]
            chunk_text = window.strip()
            if chunk_text:
                # Offsets describe the stripped text, so that
                # ``document.text[start_char:end_char] == chunk.text``.
                chunk_start = start + (len(window) - len(window.lstrip()))
                chunk_end = chunk_start + len(chunk_text)
                chunk_id = f"{document.id}_chunk_{chunk_idx}"
                chunks.append(
                    Chunk(
                        id=chunk_id,
                        doc_id=document.id,
                        text=chunk_text,
                        chunk_index=chunk_idx,
                        metadata={
                            **document.metadata,
                            "start_char": chunk_start,
                            "end_char": chunk_end,
                            "chunker": "fixed",
                        },
                    )
                )
                chunk_idx += 1

            start += step
            if end >= text_len:
                break

        return chunks


class RecursiveCharacterChunker(BaseChunker):
    """
    Hierarchical recursive character chunking splitting on structural boundaries
    (paragraphs -> sentences -> words -> characters).
    """

    DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", " ", ""]

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        separators: list[str] | None = None,
    ):
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.separators = (
            separators if separators is not None else self.DEFAULT_SEPARATORS
        )

    def _split_text(self, text: str, separators: list[str]) -> list[str]:
        """Recursively split text using the first matching separator."""
        final_chunks: list[str] = []
        if not text:
            return final_chunks

        separator = ""
        new_separators: list[str] = []
        for i, sep in enumerate(separators):
            if sep == "":
                separator = ""
                new_separators = []
                break
            if sep in text:
                separator = sep
                new_separators = separators[i + 1 :]
                break

        # Keep sentence punctuation (". ", "? ", "! ") on the preceding piece and
        # only use the whitespace part to join pieces again.
        punctuation = separator.rstrip()
        join_separator = separator[len(punctuation) :]
        if separator:
            splits = text.split(separator)
            splits = [s + punctuation for s in splits[:-1]] + splits[-1:]
        else:
            splits = list(text)

        good_splits: list[str] = []
        for s in splits:
            if not s:
                continue
            if len(s) < self.chunk_size:
                good_splits.append(s)
            else:
                if new_separators:
                    sub_splits = self._split_text(s, new_separators)
                    good_splits.extend(sub_splits)
                else:
                    step = self.chunk_size - self.chunk_overlap
                    for j in range(0, len(s), step):
                        good_splits.append(s[j : j + self.chunk_size])
                        # Later windows would only repeat text already emitted.
                        if j + self.chunk_size >= len(s):
                            break

        current_chunk: list[str] = []
        current_length = 0
        # False while the chunk holds only carried-over overlap and whitespace;
        # flushing it would repeat the previous chunk.
        has_new_text = False

        for piece in good_splits:
            piece_len = len(piece)
            sep_len = len(join_separator) if current_chunk else 0

            if current_length + piece_len + sep_len <= self.chunk_size:
                current_chunk.append(piece)
                current_length += piece_len + sep_len
                has_new_text = has_new_text or bool(piece.strip())
            else:
                if current_chunk:
                    joined = join_separator.join(current_chunk).strip()
                    if joined and has_new_text:
                        final_chunks.append(joined)

                    overlap_chunk: list[str] = []
                    overlap_len = 0
                    for rev_p in reversed(current_chunk):
                        if overlap_len + len(rev_p) <= self.chunk_overlap:
                            overlap_chunk.insert(0, rev_p)
                            overlap_len += len(rev_p)
                        else:
                            break
                    # The carried-over overlap must leave room for the next piece,
                    # otherwise the chunk would exceed ``chunk_size``.
                    while overlap_chunk and (
                        sum(len(p) for p in overlap_chunk)
                        + len(join_separator) * len(overlap_chunk)
                        + piece_len
                        > self.chunk_size
                    ):
                        overlap_chunk.pop(0)
                    current_chunk = overlap_chunk
                    current_length = sum(len(p) for p in current_chunk) + (
                        len(join_separator) * (len(current_chunk) - 1)
                        if current_chunk
                        else 0
                    )

                current_chunk.append(piece)
                current_length += len(piece) + (
                    len(join_separator) if len(current_chunk) > 1 else 0
                )
                has_new_text = bool(piece.strip())

        if current_chunk and has_new_text:
            joined = join_separator.join(current_chunk).strip()
            if joined:
                final_chunks.append(joined)

        return final_chunks

    @staticmethod
    def _locate(text: str, chunk_text: str, cursor: int) -> tuple[int, int] | None:
        """Find ``chunk_text`` in ``text`` at or after ``cursor``.

        Whitespace runs in the chunk match any whitespace run in the source, so a
        chunk whose pieces were re-joined with a single separator still maps back
        to its verbatim span. A single search finds the earliest such span; an exact
        ``str.find`` first would skip it for a later exact match of the collapsed text.
        """
        pattern = r"\s+".join(re.escape(token) for token in chunk_text.split())
        match = re.compile(pattern).search(text, cursor)
        return (match.start(), match.end()) if match else None

    def _fit(self, text: str, start: int, end: int) -> list[tuple[int, int]]:
        """Split the source span ``[start, end)`` into spans of at most ``chunk_size``.

        Chunks are measured with their separators collapsed to one character but
        reported with the verbatim source text, so a run of whitespace can push a
        chunk past ``chunk_size``. Such a span is cut at its last whitespace that
        fits (or hard cut when there is none); the cut whitespace is dropped.
        """
        spans: list[tuple[int, int]] = []
        while end - start > self.chunk_size:
            limit = start + self.chunk_size
            cut = max(
                (i for i in range(start + 1, limit + 1) if text[i].isspace()),
                default=limit,
            )
            piece_end = len(text[start:cut].rstrip()) + start
            spans.append((start, piece_end))
            start = cut
            while start < end and text[start].isspace():
                start += 1
        if start < end:
            spans.append((start, end))
        return spans

    def chunk_document(self, document: Document) -> list[Chunk]:
        text = document.text
        if not text.strip():
            return []

        raw_chunks = self._split_text(text, self.separators)
        chunks: list[Chunk] = []
        cursor = 0
        floor = 0

        for raw_chunk in raw_chunks:
            chunk_text = raw_chunk.strip()
            if not chunk_text:
                continue
            metadata: dict[str, Any] = {**document.metadata, "chunker": "recursive"}
            # Search forward from the earliest position the chunk can start at so
            # that repeated phrases resolve to the right span: overlapping chunks
            # start after the previous start and at most ``chunk_overlap`` characters
            # (plus collapsed whitespace) before the previous end.
            span = self._locate(text, chunk_text, cursor)
            if span is None and self.chunk_overlap and cursor >= floor:
                # Overlap pieces are re-joined with separators that the overlap
                # budget does not count, so fall back to the widest window.
                span = self._locate(text, chunk_text, floor)
            pieces: list[tuple[str, dict[str, Any]]] = [(chunk_text, metadata)]
            if span is not None:
                start, end = span
                # Pieces are re-joined with one separator, which collapses runs
                # of whitespace; use the verbatim source span instead.
                collapsed = (end - start) - len(chunk_text)
                pieces = [
                    (
                        text[a:b],
                        {**metadata, "start_char": a, "end_char": b},
                    )
                    for a, b in self._fit(text, start, end)
                ]
                if self.chunk_overlap:
                    cursor = max(start + 1, end - self.chunk_overlap - collapsed)
                else:
                    cursor = end
                floor = start
            for piece_text, piece_metadata in pieces:
                chunks.append(
                    Chunk(
                        id=f"{document.id}_chunk_{len(chunks)}",
                        doc_id=document.id,
                        text=piece_text,
                        chunk_index=len(chunks),
                        metadata=piece_metadata,
                    )
                )

        return chunks


class SentenceChunker(BaseChunker):
    """Pack whole sentences into chunks of at most ``chunk_size`` characters.

    Sentences end at ``.``, ``!``, ``?`` or ``…`` followed by whitespace, except
    after common abbreviations (``Dr.``, ``vb.``, ``e.g.``) and single initials.
    The overlap is made of whole trailing sentences that fit in ``chunk_overlap``
    characters. A sentence longer than ``chunk_size`` is cut at whitespace.
    Chunk text is the verbatim source span, so
    ``document.text[start_char:end_char] == chunk.text``.
    """

    ABBREVIATIONS = frozenset(
        {
            "dr", "prof", "doç", "sn", "sayın", "mr", "mrs", "ms", "st", "vs",
            "vb", "vd", "bkz", "yy", "no", "tel", "örn", "e.g", "i.e", "etc",
            "cf", "approx",
        }
    )  # fmt: skip
    _BOUNDARY = re.compile(r"[.!?…]+[\"')\]]*(?=\s)")

    def _sentence_spans(self, text: str) -> list[tuple[int, int]]:
        spans: list[tuple[int, int]] = []
        start = len(text) - len(text.lstrip())  # skip leading whitespace
        for match in self._BOUNDARY.finditer(text):
            if self._is_abbreviation(text, match):
                continue
            spans.append((start, match.end()))
            start = match.end()
            while start < len(text) and text[start].isspace():
                start += 1
        if start < len(text):
            spans.append((start, len(text)))
        return [(a, b) for a, b in spans if text[a:b].strip()]

    def _is_abbreviation(self, text: str, match: re.Match[str]) -> bool:
        if not match.group().startswith(".") or match.group().count(".") > 1:
            return False
        word = re.search(r"[\w.]+$", text[: match.start()])
        if word is None:
            return False
        token = word.group().casefold()
        return len(token) == 1 or token in self.ABBREVIATIONS

    def _cut(self, text: str, start: int, end: int) -> list[tuple[int, int]]:
        """Cut one over-long sentence into spans of at most ``chunk_size``."""
        spans: list[tuple[int, int]] = []
        while end - start > self.chunk_size:
            limit = start + self.chunk_size
            cut = max(
                (i for i in range(start + 1, limit + 1) if text[i].isspace()),
                default=limit,
            )
            spans.append((start, len(text[start:cut].rstrip()) + start))
            start = cut
            while start < end and text[start].isspace():
                start += 1
        if start < end:
            spans.append((start, end))
        return spans

    def chunk_document(self, document: Document) -> list[Chunk]:
        text = document.text
        sentences: list[tuple[int, int]] = []
        for a, b in self._sentence_spans(text):
            sentences.extend(self._cut(text, a, b))

        spans: list[tuple[int, int]] = []
        first = 0
        while first < len(sentences):
            last = first
            while (
                last + 1 < len(sentences)
                and sentences[last + 1][1] - sentences[first][0] <= self.chunk_size
            ):
                last += 1
            spans.append((sentences[first][0], sentences[last][1]))
            if last + 1 >= len(sentences):
                break
            # Restart at the earliest sentence that keeps the overlap small enough
            # and still leaves room for the next new sentence; always move forward.
            nxt = last + 1
            while (
                nxt - 1 > first
                and sentences[last][1] - sentences[nxt - 1][0] <= self.chunk_overlap
                and sentences[last + 1][1] - sentences[nxt - 1][0] <= self.chunk_size
            ):
                nxt -= 1
            first = nxt

        return [
            Chunk(
                id=f"{document.id}_chunk_{index}",
                doc_id=document.id,
                text=text[a:b],
                chunk_index=index,
                metadata={
                    **document.metadata,
                    "start_char": a,
                    "end_char": b,
                    "chunker": "sentence",
                },
            )
            for index, (a, b) in enumerate(spans)
        ]


def get_chunker(
    name: str, chunk_size: int = 500, chunk_overlap: int = 50
) -> BaseChunker:
    """Factory function for retrieving a chunker instance by name."""
    clean_name = name.lower().strip()
    if clean_name == "fixed":
        return FixedSizeChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    elif clean_name in ["recursive", "recursive_character"]:
        return RecursiveCharacterChunker(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
    elif clean_name == "sentence":
        return SentenceChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    else:
        raise ValueError(
            f"Unknown chunking strategy '{name}'. "
            "Supported strategies: 'fixed', 'recursive', 'sentence'"
        )
