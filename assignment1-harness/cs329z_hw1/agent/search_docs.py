from dataclasses import dataclass

from cs329z_hw1.tokens import count_tokens

from cs329z_hw1.pipelines.bm25 import (
    BM25Index,
    build_bm25,
    search_bm25
)


CHUNK_TOKENS = 300
SNIPPET_TOKENS = 150
WINDOW_TOKENS = 1000
MAX_WINDOW_TOKENS = 1500


@dataclass
class DocChunk:

    doc_id: str
    title: str
    text: str
    start_line: int
    end_line: int


@dataclass
class DocIndex:

    bm25: BM25Index
    chunks: list[DocChunk]
    docs_by_id: dict[str, dict]


def build_doc_index(docs: list[dict]) -> DocIndex:

    chunks = []

    docs_by_id = {}

    for doc in docs:

        doc_id = doc["doc_id"]

        title = doc["title"]

        lines = doc["text"].splitlines()

        docs_by_id[doc_id] = {
            "title": title,
            "lines": lines
        }

        current_lines = []

        start_line = 1

        for line_number, line in enumerate(
            lines,
            start=1
        ):

            candidate = "\n".join(
                current_lines + [line]
            )

            if (
                current_lines
                and count_tokens(candidate) > CHUNK_TOKENS
            ):

                chunks.append(
                    DocChunk(
                        doc_id=doc_id,
                        title=title,
                        text="\n".join(current_lines),
                        start_line=start_line,
                        end_line=line_number - 1
                    )
                )

                current_lines = []

                start_line = line_number

            current_lines.append(line)

        if current_lines:

            chunks.append(
                DocChunk(
                    doc_id=doc_id,
                    title=title,
                    text="\n".join(current_lines),
                    start_line=start_line,
                    end_line=len(lines)
                )
            )

    bm25 = build_bm25(
        [
            chunk.title + "\n" + chunk.text
            for chunk in chunks
        ]
    )

    return DocIndex(
        bm25=bm25,
        chunks=chunks,
        docs_by_id=docs_by_id
    )


def make_snippet(
    text: str,
    query: str,
    max_tokens: int = SNIPPET_TOKENS
) -> str:

    if count_tokens(text) <= max_tokens:

        return text

    # Find the position of a query term

    lower_text = text.lower()

    positions = [
        lower_text.find(term)
        for term in query.lower().split()
        if term in lower_text
    ]

    position = min(positions) if positions else 0

    start = max(0, position - 150)

    snippet = text[start:start + 1200]

    while count_tokens(snippet) > max_tokens:

        snippet = snippet[:-1]

    return snippet


def search_docs(
    index: DocIndex,
    query: str,
    k: int = 5
) -> list[dict]:

    ranked = search_bm25(
        index.bm25,
        query,
        k
    )

    results = []

    for chunk_id, score in ranked:

        chunk = index.chunks[chunk_id]

        results.append(
            {
                "doc_id": chunk.doc_id,
                "title": chunk.title,
                "snippet": make_snippet(
                    chunk.text,
                    query
                ),
                "start_line": chunk.start_line,
                "end_line": chunk.end_line,
                "score": score
            }
        )

    return results


def read_doc(
    index: DocIndex,
    doc_id: str,
    start_line: int = 1
) -> dict:

    if doc_id not in index.docs_by_id:

        raise LookupError(
            f"Unknown document: {doc_id}"
        )

    doc = index.docs_by_id[doc_id]

    lines = doc["lines"]

    total_lines = len(lines)

    if not 1 <= start_line <= total_lines:

        raise ValueError(
            f"Invalid start_line: {start_line}"
        )

    selected_lines = []

    for i in range(
        start_line - 1,
        total_lines
    ):

        candidate = "\n".join(
            selected_lines + [lines[i]]
        )

        token_count = count_tokens(candidate)

        if token_count > MAX_WINDOW_TOKENS:

            if not selected_lines:

                raise ValueError(
                    "A single line exceeds the token limit."
                )

            break

        if (
            selected_lines
            and token_count > WINDOW_TOKENS
        ):

            break

        selected_lines.append(lines[i])

    end_line = (
        start_line + len(selected_lines) - 1
    )

    return {
        "doc_id": doc_id,
        "title": doc["title"],
        "start_line": start_line,
        "end_line": end_line,
        "total_lines": total_lines,
        "text": "\n".join(selected_lines)
    }