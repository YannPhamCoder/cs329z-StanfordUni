import math

from collections import Counter, defaultdict
from dataclasses import dataclass

from cs329z_hw1.tokenizer import tokenize



@dataclass
class BM25Index:

    postings: dict[str, dict[int, int]]

    doc_lengths: list[int]

    avgdl: float

    num_docs: int

    idf: dict[str, float]



def build_bm25(docs: list[str]) -> BM25Index:

    postings = defaultdict(dict)

    doc_lengths = []

    num_docs = len(docs)

    total_length = 0

    for doc_id, doc in enumerate(docs):

        tokens = tokenize(doc)

        doc_length = len(tokens)

        doc_lengths.append(doc_length)

        total_length += doc_length

        term_freqs = Counter(tokens)

        for term, freq in term_freqs.items():

            postings[term][doc_id] = freq

    avgdl = (
        total_length / num_docs
        if num_docs > 0
        else 0.0
    )

    idf = {}

    for term, posting in postings.items():

        nt = len(posting)

        idf[term] = math.log(
            1 + (num_docs - nt + 0.5)
            / (nt + 0.5)
        )

    return BM25Index(
        postings=dict(postings),
        doc_lengths=doc_lengths,
        avgdl=avgdl,
        num_docs=num_docs,
        idf=idf
    )


def search_bm25(
    index: BM25Index,
    query: str,
    k: int
) -> list[tuple[int, float]]:

    if k <= 0 or index.avgdl == 0:
        return []

    k1 = 1.5
    b = 0.75

    query_terms = set(tokenize(query))

    scores = defaultdict(float)

    for term in query_terms:

        posting = index.postings.get(term)

        if not posting:
            continue

        idf = index.idf[term]

        for doc_id, freq in posting.items():

            doc_length = index.doc_lengths[doc_id]

            numerator = freq * (k1 + 1)

            denominator = freq + k1 * (
                1 - b
                + b * doc_length / index.avgdl
            )

            score = idf * numerator / denominator

            scores[doc_id] += score

    ranked = sorted(
        scores.items(),
        key=lambda item: (-item[1], item[0])
    )

    return ranked[:k]