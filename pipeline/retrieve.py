"""Milestone 2: Search. Pipeline step 5: retrieve.

This file finds the chunks most likely to hold the answer to a question.

`search` is called for every question, by the app and by the tests. Which
kind of search it runs is set by search_mode in settings.toml, so you can
switch between them and compare.

The starter can only search by shared words. In this milestone you build
search by meaning, measure it, then add one improvement and measure again.
"""

from helpers import config
from helpers.shapes import Chunk
from pipeline import store
from pipeline.embed import embed


def search(question: str, k: int) -> list[Chunk]:
    """Return the k chunks most likely to answer the question, best first."""
    mode = config.settings.search_mode
    match mode:
        case "shared_words":
            return search_by_shared_words(question, k)
        case "meaning":
            return search_by_meaning(question, k)
        case "improved":
            return search_improved(question, k)
        case _:
            raise ValueError(f'search_mode in settings.toml is "{mode}". It should be "shared_words", "meaning" or "improved".')


def search_by_shared_words(question: str, k: int) -> list[Chunk]:
    """The starter search: rank chunks by how many of the question's words they contain.

    It reads every chunk and counts. A chunk that says the same thing in
    different words scores zero.
    """
    question_words = set(question.lower().split())
    scored = []
    for chunk in store.all_chunks():
        chunk_words = set(chunk.text.lower().split())
        chunk.score = len(question_words & chunk_words)
        scored.append(chunk)
    scored.sort(key=lambda chunk: chunk.score, reverse=True)
    return scored[:k]


def search_by_meaning(question: str, k: int) -> list[Chunk]:
    """Search with embeddings: find the chunks whose meaning is closest to the question's.

    1. Turn the question into a vector with the same embedding model used for the chunks.
    2. Ask Pinecone for the k chunks whose vectors are closest (cosine similarity).
    """
    vector = embed([question])[0]
    return store.search_by_meaning(vector, k)


def search_improved(question: str, k: int) -> list[Chunk]:
    """Hybrid search: merge a search by meaning and a search by keyword, by rank.

    1. Run both searches, each asked for more than k chunks (a wider net).
    2. Give each chunk points from each list it appears on: 1 / (60 + its rank).
       This is reciprocal rank fusion. It uses positions, not scores, because the
       two searches score on different scales.
    3. Add up each chunk's points, sort best first, and keep the top k.
       A chunk that ranks well on both lists beats one that is first on only one.
    """
    wide = k * 3  # look further down each list before merging
    by_meaning = search_by_meaning(question, wide)
    by_keyword = store.search_by_keyword(question, wide)

    points: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    for results in (by_meaning, by_keyword):
        for rank, chunk in enumerate(results, start=1):
            points[chunk.id] = points.get(chunk.id, 0.0) + 1 / (60 + rank)
            chunks.setdefault(chunk.id, chunk)

    best_ids = sorted(points, key=points.get, reverse=True)[:k]
    merged = []
    for chunk_id in best_ids:
        chunk = chunks[chunk_id]
        chunk.score = points[chunk_id]
        merged.append(chunk)
    return merged