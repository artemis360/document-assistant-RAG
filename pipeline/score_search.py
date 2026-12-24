"""Milestone 2: Search. Scoring the search.

This file scores one search: did it find the places where your questions
file says the answer is?

`python run_eval.py` calls retrieval_scores for every question that has
sources, and averages the results into the recall and precision columns
of results.csv.
"""

from helpers.shapes import Chunk, Source


def retrieval_scores(found: list[Chunk], expected: list[Source]) -> tuple[float | None, float | None]:
    """Score one search: return (recall, precision), each between 0 and 1.

    `found` is what search returned. `expected` is where your questions file
    says the answer is. A chunk counts as relevant when it comes from an
    expected file and the expected page is inside the chunk's pages
    (from chunk.first_page to chunk.last_page).

    Recall: of the expected places, what share did the search find?
    Precision: of the chunks the search returned, what share were relevant?

    If the search returned nothing, precision is 0.
    """
    if not found:
        return (0.0 if expected else None), 0.0

    def is_relevant(chunk: Chunk, place: Source) -> bool:
        return (chunk.source == place.source
                and chunk.first_page <= place.first_page <= chunk.last_page)

    # Recall: of the expected places, how many did at least one chunk cover?
    if expected:
        places_found = sum(1 for place in expected if any(is_relevant(c, place) for c in found))
        recall = places_found / len(expected)
    else:
        recall = None  # a question with no answer in the documents has nothing to find

    # Precision: of the chunks returned, how many cover an expected place?
    relevant_chunks = sum(1 for c in found if any(is_relevant(c, place) for place in expected))
    precision = relevant_chunks / len(found)
    return recall, precision