import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reviewlens.embed import LSAEmbedder
from reviewlens.ingest import Chunk
from reviewlens.retrieve import BM25, HybridRetriever, Retrieved
from reviewlens.store import NumpyStore

CHUNKS = [
    Chunk("r1#0", "r1", "The battery lasts all day and charges quickly.", rating=5),
    Chunk("r2#0", "r2", "Screen is dim but the battery is fine.", rating=3),
    Chunk("r3#0", "r3", "Delivery was late and the box arrived damaged.", rating=1),
    Chunk("r4#0", "r4", "Battery battery battery, nothing else to say here.", rating=2),
]


@pytest.fixture(scope="module")
def retriever():
    embedder = LSAEmbedder(dims=8)
    embedder.fit([c.text for c in CHUNKS])
    store = NumpyStore()
    store.add(CHUNKS, embedder.encode([c.text for c in CHUNKS]))
    return HybridRetriever(store, embedder)


def test_bm25_scores_the_matching_chunk_and_leaves_the_rest_at_zero():
    bm25 = BM25(CHUNKS)
    scores = bm25.scores("battery")
    by_id = dict(zip([c.id for c in CHUNKS], scores))
    assert by_id["r3#0"] == 0.0
    assert by_id["r1#0"] > 0 and by_id["r2#0"] > 0 and by_id["r4#0"] > 0


def test_bm25_rewards_more_occurrences_of_the_term():
    # r4 says "battery" three times, r1 once, and both chunks are the same length,
    # so length normalisation does not explain the difference.
    bm25 = BM25(CHUNKS)
    scores = bm25.scores("battery")
    by_id = dict(zip([c.id for c in CHUNKS], scores))
    assert len(CHUNKS[3].text.split()) == len(CHUNKS[0].text.split())
    assert by_id["r4#0"] > by_id["r1#0"]


def test_bm25_ignores_query_terms_that_are_not_in_the_corpus():
    bm25 = BM25(CHUNKS)
    assert bm25.scores("quantum").sum() == 0.0


def test_bm25_coverage_is_one_when_every_query_term_is_present():
    bm25 = BM25(CHUNKS)
    assert bm25.coverage("battery screen", 1) == pytest.approx(1.0)


def test_bm25_coverage_is_zero_when_no_query_term_is_present():
    bm25 = BM25(CHUNKS)
    assert bm25.coverage("battery", 2) == 0.0


def test_bm25_coverage_counts_unseen_words_as_informative():
    bm25 = BM25(CHUNKS)
    # "battery" is in the corpus, "quantum" is not, so coverage sits between 0 and 1.
    assert 0.0 < bm25.coverage("battery quantum", 0) < 1.0


def test_bm25_coverage_of_an_empty_query_is_zero():
    bm25 = BM25(CHUNKS)
    assert bm25.coverage("the and of", 0) == 0.0


def test_lexical_search_returns_only_chunks_with_the_term(retriever):
    hits = retriever.search("battery", mode="bm25")
    assert {h.chunk.id for h in hits} == {"r1#0", "r2#0", "r4#0"}
    assert all(h.score > 0 for h in hits)


def test_lexical_search_returns_nothing_for_an_unknown_term(retriever):
    assert retriever.search("quantum", mode="bm25") == []


def test_dense_search_returns_scored_hits(retriever):
    hits = retriever.search("battery", mode="dense")
    assert hits and all(isinstance(h, Retrieved) for h in hits)
    assert all(h.score > 0 for h in hits)
    assert all(-1.0 <= h.dense <= 1.0 for h in hits)


def test_hybrid_fuses_both_rankers_and_puts_a_battery_review_first(retriever):
    hits = retriever.search("battery", mode="hybrid")
    assert hits[0].chunk.id in {"r1#0", "r2#0", "r4#0"}
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_search_honours_k(retriever):
    assert len(retriever.search("battery", k=2, mode="hybrid")) == 2


def test_search_returns_nothing_for_a_blank_query(retriever):
    assert retriever.search("", mode="hybrid") == []
    assert retriever.search("   ", mode="bm25") == []


def test_rating_filters_apply_to_the_lexical_ranker(retriever):
    hits = retriever.search("battery", mode="bm25", min_rating=4)
    assert {h.chunk.id for h in hits} == {"r1#0"}

    hits = retriever.search("battery", mode="bm25", max_rating=2)
    assert {h.chunk.id for h in hits} == {"r4#0"}


def test_rating_filters_apply_to_the_hybrid_ranker(retriever):
    hits = retriever.search("battery", mode="hybrid", min_rating=3)
    assert hits and all(h.chunk.rating >= 3 for h in hits)


def test_dense_similarity_matches_the_score_the_store_returns(retriever):
    qv = retriever.embedder.encode(["battery"])[0]
    chunks, vecs = retriever.store.all_vectors()
    expected = {c.id: float(v @ qv) for c, v in zip(chunks, vecs)}
    hits = retriever.search("battery", mode="hybrid")
    assert hits
    for h in hits:
        assert h.dense == pytest.approx(expected[h.chunk.id], abs=1e-9)


def test_unknown_retrieval_mode_is_refused(retriever):
    # An unknown mode used to return no results, which reads as "nothing
    # matched" instead of "that mode does not exist".
    with pytest.raises(ValueError, match="unknown retrieval mode"):
        retriever.search("battery", mode="dense2")
    assert retriever.search("battery", mode="dense")
