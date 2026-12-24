"""Theme mining over the vector store."""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reviewlens.embed import LSAEmbedder
from reviewlens.ingest import Chunk
from reviewlens.patterns import mine_topics
from reviewlens.store import NumpyStore


def build(chunks):
    embedder = LSAEmbedder(dims=4)
    embedder.fit([c.text for c in chunks])
    store = NumpyStore()
    store.add(chunks, embedder.encode([c.text for c in chunks]))
    return store


CHUNKS = [
    Chunk("a#0", "a", "battery dies after an hour and charging is slow", rating=1),
    Chunk("b#0", "b", "battery is terrible, it dies every morning", rating=2),
    Chunk("c#0", "c", "screen is bright and the speakers sound good", rating=5),
]


def test_topics_are_mined_from_low_rated_chunks_only():
    topics = mine_topics(build(CHUNKS), k=2)
    ids = {cid for t in topics for cid in t.chunk_ids}
    assert ids == {"a#0", "b#0"}          # the 5-star chunk is excluded


def test_every_topic_has_a_label_a_size_and_an_average_rating():
    topics = mine_topics(build(CHUNKS), k=2)
    assert topics
    for t in topics:
        assert t.label and t.size >= 1
        assert 1.0 <= t.avg_rating <= 3.0
        assert len(t.chunk_ids) == t.size


def test_topics_are_sorted_by_size():
    topics = mine_topics(build(CHUNKS), k=2)
    assert [t.size for t in topics] == sorted((t.size for t in topics), reverse=True)


def test_k_larger_than_the_corpus_is_clamped():
    topics = mine_topics(build(CHUNKS), k=99)
    assert len(topics) <= 2
    assert sum(t.size for t in topics) == 2


def test_a_store_with_no_low_rated_chunks_has_no_topics():
    only_good = [Chunk("g#0", "g", "lovely product", rating=5)]
    assert mine_topics(build(only_good), k=3) == []


def test_an_empty_store_has_no_topics():
    assert mine_topics(NumpyStore(), k=3) == []


def test_a_topic_with_no_distinctive_terms_still_gets_a_label():
    # Both chunks are nothing but stopwords, so there are no terms to name the
    # topic with. The label must not be blank.
    stopword_only = [
        Chunk("s1#0", "s1", "it is what it is", rating=1),
        Chunk("s2#0", "s2", "the and of to", rating=2),
    ]
    topics = mine_topics(build(stopword_only), k=1)
    assert topics
    assert topics[0].label == "no distinctive terms"
