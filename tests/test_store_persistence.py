"""The on-disk numpy store: what `--store-path` writes and reads back."""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reviewlens.ingest import Chunk
from reviewlens.store import ChromaStore, NumpyStore, get_store

CHUNKS = [
    Chunk("a#0", "a", "battery dies quickly", rating=1),
    Chunk("b#0", "b", "screen is lovely", rating=5),
]
VECTORS = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)


def test_a_store_without_a_path_keeps_nothing_on_disk(tmp_path):
    store = NumpyStore()
    store.add(CHUNKS, VECTORS)
    assert store.count() == 2
    assert os.listdir(tmp_path) == []


def test_a_persisted_store_reloads_the_same_chunks_and_vectors(tmp_path):
    path = str(tmp_path / "index")
    first = NumpyStore(path)
    first.add(CHUNKS, VECTORS)

    second = NumpyStore(path)
    assert second.count() == 2
    chunks, vectors = second.all_vectors()
    assert [c.id for c in chunks] == ["a#0", "b#0"]
    assert [c.rating for c in chunks] == [1, 5]
    assert np.allclose(vectors, VECTORS)


def test_query_ranks_by_similarity_and_honours_rating_filters(tmp_path):
    store = NumpyStore()
    store.add(CHUNKS, VECTORS)

    hits = store.query(np.array([1.0, 0.0, 0.0], dtype=np.float32), 2)
    assert [c.id for c, _ in hits] == ["a#0", "b#0"]

    only_good = store.query(np.array([1.0, 0.0, 0.0], dtype=np.float32), 2, min_rating=4)
    assert [c.id for c, _ in only_good] == ["b#0"]


def test_an_empty_store_returns_no_hits():
    assert NumpyStore().query(np.zeros(3, dtype=np.float32), 5) == []


def test_the_factory_returns_the_numpy_store_by_default(tmp_path):
    assert isinstance(get_store(), NumpyStore)
    assert isinstance(get_store("numpy", str(tmp_path / "i")), NumpyStore)


def test_asking_for_chroma_without_it_installed_says_what_to_do():
    try:
        import chromadb  # noqa: F401
    except ModuleNotFoundError:
        try:
            ChromaStore()
        except ModuleNotFoundError as error:
            assert "pip install chromadb" in str(error)
        else:                                     # pragma: no cover
            raise AssertionError("expected a ModuleNotFoundError")
    else:                                         # pragma: no cover
        assert isinstance(ChromaStore(), ChromaStore)
