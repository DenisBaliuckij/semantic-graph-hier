import numpy as np

from hiergraph.embedding import cosine
from hiergraph.tests.fixtures import FakeEmbedder


def test_cosine_identical_is_one():
    v = np.array([[1.0, 2, 3]])
    assert np.isclose(cosine(v, v)[0, 0], 1.0)


def test_cosine_zero_vector_safe():
    a = np.array([[0.0, 0, 0]])
    b = np.array([[1.0, 0, 0]])
    assert np.isclose(cosine(a, b)[0, 0], 0.0)


def test_fake_embedder_shape():
    emb = FakeEmbedder({"islands": [1, 0], "movement": [0, 1]})
    out = emb.encode(["islands", "movement", "unknown"])
    assert out.shape == (3, 2)
