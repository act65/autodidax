import itertools as it

import numpy as np
import pytest

from autodidax.core.primitives import matmul, reduce_sum, sin
from autodidax.tools.tropical import tropical

inf = np.inf

def test_operators():
    assert tropical(lambda x, y: x + y)(2., 5.) == 2.
    assert tropical(lambda x, y: x * y)(2., 5.) == 7.
    assert tropical(lambda x, y: x / y)(2., 5.) == -3.
    assert tropical(lambda x: x ** 3)(2.) == 6.
    assert tropical(lambda x: 10. * x + 11.)(2.) == 11.

def test_semiring_laws():
    a, b, c = np.random.default_rng(0).normal(size=(3, 5))
    same = lambda f, g: np.testing.assert_allclose(tropical(f)(a, b, c), tropical(g)(a, b, c))
    same(lambda a, b, c: a * (b + c), lambda a, b, c: a * b + a * c)
    same(lambda a, b, c: (a + b) + c, lambda a, b, c: a + (b + c))
    same(lambda a, b, c: a + inf, lambda a, b, c: a)            # inf is zero
    same(lambda a, b, c: a * 0., lambda a, b, c: a)             # 0 is one
    same(lambda a, b, c: a * inf, lambda a, b, c: b * inf)      # zero annihilates
    same(lambda a, b, c: (a + b) ** 2, lambda a, b, c: a ** 2 + b ** 2)  # freshman's dream

def test_reductions():
    x = np.array([[3., 1.], [2., 5.]])
    np.testing.assert_array_equal(tropical(lambda x: reduce_sum(x, 0))(x), [2., 1.])
    assert tropical(reduce_sum)(np.zeros((0,))) == inf
    assert tropical(lambda x: x ** 0)(inf) == 0.

def test_shortest_paths():
    """Powers of a weight matrix are shortest paths. Compare to trying all paths."""
    n = 5
    rng = np.random.default_rng(0)
    W = np.where(rng.uniform(size=(n, n)) < 0.5, rng.uniform(1, 10, (n, n)), inf)
    np.fill_diagonal(W, 0.)

    def paths(W):
        for _ in range(3): W = W @ W
        return W

    def brute_force(i, j):
        middles = (m for k in range(n - 1) for m in it.permutations(range(n), k))
        return min(sum(W[a, b] for a, b in zip((i, *m), (*m, j))) for m in middles)
    expected = [[brute_force(i, j) for j in range(n)] for i in range(n)]
    np.testing.assert_allclose(tropical(paths)(W), expected)

@pytest.mark.parametrize("shapes, out", [
    (((2, 3), (3, 4)), (2, 4)), (((3,), (3, 4)), (4,)), (((2, 3), (3,)), (2,)),
    (((3,), (3,)), ()), (((5, 2, 3), (3, 4)), (5, 2, 4))])
def test_matmul_shapes(shapes, out):
    x, y = (np.random.default_rng(0).normal(size=s) for s in shapes)
    actual = tropical(matmul)(x, y)
    assert np.shape(actual) == out
    # an entry of the result, from the definition
    first = (x if x.ndim == 1 else x[(0,) * (x.ndim - 1)]) + (y if y.ndim == 1 else y[:, 0])
    assert np.isclose(actual[(0,) * len(out)], first.min())

def test_undefined_operations_are_nan():
    """also for ints, which have no nan"""
    assert np.all(np.isnan(tropical(sin)(np.array([1, 2]))))
    assert np.isnan(tropical(lambda x: x - 1.)(2.))
