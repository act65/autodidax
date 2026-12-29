import itertools as it

import numpy as np
import pytest

from autodidax.core.primitives import add_p, matmul, min_p, mul, reduce_sum, sin
from autodidax.tools.jaxprog import make_jaxpr
from autodidax.tools.tropical import tropical
from autodidax.tools.vjp import grad
from autodidax.tools.vmap import vmap
from autodidax.utils.prog import eval_jaxpr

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

def random_graph(n=5, seed=0):
    rng = np.random.default_rng(seed)
    W = np.where(rng.uniform(size=(n, n)) < 0.5, rng.uniform(1, 10, (n, n)), inf)
    np.fill_diagonal(W, 0.)
    return W

def path_lengths(W):
    """An ordinary matrix power. But in tropical algebra: the lengths of the shortest paths."""
    for _ in range(3): W = W @ W
    return W

def shortest_path(W, i, j):
    """try all of them"""
    n = len(W)
    paths = ((i, *m, j) for k in range(n - 1)
             for m in it.permutations(set(range(n)) - {i, j}, k)) if i != j else [(i,)]
    return min((sum(W[a, b] for a, b in zip(p, p[1:])), p) for p in paths)

def test_shortest_paths():
    W = random_graph()
    expected = [[shortest_path(W, i, j)[0] for j in range(5)] for i in range(5)]
    np.testing.assert_allclose(tropical(path_lengths)(W), expected)

@pytest.mark.parametrize("seed", range(3))
def test_gradient_of_path_length_is_the_path(seed):
    """d length(i, j) / d W[a, b] is 1 if the edge (a, b) is on the shortest path, or else 0."""
    W = random_graph(seed=seed)
    n_tested = 0
    for i, j in it.permutations(range(5), 2):
        length, path = shortest_path(W, i, j)
        if length == inf: continue
        n_tested += 1
        e_i, e_j = (np.where(np.arange(5) == k, 0., inf) for k in (i, j))  # tropical basis vectors
        g = grad(tropical(lambda W: e_i @ path_lengths(W) @ e_j))(W)
        on_path = np.zeros((5, 5))
        for a, b in zip(path, path[1:]): on_path[a, b] = 1.
        off_diagonal = ~np.eye(5, dtype=bool)  # W[a, a] is waiting at a, which is free
        np.testing.assert_allclose(g[off_diagonal], on_path[off_diagonal])
    assert n_tested > 5

def test_composes():
    # a tropical polynomial: min(2x + 1, x + 3, 7), with slopes 2, 1, 0
    p = tropical(lambda x: 1. * x ** 2 + 3. * x + 7.)
    x = np.array([0., 3., 10.])
    np.testing.assert_allclose(vmap(p)(x), [1., 6., 7.])
    np.testing.assert_allclose(vmap(grad(p))(x), [2., 1., 0.])
    jaxpr, consts, _ = make_jaxpr(p, 3.)
    assert eval_jaxpr(jaxpr, [*consts, 3.]) == [6.]

def test_operations_on_constants_are_recorded_by_make_jaxpr():
    """There are two dynamic traces here. The rules of the inner one need to use the outer one."""
    c = np.float64(1.)
    jaxpr, _, _ = make_jaxpr(tropical(lambda x: x + mul(c, c)), 3.)
    assert [eqn.primitive for eqn in jaxpr.eqns] == [add_p, min_p]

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
