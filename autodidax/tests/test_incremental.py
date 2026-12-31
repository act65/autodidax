"""The claims: the answer is that of f, and it takes less work."""
import numpy as np
import pytest

from autodidax.core import primitives as P
from autodidax.core.primitives import exp, matmul, minimum, reduce_min, reduce_sum, sin
from autodidax.tools.analysis import flops
from autodidax.tools.incremental import incremental, update_rules
from autodidax.tools.vjp import grad

from autodidax.tests.cases import CASES

rng = np.random.default_rng(0)

def test_every_primitive_has_a_rule():
    assert {x for x in vars(P).values() if isinstance(x, P.Primitive)} - set(update_rules) == set()

@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
@pytest.mark.parametrize("memory", [10 ** 7, 0])
def test_same_answer(case, memory):
    """for changes of one element, several, all of them and none"""
    args = case.args()
    run = incremental(case.f, memory)
    np.testing.assert_allclose(run(*args), case.np_f(*args))
    assert run.operations == run.total == flops(case.f)(*args)
    for i in range(12):
        new = case.args(seed=i + 1)
        old, args = args, [np.where(rng.uniform(size=np.shape(a)) < [0., 0.2, 1.][i % 3], n, a) for a, n in zip(args, new)]
        out = run(*args)
        assert np.shape(out) == np.shape(case.np_f(*args))
        np.testing.assert_allclose(out, case.np_f(*args), rtol=1e-12)
        assert run.operations <= run.total
        assert run.operations == sum(run.work)
        if all(map(np.array_equal, old, args)): assert run.operations == 0
        np.testing.assert_array_equal(run.changed[-1], case.np_f(*args) != case.np_f(*old))

W1, W2 = rng.normal(size=(5, 7)), rng.normal(size=(7, 2))
network = lambda X: reduce_sum(sin(sin(X @ W1) @ W2), 1)

def test_one_row_of_a_batch():
    X = rng.normal(size=(20, 5))
    run = incremental(network)
    run(X)
    X = X.copy(); X[3, 2] = 0.
    out = run(X)
    np.testing.assert_allclose(out, network(X), rtol=1e-12)
    # X @ W1: a sum of 5 terms (0 1)(2 3) 4, of which number 2 changed. So 1 product and 3 additions, 7 times
    # then 7 sines, 2 sums of which all 7 terms changed, 2 sines and 1 addition
    assert run.operations == 7 * 4 + 7 + 2 * 13 + 2 + 1
    assert run.operations < run.total / 20
    assert np.flatnonzero(run.changed[-1]).tolist() == [3]

def test_one_input_of_a_dense_layer():
    """All of the results change, but only one term of each sum"""
    W = rng.normal(size=(32, 64))
    run, x = incremental(lambda x: W @ x), rng.normal(size=64)
    run(x)
    for k in 1, 2, 64:
        x = x.copy(); x[rng.permutation(64)[:k]] += 1.
        out = run(x)
        np.testing.assert_allclose(out, W @ x, rtol=1e-12)
        assert run.changed[-1].all() and run.work == [run.operations]
        if k == 1: assert run.operations == 32 * (1 + 6)
        if k == 64: assert run.operations == run.total == 32 * 127
    # or one of the weights, for the input that stays the same
    run = incremental(matmul)
    run(W, x)
    V = W.copy(); V[3, 5] = 0.
    np.testing.assert_allclose(run(V, x), V @ x, rtol=1e-12)
    assert run.operations == 1 + 6 and np.flatnonzero(run.changed[-1]).tolist() == [3]

@pytest.mark.parametrize("n", [1, 2, 3, 5, 6, 7, 8, 13])
@pytest.mark.parametrize("memory", [10 ** 7, 0])
def test_errors_do_not_pile_up(n, memory):
    """The answer is exactly that of a fresh start. Adding differences to the old sum fails this: there is a 10^20 in the past"""
    W = rng.normal(size=(4, n))
    f = lambda x: reduce_sum(sin(W @ x)) + reduce_sum(x)
    run, x = incremental(f, memory), rng.normal(size=n)
    run(x)
    for i in range(60):
        x = x.copy()
        x[rng.integers(n)] = 1e20 if i % 7 == 3 else rng.normal()
        assert run(x) == incremental(f)(x)

def test_minimum_stops_halfway():
    run, x = incremental(lambda x: reduce_min(x, 0)), np.array([5., 1., 7., 6., 9., 8., 4., 3.])
    run(x)
    x = x.copy(); x[0] = 2.   # the smallest of (2, 1) is still 1
    assert run(x) == 1. and run.operations == 1 and not run.changed[-1]
    x = x.copy(); x[1] = 10.
    assert run(x) == 2. and run.operations == 3

def test_infinite_terms_come_and_go():
    run = incremental(lambda x: reduce_sum(x, 0))
    assert [run(np.array([1., v, 3.])) for v in (2., np.inf, 5.)] == [6., np.inf, 9.]

def test_without_memory_for_the_sums():
    """The same answers, but every sum with a change in it is computed as a whole"""
    W = rng.normal(size=(8, 16))
    f = lambda X: reduce_sum(X @ W, 1)
    X = rng.normal(size=(5, 8))
    Y = X.copy(); Y[2, 3] = 0.
    small, large, medium = incremental(f, memory=0), incremental(f), incremental(f, memory=2 * 5 * 16)
    for run in small, large, medium: run(X)
    out = large(Y)
    for run in small, medium, incremental(f): np.testing.assert_array_equal(run(Y), out)
    assert (len(small.trees), len(medium.trees), len(large.trees)) == (0, 1, 2)
    assert small.operations == 16 * 15 + 15 and large.operations == 16 * (1 + 3) + 15

def test_large_sums_in_blocks(monkeypatch):
    from autodidax.tools import incremental as module
    A, x = rng.normal(size=(9, 5)), rng.normal(size=5)
    whole = incremental(matmul, memory=0)(A, x)
    monkeypatch.setattr(module, "BLOCK", 12)  # two rows at a time
    run = incremental(matmul, memory=0)
    np.testing.assert_array_equal(run(A, x), whole)
    np.testing.assert_allclose(whole, A @ x, rtol=1e-12)

def test_stops_where_nothing_changes():
    f = lambda x, y: exp(minimum(x, y)) * 2.
    run = incremental(f)
    run(1., 5.)
    assert run(1., 7.) == f(1., 7.) and run.operations == 1
    assert run(0., 7.) == f(0., 7.) and run.operations == 3

def test_remembers_the_last_call_and_not_the_first():
    run = incremental(lambda x: x * x)
    assert [run(x) for x in (1., 2., 1., 3.)] == [1., 4., 1., 9.]

def test_arrays_that_are_changed_in_place():
    x = np.arange(4.)
    run = incremental(lambda x: x * 2.)
    out = run(x)
    out[:] = 0.
    x[1] = 10.
    np.testing.assert_array_equal(run(x), [0., 20., 4., 6.])

def test_nan_is_not_a_change():
    run = incremental(lambda x: x * np.array([np.nan, 1.]))
    run(np.ones(2))
    run(np.array([5., 1.]))
    assert not run.changed[-1].any()

def test_new_shapes_start_over():
    run = incremental(reduce_sum)
    assert run(np.ones(3)) == 3. and run(np.ones(5)) == 5. and run(np.ones(5, int)) == 5

def test_gradients_and_pytrees():
    loss = lambda params, X: reduce_sum((X @ params['w'] + params['b']) ** 2)
    params, X = {'w': np.ones(5), 'b': 0.}, rng.normal(size=(20, 5))
    run = incremental(grad(loss))
    run(params, X)
    X = X.copy(); X[0] = 0.
    g, expected = run(params, X), grad(loss)(params, X)
    for k in params: np.testing.assert_allclose(g[k], expected[k], rtol=1e-9)
    assert run.operations < run.total
