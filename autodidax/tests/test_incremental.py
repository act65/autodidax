"""The claims: the answer is that of f, and it takes less work."""
import numpy as np
import pytest

from autodidax.core import primitives as P
from autodidax.core.primitives import exp, matmul, minimum, reduce_sum, sin
from autodidax.tools.analysis import flops
from autodidax.tools.incremental import incremental, update_rules
from autodidax.tools.vjp import grad

from autodidax.tests.cases import CASES

rng = np.random.default_rng(0)

def test_every_primitive_has_a_rule():
    assert {x for x in vars(P).values() if isinstance(x, P.Primitive)} - set(update_rules) == set()

@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_same_answer(case):
    """for changes of one element, several, all of them and none"""
    args = case.args()
    run = incremental(case.f)
    np.testing.assert_allclose(run(*args), case.np_f(*args))
    assert run.operations == run.total == flops(case.f)(*args)
    for i in range(12):
        new = case.args(seed=i + 1)
        old, args = args, [np.where(rng.uniform(size=np.shape(a)) < [0., 0.2, 1.][i % 3], n, a) for a, n in zip(args, new)]
        out = run(*args)
        assert np.shape(out) == np.shape(case.np_f(*args))
        np.testing.assert_allclose(out, case.np_f(*args), rtol=1e-12)
        assert run.operations <= run.total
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
    assert run.operations == run.total / 20
    assert np.flatnonzero(run.changed[-1]).tolist() == [3]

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
