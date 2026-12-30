import warnings

import numpy as np
import pytest

from autodidax.core.primitives import exp, greater, less, log, matmul, minimum, reduce_min, reduce_sum, sin, where
from autodidax.interpreters.secret import LARGEST, Computers, decode, encode
from autodidax.tests.cases import CASES
from autodidax.tools.secret import secret
from autodidax.tools.vjp import grad

ULP = 2. ** -16
rng = np.random.default_rng(0)
IMPOSSIBLE = {"sin", "cos", "exp", "log", "div", "div_ranks", "pow", "pow_inverse", "pow_base"}

@pytest.mark.parametrize("computers", [2, 3, 5])
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_every_primitive(case, computers):
    args = case.args()
    if case.name in IMPOSSIBLE:
        with pytest.raises(TypeError, match="secret|division"): secret(case.f, computers)(*args)
        return
    out, truth = secret(case.f, computers)(*args), case.np_f(*args)
    assert np.shape(out) == np.shape(truth) and np.asarray(out).dtype == (bool if truth.dtype == bool else float)
    np.testing.assert_allclose(out, truth, rtol=0, atol=40 * ULP)

def test_close_calls():
    """The last bit, the sign, and equal numbers"""
    x = np.array([0., ULP, -ULP, 1., -1., 1000., -1000., LARGEST / 2, -LARGEST / 2, 0.5])
    for f, truth in [(less, np.less), (greater, np.greater), (minimum, np.minimum)]:
        a, b = np.meshgrid(x, x)
        np.testing.assert_array_equal(secret(f)(a, b), truth(a, b))

def test_many_products():
    """Each one takes another path through the carries. (With 2^16 as the largest, x y < 2^30 stays in range)"""
    x, y = rng.uniform(-2 ** 14, 2 ** 14, 20000), rng.uniform(-2 ** 14, 2 ** 14, 20000)
    exact = decode(encode(x)) * decode(encode(y))
    error = secret(lambda x, y: x * y)(x, y) - exact
    assert np.abs(error).max() <= ULP and np.abs(error).max() > 0

def test_small_constants():
    x = rng.uniform(-1000, 1000, 1000)
    np.testing.assert_allclose(secret(lambda x: reduce_sum(x) / 1000)(x), x.mean(), atol=1e-2 * 1e-1)
    np.testing.assert_allclose(secret(lambda x: x * 1e-3)(x), x * 1e-3, atol=3e-5)

def uniform(x, bins=64):
    """how many standard deviations the counts are away from equal"""
    counts = np.bincount((np.ravel(x) >> np.uint64(58)).astype(int), minlength=bins)
    expected = np.size(x) / bins
    return (np.sum((counts - expected) ** 2) / expected - (bins - 1)) / np.sqrt(2 * (bins - 1))

def program(x, y): return where(less(x * y, x), x * x, y * 0.001)

@pytest.mark.parametrize("value", [0., 1., -12345.])
def test_what_anyone_sees_is_uniform(value):
    """All that is published, except for the answer. And the pieces of all but one computer"""
    x = np.full(4000, value)
    run = secret(program, seed=1)
    run(x, x)
    assert {reason for reason, _ in run.published} == {"x - a", "y - b", "x + r", "the answer"}
    for reason, numbers in run.published:
        if reason != "the answer": assert abs(uniform(numbers)) < 6, reason
    for pieces in run.pieces:
        for i in range(3): assert abs(uniform(pieces[i])) < 6
        assert abs(uniform(pieces[0] + pieces[2])) < 6
        np.testing.assert_array_equal(decode(np.sum(pieces, 0, np.uint64)), value)

def test_what_anyone_sees_does_not_depend_on_the_input():
    """Many runs with one number. Each bit that is seen is a fair coin, and they don't know about each other"""
    seen = {}
    for value in 0.25, -3.:
        rows = []
        for seed in range(400):
            run = secret(lambda x: x * x, seed=seed)
            run(value)
            rows.append([int(np.ravel(m)[0]) >> 63 for reason, m in run.published if reason != "the answer"] + [int(p) >> 63 for p in run.pieces[0][:2].ravel()])
        seen[value] = np.array(rows)
    for rows in seen.values():
        assert np.all(np.abs(rows.mean(0) - 0.5) < 5 * 0.5 / np.sqrt(400))  # each bit
        together = np.corrcoef(rows.T)
        assert np.all(np.abs(together - np.eye(len(together))) < 5 / np.sqrt(400))

def test_messages():
    x, n = np.ones((10, 10)), 100
    def sent(f, *args):
        run = secret(f)
        run(*args)
        return run.sent
    assert sent(lambda x: x + x - 3., x) == n                   # only the answer
    assert sent(lambda x: 2. * x, x) == 2 * n                   # and one to round
    assert sent(lambda x, y: x @ y, x, x) == 2 * n + n + n      # not 2 n^1.5: x - a is published once

def test_not_the_same_twice():
    a, b = secret(lambda x: x), secret(lambda x: x)
    a(1.), b(1.)
    assert a.pieces[0][0] != b.pieces[0][0]
    assert secret(lambda x: x, seed=0)(1.) == 1.

def test_private_training():
    """The gradient of a loss, without anyone seeing the data"""
    X, y = rng.normal(size=(20, 3)), rng.normal(size=20)
    def loss(w, X, y): return reduce_sum((X @ w - y) ** 2) / 20
    w = np.zeros(3)
    run = secret(grad(loss))
    for _ in range(30): w = w - 0.2 * run(w, X, y)
    exact = np.zeros(3)
    for _ in range(30): exact = exact - 0.2 * grad(loss)(exact, X, y)
    np.testing.assert_allclose(w, exact, atol=1e-3)
    assert np.linalg.norm(exact) > 0.01

def test_relu_network():
    W, V, x = rng.normal(size=(8, 5)), rng.normal(size=(3, 8)), rng.normal(size=5)
    def f(x, W, V): return V @ -minimum(-(W @ x), 0.)
    np.testing.assert_allclose(secret(f)(x, W, V), f(x, W, V), atol=1e-3)
    np.testing.assert_allclose(secret(lambda x: f(x, W, V))(x), f(x, W, V), atol=1e-3)  # a public network

def test_errors():
    with pytest.raises(ValueError, match="2 computers"): secret(lambda x: x, 1)
    with pytest.raises(ValueError, match="between"): secret(lambda x: x)(1e12)
    with pytest.raises(TypeError, match="division by a secret"): secret(lambda x: 1. / x)(2.)
    with pytest.raises(TypeError, match="secret\\(grad"): grad(lambda x: secret(lambda y: y * y)(x))(2.)
    assert secret(lambda x: exp(2.) * x)(1.) == pytest.approx(np.exp(2.), abs=1e-3)  # e^2 is public

def test_no_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        secret(lambda x: where(greater(x, 0.), x ** 3, -x))(np.float64(-2.))
