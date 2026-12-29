import numpy as np
import pytest

pytest.importorskip("jax")

from autodidax.core import primitives as P
from autodidax.core.primitives import exp, matmul, reduce_sum, sin
from autodidax.interpreters.xla import jit, xla_call_p, xla_translations
from autodidax.tools.jaxprog import make_jaxpr
from autodidax.tools.jvp import grad
from autodidax.tools.vmap import vmap

from autodidax.tests.cases import CASES

def test_every_primitive_has_a_translation():
    assert {x for x in vars(P).values() if isinstance(x, P.Primitive)} <= set(xla_translations)

@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int32])
def test_matches_eval(case, dtype):
    args = case.args(dtype=dtype)
    with np.errstate(all='ignore'):
        try:
            expected = np.asarray(case.f(*args))
        except ValueError:
            pytest.skip("numpy does not support this operation for this dtype")
    if not np.all(np.isfinite(expected)):
        pytest.skip("division by zero")
    actual = jit(case.f)(*args)
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-13 if dtype != np.float32 else 1e-5)

def test_traces_once_per_type():
    calls = []
    f = jit(lambda x: calls.append(1) or x * 2.)
    assert f(1.) == 2. and f(3.) == 6.
    assert len(calls) == 1
    np.testing.assert_allclose(f(np.ones(2)), [2., 2.])
    assert len(calls) == 2

def test_pytrees_and_array_constants():
    c = np.array([1., 2.])
    out = jit(lambda d: {'y': d['a'] / c, 'z': [d['b']]})({'a': np.ones(2), 'b': 3.})
    np.testing.assert_allclose(out['y'], [1., 0.5])
    assert out['z'][0] == 3.

X = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]])
W = np.array([[1., -2., 0.5], [0.3, 1., 2.]])
def f(x): return reduce_sum(sin(matmul(W, x)) * exp(reduce_sum(x)))

@pytest.mark.parametrize("transform", [
    lambda f: jit(vmap(grad(f))), lambda f: vmap(jit(grad(f))), lambda f: vmap(grad(jit(f))),
    lambda f: jit(vmap(jit(grad(jit(f))))),
], ids=["jit_vmap_grad", "vmap_jit_grad", "vmap_grad_jit", "all"])
def test_composes(transform):
    np.testing.assert_allclose(transform(f)(X), vmap(grad(f))(X))

def test_second_derivative():
    assert np.isclose(grad(grad(jit(lambda x: x * sin(x))))(0.7), 2 * np.cos(0.7) - 0.7 * np.sin(0.7))

def test_vmap_with_unmapped_argument():
    x, y = np.arange(3.), np.array([1., 10.])
    np.testing.assert_allclose(vmap(jit(lambda x, y: x - y), (0, None))(x, y), x[:, None] - y)

def test_is_a_single_equation():
    jaxpr, _, _ = make_jaxpr(jit(lambda x: sin(sin(x))), 1.)
    assert [e.primitive for e in jaxpr.eqns] == [xla_call_p]
