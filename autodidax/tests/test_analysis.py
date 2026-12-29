import numpy as np
import pytest

from autodidax.core import primitives as P
from autodidax.core.array import ShapedArray
from autodidax.core.primitives import exp, matmul, minimum, reduce_sum, sin, transpose, where
from autodidax.interpreters.degree import NOT_POLYNOMIAL, ZERO, Degree, degree_rules
from autodidax.interpreters.flops import flop_rules
from autodidax.tools.analysis import degree, flops, flops_by_primitive
from autodidax.tools.jvp import jacfwd
from autodidax.tools.vjp import grad, linearize, vjp
from autodidax.tools.vmap import vmap

from autodidax.tests.cases import CASES

PRIMITIVES = {x for x in vars(P).values() if isinstance(x, P.Primitive)}
all_cases = pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)

@pytest.mark.parametrize("rules", [degree_rules, flop_rules], ids=["degree", "flops"])
def test_every_primitive_has_a_rule(rules):
    assert PRIMITIVES - set(rules) == set()

# --- degree

x, A, c = np.ones(3), np.arange(9.).reshape(3, 3), np.array([1., 0., 2.])

@pytest.mark.parametrize("f, expected, description", [
    (lambda x: x, (1, 1), "linear"),
    (lambda x: matmul(A, x) / 3. - x * c, (1, 1), "linear"),
    (lambda x: reduce_sum(x) + 1., (0, 1), "affine"),
    (lambda x: x + 0., (1, 1), "linear"),
    (lambda x: x * 0., ZERO, "constant"),
    (lambda x: 5., (0, 0), "constant"),
    (lambda x: x ** 0, (0, 0), "constant"),
    (lambda x: matmul(x, matmul(A, x)), (2, 2), "quadratic"),
    (lambda x: matmul(x, matmul(A, x)) + x, (1, 2), "quadratic"),
    (lambda x: (x * x + x) ** 3, (3, 6), "polynomial of degree 6"),
    (lambda x: where(c > 0., x, x * x), (1, 2), "quadratic"),
    (lambda x: where(x > 0., x, x * x), NOT_POLYNOMIAL, "not a polynomial"),
    (lambda x: minimum(x, 0.), NOT_POLYNOMIAL, "not a polynomial"),
    (lambda x: 1. / x, NOT_POLYNOMIAL, "not a polynomial"),
    (lambda x: x ** 0.5, NOT_POLYNOMIAL, "not a polynomial"),
    (lambda x: x * sin(np.float64(2.)), (1, 1), "linear"),
])
def test_degree(f, expected, description):
    d = degree(f)(x)
    assert d == expected and str(d) == description

def test_degree_is_joint():
    assert str(degree(lambda x, y: x + y)(1., 1.)) == "linear"
    assert str(degree(lambda x, y: x * y)(1., 1.)) == "quadratic"
    out = degree(lambda x: {'a': x, 'b': sin(x)})(1.)
    assert str(out['a']) == "linear" and str(out['b']) == "not a polynomial"

@all_cases
def test_degree_is_sound(case):
    """
    Evaluate along a line through the origin: g(t) = f(t x) is a polynomial in t. If f has
    degree at most hi, then differences of order hi + 1 vanish. And no terms below lo means
    that g(t) / t^lo stays bounded.
    """
    args = case.args()
    d = degree(case.f)(*args)
    if d.hi == np.inf: return
    g = lambda t: case.f(*(t * a for a in args))
    n = int(d.hi) + 1
    np.testing.assert_allclose(np.diff([g(t) for t in np.arange(1., n + 2)], n, axis=0), 0, atol=1e-9)
    t = 1e-4
    assert np.all(np.abs(g(t)) <= 1e3 * t ** d.lo)

@pytest.mark.parametrize("case", [c for c in CASES if c.differentiable], ids=lambda c: c.name)
def test_derivatives_are_linear_in_the_tangent(case):
    """Reverse mode transposes programs under the assumption that they are linear. Are they?"""
    primals, tangents = case.args(0), case.args(1)
    y, df = linearize(case.f, *primals)
    assert str(degree(df)(*tangents)) in ("linear", "constant")
    _, f_vjp = vjp(case.f, *primals)
    for d in degree(f_vjp)(np.ones_like(y)):
        assert str(d) in ("linear", "constant")

# --- flops

@pytest.mark.parametrize("f, shapes, expected", [
    (matmul, [(2, 3), (3, 4)], 2 * 4 * (3 + 2)),
    (matmul, [(3,), (3,)], 3 + 2),
    (matmul, [(5, 2, 3), (3,)], 5 * 2 * (3 + 2)),
    (lambda x, y: x * y, [(4, 1), (1, 5)], 20),
    (lambda x: reduce_sum(x), [(4, 5)], 19),
    (lambda x: reduce_sum(x, 0), [(4, 5)], 15),
    (transpose, [(4, 5)], 0),
    (lambda x: exp(sin(x)) + 1., [(7,)], 21),
])
def test_flops(f, shapes, expected):
    assert flops(f)(*(ShapedArray(s, np.float64) for s in shapes)) == expected

def test_flops_by_primitive():
    counts = flops_by_primitive(lambda x: reduce_sum(sin(x) * 2.))(np.ones(10))
    assert counts == {'sin': 10, 'mul': 10, 'reduce_sum': 9}

def test_order_of_matmuls_matters():
    A, B, x = (ShapedArray(s, np.float64) for s in [(50, 50), (50, 50), (50,)])
    slow = flops(lambda A, B, x: matmul(matmul(A, B), x))(A, B, x)
    fast = flops(lambda A, B, x: matmul(A, matmul(B, x)))(A, B, x)
    assert slow > 20 * fast

def test_vmap_multiplies_flops():
    f = lambda x: reduce_sum(sin(x) * x)
    assert flops(vmap(f))(np.ones((8, 5))) == 8 * flops(f)(np.ones(5))

def cost_ratio(derivative, n):
    f = lambda x: reduce_sum(sin(matmul(np.ones((n, n)), x)) ** 2)
    x = ShapedArray((n,), np.float64)
    return flops(derivative(f))(x) / flops(f)(x)

def test_cheap_gradient_principle():
    """Reverse mode costs a constant times the function. Forward mode is n times as much."""
    assert all(cost_ratio(grad, n) < 4 for n in (10, 40, 160))
    assert cost_ratio(jacfwd, 40) > 3 * cost_ratio(jacfwd, 10) > 20

def test_jit_is_transparent():
    pytest.importorskip("jax")
    from autodidax.interpreters.xla import jit
    f = lambda x: reduce_sum(sin(x) * x)
    assert flops(jit(f))(x) == flops(f)(x)
    assert degree(jit(lambda x: x * x))(x) == Degree(2, 2)
