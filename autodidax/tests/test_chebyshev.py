"""The claim: it is the same function, for every x in the interval."""
import numpy as np
import pytest

from autodidax.core import primitives as P
from autodidax.core.primitives import cos, exp, log, matmul, minimum, reduce_min, reduce_sum, sin, transpose, where
from autodidax.interpreters.chebyshev import Unresolved, chebyshev_rules
from autodidax.tools.chebyshev import Series, chebyshev
from autodidax.tools.vjp import grad

from autodidax.tests.cases import CASES

def test_every_primitive_has_a_rule():
    missing = {x for x in vars(P).values() if isinstance(x, P.Primitive)} - set(chebyshev_rules)
    assert missing == {P.greater_p, P.less_p}

FUNCTIONS = {
    "x": (lambda x: x, (-1, 3)),
    "constant": (lambda x: 2., (0, 1)),
    "cubic": (lambda x: x ** 3 - 2. * x + 1., (-2, 5)),
    "sin": (lambda x: sin(10. * x) * x, (0, 7)),
    "fast": (lambda x: sin(300. * x), (-1, 1)),
    "runge": (lambda x: 1. / (1. + 25. * x * x), (-1, 1)),
    "gaussian": (lambda x: exp(-x * x), (-6, 6)),
    "small": (lambda x: exp(-50. - x) , (0, 5)),
    "log": (lambda x: log(x) * x ** 0.5, (1, 20)),
    "nested": (lambda x: sin(exp(sin(3. * x))) / (2. + cos(x)), (-3, 2)),
    "cancels": (lambda x: sin(sin(x) ** 2 + cos(x) ** 2 - 1.) + x, (-3, 3)),
    "base": (lambda x: 2. ** x, (-3, 3)),
    "min without a kink": (lambda x: minimum(exp(x), x), (-3, 3)),
    "gradient": (grad(lambda x: exp(sin(x))), (-3, 3)),
}

@pytest.mark.parametrize("name", FUNCTIONS)
def test_functions(name):
    f, (a, b) = FUNCTIONS[name]
    s = chebyshev(f, (a, b))
    xs = np.linspace(a, b, 1001)
    expected = np.array([f(x) for x in xs])
    np.testing.assert_allclose(s(xs), expected, atol=1e-11 * np.max(np.abs(expected)))

@pytest.mark.parametrize("case", [c for c in CASES if c.differentiable and c.prims[0] not in (P.min_p, P.reduce_min_p)],
                         ids=lambda c: c.name)
def test_every_primitive(case):
    """each of the inputs is a line, args + x * direction"""
    args, directions = case.args(0), [0.3 * d for d in case.args(1)]
    line = lambda x: [a + x * d for a, d in zip(args, directions)]
    s = chebyshev(lambda x: case.f(*line(x)), (-0.9, 0.8))
    xs = np.linspace(-0.9, 0.8, 7)
    np.testing.assert_allclose(s(xs), [case.np_f(*line(x)) for x in xs], rtol=1e-10, atol=1e-11)

def test_runs_once():
    calls = []
    def f(x):
        calls.append(1)
        return sin(x)
    chebyshev(f)(np.linspace(-1, 1, 100))
    assert len(calls) == 1

def test_degree():
    """polynomials have the degree that they should have"""
    assert chebyshev(lambda x: 5.).degree == 0
    assert chebyshev(lambda x: (x * x - 1.) * x ** 3 + 7., (0, 4)).degree == 5
    assert chebyshev(lambda x: x * x - x * x + x).degree == 1
    assert chebyshev(sin, (-1, 1)).degree < 16

@pytest.mark.parametrize("f, domain, expected", [
    (lambda x: x ** 2, (0, 3), 9.),
    (lambda x: 3., (1, 3), 6.),
    (sin, (0, np.pi), 2.),
    (lambda x: 1. / x, (1, np.e), 1.),
    (lambda x: 1. / (1. + x * x), (-1, 1), np.pi / 2),
    (lambda x: exp(-x * x), (-8, 8), np.pi ** 0.5),
    (lambda x: 4. * (1. + 1e-9 - x * x) ** 0 * x, (-1, 1), 0.),
])
def test_integrals(f, domain, expected):
    s = chebyshev(f, domain)
    assert s.integral() == pytest.approx(expected, abs=1e-12)
    F = s.antiderivative()
    assert F(domain[0]) == pytest.approx(0, abs=1e-13) and F(domain[1]) == pytest.approx(expected, abs=1e-12)

def test_finds_a_spike_between_the_points():
    """It is exactly 0 in the first 17 points"""
    s = chebyshev(lambda x: exp(-((x - 0.0975) * 285.) ** 2))
    assert s.integral() == pytest.approx(np.pi ** 0.5 / 285, rel=1e-9)

def test_derivative():
    xs = np.linspace(-2, 3)
    np.testing.assert_allclose(chebyshev(sin, (-2, 3)).derivative()(xs), np.cos(xs), atol=1e-12)

@pytest.mark.parametrize("f, domain, expected", [
    (lambda x: x - 0.5, (0, 2), [0.5]),
    (lambda x: x * (x - 1.) * (x + 2.), (-3, 3), [-2., 0., 1.]),
    (lambda x: sin(x), (1, 10), [np.pi, 2 * np.pi, 3 * np.pi]),
    (lambda x: sin(200. * x), (0.001, 1), np.pi * np.arange(1, 64) / 200),
    (lambda x: cos(x) - x, (0, 1), [0.7390851332151607]),
    (lambda x: (x - 1.) ** 2, (0, 3), [1.]),
    (lambda x: x ** 2 + 1e-3, (-1, 1), []),
    (lambda x: 5., (0, 1), []),
    (lambda x: x, (0, 1), [0.]),
])
def test_roots(f, domain, expected):
    roots = chebyshev(f, domain).roots()
    assert len(roots) == len(expected)
    np.testing.assert_allclose(roots, expected, atol=1e-7 if len(expected) == 1 else 1e-12)

def test_extremes():
    (x0, y0), (x1, y1) = chebyshev(lambda x: x ** 3 - 3. * x, (-1.5, 3)).extremes()
    np.testing.assert_allclose([x0, y0, x1, y1], [1., -2., 3., 18.], atol=1e-9)
    assert chebyshev(lambda x: 2.).extremes()[0][1] == 2.

@pytest.mark.parametrize("f, domain, message", [
    (lambda x: 1. / x, (-1, 1), "div"),
    (lambda x: 1. / (x - 0.3), (-1, 1), "div"),
    (log, (-1, 1), "log"),
    (lambda x: -minimum(-x, 0.), (-1, 1.3), "min"),
    (lambda x: where(x > 0.25, x, 1.), (-1, 1), "x = 0.25"),
    (lambda x: x if x < 0.25 else 1., (-1, 1), "x = 0.25"),
])
def test_unresolved(f, domain, message):
    with pytest.raises(Unresolved, match=message): chebyshev(f, domain)

def test_comparisons_with_one_answer():
    f = lambda x: where(x > 0., x * x, 1.) if x < 3. else 7.
    assert chebyshev(f, (1, 2))(1.5) == pytest.approx(2.25)
    assert chebyshev(f, (4, 5))(4.5) == 7.

def test_arrays_and_pytrees():
    W = np.array([[1., 2.], [3., -4.]])
    f = lambda x: {'a': matmul(W, sin(x * np.array([1., 2.]))), 'b': x}
    out = chebyshev(f, (0, 2))
    assert out['a'].shape == (2,) and out['a'](np.ones((3, 5))).shape == (3, 5, 2)
    np.testing.assert_allclose(out['a'](0.7), f(0.7)['a'], atol=1e-13)
    np.testing.assert_allclose(out['a'].integral(), W @ [1 - np.cos(2), (1 - np.cos(4)) / 2], atol=1e-13)

def test_limits():
    with pytest.raises(ValueError): chebyshev(sin, (0, 1))(1.5)
    with pytest.raises(ValueError): chebyshev(sin, (1, 0))
    with pytest.raises(ValueError): chebyshev(lambda x: x - x).roots()
    with pytest.raises(TypeError, match="chebyshev\\(grad"): grad(lambda a: chebyshev(lambda x: a * x)(0.5))(1.)
