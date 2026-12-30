"""The claims: the bounds contain the exact result, and are never wider than those of `err`."""
from fractions import Fraction

import numpy as np
import pytest

from autodidax.core import primitives as P
from autodidax.core.primitives import cos, exp, greater, log, matmul, minimum, reduce_min, reduce_sum, sin, transpose, where
from autodidax.interpreters.affine import affine_rules
from autodidax.tools.affine import affine
from autodidax.tools.error import err
from autodidax.tools.vjp import grad

from autodidax.tests.cases import CASES

rng = np.random.default_rng(0)
relu = lambda x: -minimum(-x, 0.)

def test_every_primitive_has_a_rule():
    # comparisons are booleans, and have no affine form
    missing = {x for x in vars(P).values() if isinstance(x, P.Primitive)} - set(affine_rules)
    assert missing == {P.greater_p, P.less_p}

def interval(f, radius, *args): return err(f, radius)(*args)[1]

def assert_sound_and_tighter(f, np_f, args, radius, sources=1000):
    out, (lb, ub) = affine(f, radius, sources)(*args)
    np.testing.assert_allclose(out, np_f(*args))
    assert np.shape(lb) == np.shape(ub) == np.shape(out)
    for i in range(200):
        # in the corners, and inside
        e = [rng.choice([-1., 1.], np.shape(a)) if i % 2 else rng.uniform(-1, 1, np.shape(a)) for a in args]
        with np.errstate(all='ignore'): y = np.asarray(np_f(*(a + radius * v for a, v in zip(args, e))))
        slack = 1e-14 * (1 + np.abs(y))  # numpy rounds as well
        ok = ~np.isnan(y.astype(float))
        assert np.all((y >= lb - slack)[ok]) and np.all((y <= ub + slack)[ok])
    lo, hi = interval(f, radius, *args)
    assert np.all(lb >= np.asarray(lo, float)) and np.all(ub <= np.asarray(hi, float))

@pytest.mark.parametrize("radius", [1e-9, 0.1, 0.45, 3.])
@pytest.mark.parametrize("case", [c for c in CASES if c.differentiable], ids=lambda c: c.name)
def test_every_primitive(case, radius):
    if case.positive and radius > 0.45: radius = 0.45
    assert_sound_and_tighter(case.f, case.np_f, case.args(), radius)

W = rng.normal(size=(3, 4))
PROGRAMS = {
    "polynomial": lambda x: x * (1. - x) + x * x * x,
    "quotient": lambda x: x / (1. + x * x) - 1. / (2. + sin(x)),
    "network": lambda x: matmul(sin(matmul(relu(matmul(x, W)), transpose(W))), W),
    "softmax": lambda x: exp(x) / reduce_sum(exp(x)),
    "mins": lambda x: reduce_min(x * x) - minimum(x, 0.5 * x + 0.1),
    "branches": lambda x: where(x > 0.1, x * x, -x) * x,
    "powers": lambda x: (1. + x * x) ** 0.5 - x ** 3 + (3. + x) ** -2 + 2. ** x,
    "logs": lambda x: log(1. + exp(x)) - x,
    "dot": lambda x: x @ x - reduce_sum(x) ** 2,
}

@pytest.mark.parametrize("sources", [0, 5, 1000])
@pytest.mark.parametrize("radius", [1e-6, 0.05, 0.6])
@pytest.mark.parametrize("name", PROGRAMS)
def test_programs(name, radius, sources):
    f, x = PROGRAMS[name], np.array([0.3, -0.8, 1.1])
    assert_sound_and_tighter(f, f, [x], radius, sources)

def width(bounds): return np.max(np.subtract(bounds[1], bounds[0]))

def test_what_cancels():
    x = 1.5
    assert affine(lambda x: x - x, 0.5)(x)[1] == (0., 0.)
    # also if the error comes from an operation, and not from the input
    def f(x):
        y = sin(x) * exp(x)
        return y - y
    assert width(affine(f, 0.5)(x)[1]) < 1e-14 and width(interval(f, 0.5, x)) > 1
    # with one limit for all of the program, there is no room for sources
    assert width(affine(f, 0.5, sources=1)(x)[1]) > 1e-3
    # (x + y) - x = y
    assert width(affine(lambda x, y: (x + y) - x, 0.5)(x, 2.)[1]) == pytest.approx(1., abs=1e-9)
    # and different inputs are different
    assert width(affine(lambda x, y: x - y, 0.5)(x, x)[1]) == pytest.approx(2.)

def test_repeated_use_does_not_blow_up():
    """x <- x - x^3 / 3 brings numbers near 1 closer together, but an interval does not know that"""
    def f(x):
        for _ in range(30): x = x - x * x * x / 3.
        return x
    lb, ub = affine(f, 1e-3)(1.)[1]
    lo, hi = interval(f, 1e-3, 1.)
    exact = f(1. + 1e-3), f(1. - 1e-3)
    assert lb <= min(exact) and max(exact) <= ub
    assert ub - lb < 1e-6 and hi - lo > 1e-2

def test_second_order():
    """The error of the line goes down with the square of the radius"""
    f = lambda x: exp(x) - x * exp(1.)     # with a slope of 0 at x = 1
    widths = [width(affine(f, r)(1.)[1]) for r in (0.1, 0.01)]
    assert 80 < widths[0] / widths[1] < 130
    assert width(interval(f, 0.01, 1.)) > 100 * widths[1]

@pytest.mark.parametrize("f, x, expected", [
    (lambda x: x * x, 0., (0., 1.)),            # never negative
    (lambda x: relu(x), 0., (0., 1.)),
    (lambda x: minimum(x, 5.), 0., (-1., 1.)),
    (lambda x: 1. / x, 0.5, (-np.inf, np.inf)),
    (lambda x: where(x - x > -1., 1., 2.), 0., (1., 1.)),
    (lambda x: exp(x) * 0., 0., (0., 0.)),
])
def test_tight(f, x, expected):
    np.testing.assert_allclose(affine(f, 1.)(x)[1], expected, atol=1e-12)

@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_contains_exact_result(dtype):
    """rounding errors, compared to exact fractions"""
    def f(x, c):
        y = x * c
        for _ in range(20): y = y + c / x - x * x
        return y * y - x
    y, (lb, ub) = affine(lambda x: f(x, 0.1))(dtype(0.7))
    exact = f(Fraction(7, 10), Fraction(1, 10))
    assert Fraction(float(lb)) <= exact <= Fraction(float(ub))
    assert ub - lb <= width(err(lambda x: f(x, 0.1))(dtype(0.7))[1])

def test_rounding_of_many_numbers():
    """sums that cancel, for numbers of very different sizes"""
    for seed in range(30):
        x = np.random.default_rng(seed).normal(size=50) * 10. ** np.random.default_rng(seed).integers(-12, 12, 50)
        exact = [Fraction(v) for v in x]
        f = lambda x: reduce_sum(x) * 3. - reduce_sum(x * 3.) + matmul(x, x)
        _, (lb, ub) = affine(f, 0.)(x)
        assert Fraction(float(lb)) <= sum(v * v for v in exact) <= Fraction(float(ub))

def test_rounding_that_cancels():
    """The computed answer is 0, but the exact one is 1. With exact inputs, so nothing else covers for it"""
    for f, args in [(lambda x, y: (x + y) - x, (1e16, 1.)), (reduce_sum, (np.array([1e16, 1., -1e16]),)),
                    (lambda x, y: x * y - (x * y - 1.), (1e8 + 1., 1e8 + 1.))]:
        _, (lb, ub) = affine(f, 0.)(*args)
        assert lb <= 1. <= ub

def test_comparisons():
    f = lambda x: greater(x * x + 1., x)  # x^2 + 1 - x >= 3/4
    assert tuple(affine(f, 0.4)(0.5)[1]) == (True, True)
    assert tuple(interval(f, 0.6, 0.5)) == (False, True) and tuple(affine(f, 0.6)(0.5)[1]) == (True, True)
    assert tuple(affine(lambda x: x > 0.5, 0.4)(0.5)[1]) == (False, True)

def test_innermost():
    f = lambda x: sin(x) * x
    lb, ub = affine(grad(f), 0.1)(1.)[1]
    xs = np.linspace(0.9, 1.1)
    assert np.all(lb <= sin(xs) + xs * cos(xs)) and np.all(sin(xs) + xs * cos(xs) <= ub)
    with pytest.raises(TypeError, match="affine\\(grad"): grad(affine(f))(1.)
