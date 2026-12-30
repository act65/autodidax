"""The claim: the bounds contain the result of exact arithmetic. So compare to exact arithmetic."""
from fractions import Fraction

import numpy as np
import pytest

from autodidax.core.primitives import (
    cos, exp, greater, log, matmul, minimum, reduce_min, reduce_sum, sin, transpose, where)
from autodidax.core.tracer import new_main
from autodidax.interpreters.bounds import ErrTrace, ErrTracer
from autodidax.tools.error import err

def run_with_bounds(f, *bounds):
    """like err, but for wide input intervals"""
    with new_main(ErrTrace) as main:
        trace = ErrTrace(main)
        out = f(*(ErrTracer(trace, (np.asarray(lb) + ub) / 2, (np.asarray(lb), np.asarray(ub)))
                  for lb, ub in bounds))
        return out.primal, out.bounds

def assert_inside(bounds, exact):
    lb, ub = (Fraction(float(b)) for b in bounds)
    assert lb <= exact <= ub, f"{float(exact)} not in [{float(lb)}, {float(ub)}]"

@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_contains_exact_result(dtype):
    """0.1 is not a float, and all of these operations round."""
    def f(x, c):
        y = x * c
        for _ in range(20):
            y = y + c / x - x * x
        return y
    y, bounds = err(lambda x: f(x, 0.1))(dtype(0.7))
    exact = f(Fraction(7, 10), Fraction(1, 10))
    assert_inside(bounds, exact)
    assert bounds[0] <= y <= bounds[1]
    # ... and are useful
    assert bounds[1] - bounds[0] < 1e3 * np.finfo(dtype).eps * abs(float(exact))

@pytest.mark.parametrize("f", [lambda x, y: x + y, lambda x, y: x - y, lambda x, y: x * y, lambda x, y: x / y],
                         ids=["add", "sub", "mul", "div"])
def test_single_rounding(f):
    """Exact inputs, so the only error is the rounding of the operation itself."""
    x, y = 0.1, 3e-20
    _, bounds = run_with_bounds(f, (x, x), (y, y))
    assert_inside(bounds, f(Fraction(x), Fraction(y)))
    assert bounds[1] - bounds[0] <= 8 * np.spacing(abs(f(x, y)))

def test_rounding_of_large_numbers():
    """1e17 + 1 rounds to 1e17. (And 1e17 - 1 == 1e17, so a step of 1 does not widen it.)"""
    _, bounds = err(lambda x: x + 1.)(1e17)
    assert_inside(bounds, Fraction(10**17 + 1))

def test_sum_rounds_outwards():
    x = np.full(1000, 0.1, np.float32)
    _, bounds = err(reduce_sum)(x)
    assert_inside(bounds, Fraction(100))

INTERVALS = [(-1., 2.), (-3., 1.), (1., 2.), (-3., -0.5), (0.25, 7.)]

@pytest.mark.parametrize("name, f", {
    "add": lambda x, y: x + y, "sub": lambda x, y: x - y, "mul": lambda x, y: x * y,
    "div": lambda x, y: x / (y * y + 1.), "sin": lambda x, y: sin(x * y), "cos": lambda x, y: cos(x + y),
    "exp": lambda x, y: exp(x) * y, "log": lambda x, y: log(x * x + 1.) - y, "square": lambda x, y: x ** 2 + y,
    "cube": lambda x, y: x ** 3 * y, "inverse": lambda x, y: (x * x + 1.) ** -1 + y,
}.items(), ids=lambda p: p if isinstance(p, str) else "")
@pytest.mark.parametrize("x", INTERVALS)
@pytest.mark.parametrize("y", INTERVALS)
def test_contains_every_point(name, f, x, y):
    """intervals that contain 0 in different places, so the sign of the operands matters"""
    _, (lb, ub) = run_with_bounds(f, x, y)
    xs, ys = np.meshgrid(np.linspace(*x, 41), np.linspace(*y, 41))
    values = f(xs, ys)
    assert lb <= values.min() and values.max() <= ub

@pytest.mark.parametrize("f, bounds, expected", [
    (lambda x, y: x * y, [(-1., 2.), (-3., 1.)], (-6., 3.)),
    (lambda x: -x, [(-1., 2.)], (-2., 1.)),
    (lambda x: x ** 2, [(-1., 2.)], (0., 4.)),
    (lambda x: x ** 3, [(-1., 2.)], (-1., 8.)),
    (lambda x: 1. / x, [(2., 4.)], (0.25, 0.5)),
    (lambda x: 1. / x, [(-1., 2.)], (-np.inf, np.inf)),
    (sin, [(0., 3.)], (0., 1.)),
    (sin, [(2., 4.)], (np.sin(4.), np.sin(2.))),
    (sin, [(4., 5.)], (-1., np.sin(4.))),
    (cos, [(-1., 0.5)], (np.cos(1.), 1.)),
    (cos, [(0., 100.)], (-1., 1.)),
    (minimum, [(-1., 2.), (0., 1.)], (-1., 1.)),
    (minimum, [(0., 1.), (-1., 2.)], (-1., 1.)),
    (reduce_min, [(np.array([0., 1., 2.]), np.array([5., 4., 3.]))], (0., 3.)),
    # the condition is certainly true, certainly false, or could be either
    (lambda x, y: where(greater(x, 0.), x, y), [(1., 2.), (5., 6.)], (1., 2.)),
    (lambda x, y: where(greater(x, 0.), x, y), [(-2., -1.), (5., 6.)], (5., 6.)),
    (lambda x, y: where(greater(x, 0.), x, y), [(-1., 2.), (5., 6.)], (-1., 6.)),
])
def test_bounds_are_tight(f, bounds, expected):
    """[-inf, inf] is always valid, so also check that they are the best possible."""
    _, actual = run_with_bounds(f, *bounds)
    np.testing.assert_allclose(actual, expected, atol=1e-12)

def test_arrays():
    A = np.array([[-1., 2.], [3., -4.]])
    x = (np.array([-1., 0.]), np.array([1., 2.]))
    _, (lb, ub) = run_with_bounds(lambda x: matmul(transpose(A), x), x)
    np.testing.assert_allclose(lb, [-1., -10.], atol=1e-12)  # rows of A.T are (-1, 3) and (2, -4)
    np.testing.assert_allclose(ub, [7., 2.], atol=1e-12)

def test_comparison_says_if_it_can_be_trusted():
    _, bounds = run_with_bounds(greater, (0., 2.), (1., 3.))
    assert tuple(bounds) == (False, True)
    _, bounds = run_with_bounds(greater, (4., 5.), (1., 3.))
    assert tuple(bounds) == (True, True)

def test_booleans_are_not_rounded():
    """False is not "somewhere between -6e-8 and 6e-8", because that counts as True"""
    _, (lb, ub) = err(lambda x: where(np.array([True, False]), x, 100.))(1.)
    np.testing.assert_allclose(lb, [1., 100.])
    np.testing.assert_allclose(ub, [1., 100.])

def test_radius():
    _, bounds = err(lambda x: x * x, radius=0.5)(2.)
    np.testing.assert_allclose(bounds, [2.25, 6.25])
    assert err(lambda x: x, radius=0.)(0.1)[1] == (0.1, 0.1)

def test_output_structure():
    out, bounds = err(lambda x, y: {'a': x + y, 'b': [x]})(1., 2.)
    assert out == {'a': 3., 'b': [1.]}
    assert bounds['a'][0] < 3. < bounds['a'][1]
