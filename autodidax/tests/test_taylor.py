import math

import numpy as np
import pytest

from autodidax.core.primitives import exp, log, sin
from autodidax.interpreters.ito import ito_diff
from autodidax.tools.jvp import jvp
from autodidax.tools.taylor import derivatives, jet, taylor
from autodidax.tools.vjp import grad
from autodidax.tools.vmap import vmap

from autodidax.tests.cases import CASES

@pytest.mark.parametrize("case", [c for c in CASES if c.differentiable], ids=lambda c: c.name)
def test_matches_nested_jvp(case):
    """The k-th derivative of f along a curve that is not a straight line, divided by k!"""
    order = 3
    # scaled so that the higher coefficients of positive inputs matter, but not too much
    series = [case.args(seed) for seed in range(order + 1)]
    curve = lambda t: case.f(*(sum((c * t ** k for k, c in enumerate(cs) if k), cs[0]) for cs in zip(*series)))
    actual = jet(case.f, *zip(*series))
    assert len(actual) == order + 1
    d = curve
    for k in range(order + 1):
        np.testing.assert_allclose(actual[k], np.asarray(d(0.)) / math.factorial(k), rtol=1e-10, atol=1e-12)
        d = (lambda f: lambda t: jvp(f, (t,), (1.,))[1])(d)

def test_well_known_series():
    k = np.arange(9)
    factorial = np.array([math.factorial(i) for i in k])
    np.testing.assert_allclose(taylor(exp, 8)(0.), 1 / factorial)
    np.testing.assert_allclose(taylor(sin, 8)(0.), np.array([0, 1, 0, -1, 0, 1, 0, -1, 0]) / factorial)
    np.testing.assert_allclose(taylor(lambda x: 1. / (1. - x), 8)(0.), np.ones(9))
    np.testing.assert_allclose(taylor(log, 8)(1.)[1:], -(-1.)**k[1:] / k[1:])
    np.testing.assert_allclose(taylor(lambda x: (1. + x) ** 4, 8)(0.), [1, 4, 6, 4, 1, 0, 0, 0, 0])
    # the generating function of the Fibonacci numbers
    np.testing.assert_allclose(taylor(lambda x: 1. / (1. - x - x * x), 8)(0.), [1, 1, 2, 3, 5, 8, 13, 21, 34])

def test_converges_to_the_function():
    f = lambda x: exp(sin(x)) / (2. + x)
    c, t = taylor(f, 12)(0.5), 0.1
    assert np.isclose(sum(c_k * t**k for k, c_k in enumerate(c)), f(0.6), rtol=1e-13)

def test_derivatives():
    np.testing.assert_allclose(derivatives(lambda x: x ** 4, 5)(2.), [16, 32, 48, 48, 24, 0])
    # integer powers at and below 0
    np.testing.assert_allclose(derivatives(lambda x: x ** 2, 2)(0.), [0, 0, 2])
    np.testing.assert_allclose(derivatives(lambda x: x ** -1, 2)(-2.), [-1/2, -1/4, -1/4])

@pytest.mark.parametrize("f", [lambda x: x ** 3, sin, lambda x: exp(x) / x, lambda x: x * log(x)])
def test_itos_lemma_is_second_order_taylor_mode(f):
    """with dW = t and dt = t^2"""
    x, drift, diffusion = 1.3, 0.7, 0.4
    process = ito_diff(f, (x,), (drift, diffusion))
    np.testing.assert_allclose(jet(f, [x, diffusion, drift]), [process.val, process.diffusion, process.drift])

def test_composes():
    x = np.linspace(-1, 1, 4)
    c = vmap(taylor(sin, 3))(x)
    np.testing.assert_allclose(c, [np.sin(x), np.cos(x), -np.sin(x) / 2, -np.cos(x) / 6])
    # the derivative of the second coefficient
    assert np.isclose(grad(lambda x: taylor(sin, 2)(x)[2])(0.3), -np.cos(0.3) / 2)

def test_multiple_arguments_and_outputs():
    out = jet(lambda x, y: {'sum': x + y, 'const': 1.}, [1., 2.], [10., 20.])
    assert out == {'sum': [11., 22.], 'const': [1., 0.]}
    with pytest.raises(ValueError):
        jet(lambda x, y: x, [1., 2.], [1.])
    with pytest.raises(TypeError):
        jet(sin, [np.ones(2), 1.])
