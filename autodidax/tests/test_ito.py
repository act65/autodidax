"""dX = mu dt + sigma dW. Expected values are from Ito's lemma, by hand."""
import numpy as np
import pytest

from autodidax.core.primitives import add, add_p, exp, log, mul, mul_p, reduce_sum, sin, sin_p
from autodidax.interpreters.ito import ItoProcess, ito_diff, ito_generic_impl, ito_impl_rules

x, mu, sigma = 3., 0.1, 0.5

@pytest.mark.parametrize("f, val, df, d2f", [
    (lambda x: x * x, x**2, 2*x, 2.),
    (lambda x: x ** 3, x**3, 3*x**2, 6*x),
    (lambda x: x * x * x, x**3, 3*x**2, 6*x),
    (lambda x: 1. / x, 1/x, -1/x**2, 2/x**3),
    (lambda x: 2. - 3. * x, 2 - 3*x, -3., 0.),
    (sin, np.sin(x), np.cos(x), -np.sin(x)),
    (log, np.log(x), 1/x, -1/x**2),
    (lambda x: sin(x * x), np.sin(x**2), 2*x*np.cos(x**2), 2*np.cos(x**2) - 4*x**2*np.sin(x**2)),
    (lambda x: 5., 5., 0., 0.),
], ids=["square", "pow", "cube", "inverse", "linear", "sin", "log", "chain", "constant"])
def test_itos_lemma(f, val, df, d2f):
    out = ito_diff(f, (x,), (mu, sigma))
    assert np.isclose(out.val, val)
    assert np.isclose(out.drift, df * mu + 0.5 * d2f * sigma**2)
    assert np.isclose(out.diffusion, df * sigma)

def test_geometric_brownian_motion():
    """S = exp((m - s^2/2) t + s W) is the solution of dS = m S dt + s S dW"""
    m, s, S = 0.05, 0.2, 7.
    out = ito_diff(exp, (np.log(S),), (m - s**2 / 2, s))
    assert np.isclose(out.drift, m * S)
    assert np.isclose(out.diffusion, s * S)

@pytest.mark.parametrize("prim, f", [(add_p, add), (mul_p, mul), (sin_p, sin)])
def test_hand_written_rules_match_generic_rule(prim, f):
    processes = [ItoProcess(3., 0.1, 0.5), ItoProcess(-2., 0.7, 0.3)][:1 if prim == sin_p else 2]
    a, = ito_impl_rules[prim](*processes)
    b, = ito_generic_impl(f, *processes)
    np.testing.assert_allclose([a.val, a.drift, a.diffusion], [b.val, b.drift, b.diffusion])

def test_vector():
    x, mu, sigma = np.array([1., 2.]), np.array([0.1, 0.2]), np.array([0.3, 0.4])
    out = ito_diff(lambda x: reduce_sum(x * x), (x,), (mu, sigma))
    assert np.isclose(out.drift, np.sum(2 * x * mu + sigma**2))
    assert np.isclose(out.diffusion, np.sum(2 * x * sigma))
