import numpy as np
import pytest

from autodidax.core import primitives as P
from autodidax.core.primitives import exp, greater, log, matmul, minimum, reduce_sum, sin, where
from autodidax.interpreters.units import Quantity, Unit, UnitError, dimensionless, unit_rules
from autodidax.tools.units import J, K, N, kg, m, s, units
from autodidax.tools.vjp import grad

from autodidax.tests.cases import CASES

def test_every_primitive_has_a_rule():
    assert {x for x in vars(P).values() if isinstance(x, P.Primitive)} - set(unit_rules) == set()

@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_values_are_unchanged(case):
    out = units(case.f)(*case.args())
    np.testing.assert_allclose(out.value, case.np_f(*case.args()), rtol=1e-14)
    assert out.unit == dimensionless

def test_unit_algebra():
    assert m * s == s * m and m / m == dimensionless and (m * s) ** 2 == m**2 * s**2
    assert N == Unit({'kg': 1, 'm': 1, 's': -2})
    assert repr(3. * (m / s**2)) == "3.0 m s^-2"
    q = np.ones(2) * m
    assert isinstance(q, Quantity) and q.unit == m

@pytest.mark.parametrize("f, unit", [
    (lambda x, t: x / t, m / s),
    (lambda x, t: x ** 2 / t, m**2 / s),
    (lambda x, t: (x * x) ** 0.5 + x, m),
    (lambda x, t: matmul(x, t), m * s),
    (lambda x, t: exp(x / x) * t, s),
    (lambda x, t: where(greater(x, x), t, 0.), s),
    (lambda x, t: reduce_sum(minimum(x, 0.)), m),
    (lambda x, t: x * 0. + t, s),
    (lambda x, t: 1. / t, s**-1),
    (lambda x, t: 2., dimensionless),
])
def test_units_of_result(f, unit):
    assert units(f)(np.ones(2) * m, np.ones(2) * s).unit == unit

@pytest.mark.parametrize("f", [
    lambda x, t: x + t, lambda x, t: x - t, lambda x, t: x + 1., lambda x, t: minimum(x, t),
    lambda x, t: greater(x, t), lambda x, t: where(greater(x, x), x, t),
    lambda x, t: sin(x), lambda x, t: log(t), lambda x, t: exp(x * t),
    lambda x, t: 2. ** x, lambda x, t: x ** np.array([1., 2.]),
])
def test_unit_errors(f):
    with pytest.raises(UnitError):
        units(f)(np.ones(2) * m, np.ones(2) * s)

def test_derivatives_have_units():
    """Force is minus the gradient of potential energy, and joule per metre is newton."""
    k, g = 5. * (N / m), 9.8 * (m / s**2)
    energy = lambda x, k, M, g: 0.5 * k * x ** 2 + M * g * x
    args = 2. * m, k, 3. * kg, g
    assert units(energy)(*args).unit == J
    force = units(grad(energy))(*args)
    assert force.unit == N
    assert np.isclose(force.value, 5. * 2. + 3. * 9.8)
    stiffness = units(grad(grad(energy)))(*args)
    assert stiffness.unit == N / m and np.isclose(stiffness.value, 5.)

def test_error_message():
    with pytest.raises(UnitError, match="add: units don't match, m and K"):
        units(lambda x, y: x + y)(1. * m, 1. * K)
