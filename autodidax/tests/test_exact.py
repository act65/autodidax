"""The claim: every digit is right. So compare to exact fractions, and to python's decimal module."""
import decimal
import math
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from autodidax.core import primitives as P
from autodidax.core.primitives import cos, exp, log, matmul, minimum, reduce_min, reduce_sum, sin, where
from autodidax.interpreters.exact import exact_rules
from autodidax.tools.exact import PI, Real, Undecided, exact
from autodidax.tools.vjp import grad
from autodidax.tools.vmap import vmap

from autodidax.tests.cases import CASES

def test_every_primitive_has_a_rule():
    assert {x for x in vars(P).values() if isinstance(x, P.Primitive)} - set(exact_rules) == set()

@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_agrees_with_floats(case):
    args = case.args()
    out, expected = exact(case.f)(*args), np.asarray(case.np_f(*args))
    assert np.shape(out) == expected.shape
    np.testing.assert_allclose(np.asarray(out).astype(float), expected, rtol=1e-13)

# --- against decimal, that has its own exp, ln and sqrt

@pytest.mark.parametrize("n", [0, 1, 30, 400])
@pytest.mark.parametrize("x", ["0.1", "1", "-0.7", "2.5", "37.25", "-60.125", "0.0001", "1000.5"])
def test_exp_log_sqrt(x, n):
    quantum = Decimal(1).scaleb(-n)
    def check(actual, expected):
        # prec has to cover the digits before the point as well (e^1000 has 435)
        with decimal.localcontext(prec=n + 600) as c:
            assert actual.decimals(n) == format(expected(c, Decimal(x)).quantize(quantum), "f")
    check(exact(exp)(float(x)), lambda c, x: x.exp())
    if float(x) > 0:
        check(exact(log)(float(x)), lambda c, x: x.ln())
        check(exact(lambda x: x ** 0.5)(float(x)), lambda c, x: x.sqrt())
        check(exact(lambda x: x ** -1.5)(float(x)), lambda c, x: 1 / (x * x.sqrt()))
        check(exact(lambda x: x ** 0.3)(float(x)), lambda c, x: (x.ln() * Decimal("0.3")).exp())

def sine(x: Fraction, digits):
    """the plain Taylor series, in exact fractions"""
    total, term, n = Fraction(0), x, 1
    while abs(term) > Fraction(1, 10 ** (digits + 5)) or n < abs(x):
        total += term
        term *= -x * x / ((n + 1) * (n + 2))
        n += 2
    return total

@pytest.mark.parametrize("x", ["0.1", "1", "-2", "3.1", "4.6", "-30.5", "12.5"])
def test_sin(x):
    expected = sine(Fraction(x), 60)
    assert exact(sin)(float(x)).decimals(60) == Real(expected).decimals(60)

def test_cos_and_sin_are_consistent():
    """for angles in every quadrant, and large ones"""
    for x in [0., 0.7, 2., 4., 5.5, -1., -100.3, 1e6, 1e20]:
        assert exact(lambda x: sin(x) ** 2 + cos(x) ** 2)(x).decimals(80) == "1." + "0" * 80
        assert exact(lambda x: cos(2. * x) - 2. * cos(x) ** 2)(x).decimals(80) == "-1." + "0" * 80

@pytest.mark.parametrize("f", [exp, log, sin, cos, lambda x: x ** 0.5, lambda x: 1. / x, lambda x: x * x * x],
                         ids=["exp", "log", "sin", "cos", "sqrt", "inverse", "cube"])
def test_every_interval_contains_the_number(f):
    """also those of a few bits, where each unit counts"""
    for x in [1e-3, 0.3, 1.7, 9.1, 24.6, 333.3]:
        truth = Fraction(exact(f)(x).at(4000)[0], 1 << 4000)
        for w in [*range(4, 80), 300, 1001]:
            interval = exact(f)(x).at(w)
            if interval is None: continue
            assert interval[0] <= truth * (1 << w) <= interval[1]
            assert interval[1] - interval[0] <= 8 + abs(4 * truth) * max(1 / x, x, 3) ** 2

def test_small_and_large_numbers():
    assert float(exact(log)(1e-300)) == pytest.approx(np.log(1e-300), rel=1e-15)
    assert exact(lambda x: x ** 0.5)(1e-60).decimals(35) == "0." + "0" * 29 + "100000"
    assert len(exact(lambda x: exp(x))(20000.).decimals(3000)) == 8686 + 1 + 3000  # more than str() wants
    def f(x):
        for _ in range(100): x = x * x + 1.
        return x
    with pytest.raises(OverflowError): exact(f)(3.).decimals(5)

def test_pi():
    assert PI.decimals(50) == "3.14159265358979323846264338327950288419716939937511"
    # fewer digits after more, and the other way around
    assert PI.decimals(5) == "3.14159" and PI.decimals(1000)[-10:] == "2164201989"
    assert exact(sin)(PI).decimals(40) in ("0." + "0" * 40, "-0." + "0" * 40)
    assert exact(cos)(PI).decimals(40) == "-1." + "0" * 40

# --- what floats get wrong

def test_floats_are_read_as_decimals():
    f = lambda x: x + 0.2
    assert f(0.1) != 0.3
    assert exact(f)(0.1).fraction == Fraction(3, 10)
    assert exact(lambda x: x)(np.float32(0.1)).fraction == Fraction(1, 10)

def test_rump():
    """Famous for being wrong in the same way for float32, 64 and 128"""
    f = lambda a, b: (333.75 * b ** 6 + a ** 2 * (11. * a ** 2 * b ** 2 - b ** 6 - 121. * b ** 4 - 2.)
                      + 5.5 * b ** 8 + a / (2. * b))
    assert abs(f(77617., 33096.)) > 1e10
    assert exact(f)(77617., 33096.).decimals(16) == "-0.8273960599468214"

def test_chaos():
    """The logistic map doubles any error at every step. So use its closed form."""
    def f(x):
        for _ in range(200): x = 4. * x * (1. - x)
        return x
    # x_n = sin^2(2^n asin(sqrt(x_0))), and asin(sqrt(1/2)) = pi / 4 is a fixed point. Use pi / 5:
    x0 = exact(lambda p: sin(p / 5.) ** 2)(PI)
    # (as an argument, because 2. ** 200 would be read as the decimal 1.6069380442589903e60)
    expected = exact(lambda p, n: sin(n * p / 5.) ** 2)(PI, Fraction(2 ** 200))
    assert exact(f)(x0).decimals(30) == expected.decimals(30)
    assert abs(f(float(x0)) - float(expected)) > 1e-3

def test_deep_programs():
    """deeper than the stack of python"""
    def f(x):
        for _ in range(3000): x = sin(x)
        return x
    x = 1.
    for _ in range(3000): x = math.sin(x)
    assert float(exact(f)(1.)) == pytest.approx(x, rel=1e-10)

# --- comparisons

def test_comparisons():
    assert exact(lambda x: x + 0.2 > 0.3)(0.1) == False
    assert exact(lambda x: exp(x) > 1. + x)(1e-30) == True   # by 1e-60
    assert exact(lambda x: 1. if x > 0. else -1.)(1e-300) == 1.
    with pytest.raises(Undecided): exact(lambda x: exp(log(x)) > x)(3.)

def test_minimum_does_not_compare():
    f = lambda x: minimum(exp(log(x)), x)
    assert exact(f)(3.).decimals(20) == "3." + "0" * 20

def test_singularities():
    with pytest.raises(ZeroDivisionError): exact(lambda x: 1. / (x - 0.1))(0.1)
    with pytest.raises(Undecided): exact(lambda x: 1. / (exp(log(x)) - x))(3.).decimals(5)
    with pytest.raises(ValueError): exact(log)(-1.)
    with pytest.raises(ValueError): exact(lambda x: log(-exp(x)))(1.).decimals(5)
    with pytest.raises(OverflowError): exact(lambda x: exp(exp(exp(x))))(4.).decimals(5)
    with pytest.raises(ValueError): exact(sin)(np.inf)
    with pytest.raises(TypeError, match="exact\\(grad"): grad(exact(lambda x: x * x))(1.)

@pytest.mark.parametrize("x, n, expected", [
    ("1/3", 4, "0.3333"), ("-1/3", 4, "-0.3333"), ("2/3", 0, "1"), ("-1/200", 2, "-0.00"), ("1234.5", 1, "1234.5"),
])
def test_decimals(x, n, expected):
    out = Real(Fraction(x)).decimals(n)
    assert out == expected or float(out) == float(expected) == 0

# --- with others

def test_gradients():
    f = lambda x: exp(sin(x)) * x ** 3
    df = lambda x: exp(sin(x)) * (cos(x) * x ** 3 + 3. * x ** 2)
    assert exact(grad(f))(0.3).decimals(60) == exact(df)(0.3).decimals(60)

def test_arrays_and_vmap():
    A = np.array([[0.1, 0.2], [0.3, -0.4]])
    f = lambda x: reduce_sum(where(x > 0., matmul(A, x), 0.) * reduce_min(x))
    out = exact(vmap(f))(np.array([[0.1, 0.3], [0.5, -1.]]))
    # A x is (0.07, -0.09), and then (-0.15, 0.55) of which only the first counts
    assert [x.fraction for x in out] == [Fraction("-0.002"), Fraction("0.15")]
