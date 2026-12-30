"""The claim: the same numbers as real hardware. numpy has float16, and ml_dtypes has the others."""
import numpy as np
import pytest

from autodidax.core import primitives as P
from autodidax.core.primitives import exp, log, matmul, reduce_sum, sin
from autodidax.tools.precision import (
    BFLOAT16, FLOAT8, FLOAT8_E4M3, FLOAT16, FLOAT32, blame, low_precision)
from autodidax.tools.vjp import grad

from autodidax.tests.cases import CASES

rng = np.random.default_rng(0)

def oracle(format):
    if format is FLOAT16: return np.float16
    if format is FLOAT32: return np.float32
    ml_dtypes = pytest.importorskip("ml_dtypes")
    return {BFLOAT16: ml_dtypes.bfloat16, FLOAT8: ml_dtypes.float8_e5m2, FLOAT8_E4M3: ml_dtypes.float8_e4m3}[format]

FORMATS = [FLOAT32, FLOAT16, BFLOAT16, FLOAT8, FLOAT8_E4M3]
formats = pytest.mark.parametrize("format", FORMATS, ids=["float32", "float16", "bfloat16", "e5m2", "e4m3"])

@formats
def test_rounding(format):
    dtype = oracle(format)
    # of every size, from below the smallest to above the largest number
    low, high = np.log2(format.smallest) - 3, np.log2(format.largest) + 2
    x = rng.choice([-1., 1.], 20000) * 2. ** rng.uniform(low, high, 20000)
    grid = format.round(x[:3000])
    grid = grid[np.isfinite(grid)]
    ties = grid * (1 + 2. ** -(format.mantissa_bits + 1))  # halfway between two (for the normal numbers)
    x = np.concatenate([x, grid, ties, [0., -0., np.inf, -np.inf, np.nan, format.largest, format.smallest,
                                        format.smallest / 2, format.smallest * 1.5]])
    with np.errstate(over='ignore'): expected = x.astype(dtype).astype(np.float64)
    np.testing.assert_array_equal(format.round(x), expected)
    np.testing.assert_array_equal(np.signbit(format.round(x)), np.signbit(expected))

@pytest.mark.parametrize("format", [FLOAT32, FLOAT16], ids=["float32", "float16"])
@pytest.mark.parametrize("case", [c for c in CASES if not {P.exp_p, P.log_p, P.sin_p, P.cos_p, P.pow_p, P.matmul_p}
                                  & set(c.prims)], ids=lambda c: c.name)
def test_arithmetic(case, format):
    """IEEE 754 says what the answer is, to the last bit. (For sums it depends on the order.)"""
    dtype = oracle(format)
    args = [a.astype(dtype) for a in case.args()]
    out = low_precision(case.f, format)(*(a.astype(float) for a in args))
    if case.prims == (P.reduce_sum_p,):
        np.testing.assert_allclose(out, case.np_f(*args), rtol=30 * 2. ** -format.mantissa_bits)
    else:
        np.testing.assert_array_equal(out, case.np_f(*args))

@formats
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_results_have_the_format(case, format):
    args = case.args()
    out = low_precision(case.f, format)(*args)
    assert np.shape(out) == np.shape(case.np_f(*args))
    np.testing.assert_array_equal(out, format.round(out))
    if format is FLOAT32: np.testing.assert_allclose(out, case.np_f(*args), rtol=1e-5, atol=1e-6)

def test_sums_stop_growing():
    """2048 + 1 = 2048 in float16"""
    assert low_precision(reduce_sum, FLOAT16)(np.ones(5000)) == 2048.
    out = low_precision(lambda x: matmul(x, x), FLOAT16)(np.ones(5000))
    assert out == 2048. and type(out) is np.float64
    assert low_precision(reduce_sum, FLOAT8)(np.ones(5000)) == 8.
    assert low_precision(lambda x: reduce_sum(x, 0), FLOAT16)(np.arange(6).reshape(3, 2)).tolist() == [6, 9]

def test_overflow():
    assert low_precision(exp, FLOAT16)(11.) == 59872. and low_precision(exp, FLOAT16)(12.) == np.inf
    assert low_precision(lambda x: x * x / x, FLOAT16)(1000.) == np.inf

def test_control_flow_uses_the_rounded_value():
    assert low_precision(lambda x: 1. if x > 1. else -1., FLOAT8)(1.05) == -1.

def test_innermost():
    assert low_precision(grad(lambda x: x ** 3), FLOAT16)(1 / 3) == pytest.approx(1 / 3, rel=1e-3)
    with pytest.raises(TypeError, match="low_precision\\(grad"): grad(low_precision(sin, FLOAT16))(1.)

# --- blame

def test_blames_the_cancellation():
    """log(1 + x) for small x. The addition is what loses x, and the rest is harmless."""
    x = 2. ** -12  # so that x itself is exact
    parts = blame(lambda x: log(1. + x) / x, FLOAT16)(x)
    assert [b.operation for b in parts] == ["inputs", "constants", "add", "log", "div"]
    errors = {b.operation: b.alone for b in parts}
    assert max(errors, key=errors.get) == "add" and errors["add"] == pytest.approx(1., abs=1e-3)
    assert errors["inputs"] == errors["constants"] == 0
    assert max(v for k, v in errors.items() if k != "add") < 1e-3
    # and all is well without it
    without = {b.operation: b.without for b in parts}
    assert without["add"] < 1e-3 and without["log"] > 0.9

def test_blame_is_complete():
    """If just one part rounds, then the error alone is the error of the whole"""
    f = lambda x: x * x
    x = 1. + 2. ** -10
    (inputs, constants, mul) = blame(f, FLOAT16)(x)
    total = abs(low_precision(f, FLOAT16)(x) - f(x))
    assert mul.alone == total > 0 and mul.without == 0 and mul.shape == ()

def test_blame_of_nan():
    """inf / inf is not a small error"""
    parts = blame(lambda x: (x * x) / (x * x), FLOAT16)(300.)
    assert [b.without for b in parts if b.operation == "div"] == [np.inf]

def test_blame_overflow():
    parts = blame(lambda x: reduce_sum(x * x) ** 0.5, FLOAT16)(np.full(4, 300.))
    assert [(b.operation, b.alone) for b in parts if b.alone == np.inf] == [("mul", np.inf), ("reduce_sum", np.inf)]
