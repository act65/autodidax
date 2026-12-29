import numpy as np
import pytest

from autodidax.core import tracer as ad_tracer
from autodidax.core.array import ConcreteArray, ShapedArray, get_aval, raise_to_shaped
from autodidax.core.primitives import add, mul, reduce_sum
from autodidax.core.tracer import new_dynamic, new_main, trace_stack
from autodidax.interpreters.fgrad import JVPTrace, JVPTracer
from autodidax.tools.eval import evalf
from autodidax.tools.jvp import jvp
from autodidax.tools.vmap import vmap

def test_shaped_array():
    aval = ShapedArray((2, 3), np.float32)
    assert aval.ndim == 2
    assert aval.str_short() == "float32[2,3]"
    assert aval == ShapedArray((2, 3), np.dtype('float32'))
    assert hash(aval) == hash(ShapedArray((2, 3), np.dtype('float32')))
    assert aval != ShapedArray((3, 2), np.float32)
    assert aval != ShapedArray((2, 3), np.float64)

def test_get_aval():
    aval = get_aval(np.array([1, 2, 3], np.int32))
    assert isinstance(aval, ConcreteArray)
    assert raise_to_shaped(aval) == ShapedArray((3,), np.int32)
    with pytest.raises(TypeError):
        get_aval("not a valid type")

# --- operators. each one is checked with a non commutative use, on both sides

X, C = np.array([2., 3.]), np.array([5., 7.])
OPERATORS = {
    "neg": lambda x, c: -x,
    "add": lambda x, c: x + c, "radd": lambda x, c: c + x,
    "sub": lambda x, c: x - c, "rsub": lambda x, c: c - x,
    "mul": lambda x, c: x * c, "rmul": lambda x, c: c * x,
    "div": lambda x, c: x / c, "rdiv": lambda x, c: c / x,
    "pow": lambda x, c: x ** c, "rpow": lambda x, c: c ** x,
    "gt": lambda x, c: x > c, "rgt": lambda x, c: c > x,
    "lt": lambda x, c: x < c, "rlt": lambda x, c: c < x,
}

@pytest.mark.parametrize("op", OPERATORS.values(), ids=OPERATORS.keys())
@pytest.mark.parametrize("c", [C, 5., 5, np.float64(5.)], ids=["array", "float", "int", "np.float64"])
def test_operators_on_tracers(op, c):
    y, _ = jvp(lambda x: op(x, c), (X,), (np.ones(2),))
    np.testing.assert_allclose(y, op(X, c))

def test_matmul_operator():
    A = np.arange(4.).reshape(2, 2)
    primals = lambda f: jvp(f, (X,), (np.ones(2),))[0]
    np.testing.assert_allclose(primals(lambda x: x @ A), X @ A)
    np.testing.assert_allclose(primals(lambda x: A @ x), A @ X)

def test_numpy_functions_reject_tracers():
    """np.sin(tracer) can't be traced. It should say so, not return nonsense."""
    with pytest.raises(TypeError):
        jvp(np.sin, (1.,), (1.,))

# --- dtypes: tracing should not change them

@pytest.mark.parametrize("f", [lambda x: x * 2., lambda x: 2 + x, lambda x: x ** 2, lambda x: 1. / x])
def test_python_scalars_do_not_promote(f):
    x = np.ones(3, np.float32)
    y, y_dot = jvp(f, (x,), (x,))
    assert y.dtype == y_dot.dtype == np.float32
    assert vmap(f)(x).dtype == np.float32

def test_reduce_sum_dtype():
    assert reduce_sum(np.ones(3, np.int32)).dtype == np.int32
    assert reduce_sum(np.array([True, True, False])) == 2

# --- the stack of interpreters

def test_the_innermost_trace_processes_first():
    with new_main(JVPTrace) as outer, new_main(JVPTrace) as inner:
        x = JVPTracer(JVPTrace(outer), 2., 1.)
        y = JVPTracer(JVPTrace(inner), 3., 1.)
        out = mul(x, y)
        assert out._trace.main is inner
        # d(xy)/dy is x: itself a tracer, of the outer trace
        assert out.tangent._trace.main is outer

def test_stack_is_restored_after_an_error():
    before = list(trace_stack)
    def f(x): raise RuntimeError("oops")
    with pytest.raises(RuntimeError):
        jvp(f, (1.,), (1.,))
    assert trace_stack == before

def test_new_dynamic_is_restored_after_an_error():
    with new_main(JVPTrace) as main:
        with pytest.raises(RuntimeError):
            with new_dynamic(main):
                assert ad_tracer.dynamic_trace is main
                raise RuntimeError
    assert ad_tracer.dynamic_trace is None

def test_using_a_leaked_tracer_is_an_error():
    leaked = []
    jvp(lambda x: leaked.append(x) or x, (1.,), (1.,))
    with pytest.raises(Exception, match="level"):
        jvp(lambda x: x + leaked[0], (1.,), (1.,))

def test_evalf():
    f = lambda x, y: add(mul(x, 2.), y)
    assert evalf(f)(3., 4.) == 10.

def test_bool_of_abstract_value():
    """`if` works on concrete values, but not on a whole batch of them."""
    f = lambda x: x * 2. if x > 0. else x * 3.
    assert jvp(f, (1.,), (1.,)) == (2., 2.)
    assert jvp(f, (-1.,), (1.,)) == (-3., 3.)
    with pytest.raises(Exception, match="converted to bool"):
        vmap(f)(np.array([1., -1.]))
