import pytest
import numpy as np
from autodidax.tools.jvp import jvp, grad
from autodidax.core.primitives import sin, cos, add, mul, neg
# from autodidax.interpreters.eval import eval_jaxpr # Not used directly here
from autodidax.core.tracer import trace_stack #, new_main, MainTrace # new_main and MainTrace not directly used in test logic
# from autodidax.interpreters.fgrad import JVPTrace # JVPTrace is used by jvp internally


# It's important to ensure a clean trace_stack for each test
# as global state can interfere between tests.
@pytest.fixture(autouse=True)
def clean_trace_stack_fixture():
    original_trace_stack = list(trace_stack)
    trace_stack.clear()
    # Ensure a default evaluation context if none is active,
    # similar to how JAX might implicitly handle it.
    # This is a guess; actual JAX might do something more complex
    # or expect explicit context management.
    # For these tests, we might need to push a JVPTrace for jvp/grad to work.
    # However, `jvp` itself creates a `new_main(JVPTrace)`.
    # Let's rely on that and ensure the stack is clear.
    yield
    trace_stack.clear()
    trace_stack.extend(original_trace_stack)


def test_jvp_sin():
    # Test jvp of sin(x)
    # d(sin(x))/dx = cos(x)
    # jvp(f, (primals,), (tangents,)) returns (f(*primals), jvp_val)
    # For f(x) = sin(x), primals = (x_val,), tangents = (x_dot,)
    # Output: (sin(x_val), cos(x_val) * x_dot)

    x_val = 3.0
    x_dot = 1.0  # Tangent, representing the direction of differentiation

    y, sin_deriv_at_3_times_x_dot = jvp(sin, (x_val,), (x_dot,))

    expected_y = np.sin(x_val)
    expected_sin_deriv = np.cos(x_val) * x_dot

    assert np.isclose(y, expected_y), f"Expected {expected_y}, got {y}"
    assert np.isclose(sin_deriv_at_3_times_x_dot, expected_sin_deriv), f"Expected {expected_sin_deriv}, got {sin_deriv_at_3_times_x_dot}"

def test_jvp_cos():
    # Test jvp of cos(x)
    # d(cos(x))/dx = -sin(x)
    x_val = np.pi / 4.0
    x_dot = 1.0

    y, cos_deriv_times_x_dot = jvp(cos, (x_val,), (x_dot,))

    expected_y = np.cos(x_val)
    expected_cos_deriv = -np.sin(x_val) * x_dot

    assert np.isclose(y, expected_y)
    assert np.isclose(cos_deriv_times_x_dot, expected_cos_deriv)

def test_grad_sin():
    # Test grad of sin(x)
    # grad(f)(x) computes the gradient of f at x.
    # For f(x) = sin(x), grad(f)(x) = cos(x)

    grad_sin = grad(sin)
    x_val = 3.0

    # The grad function in jvp.py is defined as `lambda x: jvp(f, (x,), (1.,))[1]`
    # So it directly returns the tangent part, assuming an input tangent of 1.0
    sin_deriv_at_3 = grad_sin(x_val)
    expected_sin_deriv = np.cos(x_val)

    assert np.isclose(sin_deriv_at_3, expected_sin_deriv)

def test_grad_cos():
    # Test grad of cos(x)
    # grad(cos)(x) = -sin(x)
    grad_cos = grad(cos)
    x_val = np.pi / 6.0

    cos_deriv = grad_cos(x_val)
    expected_cos_deriv = -np.sin(x_val)

    assert np.isclose(cos_deriv, expected_cos_deriv)

def test_jvp_linear():
    # f(x) = 2x + 1
    def linear_func(x):
        # Need to use autodidax primitives if we expect them to be traced
        # For simplicity, assuming eval_jaxpr can handle Python numbers with traced ops
        # However, true JAX would require JAX ops here.
        # Let's use `add` and `mul` if they are traceable as defined.
        # Primitives like `add` and `mul` expect Tracers or compatible types.
        # If x is a float, this won't work directly with `add_p` or `mul_p`
        # unless `jvp` correctly wraps them.
        # The `jvp` implementation creates `JVPTracer` instances.
        return add(mul(2.0, x), 1.0)

    x_val = 5.0
    x_dot = 1.0

    y, y_dot = jvp(linear_func, (x_val,), (x_dot,))

    expected_y = 2.0 * x_val + 1.0 # 11.0
    expected_y_dot = 2.0 * x_dot    # 2.0

    assert np.isclose(y, expected_y)
    assert np.isclose(y_dot, expected_y_dot)

def test_grad_quadratic():
    # f(x) = x^2 - 3x + 2
    # f'(x) = 2x - 3
    def quadratic_func(x):
        # x_squared = mul(x, x)
        # term_3x = mul(3.0, x)
        # return add(sub(x_squared, term_3x), 2.0) # Assuming sub is defined
        # Re-implementing with available primitives:
        # f(x) = x*x + (-3)*x + 2
        x_squared = mul(x, x)
        neg_3_times_x = mul(neg(3.0), x) # or mul(-3.0, x) if neg not needed for const
        return add(add(x_squared, neg_3_times_x), 2.0)

    grad_quadratic = grad(quadratic_func)
    x_val = 4.0

    # f'(4.0) = 2*4 - 3 = 8 - 3 = 5
    y_prime = grad_quadratic(x_val)
    expected_y_prime = 2 * x_val - 3

    assert np.isclose(y_prime, expected_y_prime)

from autodidax.core.primitives import reduce_sum

def test_jvp_with_numpy_array():
    # f(x) = sum(sin(x)) where x is a numpy array
    def sum_sin_numpy(x_arr): # x_arr will be a JVPTracer
        sinned_x = sin(x_arr) # sin is autodidax.core.primitives.sin; sinned_x is JVPTracer
        return reduce_sum(sinned_x) # reduce_sum is autodidax.core.primitives.reduce_sum

    x_val_arr = np.array([1.0, 2.0, 3.0])
    x_dot_arr = np.array([0.1, 0.2, 0.3])

    # The current `grad` and `jvp` in `jvp.py` might not directly support array tangents (1.0)
    # for array inputs in `grad`. `jvp` should be more flexible.
    # We need to ensure that primitives and JVPTrace handle numpy arrays.

    y, y_dot = jvp(sum_sin_numpy, (x_val_arr,), (x_dot_arr,))

    expected_y = np.sum(np.sin(x_val_arr))
    # For f(x) = sum(sin(x_i)), JVP is sum(cos(x_i) * x_dot_i)
    expected_y_dot = np.sum(np.cos(x_val_arr) * x_dot_arr)

    assert np.isclose(y, expected_y)
    assert np.isclose(y_dot, expected_y_dot)

# Placeholder for a test that might require a specific evaluation context
# if primitives don't automatically work with numbers/numpy arrays inside jvp
def test_jvp_custom_eval_context_if_needed():
    # This test is more about ensuring the environment is right.
    # If tests fail because primitives aren't evaluating numbers correctly,
    # we might need to push an EvalTrace or similar.
    # For now, assuming JVPTrace handles this.
    pass
