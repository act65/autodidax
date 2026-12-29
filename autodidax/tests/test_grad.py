import numpy as np
import pytest

from autodidax.core.primitives import cos, exp, log, matmul, reduce_sum, sin
from autodidax.tools.jvp import grad, jvp

def test_jvp_tangent_is_linear():
    f = lambda x: sin(x) * x
    d = lambda t: jvp(f, (2.,), (t,))[1]
    assert d(1.) != 0
    assert np.isclose(d(-3.), -3. * d(1.))

def test_jvp_multiple_arguments():
    # df = y^2 dx + 2 x y dy
    y, y_dot = jvp(lambda x, y: x * y ** 2, (3., 5.), (0.1, 0.01))
    assert np.isclose(y, 75.)
    assert np.isclose(y_dot, 25 * 0.1 + 30 * 0.01)

def test_jvp_checks_shapes():
    with pytest.raises(TypeError):
        jvp(sin, (np.ones(3),), (1.,))
    with pytest.raises(TypeError):
        jvp(lambda x: x['a'], ({'a': 1.},), ({'b': 1.},))

@pytest.mark.parametrize("x", [0.3, 2.])
def test_grad_scalar(x):
    # quotient, product and chain rule in one
    f = lambda x: exp(sin(x)) / (1. + x ** 2)
    expected = np.exp(np.sin(x)) * (np.cos(x) * (1 + x**2) - 2 * x) / (1 + x**2)**2
    assert np.isclose(grad(f)(x), expected)

def test_grad_vector():
    x = np.array([1., 2., 3.])
    np.testing.assert_allclose(grad(lambda x: reduce_sum(sin(x)))(x), np.cos(x))

def test_grad_matrix():
    """d/dA (x^T A y) = x y^T. Not symmetric, so a transposed result is wrong."""
    x, y = np.array([1., 2.]), np.array([3., 4., 5.])
    g = grad(lambda A: matmul(matmul(x, A), y))(np.ones((2, 3)))
    np.testing.assert_allclose(g, np.outer(x, y))

def test_grad_pytree():
    f = lambda p: reduce_sum(p['w'] * p['w']) * p['b'][0]
    g = grad(f)({'w': np.array([1., 2.]), 'b': [3.]})
    np.testing.assert_allclose(g['w'], [6., 12.])
    np.testing.assert_allclose(g['b'][0], 5.)

def test_grad_is_of_the_first_argument():
    assert np.isclose(grad(lambda x, y: x * y ** 2)(3., 5.), 25.)

def test_grad_requires_scalar_output():
    with pytest.raises(TypeError):
        grad(sin)(np.ones(3))
    with pytest.raises(TypeError):
        grad(lambda x: (x, x))(1.)

def test_grad_keeps_float32():
    assert grad(lambda x: reduce_sum(x * x))(np.ones(2, np.float32)).dtype == np.float32

def test_higher_order():
    # sin -> cos -> -sin -> -cos -> sin
    f, expected = sin, [np.sin, np.cos, lambda x: -np.sin(x), lambda x: -np.cos(x), np.sin]
    for e in expected:
        assert np.isclose(f(0.7), e(0.7))
        f = grad(f)

def test_hessian():
    # f = x^T A x has hessian A + A^T
    A = np.array([[1., 2.], [5., 3.]])
    f = lambda x: matmul(x, matmul(A, x))
    x = np.array([0.3, 0.4])
    rows = [grad(lambda x: matmul(grad(f)(x), e))(x) for e in np.eye(2)]
    np.testing.assert_allclose(np.stack(rows), A + A.T)

def test_perturbation_confusion():
    """
    d/dx [x * d/dy (x + y)] = 1. If the tangents of the two derivatives are mixed up,
    then d/dy (x + y) looks like 2.
    """
    assert grad(lambda x: x * grad(lambda y: x + y)(1.))(1.) == 1.

def test_pow_at_zero_and_below():
    """x^n is fine for x <= 0, although the general rule involves log(x) and x^-1."""
    for n, x, expected in [(2, 0., 0.), (2, -3., -6.), (3, -2., 12.), (1, 0., 1.), (0, 0., 0.)]:
        with np.errstate(all='raise'):
            assert grad(lambda x: x ** n)(x) == expected, (n, x)
    assert grad(grad(lambda x: x ** 2))(0.) == 2.
    assert grad(grad(grad(lambda x: x ** 2)))(0.) == 0.

def test_grad_through_control_flow():
    def f(x):
        for _ in range(3):
            x = x * 2. if x < 5. else log(x)
        return x
    # 2 -> 4 -> 8 -> log(8), so f(x) = log(4x)
    assert np.isclose(grad(f)(2.), 0.5)
    assert np.isclose(f(2.), np.log(8.))

def test_constant_function():
    assert grad(lambda x: 3.)(1.) == 0.
    assert grad(lambda x: cos(2.))(1.) == 0.
