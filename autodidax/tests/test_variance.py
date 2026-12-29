import numpy as np
import pytest

from autodidax.core.primitives import matmul, reduce_sum, sin, transpose
from autodidax.tools.variance import var, var_v1

def test_linear_functions_are_exact():
    # Var(A x) = diag(A diag(v) A^T)
    A, x, v = np.array([[1., -2., 3.], [0., 1., 5.]]), np.ones(3), np.array([0.1, 0.2, 0.3])
    mean, variance = var(lambda x: matmul(A, x) + 7.)(x, v)
    np.testing.assert_allclose(mean, A @ x + 7.)
    np.testing.assert_allclose(variance, np.diag(A @ np.diag(v) @ A.T))

@pytest.mark.parametrize("f, expected", [
    (lambda x: x + x, 4.), (lambda x: x - x, 0.), (lambda x: x * 2. - x, 1.),
])
def test_correlated_operands(f, expected):
    """These have the same variances as a sum of independent variables, but are not one."""
    assert np.isclose(var(f)(3., 1.)[1], expected)

def test_nonlinear():
    # (d/dx x sin(x))^2 v
    x, v = 1.2, 0.01
    mean, variance = var(lambda x: x * sin(x))(x, v)
    assert np.isclose(mean, x * np.sin(x))
    assert np.isclose(variance, (np.sin(x) + x * np.cos(x))**2 * v)

def test_multiple_arguments():
    # Var(x y) = y^2 var(x) + x^2 var(y) + O(v^2)
    _, variance = var_v1(lambda x, y: x * y, (3., 5.), (0.1, 0.01))
    assert np.isclose(variance, 25 * 0.1 + 9 * 0.01)

def test_constants_have_no_variance():
    assert var(lambda x: 3.)(1., 1.)[1] == 0.
    assert np.isclose(var(lambda x: 3. * x)(1., 2.)[1], 18.)

def test_monte_carlo():
    A = np.array([[1., 2.], [-1., 0.5], [0.3, 0.3]])
    f = lambda X: reduce_sum(sin(matmul(transpose(A), X)) ** 2, 0)
    x, v = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]), np.full((3, 2), 1e-6)
    v[0] = 4e-6
    _, variance = var(f)(x, v)
    n = 100_000
    X = x + np.sqrt(v) * np.random.default_rng(0).normal(size=(n, 3, 2))
    samples = (np.sin(np.swapaxes(A, 0, 1) @ X) ** 2).sum(1)
    # the standard error of a sample variance is var * sqrt(2 / n)
    np.testing.assert_allclose(samples.var(0), variance, rtol=5 * np.sqrt(2 / n) + 1e-3)

def test_shapes_must_match():
    with pytest.raises(TypeError):
        var(sin)(np.ones(3), 1.)
