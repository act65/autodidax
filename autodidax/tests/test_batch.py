"""vmap itself. The batching rules of the primitives are tested in test_rules.py"""
import numpy as np
import pytest

from autodidax.core.primitives import matmul, reduce_sum, sin
from autodidax.tools.vmap import vmap

A = np.arange(6.).reshape(2, 3)

def test_the_function_sees_a_single_example():
    shapes = []
    vmap(lambda x: shapes.append((x.shape, x.ndim)) or x, 1)(A)
    assert shapes == [((2,), 1)]

def test_batch_size_equal_to_data_size():
    """The per-example shapes are (3,) and (), so y should scale rows, not columns."""
    x, y = np.arange(9.).reshape(3, 3), np.array([1., 10., 100.])
    np.testing.assert_allclose(vmap(lambda x, y: x * y)(x, y), x * y[:, None])

def test_nested():
    x, y = np.arange(3.), np.array([1., 10.])
    outer = vmap(vmap(lambda x, y: x - y, (None, 0)), (0, None))
    np.testing.assert_allclose(outer(x, y), x[:, None] - y[None, :])

def test_matmul_from_dot_products():
    B = np.arange(12.).reshape(3, 4)
    out = vmap(lambda row: vmap(lambda col: matmul(row, col), 1)(B))(A)
    np.testing.assert_allclose(out, A @ B)

def test_output_that_does_not_depend_on_the_input():
    out = vmap(lambda x: (x, 7.))(np.arange(3.))
    np.testing.assert_array_equal(out[1], [7., 7., 7.])

def test_negative_in_axes():
    np.testing.assert_allclose(vmap(lambda x: reduce_sum(x, 0), -1)(A), A.sum(0))
    np.testing.assert_allclose(vmap(lambda x: reduce_sum(x * np.array([1., 10.])), -1)(A), A[0] + 10 * A[1])

def test_pytrees():
    f = lambda d, z: {'out': [d['x'] + z, sin(d['y'])]}
    d = {'x': np.arange(3.), 'y': np.arange(6.).reshape(2, 3)}
    out = vmap(f, ({'x': 0, 'y': 1}, None))(d, 10.)
    np.testing.assert_allclose(out['out'][0], d['x'] + 10.)
    np.testing.assert_allclose(out['out'][1], np.sin(d['y'].T))

def test_bad_in_axes():
    with pytest.raises(ValueError, match="size"):
        vmap(lambda x, y: x)(np.ones(2), np.ones(3))
    with pytest.raises(ValueError, match="size"):
        vmap(lambda x: x, (None,))(np.ones(2))
    with pytest.raises(ValueError):
        vmap(lambda x: x, 1)(np.ones(2))
    with pytest.raises(TypeError):
        vmap(lambda x: x, (0, 0))(np.ones(2))
