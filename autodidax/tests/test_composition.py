"""
Interpreters inside of interpreters. The point of the whole design, and the first thing
to break: any rule that calls numpy instead of a primitive only works on its own.
"""
import numpy as np
import pytest

from autodidax.core.primitives import exp, matmul, reduce_sum, sin
from autodidax.tools.jaxprog import make_jaxpr
from autodidax.tools.jvp import grad
from autodidax.tools.vmap import vmap
from autodidax.utils.prog import eval_jaxpr

X = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]])
W = np.array([[1., -2., 0.5], [0.3, 1., 2.]])

# sum_i sin(W x)_i exp(x_0 ...): mixes matmul, broadcasting and reductions
def f(x): return reduce_sum(sin(matmul(W, x)) * exp(reduce_sum(x)))

def grad_f(x):
    s = np.exp(x.sum())
    return W.T @ np.cos(W @ x) * s + np.sin(W @ x).sum() * s

def via_jaxpr(g):
    def run(*args):
        jaxpr, consts, _ = make_jaxpr(g, *args)
        out, = eval_jaxpr(jaxpr, [*consts, *args])
        return out
    return run

expected = np.stack([grad_f(x) for x in X])

@pytest.mark.parametrize("transform", [
    lambda f: vmap(grad(f)),
    lambda f: grad(lambda X: reduce_sum(vmap(f)(X))),
    lambda f: via_jaxpr(vmap(grad(f))),
    lambda f: vmap(via_jaxpr(grad(f))),
    lambda f: vmap(grad(via_jaxpr(f))),
    lambda f: via_jaxpr(vmap(grad(via_jaxpr(f)))),
], ids=["vmap_grad", "grad_vmap", "jaxpr_vmap_grad", "vmap_jaxpr_grad", "vmap_grad_jaxpr", "all"])
def test_batch_of_gradients(transform):
    np.testing.assert_allclose(transform(f)(X), expected)

def test_vmap_of_second_derivative():
    x = np.linspace(-1, 1, 5)
    np.testing.assert_allclose(vmap(grad(grad(lambda x: sin(x) * x)))(x),
                               2 * np.cos(x) - x * np.sin(x))

def test_closure_over_tracer_of_outer_transform():
    x, y = np.array([1., 2.]), np.array([3., 4., 5.])
    out = vmap(lambda a: vmap(lambda b: grad(lambda c: a * b * c ** 2)(2.))(y))(x)
    np.testing.assert_allclose(out, 4 * np.outer(x, y))
