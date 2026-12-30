"""The claim: every symmetry that is reported is there. So flip, scale and permute, and look."""
import numpy as np
import pytest

from autodidax.core import primitives as P
from autodidax.core.primitives import cos, exp, expand_dims, log, minimum, reduce_min, reduce_sum, sin, transpose, where
from autodidax.interpreters.symmetry import ANY, MOVED, symmetry_rules
from autodidax.tools.analysis import symmetry
from autodidax.tools.vjp import grad

from autodidax.tests.cases import CASES

def test_every_primitive_has_a_rule():
    assert {x for x in vars(P).values() if isinstance(x, P.Primitive)} - set(symmetry_rules) == set()

rng = np.random.default_rng(0)

def assert_sound(f, s, args):
    x, *rest = args
    y = np.asarray(f(x, *rest))
    close = lambda a, b: np.testing.assert_allclose(np.asarray(a, float), np.asarray(b, float), rtol=1e-9, atol=1e-9)
    with np.errstate(invalid='ignore'):
        if s.parity == ANY: close(y, 0. * y)
        elif s.parity is not None: close(f(-x, *rest), s.parity * y)
        if s.degree not in (None, ANY):
            for c in (0.3, 2.5): close(f(c * x, *rest), c ** s.degree * y if s.degree else y)
        if s.invariant or s.equivariant:
            for _ in range(4):
                p = rng.permutation(len(x))
                expected = y
                for axis, kind in enumerate(s.axes):
                    if kind == MOVED: expected = np.take(expected, p, axis)
                close(f(x[p], *rest), expected)

W, w = rng.normal(size=(3, 3)), rng.normal(size=3)
relu = lambda x: -minimum(-x, 0.)

def attention(X):
    scores = exp(X @ W @ transpose(X))
    return scores / expand_dims(reduce_sum(scores, 1), (1,)) @ X

FACTS = {
    "input": (lambda X: X, "odd, homogeneous of degree 1, reorders with the input"),
    "even": (lambda X: cos(X) * X ** 2, "even, reorders with the input"),
    "odd": (lambda X: sin(X) * X ** 2 + X ** 3, "odd, reorders with the input"),
    "both": (lambda X: X + X ** 2, "reorders with the input"),
    "norm": (lambda X: reduce_sum(X * X) ** 0.5, "even, homogeneous of degree 1, does not depend on the order of the input"),
    "normalised": (lambda X: X / reduce_sum(X * X) ** 0.5, "odd, does not depend on the scale of the input, reorders with the input"),
    "relu network": (lambda X: relu(relu(X @ W) @ W), "homogeneous of degree 1, reorders with the input"),
    "with a bias": (lambda X: relu(X @ W + w), "reorders with the input"),
    "sum over the rows": (lambda X: reduce_sum(sin(X @ W), 0), "odd, does not depend on the order of the input"),
    "sum over the columns": (lambda X: reduce_sum(X, 1), "odd, homogeneous of degree 1, reorders with the input"),
    "deep set": (lambda X: w @ relu(reduce_sum(relu(X @ W + w), 0) @ W), "does not depend on the order of the input"),
    # odd, since the scores contain X twice
    "attention": (attention, "odd, reorders with the input"),
    "pairs": (lambda X: X @ transpose(X), "even, homogeneous of degree 2, reorders with the input"),
    "covariance": (lambda X: transpose(X) @ X, "even, homogeneous of degree 2, does not depend on the order of the input"),
    "without the diagonal": (lambda X: reduce_sum(exp(X @ transpose(X)) * (1. - np.eye(4))), "even, does not depend on the order of the input"),
    "position": (lambda X: X * np.arange(4.)[:, None], "odd, homogeneous of degree 1"),
    "causal mask": (lambda X: np.tril(np.ones((4, 4))) @ X, "odd, homogeneous of degree 1"),
    "min": (lambda X: reduce_min(X, 0), "homogeneous of degree 1, does not depend on the order of the input"),
    "comparison": (lambda X: where(X > 0., X, 2. * X), "homogeneous of degree 1, reorders with the input"),
    "threshold": (lambda X: where(X > 1., X, 2. * X), "reorders with the input"),
    "zero": (lambda X: 0. * X, "zero, reorders with the input"),
}

@pytest.mark.parametrize("name", FACTS)
def test_facts(name):
    f, expected = FACTS[name]
    X = rng.normal(size=(4, 3))
    s = symmetry(f)(X)
    assert str(s) == expected
    assert_sound(f, s, [X])

@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_sound_for_every_primitive(case):
    args = case.args()
    s = symmetry(case.f)(*args)
    assert s.shape == np.shape(case.np_f(*args))
    if case.positive: s = s._replace(parity=None)  # not defined for -x
    assert_sound(case.f, s, args)

def test_constants_that_look_like_a_permutation():
    """np.eye(3) is not symmetric under permutations of 4 rows"""
    f = lambda X: np.eye(3) * reduce_sum(X)
    s = symmetry(f)(np.ones((4, 3)))
    assert not s.equivariant

def test_other_arguments():
    f = lambda W, X: sin(X @ W)
    assert str(symmetry(f, 1)(W, np.ones((4, 3)))) == "odd, reorders with the input"
    assert str(symmetry(lambda x, y: x * y)(1., 1.)) == "odd, homogeneous of degree 1"
    # an argument could be anything, so also in the wrong order
    assert symmetry(lambda x, y: x @ y)(w, w).axes is None

def test_derivatives():
    """the gradient of an even function is odd, and it loses a degree"""
    assert str(symmetry(grad(lambda x: x ** 4))(1.)) == "odd, homogeneous of degree 3"
