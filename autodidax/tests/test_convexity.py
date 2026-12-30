"""The claim: if it says convex, then no line between two points of the graph goes below it."""
import numpy as np
import pytest

from autodidax.core import primitives as P
from autodidax.core.primitives import cos, exp, log, minimum, reduce_min, reduce_sum, sin, transpose, where
from autodidax.interpreters.convexity import convexity_rules
from autodidax.tools.analysis import convexity
from autodidax.tools.vjp import grad

from autodidax.tests.cases import CASES

def test_every_primitive_has_a_rule():
    assert {x for x in vars(P).values() if isinstance(x, P.Primitive)} - set(convexity_rules) == set()

rng = np.random.default_rng(0)
X, y = rng.normal(size=(6, 3)), np.array([1., -1., 1., 1., -1., -1.])
relu = lambda x: -minimum(-x, 0.)
norm2 = lambda x: reduce_sum(x * x)
x = np.array([0.3, -1.2, 0.8])

# (f, domain, answer). Some of the unknown ones really are neither, others are just not found.
PROGRAMS = {
    "input": (lambda x: x, None, "affine"),
    "affine": (lambda x: X @ x * 2. - 3., None, "affine"),
    "square": (lambda x: x * x, None, "convex"),
    "minus square": (lambda x: 5. - 2. * x ** 2, None, "concave"),
    "mixed": (lambda x: x * x * np.array([1., -1., 1.]), None, "partly convex, partly concave"),
    "dot": (lambda x: x @ x, None, "convex"),
    "least squares": (lambda x: norm2(X @ x - y), None, "convex"),
    "ridge": (lambda x: norm2(X @ x - y) + 0.1 * norm2(x), None, "convex"),
    "logistic regression": (lambda x: reduce_sum(log(1. + exp(-y * (X @ x)))), None, "convex"),
    "log sum exp": (lambda x: log(reduce_sum(exp(X @ x))), None, "convex"),
    "log of a product": (lambda x: log(exp(x) * 3. * exp(2. * x)), None, "affine"),
    "hinge": (lambda x: reduce_sum(relu(1. - y * (X @ x))), None, "convex"),
    "relu of convex": (lambda x: relu(norm2(x) - 1.), None, "convex"),
    "max": (lambda x: -reduce_min(-(X @ x)), None, "convex"),
    "min": (lambda x: reduce_min(X @ x), None, "concave"),
    "square of relu": (lambda x: relu(x) ** 2, None, "convex"),
    "square of square": (lambda x: (x * x - 1.) ** 2, None, "unknown"),        # and it isn't
    "exp of convex": (lambda x: exp(norm2(x)), None, "convex"),
    "exp of concave": (lambda x: exp(-norm2(x)), None, "unknown"),               # and it isn't
    "log of gaussian": (lambda x: log(exp(-norm2(x))), None, "concave"),
    "power of 2": (lambda x: 2. ** x, None, "convex"),
    "power of 1/2": (lambda x: 0.5 ** (norm2(x)), None, "unknown"),
    "cube": (lambda x: x ** 3, None, "unknown"),
    "cube positive": (lambda x: x ** 3, "positive", "convex"),
    "cube negative": (lambda x: x ** 3, "negative", "concave"),
    "inverse": (lambda x: 1. / x, None, "unknown"),
    "inverse positive": (lambda x: 1. / x, "positive", "convex"),
    "inverse negative": (lambda x: 1. / x, "negative", "concave"),
    "inverse square negative": (lambda x: x ** -2, "negative", "convex"),
    "inverse of a sum": (lambda x: 1. / (1. + reduce_sum(x)), "positive", "convex"),
    "inverse of convex": (lambda x: 1. / (1. + x * x), None, "unknown"),         # and it isn't
    "root": (lambda x: (x + 1.) ** 0.5, None, "concave"),
    "power 3/2": (lambda x: (x + 1.) ** 1.5, None, "convex"),
    "power 3/2 of convex": (lambda x: (x * x - 1.) ** 1.5, None, "unknown"),     # not defined everywhere
    "log": (lambda x: log(X @ x + 5.), None, "concave"),
    "entropy": (lambda x: x * log(x), "positive", "unknown"),                    # it is, but not found
    "sin": (sin, None, "unknown"),
    "product": (lambda x: x * exp(x), None, "unknown"),
    "where known": (lambda x: where(np.arange(3) > 0, x * x, exp(x)), None, "convex"),
    "where unknown": (lambda x: where(x > 0., x, 0.), None, "unknown"),
    "times zero": (lambda x: 0. * sin(x), None, "affine"),
    "first power": (lambda x: sin(x) ** 1 * 0. + x ** 1, None, "affine"),
    "transpose": (lambda x: transpose(P.broadcast(x * x, (2, 3), (0,))), None, "convex"),
    "constant": (lambda x: 3., None, "affine"),
}

def assert_sound(f, curvature, draw):
    """on random segments"""
    for t in rng.uniform(size=60):
        a, b = draw(), draw()
        with np.errstate(all='ignore'):
            chord = t * f(*a) + (1 - t) * f(*b)
            middle = f(*(t * u + (1 - t) * v for u, v in zip(a, b)))
        gap = np.asarray(chord - middle)
        slack = 1e-9 * (1 + np.abs(chord))
        ok = np.isfinite(gap)
        assert np.all((gap >= -slack)[curvature.convex & ok]) and np.all((gap <= slack)[curvature.concave & ok])
        for sign, claim in [(1, curvature.nonneg), (-1, curvature.nonpos)]:
            assert np.all((sign * np.asarray(middle) >= -slack)[claim & ok])

@pytest.mark.parametrize("name", PROGRAMS)
def test_programs(name):
    f, domain, expected = PROGRAMS[name]
    curvature = convexity(f, domain and (domain,))(x)
    assert str(curvature) == expected
    signed = {None: lambda v: v, "positive": np.abs, "negative": lambda v: -np.abs(v)}[domain]
    assert_sound(f, curvature, lambda: [signed(3 * rng.normal(size=3))])

@pytest.mark.parametrize("domain", [None, "positive", "negative"])
@pytest.mark.parametrize("case", [c for c in CASES if c.differentiable], ids=lambda c: c.name)
def test_sound_for_every_primitive(case, domain):
    if case.positive: domain = "positive"
    curvature = convexity(case.f, (domain,) * len(case.shapes))(*case.args())
    signed = {None: lambda v: v, "positive": np.abs, "negative": lambda v: -np.abs(v)}[domain]
    assert curvature.convex.shape == np.shape(case.np_f(*case.args()))
    assert_sound(case.f, curvature, lambda: [signed(rng.normal(size=s)) for s in case.shapes])

def test_joint():
    """x y is affine in x and affine in y, but it is not convex"""
    assert str(convexity(lambda x, y: x * y)(1., 1.)) == "unknown"
    assert str(convexity(lambda x, y: (x - y) ** 2 + exp(x))(1., 1.)) == "convex"
    out = convexity(lambda x: {'a': x * x, 'b': -exp(x)})(1.)
    assert str(out['a']) == "convex" and str(out['b']) == "concave"

def test_gradients():
    assert str(convexity(grad(lambda x: x ** 3))(1.)) == "convex"

def test_domain():
    with pytest.raises(ValueError): convexity(sin, ("somewhere",))(1.)
    with pytest.raises(TypeError): convexity(sin, (None, None))(1.)
