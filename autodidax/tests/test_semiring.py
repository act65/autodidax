"""test_tropical.py has more on (min, +)."""
import itertools as it
import math

import numpy as np
import pytest

from autodidax.core.primitives import greater, less, minimum, reduce_sum, sin, where
from autodidax.tools.jaxprog import make_jaxpr
from autodidax.tools.semiring import (
    BOOLEAN, INTEGERS_MOD, MAX_TIMES, MIN_PLUS, POLYNOMIALS, REAL, SOFTMIN,
    same_polynomial, semiring, tropical, variables)
from autodidax.tools.vjp import grad
from autodidax.tools.vmap import vmap
from autodidax.utils.prog import eval_jaxpr

from autodidax.tests.cases import CASES

inf, P = np.inf, 2**31 - 1
rng = np.random.default_rng(0)
ELEMENTS = {  # three arrays of random elements
    "real": (REAL, rng.normal(size=(3, 6))),
    "min_plus": (MIN_PLUS, rng.normal(size=(3, 6))),
    "max_times": (MAX_TIMES, rng.uniform(size=(3, 6))),
    "boolean": (BOOLEAN, rng.uniform(size=(3, 8)) < 0.5),
    "softmin": (SOFTMIN(0.5), rng.normal(size=(3, 6))),
    "mod_p": (INTEGERS_MOD(P), rng.integers(0, P, (3, 6))),
    "polynomials": (POLYNOMIALS, variables([["a", "b", "c", "a"], ["b", "b", "", "c"], ["c", "a", "a", "b"]])),
}
every_semiring = pytest.mark.parametrize("R, abc", ELEMENTS.values(), ids=ELEMENTS)

def assert_equal(R, x, y):
    x, y = np.asarray(x), np.asarray(y)
    assert x.shape == y.shape
    if np.issubdtype(x.dtype, np.floating): np.testing.assert_allclose(x, y, rtol=1e-12, atol=1e-12)
    else: assert np.all(x == y), (x, y)

@every_semiring
def test_laws(R, abc):
    zero, one = R.zero, R.one
    for f, g in [
        (lambda a, b, c: a + b, lambda a, b, c: b + a),
        (lambda a, b, c: (a + b) + c, lambda a, b, c: a + (b + c)),
        (lambda a, b, c: (a * b) * c, lambda a, b, c: a * (b * c)),
        (lambda a, b, c: a * b, lambda a, b, c: b * a),
        (lambda a, b, c: a * (b + c), lambda a, b, c: a * b + a * c),
        (lambda a, b, c: (b + c) * a, lambda a, b, c: b * a + c * a),
        (lambda a, b, c: a * a * a, lambda a, b, c: a ** 3),
    ]:
        assert_equal(R, semiring(f, R)(*abc), semiring(g, R)(*abc))
    zeros, ones = np.broadcast_to(zero, abc[0].shape), np.broadcast_to(one, abc[0].shape)
    assert_equal(R, semiring(lambda a, z: a + z, R)(abc[0], zeros), abc[0])
    assert_equal(R, semiring(lambda a, o: a * o, R)(abc[0], ones), abc[0])
    assert_equal(R, semiring(lambda a, z: a * z, R)(abc[0], zeros), zeros)
    assert_equal(R, semiring(lambda a: a ** 0, R)(abc[0]), ones)

@every_semiring
def test_sum_and_matmul_are_made_of_add_and_mul(R, abc):
    a, b, _ = abc
    split = lambda x: [x[i:i + 1] for i in range(len(x))]
    loop = lambda a, b: sum((a_i * b_i for a_i, b_i in zip(a[1:], b[1:])), a[0] * b[0])
    dot = semiring(loop, R)(split(a), split(b))[0]
    assert_equal(R, semiring(lambda a, b: a @ b, R)(a, b), dot)
    assert_equal(R, semiring(lambda a, b: reduce_sum(a * b), R)(a, b), dot)
    # and the sum of nothing is zero
    assert_equal(R, semiring(reduce_sum, R)(a[:0]), R.zero)

NOT_ALGEBRA = {"sin", "cos", "exp", "log", "min", "reduce_min"}

@pytest.mark.parametrize("case", [c for c in CASES if not NOT_ALGEBRA & {p.name for p in c.prims}],
                         ids=lambda c: c.name)
def test_real_is_ordinary_evaluation(case):
    np.testing.assert_allclose(semiring(case.f, REAL)(*case.args()), case.np_f(*case.args()), rtol=1e-14)

# --- one program, in many semirings

EDGES = {(0, 1): 1., (0, 2): 4., (1, 2): 2., (1, 3): 6., (2, 3): 3., (2, 4): 7., (3, 4): 1., (1, 4): 9., (5, 0): 1.}
N = 6

def paths_between(i, j):
    if i == j: return [()]
    return [((i, k), *rest) for (a, k) in EDGES if a == i for rest in paths_between(k, j)]

def total_over_paths(W, start, end):
    """The sum over paths, of the product of the edges. (Horner's rule, or Bellman-Ford)"""
    x = end
    for _ in range(N - 1):
        x = W @ x + end
    return start @ x

def run(R, edge, i=0, j=4, transform=lambda f: f, dtype=float):
    W = np.empty((N, N), dtype); W[...] = R.zero
    for e, w in EDGES.items(): W[e] = edge(e, w)
    def unit(k):
        out = np.empty(N, dtype); out[...] = R.zero; out[k] = np.asarray(R.one)[()]
        return out
    return transform(semiring(lambda W: total_over_paths(W, unit(i), unit(j)), R))(W)

ALL = paths_between(0, 4)
length = lambda path: sum(EDGES[e] for e in path)

def test_fixture_is_interesting():
    assert len(ALL) == 6 and sorted(map(length, ALL))[:2] == [7., 8.]

def test_count_paths():
    assert run(REAL, lambda e, w: 1.) == len(ALL)

def test_shortest_path():
    assert run(MIN_PLUS, lambda e, w: w) == min(map(length, ALL))

def test_reachability():
    assert run(BOOLEAN, lambda e, w: True, dtype=bool) == True
    assert run(BOOLEAN, lambda e, w: True, i=0, j=5, dtype=bool) == False
    assert run(BOOLEAN, lambda e, w: True, i=5, j=4, dtype=bool) == True

def test_most_likely_path():
    p = lambda e, w: 1 / (1 + w)
    assert np.isclose(run(MAX_TIMES, p), max(np.prod([p(e, EDGES[e]) for e in path]) for path in ALL))

def test_polynomial_lists_the_paths():
    name = lambda e, w: variables(f"{e[0]}{e[1]}")[()]
    out = run(POLYNOMIALS, name, dtype=object)[()]
    assert out.terms == {tuple(sorted((f"{a}{b}", 1) for a, b in path)): 1 for path in ALL}
    assert repr(out).startswith("01·14 + 02·24 + 01·12·24 + ")

T = 1.5
WEIGHTS = np.exp(-np.array(list(map(length, ALL))) / T)

def test_softmin():
    assert np.isclose(run(SOFTMIN(T), lambda e, w: w), -T * np.log(WEIGHTS.sum()))

def test_gradient_of_softmin_is_the_probability_of_an_edge():
    """for the distribution over paths that is proportional to exp(-length / T)"""
    g = run(SOFTMIN(T), lambda e, w: w, transform=grad)
    for e in EDGES:
        expected = sum(w for w, path in zip(WEIGHTS, ALL) if e in path) / WEIGHTS.sum()
        assert np.isclose(g[e], expected), e
    assert np.all(np.isfinite(g))

def test_softmin_at_low_temperature_is_tropical():
    """without overflow, although exp(-7 / 1e-3) is 0"""
    np.testing.assert_allclose(run(SOFTMIN(1e-3), lambda e, w: w), run(MIN_PLUS, lambda e, w: w))
    cold, zero = (run(R, lambda e, w: w, transform=grad) for R in (SOFTMIN(1e-3), MIN_PLUS))
    for e in EDGES: assert np.isclose(cold[e], zero[e])
    with pytest.raises(ValueError):
        SOFTMIN(0.)

@pytest.mark.parametrize("R, to_element", [
    (REAL, lambda v: v), (MIN_PLUS, lambda v: v), (MAX_TIMES, lambda v: v), (SOFTMIN(2.), lambda v: v)])
def test_polynomials_know_the_answer_in_every_semiring(R, to_element):
    """N[X] is the free semiring: substitute values in the polynomial, to get any other result."""
    f = lambda x, y: (x + y) ** 2 * x + 3 * y * y + x @ y
    names, values = [["x0", "x1"], ["y0", "y1"]], np.array([[0.3, 0.7], [1.1, 0.2]])
    env = {n: v for ns, vs in zip(names, values) for n, v in zip(ns, vs)}
    polys = semiring(f, POLYNOMIALS)(*map(variables, names))

    def substitute(poly):
        total = np.float64(R.zero)
        for monomial, c in poly.terms.items():
            term = np.float64(R.one)
            for name, n in monomial:
                for _ in range(n): term = R.mul(term, np.float64(env[name]))
            for _ in range(c): total = R.add(total, term)  # c is 1 + 1 + ... + 1
        return total
    # in R, the constant 3 is not 1 + 1 + 1. so write that out
    g = lambda x, y: (x + y) ** 2 * x + (y * y + y * y + y * y) + x @ y
    np.testing.assert_allclose(semiring(g, R)(*values), [substitute(p) for p in polys])

def test_composes():
    f = lambda x: x * x + 3. * x
    x = np.array([0., 5.])
    soft = semiring(f, SOFTMIN(1.))
    expected = -np.log(np.exp(-2 * x) + np.exp(-(x + 3)))
    np.testing.assert_allclose(vmap(soft)(x), expected)
    jaxpr, consts, _ = make_jaxpr(soft, x)
    np.testing.assert_allclose(eval_jaxpr(jaxpr, [*consts, x])[0], expected)

# --- identity testing

@pytest.mark.parametrize("f, g, same", [
    (lambda x, y: (x + y) ** 2, lambda x, y: x * x + 2. * x * y + y ** 2, True),
    (lambda x, y: (x + y) ** 2, lambda x, y: x * x + x * y + y ** 2, False),
    (lambda x, y: x - y, lambda x, y: -(y - x), True),
    (lambda x, y: x - y, lambda x, y: y - x, False),
    (lambda x, y: (x * x - y * y) / (x - y), lambda x, y: x + y, True),
    (lambda x, y: x ** -2, lambda x, y: 1. / (x * x), True),
    (lambda x, y: x * 0.5 + x / 2., lambda x, y: x, True),
    (lambda x, y: x * 1e-30, lambda x, y: x * 0., False),            # numerically hard to see
    (lambda x, y: x * (0.1 + 0.2), lambda x, y: x * 0.3, False),
    (lambda x, y: {'a': x}, lambda x, y: [x], False),
])
def test_same_polynomial(f, g, same):
    assert same_polynomial(f, g, seed=0)(1., 1.) == same

def test_same_polynomial_for_matrices():
    A = np.ones((3, 3))
    trace = lambda A: reduce_sum(A * np.eye(3))
    check = lambda f, g: same_polynomial(f, g, seed=0)(A, A)
    assert check(lambda A, B: trace(A @ B), lambda A, B: trace(B @ A))
    assert not check(lambda A, B: A @ B, lambda A, B: B @ A)

def test_derivatives_can_be_tested():
    """d/dx x^5 = 5 x^4, for all x"""
    assert same_polynomial(grad(lambda x: x * x * x * x * x), lambda x: 5. * x ** 4, seed=0)(1.)

@pytest.mark.parametrize("p", [2**31 - 1, 2**31 - 19])
def test_primes(p):
    assert all(p % d for d in range(2, math.isqrt(p) + 1))

def test_modular_arithmetic_is_exact():
    big = lambda x: (x * 3. + 0.25) ** 9 / 7.
    from fractions import Fraction
    exact = (Fraction(12345) * 3 + Fraction(1, 4)) ** 9 / 7
    assert semiring(big, INTEGERS_MOD(P))(12345) == exact.numerator * pow(exact.denominator, -1, P) % P

# --- errors

@pytest.mark.parametrize("f, R", [
    (sin, BOOLEAN), (sin, INTEGERS_MOD(7)), (lambda x: -x, BOOLEAN), (lambda x: x / x, BOOLEAN),
    (lambda x: minimum(x, x), MAX_TIMES), (lambda x: x ** 0.5, INTEGERS_MOD(7)), (lambda x: x ** -1, POLYNOMIALS),
    (lambda x: x * 0.5, POLYNOMIALS)])
def test_undefined_operations(f, R):
    with pytest.raises(TypeError):
        semiring(f, R)(1)

def test_division_by_zero():
    with pytest.raises(ZeroDivisionError):
        semiring(lambda x: 1 / (x - x), INTEGERS_MOD(7))(3)
