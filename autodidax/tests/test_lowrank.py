"""The claims: `error` bounds the error, and large matrices are never made."""
import numpy as np
import pytest

from autodidax.core import primitives as P
from autodidax.core.primitives import cos, exp, greater, log, minimum, reduce_min, reduce_sum, sin, transpose, where
from autodidax.interpreters.lowrank import Approx, lowrank_rules
from autodidax.tools.lowrank import from_factors, lowrank
from autodidax.tools.vjp import grad
from autodidax.tools.vmap import vmap

from autodidax.tests.cases import CASES

def matrix(m=12, n=10, decay=0.5, seed=0):
    """Full rank, with singular values 1, decay, decay^2, ..."""
    rng = np.random.default_rng(seed)
    u, v = (np.linalg.qr(rng.normal(size=(d, min(m, n))))[0] for d in (m, n))
    return (u * decay ** np.arange(min(m, n))) @ v.T

def test_every_primitive_has_a_rule():
    assert {x for x in vars(P).values() if isinstance(x, P.Primitive)} - set(lowrank_rules) == set()

@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_exact_if_the_rank_is_large_enough(case):
    out = lowrank(case.f, 10)(*case.args())
    expected = case.np_f(*case.args())
    assert out.shape == np.shape(expected)
    np.testing.assert_allclose(out.value, expected, rtol=1e-11, atol=1e-11)
    assert out.error < 1e-12

A, B = matrix(seed=1), matrix(seed=2)
C = matrix(10, 10, seed=3)
v, w = np.linspace(-1, 2, 10), np.linspace(1, 2, 12)

PROGRAMS = {
    "identity": lambda A, B, C: A,
    "add": lambda A, B, C: A + B,
    "sub": lambda A, B, C: A - B,
    "matmul": lambda A, B, C: A @ C,
    "chain": lambda A, B, C: A @ C @ C @ transpose(B),
    "transpose": lambda A, B, C: transpose(A) @ B,
    "matvec": lambda A, B, C: A @ (C @ v),
    "vecmat": lambda A, B, C: w @ A @ C,
    "hadamard": lambda A, B, C: A * B,
    "scale": lambda A, B, C: 3. * A / 2.,
    "scale_columns": lambda A, B, C: A * v,
    "scale_rows": lambda A, B, C: transpose(transpose(A) / w),
    "scale_by_approximation": lambda A, B, C: A * (C @ v),
    "add_vector": lambda A, B, C: A + C @ v,
    "add_column": lambda A, B, C: B + P.expand_dims(A @ v, (1,)),
    "sum": lambda A, B, C: reduce_sum(A),
    "sum_rows": lambda A, B, C: reduce_sum(A, 0),
    "sum_columns": lambda A, B, C: reduce_sum(A, 1),
    "trace": lambda A, B, C: reduce_sum(C * np.eye(10)),
    "sin": lambda A, B, C: sin(A * 3.),
    "cos": lambda A, B, C: cos(A @ C),
    "exp": lambda A, B, C: exp(A * 2.),
    "exp_steep": lambda A, B, C: exp(A + 4.),
    "log": lambda A, B, C: log(A + 3.),
    "square": lambda A, B, C: A ** 2,
    "root": lambda A, B, C: (A + 3.) ** 0.5,
    "power": lambda A, B, C: 2. ** A,
    "divide": lambda A, B, C: B / (3. + A),
    "min": lambda A, B, C: minimum(A, B),
    "min_all": lambda A, B, C: reduce_min(A, 1),
    "where_known": lambda A, B, C: where(np.arange(10) > 4, A, B),
    "where_sure": lambda A, B, C: where(greater(A, 100.), A, B),
    "stack": lambda A, B, C: P.broadcast(A, (3, 12, 10), (0,)),
    "stacked_matmul": lambda A, B, C: P.broadcast(A @ v, (3, 2, 12), (0, 1)) @ (B @ v),
    "matmul_of_stack": lambda A, B, C: P.broadcast(A, (3, 12, 10), (0,)) @ C,
    "network": lambda A, B, C: reduce_sum(sin(sin(A @ C) @ transpose(B) + 0.1), 1),
}

@pytest.mark.parametrize("rank", [1, 2, 3, 5])
@pytest.mark.parametrize("name", PROGRAMS)
def test_error_is_a_bound(name, rank):
    f = PROGRAMS[name]
    out, exact = lowrank(f, rank)(A, B, C), f(A, B, C)
    assert out.shape == np.shape(exact)
    if len(out.shape) == 2: assert out.rank <= rank
    error = np.linalg.norm(np.ravel(out.value - exact))
    assert error <= out.error * (1 + 1e-9) + 1e-12
    assert np.isfinite(out.error)
    # there is something to bound, and the bound is not ridiculous
    if rank == 1 and name != "min_all": assert error > 1e-3
    if rank == 5: assert out.error < 20

def test_approximation_of_one_matrix_is_the_best_one():
    """Eckart-Young. And then the bound is the error."""
    out = lowrank(lambda A: A, 3)(A)
    tail = 0.5 ** np.arange(3, 10)
    assert np.isclose(np.linalg.norm(out.value - A), np.linalg.norm(tail))
    assert np.isclose(out.error, np.linalg.norm(tail))

def test_error_gets_smaller():
    f = PROGRAMS["network"]
    errors = [lowrank(f, k)(A, B, C).error for k in range(1, 13)]
    assert all(a > b for a, b in zip(errors, errors[1:]))
    assert errors[-1] < 1e-10

def test_unknown_is_infinite():
    """if a comparison is too close to call, or a slope can be infinite"""
    assert lowrank(lambda A, B: where(greater(A, B), 1., 0.), 2)(A, B).error == np.inf
    assert lowrank(lambda A: 1. / A, 2)(A).error == np.inf
    # but an exact zero is still an exact zero
    assert lowrank(lambda A: 0. * (1. / (A - A + 1.)), 2)(A).error == 0.

def test_never_makes_the_full_matrix():
    """A full matrix here would be 80 GB."""
    n, rng = 100_000, np.random.default_rng(0)
    X, Y = (from_factors(rng.normal(size=(n, 3)), rng.normal(size=(n, 3)) / n) for _ in range(2))
    x = rng.normal(size=n)
    f = lambda X, Y, x: (2. * X @ Y + transpose(X) * x - Y) @ x
    out = lowrank(f, 20)(X, Y, x)
    def exact():
        (a, s, b), (c, t, d) = X.factors, Y.factors
        apply = lambda u, s, v, x: u @ (s * (v.T @ x))
        return 2 * apply(a, s, b, apply(c, t, d, x)) + apply(b, s, a, x * x) - apply(c, t, d, x)
    np.testing.assert_allclose(out.value, exact(), rtol=1e-6, atol=1e-9)
    assert out.error < 1e-8

def test_has_to_be_innermost():
    f = lambda C: reduce_sum(sin(C @ C))
    out, exact = lowrank(grad(f), 3)(C), grad(f)(C)
    assert out.rank == 3 and 1e-3 < np.linalg.norm(out.value - exact) <= out.error < np.inf
    for transform, x in [(grad, C), (vmap, np.stack([C, C]))]:
        with pytest.raises(TypeError, match="concrete"):
            transform(lambda C: lowrank(f, 3)(C).value)(x)

def test_result():
    out = lowrank(lambda A, B: {'a': A @ transpose(B), 'b': 1.}, 2)(A, B)
    assert isinstance(out['a'], Approx) and out['a'].rank == 2
    assert repr(out['a']).startswith("Approx(float64[12,12], rank 2, error <= ")
    assert out['b'].value == 1. and out['b'].error == 0.
    with pytest.raises(ValueError):
        lowrank(sin, 0)
