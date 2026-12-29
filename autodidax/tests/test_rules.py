"""Every primitive, in every interpreter that is supposed to be complete."""
import itertools as it

import numpy as np
import pytest

from autodidax.core import primitives as P
from autodidax.core.array import ShapedArray, get_aval, raise_to_shaped
from autodidax.interpreters.batch import vmap_rules
from autodidax.interpreters.bounds import err_rules
from autodidax.interpreters.eval import impl_rules
from autodidax.interpreters.fgrad import jvp_rules
from autodidax.interpreters.tropical import tropical_impl_rules
from autodidax.tools.jaxprog import make_jaxpr, make_jaxpr_v1
from autodidax.tools.jvp import jvp
from autodidax.tools.vjp import vjp
from autodidax.tools.vmap import vmap
from autodidax.utils.prog import abstract_eval_rules, eval_jaxpr

from autodidax.tests.cases import CASES

PRIMITIVES = {x for x in vars(P).values() if isinstance(x, P.Primitive)}
all_cases = pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
smooth_cases = pytest.mark.parametrize("case", [c for c in CASES if c.differentiable], ids=lambda c: c.name)

def assert_same_type(actual, expected):
    actual, expected = (raise_to_shaped(get_aval(x)) for x in (actual, expected))
    assert actual == expected

# --- coverage

def test_every_primitive_has_a_case():
    assert {p for c in CASES for p in c.prims} == PRIMITIVES

@pytest.mark.parametrize("rules", [impl_rules, jvp_rules, vmap_rules, abstract_eval_rules,
                                   err_rules, tropical_impl_rules],
                         ids=["eval", "jvp", "vmap", "jaxpr", "bounds", "tropical"])
def test_every_primitive_has_a_rule(rules):
    assert PRIMITIVES - set(rules) == set()

# --- eval, against numpy

@all_cases
def test_eval(case):
    args = case.args()
    np.testing.assert_allclose(case.f(*args), case.np_f(*args), rtol=1e-14)

# --- jvp, against finite differences

def finite_difference(f, primals, tangents, eps=1e-6):
    shifted = lambda s: f(*(x + s * eps * t for x, t in zip(primals, tangents)))
    return (shifted(1) - shifted(-1)) / (2 * eps)

@smooth_cases
def test_jvp(case):
    primals, tangents = case.args(0), [np.asarray(t) for t in case.args(1)]
    y, y_dot = jvp(case.f, tuple(primals), tuple(tangents))
    np.testing.assert_allclose(y, case.np_f(*primals), rtol=1e-14)
    np.testing.assert_allclose(y_dot, finite_difference(case.np_f, primals, tangents), rtol=1e-6, atol=1e-8)
    assert_same_type(y_dot, y)

@smooth_cases
def test_second_order_jvp(case):
    """Rules that call numpy instead of primitives break as soon as a tracer is inside a tracer."""
    primals, tangents = tuple(case.args(0)), tuple(case.args(1))
    df = lambda *xs: jvp(case.f, xs, tangents)[1]
    _, d2f = jvp(df, primals, tangents)
    eps = 1e-4
    at = lambda s: case.np_f(*(x + s * eps * t for x, t in zip(primals, tangents)))
    np.testing.assert_allclose(d2f, (at(1) - 2 * at(0) + at(-1)) / eps**2, rtol=1e-5, atol=1e-6)

def dot(xs, ys): return sum(np.sum(x * y) for x, y in zip(xs, ys))

@smooth_cases
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_vjp_is_the_transpose_of_jvp(case, dtype):
    """<ct, J t> = <J^T ct, t>. (And test_jvp has checked J.)"""
    primals, tangents = tuple(case.args(0, dtype)), tuple(case.args(1, dtype))
    y, y_dot = jvp(case.f, primals, tangents)
    ct = np.random.default_rng(2).normal(size=np.shape(y)).astype(dtype)
    y2, f_vjp = vjp(case.f, *primals)
    np.testing.assert_array_equal(y, y2)
    cts = f_vjp(ct)
    for x, x_ct in zip(primals, cts): assert_same_type(x_ct, x)
    np.testing.assert_allclose(dot([ct], [y_dot]), dot(cts, tangents), rtol=1e-12 if dtype == np.float64 else 1e-4)

@pytest.mark.parametrize("case", [c for c in CASES if not c.differentiable], ids=lambda c: c.name)
def test_jvp_of_comparison_is_zero(case):
    primals, tangents = case.args(0), case.args(1)
    y, y_dot = jvp(case.f, tuple(primals), tuple(tangents))
    np.testing.assert_array_equal(y, case.np_f(*primals))
    assert np.shape(y_dot) == np.shape(y) and not np.any(y_dot)

# --- vmap, against a python loop, for all combinations of in_axes

@all_cases
@pytest.mark.parametrize("batch_size", [1, 3, 4])
def test_vmap(case, batch_size):
    examples = [case.args(seed) for seed in range(batch_size)]
    for in_axes in it.product(*([None, *range(len(s) + 1)] for s in case.shapes)):
        if all(ax is None for ax in in_axes): continue
        batched = [examples[0][i] if ax is None else np.stack([e[i] for e in examples], ax)
                   for i, ax in enumerate(in_axes)]
        expected = np.stack([
            case.np_f(*(examples[0 if ax is None else n][i] for i, ax in enumerate(in_axes)))
            for n in range(batch_size)])
        actual = vmap(case.f, in_axes)(*batched)
        np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-14, err_msg=f"{in_axes=}")

# --- jaxprs: the program computes the same thing, and its types are not lies

@all_cases
@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int32, bool])
@pytest.mark.parametrize("make", [make_jaxpr, make_jaxpr_v1])
def test_jaxpr(case, dtype, make):
    args = case.args(dtype=dtype)
    with np.errstate(all='ignore'):
        try:
            expected = case.f(*args)
        except (TypeError, ValueError):
            pytest.skip("numpy does not support this operation for this dtype")
        jaxpr, consts, _ = make(case.f, *args)
        out, = eval_jaxpr(jaxpr, [*consts, *args])
    np.testing.assert_array_equal(out, expected)
    assert_same_type(out, expected)
    assert jaxpr.outs[0].aval == raise_to_shaped(get_aval(expected))

@smooth_cases
def test_jaxpr_of_jvp(case):
    primals, tangents = tuple(case.args(0)), tuple(case.args(1))
    f = lambda primals, tangents: jvp(case.f, primals, tangents)
    jaxpr, consts, _ = make_jaxpr(f, primals, tangents)
    y, y_dot = eval_jaxpr(jaxpr, [*consts, *primals, *tangents])
    np.testing.assert_allclose(y, case.np_f(*primals), rtol=1e-14)
    np.testing.assert_allclose(y_dot, finite_difference(case.np_f, primals, tangents), rtol=1e-6, atol=1e-8)

# --- type errors are found while tracing

f64 = lambda *shape: ShapedArray(shape, np.float64)

@pytest.mark.parametrize("f, avals", [
    (P.add, (f64(3), f64(2))),
    (P.greater, (f64(3), f64(2))),
    (P.matmul, (f64(2, 3), f64(2, 3))),
    (P.matmul, (f64(), f64(3))),
])
def test_jaxpr_shape_errors(f, avals):
    with pytest.raises(TypeError):
        make_jaxpr(f, *avals)

@pytest.mark.parametrize("f", [
    lambda x: P.reduce_sum(x, 2),
    lambda x: P.reduce_sum(x, (0, -2)),
    lambda x: P.transpose(x, (0, 0)),
    lambda x: P.broadcast(x, (4, 2, 3), ()),
])
def test_invalid_axes(f):
    with pytest.raises(ValueError):
        f(np.ones((2, 3)))
