import numpy as np
import pytest

import autodidax.utils  # adds Jaxpr.__repr__
from autodidax.core.array import ShapedArray
from autodidax.core.primitives import Primitive, add_p, matmul_p, mul_p, neg, sin, sin_p
from autodidax.interpreters.eval import impl_rules
from autodidax.tools.jaxprog import make_jaxpr, make_jaxpr_v1
from autodidax.utils.prog import (
    Jaxpr, JaxprEqn, Lit, Var, abstract_eval_rules, eval_jaxpr, typecheck_jaxpr)

f64 = ShapedArray((), np.float64)

def prims(jaxpr): return [eqn.primitive for eqn in jaxpr.eqns]

# --- make_jaxpr

def test_records_the_program():
    jaxpr, consts, _ = make_jaxpr(lambda x, y: sin(x * y) + 1., f64, f64)
    assert prims(jaxpr) == [mul_p, sin_p, add_p]
    assert consts == []
    lit = jaxpr.eqns[-1].inputs[1]
    assert isinstance(lit, Lit) and lit.val == 1.
    assert eval_jaxpr(jaxpr, [2., 3.]) == [np.sin(6.) + 1.]

def test_constants_come_before_arguments():
    """Not symmetric in x and c, unlike x * c, so the order matters."""
    c = np.array([10., 20.])
    jaxpr, consts, _ = make_jaxpr(lambda x: x / c, ShapedArray((2,), np.float64))
    assert len(consts) == 1 and consts[0] is c
    x = np.array([1., 2.])
    np.testing.assert_allclose(eval_jaxpr(jaxpr, [*consts, x])[0], x / c)

def test_reused_constant_is_captured_once():
    c = np.array([10., 20.])
    jaxpr, consts, _ = make_jaxpr(lambda x: x * c + c, c)
    assert len(consts) == 1

def test_trace_is_not_cached():
    """A function can close over something that changes."""
    scale = [1.]
    f = lambda x: x * scale[0]
    assert eval_jaxpr(make_jaxpr(f, f64)[0], [5.]) == [5.]
    scale[0] = 2.
    assert eval_jaxpr(make_jaxpr(f, f64)[0], [5.]) == [10.]

def test_dynamic_trace_records_constant_operations():
    f = lambda x: x + sin(np.float64(1.))
    assert prims(make_jaxpr(f, f64)[0]) == [sin_p, add_p]
    assert prims(make_jaxpr_v1(f, f64)[0]) == [add_p]

def test_pytrees_and_example_values():
    f = lambda d: (d['b'], [neg(d['a'])])
    jaxpr, _, out_tree = make_jaxpr(f, {'a': 1., 'b': np.ones(3)})
    assert [v.aval.shape for v in jaxpr.in_binders] == [(), (3,)]
    assert jaxpr.outs[0] is jaxpr.in_binders[1]

def test_no_control_flow_on_traced_values():
    with pytest.raises(Exception, match="converted to bool"):
        make_jaxpr(lambda x: x if x > 0. else -x, f64)

# --- typecheck and eval

def test_typecheck_returns_the_type():
    jaxpr, _, _ = make_jaxpr(lambda x: x @ x > 0., ShapedArray((3, 3), np.float32))
    assert str(typecheck_jaxpr(jaxpr)) == "(float32[3,3]) -> (bool[3,3])"

def test_typecheck_rejects_ill_formed_programs():
    x, y, z = Var(f64), Var(f64), Var(f64)
    eqn = lambda i, o: JaxprEqn(sin_p, [i], {}, [o])
    typecheck_jaxpr(Jaxpr([x], [eqn(x, y), eqn(y, z)], [z]))
    wrong_type = Var(ShapedArray((2,), np.float64))
    for bad in [Jaxpr([x, x], [], [x]),                       # duplicate input
                Jaxpr([x], [eqn(x, y), eqn(y, y)], [y]),      # assigned twice
                Jaxpr([x], [eqn(y, z), eqn(x, y)], [z]),      # used before assignment
                Jaxpr([x], [], [y]),                          # unbound output
                Jaxpr([x], [eqn(x, wrong_type)], [x])]:       # wrong annotation
        with pytest.raises(TypeError):
            typecheck_jaxpr(bad)

@pytest.fixture
def two_outputs_p():
    p = Primitive("sin_and_cos")
    abstract_eval_rules[p] = lambda x: [x, x]
    impl_rules[p] = lambda x: [np.sin(x), np.cos(x)]
    yield p
    del abstract_eval_rules[p], impl_rules[p]

def test_primitive_with_two_outputs(two_outputs_p):
    x, s, c = Var(f64), Var(f64), Var(f64)
    jaxpr = Jaxpr([x], [JaxprEqn(two_outputs_p, [x], {}, [s, c])], [c, s])
    typecheck_jaxpr(jaxpr)
    assert eval_jaxpr(jaxpr, [1.]) == [np.cos(1.), np.sin(1.)]
    # but not if one of them is ignored
    with pytest.raises(TypeError):
        typecheck_jaxpr(Jaxpr([x], [JaxprEqn(two_outputs_p, [x], {}, [s])], [s]))

def test_eval_checks_the_number_of_arguments():
    jaxpr, _, _ = make_jaxpr(lambda x, y: x, f64, f64)
    with pytest.raises(TypeError):
        eval_jaxpr(jaxpr, [1.])

def test_jaxprs_compare_by_identity():
    a, b = (make_jaxpr(sin, f64)[0] for _ in range(2))
    assert a == a and a != b and len({a, b}) == 2

def test_print():
    jaxpr, _, _ = make_jaxpr(lambda x: (x @ x) * 2., ShapedArray((3, 3), np.float64))
    assert repr(jaxpr) == """\
{ lambda a:float64[3,3] .
  let b:float64[3,3] = matmul a a
      c:float64[3,3] = mul b 2.0
  in ( c ) }"""
    assert matmul_p in prims(jaxpr)
