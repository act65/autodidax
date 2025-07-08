import unittest
import numpy as np

from typing import List

from autodidax.core.primitives import add_p, mul, sin
from autodidax.utils.prog import typecheck_jaxpr, eval_jaxpr
from autodidax.core.array import ConcreteArray, ShapedArray, get_aval, raise_to_shaped

from autodidax.tools.jvp import jvp
from autodidax.tools.jaxprog import make_jaxpr, make_jaxpr_v1

from autodidax.utils.prog import Jaxpr, typecheck_jaxpr, Var, Atom, Lit, JaxprEqn, JaxprType, abstract_eval_rules

def binop_abstract_eval(x: ShapedArray, y: ShapedArray) -> List[ShapedArray]:
    return [ShapedArray(x.shape, x.dtype)]

abstract_eval_rules[add_p] = binop_abstract_eval

class TestJaxPR(unittest.TestCase):
    def test_eval_jaxpr(self):
        x = Lit(np.array(3.0))
        y = Lit(np.array(2.0))
        z = Var(ShapedArray((), np.float64))

        eqn = JaxprEqn(
            primitive=add_p,
            inputs=[x, y],
            params={},
            out_binders=[z]
        )

        pr = Jaxpr(
            in_binders=[Var(x.aval), Var(y.aval)],
            eqns=[eqn],
            outs=[z]
        )

        pr_type = typecheck_jaxpr(pr)
        print(pr_type)

        out = eval_jaxpr(pr, [x, y])
        print(out)

    def test_typecheck_jaxpr(self):
        """
        Should fail if a variable is bound twice.
        """
        pass


    def test_make_jaxpr(self):
        jaxpr, consts, _ = make_jaxpr(lambda: mul(2., 2.))
        print(jaxpr)
        y = eval_jaxpr(jaxpr, consts)
        print(list(y))

    def test_print_jaxpr(self):
        x = np.array([3.0], np.float32)
        # a = 3.3
        # b = 1.2
        a = np.array([3.3], np.float32)
        b = np.array([1.2], np.float32)

        def f(x):
            x = sin(x) + 4.3
            x = x + a
            return x * b
            # return x + b
        
        jaxpr, consts, _ = make_jaxpr(f, raise_to_shaped(x))

        print(jaxpr, consts)
        pr_type = typecheck_jaxpr(jaxpr)
        print(pr_type)
        y = eval_jaxpr(jaxpr, [x]+consts)
        print(y)

    

    """
    Mul doesnt work but add does. Why?
    """
    def test_jaxpr_mul(self):
        x = np.array([3.0], np.float32)

        def f(x):
            return x * 3.3
        
        jaxpr, consts, _ = make_jaxpr(f, raise_to_shaped(x))
        y = eval_jaxpr(jaxpr, [x]+consts)
        print(y)

    def test_jaxpr_add(self):
        x = np.array([3.0], np.float32)

        def f(x):
            return x + 3.3
        
        jaxpr, consts, _ = make_jaxpr(f, raise_to_shaped(x))
        y = eval_jaxpr(jaxpr, [x]+consts)
        print(y)


    ###
    def test_jaxpr_examine(self):
        def foo(x):
            return x + 1
        print("foo")
        print("=====")
        jaxpr, consts, _ = make_jaxpr(foo, raise_to_shaped(np.array(5)))
        examine_jaxpr(jaxpr)


def examine_jaxpr(jaxpr):
    # jaxpr = closed_jaxpr.jaxpr
    # print("invars:", jaxpr.invars)
    # print("outvars:", jaxpr.outvars) # Jaxpr itself doesn't have outvars directly like this
    # print("constvars:", jaxpr.constvars) # Jaxpr itself doesn't have constvars directly
    for eqn in jaxpr.eqns:
        print("equation:", eqn.inputs, eqn.primitive, eqn.out_binders, eqn.params) # Changed invars to inputs, outvars to out_binders
    print()
    print("jaxpr:", jaxpr)