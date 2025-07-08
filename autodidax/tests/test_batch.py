import unittest
import numpy as np
from functools import partial

from typing import List

from autodidax.core.primitives import add_p, add
from autodidax.core.tracer import new_main
from autodidax.utils.prog import typecheck_jaxpr, eval_jaxpr
from autodidax.core.array import ConcreteArray, ShapedArray, get_aval, raise_to_shaped

from autodidax.tools.vmap import vmap
from autodidax.tools.eval import evalf
from autodidax.interpreters.batch import BatchTrace, BatchTracer, not_mapped, vmap_rules, binop_batching_rule

class TestBatch(unittest.TestCase):
    def test_batch_add(self):
        x = np.array([1., 2., 3.])
        y = np.array([4., 5., 6.])

        with new_main(BatchTrace) as main:
            trace = BatchTrace(main)
            x = BatchTracer(trace, x, 0)
            y = BatchTracer(trace, y, 0)
            (z,), (d,) = vmap_rules[add_p](1, [x, y], [0, 0])

        print(z.val)

    def test_batch_add_alone(self):
        x = np.array([1., 2., 3.])
        y = np.array([4., 5., 6.])

        (z,), (d,) = binop_batching_rule(add, 3, [x, y], [0, 0])
        print(z)
        
    def test_vmap(self):
        def add_one_to_a_scalar(scalar):
            print(scalar)
            assert np.ndim(scalar) == 0
            return 1 + scalar

        vector_in = np.arange(3.)
        vector_out = vmap(add_one_to_a_scalar, in_axes=(0,))(vector_in)

        print(vector_in)
        print(vector_out)

    def test_vmap_reduce_sum(self):
        def add_one_to_a_scalar(scalar):
            assert np.ndim(scalar) == 1
            print(scalar.shape)
            return np.sum(1 + scalar)

        vector_in = np.ones((3,3 ))
        vector_out = vmap(add_one_to_a_scalar, (0,))(vector_in)

        print(vector_in)
        print(vector_out)
