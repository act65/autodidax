"""
Example uses of every primitive, shared by the tests of all interpreters.

A new primitive needs a case here, and then gets tested in eval, jvp, vmap, make_jaxpr
and jit. (test_rules.py fails if there is no case.)

Fixtures are chosen such that likely bugs change the answer:
- the dims are not all distinct from the batch size that is used for vmap (3), since
  confusing the two is an error for distinct sizes, but silently wrong for equal ones.
- operands have different ranks, so broadcasting matters
- transposes are not their own inverse
"""
from typing import Callable, NamedTuple, Tuple

import numpy as np

from autodidax.core import primitives as P

class Case(NamedTuple):
    name: str
    prims: Tuple[P.Primitive, ...]
    f: Callable                      # using autodidax primitives
    np_f: Callable                   # the same function in plain numpy
    shapes: Tuple[Tuple[int, ...], ...]
    positive: bool = False           # are inputs restricted to x > 0?
    differentiable: bool = True

    def args(self, seed=0, dtype=np.float64):
        rng = np.random.default_rng(seed)
        if self.positive:
            return [rng.uniform(0.5, 2., s).astype(dtype) for s in self.shapes]
        # the sign is random and magnitudes are bounded away from 0, for div
        return [(rng.choice([-1., 1.], s) * rng.uniform(0.5, 2., s)).astype(dtype)
                for s in self.shapes]

CASES = [
    Case("add", (P.add_p,), P.add, np.add, ((3, 2), (3, 2))),
    Case("add_ranks", (P.add_p,), P.add, np.add, ((3,), (3, 3))),
    Case("add_scalar", (P.add_p,), P.add, np.add, ((3,), ())),
    Case("add_const", (P.add_p,), lambda x: P.add(1.5, x), lambda x: 1.5 + x, ((3, 2),)),
    Case("mul", (P.mul_p,), P.mul, np.multiply, ((2, 3), (2, 3))),
    Case("mul_ranks", (P.mul_p,), P.mul, np.multiply, ((3, 3), (3,))),
    Case("mul_ones", (P.mul_p,), P.mul, np.multiply, ((3, 1), (1, 3))),
    Case("div", (P.div_p,), P.div, np.divide, ((3,), (3,))),
    Case("div_ranks", (P.div_p,), P.div, np.divide, ((), (3, 2))),
    Case("pow", (P.pow_p,), P.pow, np.power, ((3,), (3, 3)), positive=True),
    Case("pow_square", (P.pow_p,), lambda x: P.pow(x, 2), np.square, ((3,),)),
    Case("pow_cube", (P.pow_p,), lambda x: P.pow(x, 3.), lambda x: x * x * x, ((3,),)),
    Case("pow_inverse", (P.pow_p,), lambda x: P.pow(x, -1.), np.reciprocal, ((3,),)),
    Case("pow_base", (P.pow_p,), lambda x: P.pow(2., x), np.exp2, ((3,),)),
    Case("neg", (P.neg_p,), P.neg, np.negative, ((2, 3),)),
    Case("sin", (P.sin_p,), P.sin, np.sin, ((2, 3),)),
    Case("cos", (P.cos_p,), P.cos, np.cos, ((),)),
    Case("exp", (P.exp_p,), P.exp, np.exp, ((3,),)),
    Case("log", (P.log_p,), P.log, np.log, ((3,),), positive=True),
    Case("sum_all", (P.reduce_sum_p,), P.reduce_sum, np.sum, ((2, 3),)),
    Case("sum_first", (P.reduce_sum_p,), lambda x: P.reduce_sum(x, 0),
         lambda x: np.sum(x, 0), ((3, 2, 3),)),
    Case("sum_last", (P.reduce_sum_p,), lambda x: P.reduce_sum(x, -1),
         lambda x: np.sum(x, -1), ((3, 2, 3),)),
    Case("sum_outer", (P.reduce_sum_p,), lambda x: P.reduce_sum(x, (0, 2)),
         lambda x: np.sum(x, (0, 2)), ((3, 2, 3),)),
    Case("transpose", (P.transpose_p,), P.transpose, np.transpose, ((3, 2),)),
    Case("transpose_perm", (P.transpose_p,), lambda x: P.transpose(x, (1, 2, 0)),
         lambda x: np.transpose(x, (1, 2, 0)), ((3, 2, 3),)),
    Case("broadcast", (P.broadcast_p,), lambda x: P.broadcast(x, (3, 2, 3), (0, 2)),
         lambda x: np.stack([np.stack([x] * 3, -1)] * 3), ((2,),)),
    Case("broadcast_ones", (P.broadcast_p,), lambda x: P.broadcast(x, (2, 3), (0,)),
         lambda x: np.full((2, 3), x[0]), ((1,),)),
    Case("matmul", (P.matmul_p,), P.matmul, np.matmul, ((2, 3), (3, 4))),
    Case("matmul_square", (P.matmul_p,), P.matmul, np.matmul, ((3, 3), (3, 3))),
    Case("matvec", (P.matmul_p,), P.matmul, np.matmul, ((3, 3), (3,))),
    Case("vecmat", (P.matmul_p,), P.matmul, np.matmul, ((3,), (3, 3))),
    Case("vecvec", (P.matmul_p,), P.matmul, np.matmul, ((3,), (3,))),
    Case("matmul_ranks", (P.matmul_p,), P.matmul, np.matmul, ((3, 3, 2), (2, 4))),
    Case("matvec_ranks", (P.matmul_p,), P.matmul, np.matmul, ((3, 3, 2), (2,))),
    Case("min", (P.min_p,), P.minimum, np.minimum, ((3,), (3, 3))),
    Case("min_const", (P.min_p,), lambda x: P.minimum(x, 0.), lambda x: np.minimum(x, 0.), ((3, 2),)),
    Case("reduce_min", (P.reduce_min_p,), P.reduce_min, np.min, ((2, 3),)),
    Case("reduce_min_axis", (P.reduce_min_p,), lambda x: P.reduce_min(x, (0, -1)),
         lambda x: np.min(x, (0, 2)), ((3, 2, 3),)),
    Case("where", (P.where_p,), lambda c, x, y: P.where(P.greater(c, 0.), x, y),
         lambda c, x, y: np.where(c > 0, x, y), ((3,), (3, 3), ())),
    Case("where_const", (P.where_p,), lambda c, x: P.where(P.greater(c, 0.), x, 2.),
         lambda c, x: np.where(c > 0, x, 2.), ((3, 1), (3,))),
    Case("greater", (P.greater_p,), P.greater, np.greater, ((3,), (3, 3)), differentiable=False),
    Case("less", (P.less_p,), P.less, np.less, ((3, 2), ()), differentiable=False),
    Case("greater_const", (P.greater_p,), lambda x: P.greater(x, 0.),
         lambda x: x > 0, ((3,),), differentiable=False),
]
