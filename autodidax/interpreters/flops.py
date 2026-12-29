"""
Count floating point operations. This only needs shapes, so it is an analysis of the
jaxpr: nothing is computed. (Every elementwise function counts as one, also exp.)
"""
from collections import Counter

import numpy as np

from autodidax.core.primitives import (
    add_p, mul_p, neg_p, div_p, pow_p, matmul_p, sin_p, cos_p, exp_p, log_p,
    reduce_sum_p, transpose_p, broadcast_p, greater_p, less_p, min_p, reduce_min_p, where_p)
from autodidax.utils.prog import Jaxpr

def size(aval) -> int: return int(np.prod(aval.shape))

# input types, output type -> number of operations
flop_rules = {}
for p in [add_p, mul_p, neg_p, div_p, pow_p, sin_p, cos_p, exp_p, log_p, greater_p, less_p, min_p]:
    flop_rules[p] = lambda *avals: size(avals[-1])
for p in [reduce_sum_p, reduce_min_p]:
    flop_rules[p] = lambda x, out: size(x) - size(out) if size(x) else 0
for p in [transpose_p, broadcast_p, where_p]:
    flop_rules[p] = lambda *avals: 0  # moves data around

def matmul_flops(x, y, out):
    n = x.shape[-1]
    return size(out) * (2 * n - 1) if n else 0  # n multiplications and n - 1 additions
flop_rules[matmul_p] = matmul_flops

def count_flops(jaxpr: Jaxpr) -> Counter:
    counts = Counter()
    for eqn in jaxpr.eqns:
        if 'jaxpr' in eqn.params:  # e.g. jit
            counts += count_flops(eqn.params['jaxpr'])
        else:
            avals = [x.aval for x in (*eqn.inputs, *eqn.out_binders)]
            counts[eqn.primitive.name] += flop_rules[eqn.primitive](*avals)
    return +counts  # drops zeros
