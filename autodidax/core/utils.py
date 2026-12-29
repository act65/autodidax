import numpy as np
import operator as op
from typing import Any

from autodidax.core.tracer import Tracer, Trace
import autodidax.core.tracer as at

def unzip2(pairs):
    lst1, lst2 = [], []
    for x1, x2 in pairs:
        lst1.append(x1)
        lst2.append(x2)
    return lst1, lst2

jax_types = {bool, int, float,
    np.bool_, np.int32, np.int64, np.float32, np.float64, np.ndarray,
    np.float16, np.int8, np.int16,
    np.uint8, np.uint16, np.uint32, np.uint64
}

def find_top_trace(xs) -> Trace:
    # note. if x is not a tracer (ie for the eval interpreter) 
    # then this defaults to the main trace. top_main=trace_stack[0]
    top_main = max((x._trace.main for x in xs if isinstance(x, Tracer)),
                    default=at.trace_stack[0], key=op.attrgetter('level'))
    if at.dynamic_trace and at.dynamic_trace.level > top_main.level:
        top_main = at.dynamic_trace
    return top_main.trace_type(top_main)

def full_lower(val: Any):
    if isinstance(val, Tracer):
        return val.full_lower()
    else:
        return val

def full_raise(trace: Trace, val: Any) -> Tracer:
    if not isinstance(val, Tracer):
        if type(val) not in jax_types:
            raise TypeError(f"{type(val)} is not a valid autodidax type")
        return trace.pure(val)
    level = trace.main.level
    if val._trace.main is trace.main:
        return val
    elif val._trace.main.level < level:
        return trace.lift(val)
    elif val._trace.main.level > level:
        raise Exception(f"Can't lift level {val._trace.main.level} to {level}.")
    else:  # val._trace.level == level
        raise Exception(f"Different traces at same level: {val._trace}, {trace}.")


def matmul_operands(x, y):
    """
    For interpreters with their own idea of + and *: x @ y is `sum_k a * b` over axis -2,
    followed by dropping the axes in `squeeze` (which are there if x or y is a vector).
    """
    if x.ndim == 0 or y.ndim == 0:
        raise ValueError("matmul does not accept scalars")
    squeeze = (-2,) * (x.ndim == 1) + (-1,) * (y.ndim == 1)
    if x.ndim == 1: x = x[None, :]
    if y.ndim == 1: y = y[:, None]
    if x.shape[-1] != y.shape[-2]:
        raise ValueError(f"matmul of incompatible shapes {x.shape} and {y.shape}")
    return x[..., :, :, None], y[..., None, :, :], squeeze
