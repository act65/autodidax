import numpy as np
from typing import NamedTuple
from autodidax.core.utils import find_top_trace, full_lower, full_raise

class Primitive(NamedTuple):
    name: str

add_p = Primitive("add")
mul_p = Primitive("mul")
neg_p = Primitive("neg")
sin_p = Primitive("sin")
cos_p = Primitive("cos")
reduce_sum_p = Primitive("reduce_sum")
greater_p = Primitive("greater")
less_p = Primitive("less")
transpose_p = Primitive("transpose")
broadcast_p = Primitive("broadcast")

div_p = Primitive("div")
pow_p = Primitive("pow")
matmul_p = Primitive("matmul")

def div(x, y): return bind1(div_p, x, y)
def pow(x, y): return bind1(pow_p, x, y)
def matmul(x, y): return bind1(matmul_p, x, y)

def add(x, y): return bind1(add_p, x, y)
def mul(x, y): return bind1(mul_p, x, y)
def neg(x): return bind1(neg_p, x)
def sin(x): return bind1(sin_p, x)
def cos(x): return bind1(cos_p, x)
def greater(x, y): return bind1(greater_p, x, y)
def less(x, y): return bind1(less_p, x, y)
def transpose(x, perm): return bind1(transpose_p, x, perm=perm)
def broadcast(x, shape, axes): return bind1(broadcast_p, x, shape=shape, axes=axes)
from autodidax.core.array import get_aval

def reduce_sum(x, axis=None):
    # If x is a tracer, we should get its aval to determine ndim.
    # However, the actual np.sum will be applied to the primal data in the JVP rule.
    # This definition is mostly for setting up the bind call.
    # The JVP rule `reduce_sum_jvp` handles the actual computation on primals.
    # For `np.ndim`, it's safer to use aval if x could be a tracer.
    aval = get_aval(x) # get_aval handles tracers and concrete values
    if axis is None:
        axis = tuple(range(aval.ndim))
    if isinstance(axis, int):
        axis = (axis,)
    return bind1(reduce_sum_p, x, axis=axis)

def bind1(prim, *args, **params):
    # unwrap from lists
    # all of the above primitives return a single output of interest
    out, = bind(prim, *args, **params)
    return out

def bind(prim, *args, **params):
    """
    This is the main entry point for the JAX interpreter.
    Note, this finds the top trace of the args (not of the trace_stack).
    """
    top_trace = find_top_trace(args)
    tracers = [full_raise(top_trace, arg) for arg in args]
    outs = top_trace.process_primitive(prim, tracers, params)
    return [full_lower(out) for out in outs]
