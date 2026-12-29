import numpy as np
from operator import index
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
exp_p = Primitive("exp")
log_p = Primitive("log")
min_p = Primitive("min")
reduce_min_p = Primitive("reduce_min")
where_p = Primitive("where")

def div(x, y): return bind1(div_p, *match_scalar_dtypes(x, y))
def pow(x, y): return bind1(pow_p, *match_scalar_dtypes(x, y))
def matmul(x, y): return bind1(matmul_p, x, y)

def add(x, y): return bind1(add_p, *match_scalar_dtypes(x, y))
def mul(x, y): return bind1(mul_p, *match_scalar_dtypes(x, y))
def neg(x): return bind1(neg_p, x)
def sin(x): return bind1(sin_p, x)
def cos(x): return bind1(cos_p, x)
def exp(x): return bind1(exp_p, x)
def log(x): return bind1(log_p, x)
def greater(x, y): return bind1(greater_p, *match_scalar_dtypes(x, y))
def less(x, y): return bind1(less_p, *match_scalar_dtypes(x, y))
def minimum(x, y): return bind1(min_p, *match_scalar_dtypes(x, y))
def where(cond, x, y): return bind1(where_p, cond, *match_scalar_dtypes(x, y))

def transpose(x, perm=None):
    ndim = get_aval(x).ndim
    if perm is None:
        perm = reversed(range(ndim))
    return bind1(transpose_p, x, perm=normalize_axes(perm, ndim))

def broadcast(x, shape, axes):
    """Insert new dimensions at positions `axes` of the output, then broadcast to `shape`."""
    shape = tuple(map(index, shape))
    axes = normalize_axes(axes, len(shape))
    if get_aval(x).ndim + len(axes) != len(shape):
        raise ValueError(f"inserting axes {axes} into {get_aval(x).shape} does not give {shape}")
    return bind1(broadcast_p, x, shape=shape, axes=axes)

from autodidax.core.array import get_aval

def normalize_axes(axes, ndim):
    """Interpreter rules do arithmetic on axes, so they must never see a negative one."""
    axes = tuple(index(ax) for ax in axes)
    if not all(-ndim <= ax < ndim for ax in axes):
        raise ValueError(f"axes {axes} out of bounds for {ndim} dimensions")
    axes = tuple(ax % ndim for ax in axes)
    if len(set(axes)) != len(axes):
        raise ValueError(f"repeated axis in {axes}")
    return axes

python_scalars = (bool, int, float)

def match_scalar_dtypes(x, y):
    """
    Give a python scalar the dtype numpy would use for it next to the other operand.
    (np.float32 array * 2.0 is float32.) Done before `bind` so that every
    interpreter sees the same dtypes that plain numpy evaluation would produce.
    """
    if type(x) in python_scalars and type(y) not in python_scalars:
        x = np.asarray(x, np.result_type(get_aval(y).dtype, x))
    elif type(y) in python_scalars and type(x) not in python_scalars:
        y = np.asarray(y, np.result_type(get_aval(x).dtype, y))
    return x, y

def reduction_axes(x, axis):
    ndim = get_aval(x).ndim
    if axis is None:
        axis = range(ndim)
    elif not isinstance(axis, (tuple, list)):
        axis = (axis,)
    return normalize_axes(axis, ndim)

def reduce_sum(x, axis=None): return bind1(reduce_sum_p, x, axis=reduction_axes(x, axis))
def reduce_min(x, axis=None): return bind1(reduce_min_p, x, axis=reduction_axes(x, axis))

# --- not primitives, but made from them

def expand_dims(x, axes):
    """Insert size 1 dimensions at positions `axes` of the output."""
    if not axes: return x
    shape = list(get_aval(x).shape)
    for ax in sorted(axes):
        shape.insert(ax, 1)
    return broadcast(x, shape, axes)

def matmul_operands(x, y):
    """
    For interpreters with their own idea of + and *.
    Returns (a, b, axes) such that x @ y = reduce_sum(a * b, axes).
    """
    x_ndim, y_ndim = get_aval(x).ndim, get_aval(y).ndim
    if x_ndim == 0 or y_ndim == 0:
        raise ValueError("matmul does not accept scalars")
    if x_ndim == 1: x = expand_dims(x, (0,))
    if y_ndim == 1: y = expand_dims(y, (1,))
    x_shape, y_shape = get_aval(x).shape, get_aval(y).shape
    if x_shape[-1] != y_shape[-2]:
        raise ValueError(f"matmul of incompatible shapes {x_shape} and {y_shape}")
    a = expand_dims(x, (len(x_shape),))      # (..., i, k, 1)
    b = expand_dims(y, (len(y_shape) - 2,))  # (..., 1, k, j)
    ndim = max(len(x_shape), len(y_shape)) + 1
    # vectors have an extra i or j, of size 1
    axes = (ndim - 2,) + (ndim - 3,) * (x_ndim == 1) + (ndim - 1,) * (y_ndim == 1)
    return a, b, axes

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
