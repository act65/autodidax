import numpy as np
from functools import partial
from typing import Optional

from autodidax.core.array import ShapedArray, get_aval
from autodidax.core.primitives import (
    transpose, broadcast, reduce_sum, 
    add, mul, neg, sin, cos, greater, less, div, pow, matmul, exp, log,
    minimum, reduce_min, where, expand_dims,
    cos_p, sin_p, neg_p, mul_p, add_p, reduce_sum_p, greater_p, less_p,
    div_p, pow_p, matmul_p, exp_p, log_p, transpose_p, broadcast_p,
    min_p, reduce_min_p, where_p
)
from autodidax.core.tracer import Tracer, Trace
from autodidax.core.utils import full_lower, unzip2

not_mapped = None
BatchAxis = Optional[int]

class BatchTracer(Tracer):
    def __init__(self, trace, val, batch_dim: BatchAxis):
        self._trace = trace
        self.val = val
        self.batch_dim = batch_dim

    @property
    def aval(self):
        if self.batch_dim is not_mapped:
            return get_aval(self.val)
        else:
            return mapped_aval(self.batch_dim, get_aval(self.val))

    def full_lower(self):
        if self.batch_dim is not_mapped:
            return full_lower(self.val)
        else:
            return self

class BatchTrace(Trace):
    pure = lift = lambda self, val: BatchTracer(self, val, not_mapped)

    def process_primitive(self, primitive, tracers, params):
        vals_in, bdims_in = unzip2((t.val, t.batch_dim) for t in tracers)
        vmap_rule = vmap_rules[primitive]
        val_outs, bdim_outs = vmap_rule(self.axis_size, vals_in, bdims_in, **params)
        return [BatchTracer(self, x, bd) for x, bd in zip(val_outs, bdim_outs)]

    @property
    def axis_size(self):
        return self.main.global_data

vmap_rules = {}

def batch_dims_first(axis_size, vals_in, dims_in):
    """
    Move batch dims to the front, and pad with size 1 dims so that the per-example
    dims broadcast against each other and never against the batch dim.
    e.g. per-example shapes (3,) and () are (N, 3) and (N, 1), not (N, 3) and (N,).
    """
    ndims = [np.ndim(x) - (d is not not_mapped) for x, d in zip(vals_in, dims_in)]
    out = []
    for x, d, ndim in zip(vals_in, dims_in, ndims):
        if d is not not_mapped:
            x = move_batch_axis(axis_size, d, 0, x)
            x = expand_dims(x, tuple(range(1, 1 + max(ndims) - ndim)))
        out.append(x)
    return out

def binop_batching_rule(op, axis_size, vals_in, dims_in):
    return [op(*batch_dims_first(axis_size, vals_in, dims_in))], [0]
vmap_rules[add_p] = partial(binop_batching_rule, add)
vmap_rules[mul_p] = partial(binop_batching_rule, mul)
vmap_rules[div_p] = partial(binop_batching_rule, div)
vmap_rules[pow_p] = partial(binop_batching_rule, pow)
vmap_rules[greater_p] = partial(binop_batching_rule, greater)
vmap_rules[less_p] = partial(binop_batching_rule, less)
vmap_rules[min_p] = partial(binop_batching_rule, minimum)
vmap_rules[where_p] = partial(binop_batching_rule, where)  # a "ternop", but the same

def matmul_batching_rule(axis_size, vals_in, dims_in):
    (x, y), (x_bdim, y_bdim) = vals_in, dims_in
    x_mapped, y_mapped = x_bdim is not not_mapped, y_bdim is not not_mapped
    # np.matmul treats 1d arguments specially, and a batched vector is not 1d.
    # So do vectors as matrices, and sum out the extra (size 1) dim afterwards.
    if x_mapped: x = move_batch_axis(axis_size, x_bdim, 0, x)
    if y_mapped: y = move_batch_axis(axis_size, y_bdim, 0, y)
    x_is_vec = np.ndim(x) - x_mapped == 1
    y_is_vec = np.ndim(y) - y_mapped == 1
    if x_is_vec: x = expand_dims(x, (np.ndim(x) - 1,))
    if y_is_vec: y = expand_dims(y, (np.ndim(y),))
    bdims = [0 if m else not_mapped for m in (x_mapped, y_mapped)]
    out = matmul(*batch_dims_first(axis_size, (x, y), bdims))
    ndim = np.ndim(out)
    axes = (ndim - 2,) * x_is_vec + (ndim - 1,) * y_is_vec
    return [reduce_sum(out, axes) if axes else out], [0]
vmap_rules[matmul_p] = matmul_batching_rule

def vectorized_unop_batching_rule(op, axis_size, vals_in, dims_in):
    (x,), (x_bdim,) = vals_in, dims_in
    return [op(x)], [x_bdim]
vmap_rules[sin_p] = partial(vectorized_unop_batching_rule, sin)
vmap_rules[cos_p] = partial(vectorized_unop_batching_rule, cos)
vmap_rules[neg_p] = partial(vectorized_unop_batching_rule, neg)
vmap_rules[exp_p] = partial(vectorized_unop_batching_rule, exp)
vmap_rules[log_p] = partial(vectorized_unop_batching_rule, log)

def reduce_batching_rule(op, axis_size, vals_in, dims_in, *, axis):
    (x,), (x_bdim,) = vals_in, dims_in
    # if batch dim = 0 then add 1 to each axis
    # if batch dim = 1 then add 1 to each axis that is greater than 1
    # ...
    new_axis = tuple(ax + (x_bdim <= ax) for ax in axis)
    # if the bdim is more than the axes summed over, then shift bdim
    out_bdim = x_bdim - sum(ax < x_bdim for ax in axis)
    return [op(x, new_axis)], [out_bdim]
vmap_rules[reduce_sum_p] = partial(reduce_batching_rule, reduce_sum)
vmap_rules[reduce_min_p] = partial(reduce_batching_rule, reduce_min)

def transpose_batching_rule(axis_size, vals_in, dims_in, *, perm):
    (x,), (x_bdim,) = vals_in, dims_in
    x = move_batch_axis(axis_size, x_bdim, 0, x)
    return [transpose(x, (0, *(p + 1 for p in perm)))], [0]
vmap_rules[transpose_p] = transpose_batching_rule

def broadcast_batching_rule(axis_size, vals_in, dims_in, *, shape, axes):
    (x,), (x_bdim,) = vals_in, dims_in
    x = move_batch_axis(axis_size, x_bdim, 0, x)
    return [broadcast(x, (axis_size, *shape), tuple(ax + 1 for ax in axes))], [0]
vmap_rules[broadcast_p] = broadcast_batching_rule

def mapped_aval(batch_dim, aval):
    shape = list(aval.shape)
    del shape[batch_dim]
    return ShapedArray(tuple(shape), aval.dtype)

def move_batch_axis(axis_size, src, dst, x):
    if src is not_mapped:
        target_shape = list(np.shape(x))
        target_shape.insert(dst, axis_size)
        return broadcast(x, target_shape, [dst])
    elif src == dst:
        return x
    else:
        return moveaxis(x, src, dst)

def moveaxis(x, src: int, dst: int):
    perm = [i for i in range(np.ndim(x)) if i != src]
    perm.insert(dst, src)
    return transpose(x, perm)
