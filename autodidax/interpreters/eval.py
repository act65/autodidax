import numpy as np
from autodidax.core.tracer import Trace
from autodidax.core.primitives import (
    add_p, mul_p, neg_p, sin_p, cos_p, reduce_sum_p, 
    greater_p, less_p, transpose_p, broadcast_p, pow_p,
	div_p, matmul_p, exp_p, log_p,
	min_p, reduce_min_p, where_p
)

"""
Because the impl_rules apply to ConcreteArrays, we don't need to use tracers (??)
"""

class EvalTrace(Trace):
	pure = lift = lambda self, x: x  # no boxing in Tracers needed

	def process_primitive(self, primitive, tracers, params):
		return impl_rules[primitive](*tracers, **params)
        
impl_rules = {}

impl_rules[add_p] = lambda x, y: [np.add(x, y)]
impl_rules[mul_p] = lambda x, y: [np.multiply(x, y)]
impl_rules[neg_p] = lambda x: [np.negative(x)]
impl_rules[sin_p] = lambda x: [np.sin(x)]
impl_rules[cos_p] = lambda x: [np.cos(x)]

def reduce_sum_impl(x, *, axis):
	# keep the dtype (np.sum would widen int32 to int64). bools are counted.
	dtype = np.asarray(x).dtype
	return [np.sum(x, axis, dtype=np.int64 if dtype == bool else dtype)]

impl_rules[reduce_sum_p] = reduce_sum_impl
impl_rules[greater_p] = lambda x, y: [np.greater(x, y)]
impl_rules[less_p] = lambda x, y: [np.less(x, y)]
impl_rules[transpose_p] = lambda x, *, perm: [np.transpose(x, perm)]

def broadcast_impl(x, *, shape, axes):
	for axis in sorted(axes):
		x = np.expand_dims(x, axis)
	return [np.broadcast_to(x, shape)]

impl_rules[broadcast_p] = broadcast_impl

impl_rules[div_p] = lambda x, y: [np.divide(x, y)]
impl_rules[pow_p] = lambda x, y: [np.power(x, y)]
impl_rules[matmul_p] = lambda x, y: [np.matmul(x, y)]
impl_rules[exp_p] = lambda x: [np.exp(x)]
impl_rules[log_p] = lambda x: [np.log(x)]
impl_rules[min_p] = lambda x, y: [np.minimum(x, y)]
impl_rules[reduce_min_p] = lambda x, *, axis: [np.min(x, axis)]
impl_rules[where_p] = lambda cond, x, y: [np.where(cond, x, y)]
