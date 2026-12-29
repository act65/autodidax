import numpy as np
from functools import partial
from typing import Any, Dict, List, Tuple, Sequence

from autodidax.core.tracer import Trace, Tracer
from autodidax.core.array import ShapedArray, get_aval, raise_to_shaped
from autodidax.utils.prog import Var, JaxprEqn, Jaxpr, typecheck_jaxpr, Lit, abstract_eval_rules
from autodidax.core.utils import jax_types, unzip2
from autodidax.core.primitives import (
    add_p, mul_p, neg_p, sin_p, cos_p, greater_p, less_p, reduce_sum_p, broadcast_p,
    div_p, pow_p, matmul_p, exp_p, log_p, transpose_p,
    min_p, reduce_min_p, where_p
)

def split_list(lst: List[Any], n: int) -> Tuple[List[Any], List[Any]]:
    assert 0 <= n <= len(lst)
    return lst[:n], lst[n:]

def partition_list(bs: List[bool], l: List[Any]) -> Tuple[List[Any], List[Any]]:
    assert len(bs) == len(l)
    lists = lst1, lst2 = [], []
    for b, x in zip(bs, l):
        lists[b].append(x)
    return lst1, lst2

class JaxprTracer(Tracer):
    __slots__ = ['aval']
    aval: ShapedArray

    def __init__(self, trace, aval):
        self._trace = trace
        self.aval = aval

class JaxprTrace(Trace):
    def new_arg(self, aval: ShapedArray) -> JaxprTracer:
        aval = raise_to_shaped(aval)
        tracer = self.builder.new_tracer(self, aval)
        self.builder.tracer_to_var[id(tracer)] = Var(aval)
        return tracer

    def get_or_make_const_tracer(self, val: Any) -> JaxprTracer:
        tracer = self.builder.const_tracers.get(id(val))
        if tracer is None:
            tracer = self.builder.new_tracer(self, raise_to_shaped(get_aval(val)))
            self.builder.add_const(tracer, val)
        return tracer
    pure = lift = get_or_make_const_tracer

    def process_primitive(self, primitive, tracers, params):
        avals_in = [t.aval for t in tracers]
        avals_out = abstract_eval_rules[primitive](*avals_in, **params)
        out_tracers = [self.builder.new_tracer(self, a) for a in avals_out]
        inputs = [self.builder.getvar(t) for t in tracers]
        outvars = [self.builder.add_var(t) for t in out_tracers]
        self.builder.add_eqn(JaxprEqn(primitive, inputs, params, outvars))
        return out_tracers

    @property
    def builder(self):
        return self.main.global_data

class JaxprBuilder:
    eqns: List[JaxprEqn]
    tracer_to_var: Dict[int, Var]
    const_tracers: Dict[int, JaxprTracer]
    constvals: Dict[Var, Any]
    tracers: List[JaxprTracer]

    def __init__(self):
        self.eqns = []
        self.tracer_to_var = {}
        self.const_tracers = {}
        self.constvals = {}
        self.tracers = []

    def new_tracer(self, trace: JaxprTrace, aval: ShapedArray) -> JaxprTracer:
        tracer = JaxprTracer(trace, aval)
        self.tracers.append(tracer)
        return tracer

    def add_eqn(self, eqn: JaxprEqn) -> None:
        self.eqns.append(eqn)

    def add_var(self, tracer: JaxprTracer) -> Var:
        assert id(tracer) not in self.tracer_to_var
        var = self.tracer_to_var[id(tracer)] = Var(tracer.aval)
        return var

    def getvar(self, tracer: JaxprTracer) -> Var:
        var = self.tracer_to_var.get(id(tracer))
        assert var is not None
        return var

    def add_const(self, tracer: JaxprTracer, val: Any) -> Var:
        var = self.add_var(tracer)
        self.const_tracers[id(val)] = tracer
        self.constvals[var] = val
        return var

    def build(self, in_tracers: List[JaxprTracer], out_tracers: List[JaxprTracer]
                ) -> Tuple[Jaxpr, List[Any]]:
        constvars, constvals = unzip2(self.constvals.items())
        t2v = lambda t: self.tracer_to_var[id(t)]
        in_binders = constvars + [t2v(t) for t in in_tracers]
        out_vars = [t2v(t) for t in out_tracers]
        jaxpr = Jaxpr(in_binders, self.eqns, out_vars)
        typecheck_jaxpr(jaxpr)
        jaxpr, constvals = _inline_literals(jaxpr, constvals)
        return jaxpr, constvals

def _inline_literals(jaxpr: Jaxpr, consts: List[Any]) -> Tuple[Jaxpr, List[Any]]:
    const_binders, other_binders = split_list(jaxpr.in_binders, len(consts))
    scalars = [type(x) in jax_types and not get_aval(x).shape for x in consts]
    new_const_binders, lit_binders = partition_list(scalars, const_binders)
    new_consts, lit_vals = partition_list(scalars, consts)
    literals = dict(zip(lit_binders, map(Lit, lit_vals)))
    new_eqns = [JaxprEqn(eqn.primitive, [literals.get(x, x) for x in eqn.inputs],
                        eqn.params, eqn.out_binders) for eqn in jaxpr.eqns]
    new_outs = [literals.get(x, x) for x in jaxpr.outs]
    new_jaxpr = Jaxpr(new_const_binders + other_binders, new_eqns, new_outs)
    typecheck_jaxpr(new_jaxpr)
    return new_jaxpr, new_consts

def result_dtype(ufunc, *avals: ShapedArray) -> np.dtype:
    # ask numpy, e.g. sin of an int is a float, and int / int is a float
    return ufunc(*(np.ones((), a.dtype) for a in avals)).dtype

def broadcast_shapes(*shapes) -> Tuple[int, ...]:
    try:
        return np.broadcast_shapes(*shapes)
    except ValueError:
        raise TypeError(f"shapes {shapes} are not broadcast compatible") from None

def binop_abstract_eval(ufunc, x: ShapedArray, y: ShapedArray) -> List[ShapedArray]:
    if not isinstance(x, ShapedArray) or not isinstance(y, ShapedArray):
        raise TypeError
    return [ShapedArray(broadcast_shapes(x.shape, y.shape), result_dtype(ufunc, x, y))]

for p, ufunc in [(add_p, np.add), (mul_p, np.multiply), (div_p, np.divide),
                 (pow_p, np.power), (min_p, np.minimum), (greater_p, np.greater), (less_p, np.less)]:
    abstract_eval_rules[p] = partial(binop_abstract_eval, ufunc)

def vectorized_unop_abstract_eval(ufunc, x: ShapedArray) -> List[ShapedArray]:
    return [ShapedArray(x.shape, result_dtype(ufunc, x))]

for p, ufunc in [(neg_p, np.negative), (sin_p, np.sin), (cos_p, np.cos),
                 (exp_p, np.exp), (log_p, np.log)]:
    abstract_eval_rules[p] = partial(vectorized_unop_abstract_eval, ufunc)

def matmul_abstract_eval(x: ShapedArray, y: ShapedArray) -> List[ShapedArray]:
    if not x.shape or not y.shape:
        raise TypeError("matmul does not accept scalars")
    if x.shape[-1] != y.shape[-2 if y.ndim > 1 else 0]:
        raise TypeError(f"matmul of incompatible shapes {x.shape} and {y.shape}")
    shape = (broadcast_shapes(x.shape[:-2], y.shape[:-2])
             + x.shape[-2:-1]                       # empty if x is a vector
             + (y.shape[-1:] if y.ndim > 1 else ()))
    return [ShapedArray(shape, np.promote_types(x.dtype, y.dtype))]
abstract_eval_rules[matmul_p] = matmul_abstract_eval

def reduce_sum_abstract_eval(x: ShapedArray, *, axis: Tuple[int, ...]
                             ) -> List[ShapedArray]:
    new_shape = tuple(d for i, d in enumerate(x.shape) if i not in axis)
    return [ShapedArray(new_shape, np.int64 if x.dtype == bool else x.dtype)]
abstract_eval_rules[reduce_sum_p] = reduce_sum_abstract_eval

abstract_eval_rules[reduce_min_p] = lambda x, *, axis: [
    ShapedArray(tuple(d for i, d in enumerate(x.shape) if i not in axis), x.dtype)]

def where_abstract_eval(cond: ShapedArray, x: ShapedArray, y: ShapedArray) -> List[ShapedArray]:
    return [ShapedArray(broadcast_shapes(cond.shape, x.shape, y.shape),
                        np.promote_types(x.dtype, y.dtype))]
abstract_eval_rules[where_p] = where_abstract_eval

def transpose_abstract_eval(x: ShapedArray, *, perm: Sequence[int]) -> List[ShapedArray]:
    if sorted(perm) != list(range(x.ndim)):
        raise TypeError(f"{perm} is not a permutation of the axes of {x}")
    return [ShapedArray(tuple(x.shape[i] for i in perm), x.dtype)]
abstract_eval_rules[transpose_p] = transpose_abstract_eval

def broadcast_abstract_eval(x: ShapedArray, *, shape: Sequence[int],
                            axes: Sequence[int]) -> List[ShapedArray]:
    expanded = list(x.shape)
    for ax in sorted(axes):
        expanded.insert(ax, 1)
    if (len(expanded) != len(shape)
            or broadcast_shapes(tuple(expanded), tuple(shape)) != tuple(shape)):
        raise TypeError(f"can't broadcast {x.shape} to {shape} with new axes {axes}")
    return [ShapedArray(tuple(shape), x.dtype)]
abstract_eval_rules[broadcast_p] = broadcast_abstract_eval
