# from jax._src.lib import xla_client as xc
from jax._src import xla_bridge as xb
from jax._src.lib import xla_client as xc

xe = xc._xla
xops = xc._xla.ops

import numpy as np
from functools import partial, lru_cache
from typing import Any, Dict, List, Tuple

from autodidax.utils.prog import Jaxpr, typecheck_jaxpr, Var, Atom
from autodidax.core.primitives import (
    reduce_sum_p, add_p, mul_p, neg_p, sin_p, cos_p, greater_p, less_p, broadcast_p,
    bind, Primitive)
from autodidax.core.array import ShapedArray, raise_to_shaped, get_aval
from autodidax.utils.tree import tree_unflatten
from autodidax.tools.jaxprog import make_jaxpr

from autodidax.interpreters.eval import impl_rules

xla_call_p = Primitive('xla_call')

class IDHashable:
    val: Any

    def __init__(self, val):
        self.val = val

    def __hash__(self) -> int:
        return id(self.val)

    def __eq__(self, other):
        return type(other) is IDHashable and id(self.val) == id(other.val)

def xla_call_impl(*args, jaxpr: Jaxpr, num_consts: int):
    consts, args = args[:num_consts], args[num_consts:]
    hashable_consts = tuple(map(IDHashable, consts))
    execute = xla_callable(IDHashable(jaxpr), hashable_consts)
    return execute(*args)
impl_rules[xla_call_p] = xla_call_impl

@lru_cache()
def xla_callable(hashable_jaxpr: IDHashable,
                    hashable_consts: Tuple[IDHashable, ...]):
    jaxpr: Jaxpr = hashable_jaxpr.val
    typecheck_jaxpr(jaxpr)
    consts = [x.val for x in hashable_consts]
    in_avals = [v.aval for v in jaxpr.in_binders[len(consts):]]
    c = xc.XlaBuilder('xla_call')
    xla_consts = _xla_consts(c, consts)
    xla_params = _xla_params(c, in_avals)
    outs = jaxpr_subcomp(c, jaxpr, xla_consts + xla_params)
    out = xops.Tuple(c, outs)
    compiled = xb.get_backend(None).compile(
        xc._xla.mlir.xla_computation_to_mlir_module(c.build(out)))
    return partial(execute_compiled, compiled, [v.aval for v in jaxpr.outs])

def _xla_consts(c: xe.XlaBuilder, consts: List[Any]) -> List[xe.XlaOp]:
    unique_consts = {id(cnst): cnst for cnst in consts}
    xla_consts = {
        id_: xops.ConstantLiteral(c, cnst) for id_, cnst in unique_consts.items()}
    return [xla_consts[id(cnst)] for cnst in consts]

def _xla_params(c: xe.XlaBuilder, avals_in: List[ShapedArray]) -> List[xe.XlaOp]:
    return [xops.Parameter(c, i, _xla_shape(a)) for i, a in enumerate(avals_in)]

def _xla_shape(aval: ShapedArray) -> xe.Shape:
    return xc.Shape.array_shape(xc.dtype_to_etype(aval.dtype), aval.shape)

def jit(f):
    def f_jitted(*args):
        avals_in = [raise_to_shaped(get_aval(x)) for x in args]
        jaxpr, consts, out_tree = make_jaxpr(f, *avals_in)
        outs = bind(xla_call_p, *consts, *args, jaxpr=jaxpr, num_consts=len(consts))
        return tree_unflatten(out_tree, outs)
    return f_jitted

def jaxpr_subcomp(c: xe.XlaBuilder, jaxpr: Jaxpr, args: List[xe.XlaOp]
                  ) -> xe.XlaOp:
    env: Dict[Var, xe.XlaOp] = {}

    def read(x: Atom) -> xe.XlaOp:
        return env[x] if type(x) is Var else xops.Constant(c, np.asarray(x.val))

    def write(v: Var, val: xe.XlaOp) -> None:
        env[v] = val

    map(write, jaxpr.in_binders, args)
    for eqn in jaxpr.eqns:
        in_avals = [x.aval for x in eqn.inputs]
        in_vals = map(read, eqn.inputs)
        rule = xla_translations[eqn.primitive]
        out_vals = rule(c, in_avals, in_vals, **eqn.params)
        map(write, eqn.out_binders, out_vals)
    return map(read, jaxpr.outs)

def execute_compiled(compiled, out_avals, *args):
    input_bufs = [input_handlers[type(x)](x) for x in args]
    out_bufs = compiled.execute(input_bufs)
    return [handle_result(aval, buf) for aval, buf in zip(out_avals, out_bufs)]

default_input_handler = xb.get_backend(None).buffer_from_pyval
input_handlers = {ty: default_input_handler for ty in
                  [bool, int, float, np.ndarray, np.float64, np.float32]}

def handle_result(aval: ShapedArray, buf):
    del aval  # Unused for now
    return np.asarray(buf)

xla_translations = {}

def direct_translation(op, c, in_avals, in_vals):
    del c, in_avals
    return [op(*in_vals)]

xla_translations[add_p] = partial(direct_translation, xops.Add)
xla_translations[mul_p] = partial(direct_translation, xops.Mul)
xla_translations[neg_p] = partial(direct_translation, xops.Neg)
xla_translations[sin_p] = partial(direct_translation, xops.Sin)
xla_translations[cos_p] = partial(direct_translation, xops.Cos)
xla_translations[greater_p] = partial(direct_translation, xops.Gt)
xla_translations[less_p] = partial(direct_translation, xops.Lt)

def reduce_sum_translation(c, in_avals, in_vals, *, axis):
    (x_aval,), (x,) = in_avals, in_vals
    zero = xops.ConstantLiteral(c, np.array(0, x_aval.dtype))
    subc = xc.XlaBuilder('add')
    shape = _xla_shape(ShapedArray((), x_aval.dtype))
    xops.Add(xops.Parameter(subc, 0, shape), xops.Parameter(subc, 1, shape))
    return [xops.Reduce(c, [x], [zero], subc.build(), axis)]
xla_translations[reduce_sum_p] = reduce_sum_translation

def broadcast_translation(c, in_avals, in_vals, *, shape, axes):
    x, = in_vals
    dims_complement = [i for i in range(len(shape)) if i not in axes]
    return [xops.BroadcastInDim(x, shape, dims_complement)]
xla_translations[broadcast_p] = broadcast_translation