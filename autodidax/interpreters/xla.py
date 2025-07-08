# from jax._src.lib import xla_client as xc
from jax._src import xla_bridge as xb
from jax._src.lib import xla_client as xc
import sys # for exiting
print("--- dir(jax._src.lib.xla_client) ---")
print(dir(xc))
print("--- end dir(jax._src.lib.xla_client) ---")
# sys.exit(0) # Keep this commented for now, let collection fail if it still does.

# xe and xops are removed, assuming ops are methods on XlaBuilder (c)
# or come from jax.lax for higher-level ops.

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
    out = c.Tuple(outs) # Changed xops.Tuple(c, outs) to c.Tuple(outs)
    compiled = xb.get_backend(None).compile(
        xc._xla.mlir.xla_computation_to_mlir_module(c.build(out)))
    return partial(execute_compiled, compiled, [v.aval for v in jaxpr.outs])

def _xla_consts(c: xc.XlaBuilder, consts: List[Any]) -> List[xc.XlaOp]: # Changed xe.XlaBuilder to xc.XlaBuilder, xe.XlaOp to xc.XlaOp
    unique_consts = {id(cnst): cnst for cnst in consts}
    xla_consts = {
        id_: c.ConstantLiteral(cnst) for id_, cnst in unique_consts.items()} # Changed xops.ConstantLiteral(c, cnst) to c.ConstantLiteral(cnst)
    return [xla_consts[id(cnst)] for cnst in consts]

def _xla_params(c: xc.XlaBuilder, avals_in: List[ShapedArray]) -> List[xc.XlaOp]: # Changed xe.XlaBuilder to xc.XlaBuilder, xe.XlaOp to xc.XlaOp
    return [c.Parameter(i, _xla_shape(a)) for i, a in enumerate(avals_in)] # Changed xops.Parameter(c, i, shape) to c.Parameter(i, shape)

def _xla_shape(aval: ShapedArray) -> xc.Shape: # Changed xe.Shape to xc.Shape
    return xc.Shape.array_shape(xc.dtype_to_etype(aval.dtype), aval.shape)

def jit(f):
    def f_jitted(*args):
        avals_in = [raise_to_shaped(get_aval(x)) for x in args]
        jaxpr, consts, out_tree = make_jaxpr(f, *avals_in)
        outs = bind(xla_call_p, *consts, *args, jaxpr=jaxpr, num_consts=len(consts))
        return tree_unflatten(out_tree, outs)
    return f_jitted

def jaxpr_subcomp(c: xc.XlaBuilder, jaxpr: Jaxpr, args: List[xc.XlaOp] # Changed xe.XlaBuilder to xc.XlaBuilder, xe.XlaOp to xc.XlaOp
                  ) -> xc.XlaOp: # Changed xe.XlaOp to xc.XlaOp
    env: Dict[Var, xc.XlaOp] = {} # Changed xe.XlaOp to xc.XlaOp

    def read(x: Atom) -> xc.XlaOp: # Changed xe.XlaOp to xc.XlaOp
        return env[x] if type(x) is Var else c.Constant(np.asarray(x.val)) # Changed xops.Constant(c, ...) to c.Constant(...)

    def write(v: Var, val: xc.XlaOp) -> None: # Changed xe.XlaOp to xc.XlaOp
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

# New direct_translation that calls methods on the builder instance
def direct_translation_builder(method_name: str, c: xc.XlaBuilder, in_avals: List[ShapedArray], in_vals: List[xc.XlaOp]):
    del in_avals # in_avals might be needed for type checking or specific op dispatch later
    method = getattr(c, method_name)
    return [method(*in_vals)]

xla_translations[add_p] = partial(direct_translation_builder, 'Add')
xla_translations[mul_p] = partial(direct_translation_builder, 'Mul')
xla_translations[neg_p] = partial(direct_translation_builder, 'Neg')
xla_translations[sin_p] = partial(direct_translation_builder, 'Sin')
xla_translations[cos_p] = partial(direct_translation_builder, 'Cos')
xla_translations[greater_p] = partial(direct_translation_builder, 'Gt') # Or Greater
xla_translations[less_p] = partial(direct_translation_builder, 'Lt')    # Or Less

def reduce_sum_translation(c: xc.XlaBuilder, in_avals: List[ShapedArray], in_vals: List[xc.XlaOp], *, axis):
    (x_aval,), (x,) = in_avals, in_vals
    # zero = xops.ConstantLiteral(c, np.array(0, x_aval.dtype)) # Old
    zero = c.ConstantLiteral(np.array(0, x_aval.dtype)) # New

    # The reduction function itself needs to be built using the builder 'subc'
    # subc = xc.XlaBuilder('add') # This creates a new builder for the subcomputation
    # shape = _xla_shape(ShapedArray((), x_aval.dtype))
    # param0 = subc.Parameter(0, shape)
    # param1 = subc.Parameter(1, shape)
    # subc.Add(param0, param1)
    # add_computation = subc.build()
    # This part needs careful review of how to build reduction computations.
    # For now, I'll assume a simpler path if available, or this will error.
    # The original xops.Add(xops.Parameter(...)) suggests the ops were composable.
    # If c.Add returns an XlaOp, then subc.Add should be used.

    # Let's replicate the structure of creating a subcomputation for reduce.
    # This is a common pattern in XLA.
    sub_builder = xc.XlaBuilder(f"{c.name()}_reduce_sum_sub")
    # Define parameters for the subcomputation (reducer)
    # These shapes are scalar, matching the elements being reduced.
    param_shape = _xla_shape(ShapedArray(tuple(), dtype=x_aval.dtype))
    p0 = sub_builder.Parameter(0, param_shape)
    p1 = sub_builder.Parameter(1, param_shape)
    # Define the operation for the subcomputation
    sub_builder.Add(p0, p1)
    add_computation = sub_builder.build()

    # return [xops.Reduce(c, [x], [zero], subc.build(), axis)] # Old
    return [c.Reduce([x], [zero], add_computation, axis)] # New, assuming c.Reduce exists
xla_translations[reduce_sum_p] = reduce_sum_translation

def broadcast_translation(c: xc.XlaBuilder, in_avals: List[ShapedArray], in_vals: List[xc.XlaOp], *, shape, axes):
    x, = in_vals
    dims_complement = [i for i in range(len(shape)) if i not in axes]
    # return [xops.BroadcastInDim(x, shape, dims_complement)] # Old
    return [c.BroadcastInDim(x, shape, dims_complement)] # New, assuming c.BroadcastInDim exists
xla_translations[broadcast_p] = broadcast_translation