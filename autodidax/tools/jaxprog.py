from typing import List, Tuple, Any, Callable

from autodidax.core.array import ShapedArray, get_aval
from autodidax.core.utils import full_raise
from autodidax.core.tracer import new_main, new_dynamic
from autodidax.interpreters.jaxprs import JaxprBuilder, JaxprTrace
from autodidax.utils.tree import tree_flatten, flatten_fun, PyTreeDef
from autodidax.utils.prog import Jaxpr

# NOTE. These are not cached. `f` can close over values that change between calls,
# and a cache keyed on `f` would return the stale program.
# (`jit` does cache, and so does assume that `f` is pure.)

def _as_aval(x) -> ShapedArray:
    return x if isinstance(x, ShapedArray) else get_aval(x)

def make_jaxpr_v1(f, *avals_in):
    """Without a dynamic trace: only operations that depend on an input are recorded."""
    avals_in, in_tree = tree_flatten(avals_in)
    f, out_tree = flatten_fun(f, in_tree)

    builder = JaxprBuilder()
    with new_main(JaxprTrace, builder) as main:
        trace = JaxprTrace(main)
        tracers_in = [trace.new_arg(_as_aval(aval)) for aval in avals_in]
        outs = f(*tracers_in)
        tracers_out = [full_raise(trace, out) for out in outs]
        jaxpr, consts = builder.build(tracers_in, tracers_out)
    return jaxpr, consts, out_tree()

def make_jaxpr(f: Callable, *avals_in: ShapedArray,
                ) -> Tuple[Jaxpr, List[Any], PyTreeDef]:
    """
    Trace `f` into a jaxpr. `avals_in` are pytrees of ShapedArrays or example values.

    Returns (jaxpr, consts, out_tree). Array constants that `f` closes over become the
    *first* inputs of the jaxpr: call `eval_jaxpr(jaxpr, [*consts, *flat_args])`.
    """
    avals_in, in_tree = tree_flatten(avals_in)
    f, out_tree = flatten_fun(f, in_tree)

    builder = JaxprBuilder()
    with new_main(JaxprTrace, global_data=builder) as main:
        with new_dynamic(main):
            trace = JaxprTrace(main)
            tracers_in = [trace.new_arg(_as_aval(aval)) for aval in avals_in]
            outs = f(*tracers_in)
            tracers_out = [full_raise(trace, out) for out in outs]
            jaxpr, consts = builder.build(tracers_in, tracers_out)
    return jaxpr, consts, out_tree()
