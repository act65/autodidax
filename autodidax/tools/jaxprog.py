from functools import lru_cache
from typing import List, Tuple, Any, Dict, Callable
import itertools as it

from autodidax.core.utils import full_raise
from autodidax.core.tracer import new_main, new_dynamic
from autodidax.core.primitives import Primitive
from autodidax.core.array import ShapedArray
from autodidax.interpreters.jaxprs import JaxprBuilder, JaxprTrace
from autodidax.utils.tree import tree_flatten, flatten_fun, PyTreeDef
from autodidax.utils.prog import Var, Jaxpr, JaxprEqn

import autodidax.core.tracer as at

@lru_cache()
def make_jaxpr_v1(f, *avals_in):
    avals_in, in_tree = tree_flatten(avals_in)
    f, out_tree = flatten_fun(f, in_tree)

    builder = JaxprBuilder()
    with new_main(JaxprTrace, builder) as main:
        trace = JaxprTrace(main)
        tracers_in = [trace.new_arg(aval) for aval in avals_in]
        outs = f(*tracers_in)
        tracers_out = [full_raise(trace, out) for out in outs]
        jaxpr, consts = builder.build(tracers_in, tracers_out)
    return jaxpr, consts, out_tree()

@lru_cache()
def make_jaxpr(f: Callable, *avals_in: ShapedArray,
                ) -> Tuple[Jaxpr, List[Any], PyTreeDef]:
    avals_in, in_tree = tree_flatten(avals_in)
    f, out_tree = flatten_fun(f, in_tree)


    builder = JaxprBuilder()
    with new_main(JaxprTrace, global_data=builder) as main:
        with new_dynamic(main):
            trace = JaxprTrace(main)
            tracers_in = [trace.new_arg(aval) for aval in avals_in]
            outs = f(*tracers_in)
            tracers_out = [full_raise(trace, out) for out in outs]
            jaxpr, consts = builder.build(tracers_in, tracers_out)
    return jaxpr, consts, out_tree()