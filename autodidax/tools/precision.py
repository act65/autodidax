from typing import List, NamedTuple, Tuple

import numpy as np

from autodidax.core.tracer import new_main
from autodidax.core.utils import full_raise
from autodidax.interpreters.precision import (
    BFLOAT16, FLOAT8, FLOAT8_E4M3, FLOAT16, FLOAT32, Format, RoundedTrace, rounded)
from autodidax.tools.jaxprog import make_jaxpr
from autodidax.utils.prog import Lit
from autodidax.utils.tree import tree_flatten, tree_unflatten, flatten_fun

def low_precision(f, format: Format):
    """Evaluate `f` as if all floats have this format. The result is still an array of float64."""
    def low_precision_f(*args):
        args_flat, in_tree = tree_flatten(args)
        f_flat, out_tree = flatten_fun(f, in_tree)
        with new_main(RoundedTrace, format.round) as main:
            trace = RoundedTrace(main)
            outs = f_flat(*(trace.pure(x) for x in args_flat))
            outs = [full_raise(trace, out).val for out in outs]
        return tree_unflatten(out_tree(), outs)
    return low_precision_f

class Blame(NamedTuple):
    operation: str       # the name of a primitive, or "inputs" or "constants"
    shape: Tuple[int, ...]
    alone: float         # the error of the output if only this is rounded
    without: float       # the error of the output if everything but this is rounded

def blame(f, format: Format):
    """
    Which operation ruins the answer? blame(f, format)(*args) returns a `Blame` for the inputs, the
    constants, and then for each operation of make_jaxpr(f)(*args), in order. Errors are the
    largest absolute difference with float64, over all outputs.
    """
    def blame_f(*args) -> List[Blame]:
        jaxpr, consts, _ = make_jaxpr(f, *args)
        flat = tree_flatten(args)[0]

        def run(is_rounded):
            keep = lambda x: x
            rounding = lambda i: format.round if is_rounded(i) else keep
            values = [*map(rounding(1), consts), *map(rounding(0), flat)]
            env = dict(zip(jaxpr.in_binders, values))
            read = lambda x: rounding(1)(x.val) if isinstance(x, Lit) else env[x]
            for i, eqn in enumerate(jaxpr.eqns, 2):
                env[eqn.out_binders[0]] = rounded(eqn.primitive, list(map(read, eqn.inputs)), eqn.params, rounding(i))
            return list(map(read, jaxpr.outs))

        exact = run(lambda i: False)
        def error(outs):
            with np.errstate(invalid='ignore'):
                errors = [np.max(np.abs(np.subtract(a, b, dtype=float)), initial=0.) for a, b in zip(outs, exact)]
            total = float(np.max(errors, initial=0.))
            return np.inf if np.isnan(total) else total

        shape_of = lambda i: () if i < 2 else jaxpr.eqns[i - 2].out_binders[0].aval.shape
        name = lambda i: ("inputs", "constants")[i] if i < 2 else jaxpr.eqns[i - 2].primitive.name
        return [Blame(name(i), shape_of(i), error(run(lambda j: j == i)), error(run(lambda j: j != i)))
                for i in range(len(jaxpr.eqns) + 2)]
    return blame_f
