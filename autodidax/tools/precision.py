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
            outs = [np.asarray(full_raise(trace, out).val)[()] for out in outs]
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
        inputs = dict(zip(jaxpr.in_binders, [*consts, *tree_flatten(args)[0]]))
        n = len(consts)
        keep = lambda x: x

        def run(round_inputs, round_constants, rounding, env=None, start=0):
            """from operation number `start`, given the results of the ones before that"""
            if env is None:
                env = {v: (round_constants if i < n else round_inputs)(x) for i, (v, x) in enumerate(inputs.items())}
            env = dict(env)
            read = lambda x: round_constants(x.val) if isinstance(x, Lit) else env[x]
            for i, eqn in enumerate(jaxpr.eqns[start:], start):
                env[eqn.out_binders[0]] = rounded(eqn.primitive, list(map(read, eqn.inputs)), eqn.params, rounding(i))
            return env, list(map(read, jaxpr.outs))

        r = format.round
        exact_env, exact = run(keep, keep, lambda i: keep)
        rounded_env, _ = run(r, r, lambda i: r)
        def error(result):
            with np.errstate(invalid='ignore'):
                errors = [np.max(np.abs(np.subtract(a, b, dtype=float)), initial=0.) for a, b in zip(result[1], exact)]
            total = float(np.max(errors, initial=0.))
            return np.inf if np.isnan(total) else total

        out = [Blame("inputs", (), error(run(r, keep, lambda i: keep)), error(run(keep, r, lambda i: r))),
               Blame("constants", (), error(run(keep, r, lambda i: keep)), error(run(r, keep, lambda i: r)))]
        for j, eqn in enumerate(jaxpr.eqns):
            alone = run(keep, keep, lambda i: r if i == j else keep, exact_env, j)
            without = run(r, r, lambda i: keep if i == j else r, rounded_env, j)
            out.append(Blame(eqn.primitive.name, eqn.out_binders[0].aval.shape, error(alone), error(without)))
        return out
    return blame_f
