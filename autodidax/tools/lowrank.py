import numpy as np

from autodidax.core.tracer import new_main
from autodidax.core.utils import full_raise
from autodidax.interpreters.lowrank import (
    Approx, LowRankTrace, LowRankTracer, compress, compress_product)
from autodidax.utils.tree import tree_flatten, tree_unflatten, flatten_fun

def lowrank(f, rank):
    """
    Evaluate `f` with every matrix replaced by an approximation of at most this rank.

    Returns an `Approx` for each output, with a `.value` and an `.error`, that is a bound on
    the Frobenius norm of f(*args) - value. (inf if there is no bound.) Arguments can be arrays,
    or an `Approx`, such as the output of `from_factors`.
    """
    if rank < 1: raise ValueError("the rank needs to be at least 1")
    def lowrank_f(*args):
        args_flat, in_tree = tree_flatten(args)
        f_flat, out_tree = flatten_fun(f, in_tree)
        with new_main(LowRankTrace, rank) as main:
            trace = LowRankTrace(main)
            approx = [x if isinstance(x, Approx) else compress(x, rank) for x in args_flat]
            outs = f_flat(*(LowRankTracer(trace, x) for x in approx))
            outs = [full_raise(trace, out).approx for out in outs]
        return tree_unflatten(out_tree(), outs)
    return lowrank_f

def from_factors(a, b) -> Approx:
    """The matrix a @ b.T, for thin a and b, without computing it."""
    return compress_product(np.asarray(a), np.asarray(b), min(a.shape + b.shape), 0.)
