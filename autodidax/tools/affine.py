from autodidax.core.tracer import new_main
from autodidax.core.utils import full_raise, unzip2
from autodidax.interpreters.affine import AffineTrace, Sources
from autodidax.utils.tree import tree_flatten, tree_unflatten, flatten_fun

def affine(f, radius=None, sources=1000):
    """
    Like `err`: returns (out, bounds), and the bounds contain the result of exact arithmetic. But
    these remember which input or operation an error came from, so that it can cancel.

    radius: how far off each number of the input can be. By default, it is just a rounding error.
    sources: how many sources of error to keep apart. It costs memory, for each number in the program.
    """
    def affine_f(*args):
        args_flat, in_tree = tree_flatten(args)
        f_flat, out_tree = flatten_fun(f, in_tree)
        with new_main(AffineTrace, Sources(sources)) as main:
            trace = AffineTrace(main)
            outs = [full_raise(trace, out) for out in f_flat(*(trace.input(x, radius) for x in args_flat))]
            primals, bounds = unzip2((t.primal, t.bounds) for t in outs)
        return tree_unflatten(out_tree(), primals), tree_unflatten(out_tree(), bounds)
    return affine_f
