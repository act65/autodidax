from autodidax.core.tracer import new_main
from autodidax.core.utils import full_raise, unzip2

from autodidax.utils.tree import tree_flatten, flatten_fun, tree_unflatten

from autodidax.interpreters.bounds import ErrTracer, ErrTrace, within

def err_flat_v1(f, primals, radius=None):
    with new_main(ErrTrace) as main:
        trace = ErrTrace(main)
        tracers_in = [ErrTracer(trace, x, None if radius is None else within(x, radius)) for x in primals]
        outs = f(*tracers_in)
        tracers_out = [full_raise(trace, out) for out in outs]
        primals_out, bounds_out = unzip2((t.primal, t.bounds) for t in tracers_out)
    return primals_out, bounds_out

def err_v1(f, x, radius=None):
    primals_flat, in_tree = tree_flatten(x)
    f, out_tree = flatten_fun(f, in_tree)
    x_out_flat, bounds_out_flat = err_flat_v1(f, primals_flat, radius)
    primals_out = tree_unflatten(out_tree(), x_out_flat)
    bounds_out = tree_unflatten(out_tree(), bounds_out_flat)
    return primals_out, bounds_out

def err(f, radius=None):
    """
    err(f)(*args) returns (out, bounds). `bounds` has the structure of `out`, with a
    (lower, upper) pair for each leaf that contains the result of exact arithmetic,
    given that the inputs and constants are themselves rounded to the nearest float. Or, with
    a `radius`, given that each number of the input is at most that far from the true one.
    """
    return lambda *args: err_v1(f, args, radius)
# TODO let the caller provide different bounds for each argument (to propagate confidence intervals)
