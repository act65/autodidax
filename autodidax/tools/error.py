# from autodidax.core.primitives import new_main
from autodidax.core.tracer import new_main
from autodidax.core.array import get_aval
from autodidax.core.utils import full_raise, unzip2

from autodidax.utils.tree import tree_flatten, flatten_fun, tree_unflatten

from autodidax.interpreters.bounds import ErrTracer, ErrTrace

def err_flat_v1(f, primals):
    with new_main(ErrTrace) as main:
        trace = ErrTrace(main)
        tracers_in = [ErrTracer(trace, x) for x in primals]
        outs = f(*tracers_in)
        tracers_out = [full_raise(trace, out) for out in outs]
        primals_out, bounds_out = unzip2((t.primal, t.bounds) for t in tracers_out)
    return primals_out, bounds_out

def err_v1(f, x):
    primals_flat, in_tree = tree_flatten(x)
    f, out_tree = flatten_fun(f, in_tree)
    x_out_flat, bounds_out_flat = err_flat_v1(f, primals_flat)
    primals_out = tree_unflatten(out_tree(), x_out_flat)
    bounds_out = tree_unflatten(out_tree(), bounds_out_flat)
    return x_out_flat, bounds_out_flat

def err(f):
    return lambda x: err_v1(f, (x,))

# def err_flat_v2(f, primals):
#     with new_main(ErrTrace) as main:
#         trace = ErrTrace(main)
#         # tracers_in = [ErrTracer(trace, x, b) for x, b in zip(primals, bounds)]
#         tracers_in = [ErrTracer(trace, x) for x in primals]
#         outs = f(*tracers_in)
#         tracers_out = [full_raise(trace, out) for out in outs]
#         primals_out, bounds_out = unzip2((t.primal, t.bounds) for t in tracers_out)
#     return primals_out, bounds_out

# def err_v2(f):
#     """
#     """
#     def batched_f(*args, **kwargs):
#         # can provide lower and upper bounds for each argument
#         # (for propagation of confidence intervals)
        
#         args_flat, in_tree = tree_flatten(args)
#         f_flat, out_tree = flatten_fun(f, in_tree)
#         outs_primals_flat = err_flat_v2(f_flat, args_flat)
#         return tree_unflatten(out_tree(), outs_primals_flat)
#     return batched_f