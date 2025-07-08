# from autodidax.core.primitives import new_main
from autodidax.core.tracer import new_main
from autodidax.core.array import get_aval
from autodidax.core.utils import full_raise, unzip2

from autodidax.utils.tree import tree_flatten, flatten_fun, tree_unflatten

from autodidax.interpreters.variance import VarTracer, VarTrace

def var_flat_v1(f, xs, vs):
    with new_main(VarTrace) as main:
        trace = VarTrace(main)
        tracers_in = [VarTracer(trace, mean, var) for mean, var in zip(xs, vs)]
        outs = f(*tracers_in)
        tracers_out = [full_raise(trace, out) for out in outs]
        mean_out, var_out = unzip2((t.mean, t.var) for t in tracers_out)
    return mean_out, var_out

def var_v1(f, xs, vs):
    x_flat, in_tree = tree_flatten(xs)
    v_flat, in_tree2 = tree_flatten(vs)
    if in_tree != in_tree2: raise TypeError
    f, out_tree = flatten_fun(f, in_tree)
    x_out_flat, var_out_flat = var_flat_v1(f, x_flat, v_flat)
    x_out = tree_unflatten(out_tree(), x_out_flat)
    var_out = tree_unflatten(out_tree(), var_out_flat)
    return x_out, var_out

def var(f):
    return lambda x, v: var_v1(f, (x,), (v,))
