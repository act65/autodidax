import numpy as np

from autodidax.core.tracer import new_main
from autodidax.core.utils import full_raise, unzip2

from autodidax.utils.tree import tree_flatten, flatten_fun, tree_unflatten

from autodidax.interpreters.variance import VarTracer, VarTrace

def var_flat_v1(f, xs, vs):
    xs, vs = [np.asarray(x) for x in xs], [np.asarray(v) for v in vs]
    for x, v in zip(xs, vs):
        if x.shape != v.shape:
            raise TypeError(f"mean and variance shapes differ: {x.shape} and {v.shape}")
    input_vars = np.concatenate([v.ravel() for v in vs])
    n = len(input_vars)
    # the sensitivity of the inputs to themselves is the identity, in blocks
    jacs = np.split(np.eye(n), np.cumsum([x.size for x in xs])[:-1], axis=1)
    with new_main(VarTrace, input_vars) as main:
        trace = VarTrace(main)
        tracers_in = [VarTracer(trace, x, jac.reshape(n, *x.shape)) for x, jac in zip(xs, jacs)]
        outs = f(*tracers_in)
        tracers_out = [full_raise(trace, out) for out in outs]
        mean_out, jacs_out = unzip2((t.mean, t.jac) for t in tracers_out)
        var_out = [np.tensordot(input_vars, np.square(jac), 1) for jac in jacs_out]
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
    """
    var(f)(x, v) returns f(x) and the first order variance of f(X), where X has mean x and
    variance v. The elements of X are taken to be independent. x and v can be pytrees.
    """
    return lambda x, v: var_v1(f, (x,), (v,))
