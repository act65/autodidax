import numpy as np

from autodidax.core.array import get_aval
from autodidax.core.primitives import transpose
from autodidax.core.tracer import new_main
from autodidax.core.utils import full_raise, unzip2
from autodidax.utils.tree import tree_flatten, tree_unflatten, flatten_fun

from autodidax.interpreters.fgrad import JVPTrace, JVPTracer, zeros_like
from autodidax.tools.vmap import vmap

def jvp_flat(f, primals, tangents):
    with new_main(JVPTrace) as main:
        trace = JVPTrace(main)
        tracers_in = [JVPTracer(trace, x, t) for x, t in zip(primals, tangents)]
        outs = f(*tracers_in)
        tracers_out = [full_raise(trace, out) for out in outs]
        primals_out, tangents_out = unzip2((t.primal, t.tangent) for t in tracers_out)
    return primals_out, tangents_out

def jvp(f, primals, tangents):
    primals_flat, in_tree = tree_flatten(primals)
    tangents_flat, in_tree2 = tree_flatten(tangents)
    if in_tree != in_tree2: raise TypeError
    for x, t in zip(primals_flat, tangents_flat):
        if get_aval(x).shape != get_aval(t).shape:
            raise TypeError(f"primal and tangent shapes differ: "
                            f"{get_aval(x).shape} and {get_aval(t).shape}")
    f, out_tree = flatten_fun(f, in_tree)
    primals_out_flat, tangents_out_flat = jvp_flat(f, primals_flat, tangents_flat)
    primals_out = tree_unflatten(out_tree(), primals_out_flat)
    tangents_out = tree_unflatten(out_tree(), tangents_out_flat)
    return primals_out, tangents_out

def basis_like(x):
    """basis[i, j, ...] is one-hot, with the shape of x and a 1 at [i, j, ...]"""
    aval = get_aval(x)
    dtype = aval.dtype if np.issubdtype(aval.dtype, np.floating) else np.float64
    return np.eye(int(np.prod(aval.shape)), dtype=dtype).reshape(aval.shape + aval.shape)

def jacfwd(f):
    """
    The Jacobian of an array valued `f`, with shape (*out, *in). A jvp per input element.
    If the input is a pytree of arrays, then the output is a pytree of Jacobians.
    """
    def jac_f(x):
        leaves, tree = tree_flatten(x)

        def jac_leaf(i, leaf):
            def push(t):
                tangents = [t if i == j else zeros_like(l) for j, l in enumerate(leaves)]
                return jvp(f, (x,), (tree_unflatten(tree, tangents),))[1]
            for _ in get_aval(leaf).shape:
                push = vmap(push)
            # vmap puts the input axes first
            jac, n_in = push(basis_like(leaf)), get_aval(leaf).ndim
            ndim = get_aval(jac).ndim
            return transpose(jac, (*range(n_in, ndim), *range(n_in)))

        return tree_unflatten(tree, [jac_leaf(i, leaf) for i, leaf in enumerate(leaves)])
    return jac_f
