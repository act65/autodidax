import numpy as np

from autodidax.core.array import get_aval
from autodidax.core.tracer import new_main
from autodidax.core.utils import full_raise, unzip2
from autodidax.utils.tree import tree_flatten, tree_unflatten, flatten_fun, leaf as scalar_tree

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

def grad(f):
    """
    Gradient of a scalar valued `f` with respect to its first argument (a pytree).

    Forward mode: a jvp for every element of the input, vmapped over basis vectors.
    So the cost scales with the size of the input (reverse mode would not).
    """
    def grad_f(x, *args):
        leaves, tree = tree_flatten(x)

        def directional(i, t):
            tangents = [t if i == j else zeros_like(leaf) for j, leaf in enumerate(leaves)]
            y, y_dot = jvp(lambda x: f(x, *args), (x,), (tree_unflatten(tree, tangents),))
            if tree_flatten(y)[1] is not scalar_tree or np.shape(y) != ():
                raise TypeError("grad requires a function with a scalar output")
            return y_dot

        def grad_leaf(i, leaf):
            aval = get_aval(leaf)
            dtype = aval.dtype if np.issubdtype(aval.dtype, np.floating) else np.float64
            # basis[j, k, ...] is the one-hot array with the shape of leaf and a 1 at [j, k, ...]
            size = int(np.prod(aval.shape))
            basis = np.eye(size, dtype=dtype).reshape(aval.shape + aval.shape)
            g = lambda t: directional(i, t)
            for _ in aval.shape:
                g = vmap(g, 0)
            return g(basis)

        return tree_unflatten(tree, [grad_leaf(i, leaf) for i, leaf in enumerate(leaves)])
    return grad_f
