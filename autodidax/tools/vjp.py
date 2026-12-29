import numpy as np

from autodidax.core.array import get_aval
from autodidax.interpreters.linear import Linear, backward_pass, linearize_flat, tangent_aval
from autodidax.tools.jvp import basis_like, jacfwd
from autodidax.tools.vmap import vmap
from autodidax.utils.prog import eval_jaxpr
from autodidax.utils.tree import tree_flatten, tree_unflatten, flatten_fun, leaf

def linearize(f, *primals):
    """
    Returns f(*primals), and the linear function df: tangents -> out tangents.
    Calling df does not evaluate f again.
    """
    primals_flat, in_tree = tree_flatten(primals)
    f_flat, out_tree = flatten_fun(f, in_tree)
    outs, jaxpr, consts = linearize_flat(f_flat, primals_flat)

    def f_lin(*tangents):
        tangents_flat, tree = tree_flatten(tangents)
        if tree != in_tree: raise TypeError
        return tree_unflatten(out_tree(), eval_jaxpr(jaxpr, [*consts, *tangents_flat]))
    return tree_unflatten(out_tree(), outs), f_lin

def vjp(f, *primals):
    """Returns f(*primals), and a function from the cotangent of f to those of the primals."""
    primals_flat, in_tree = tree_flatten(primals)
    f_flat, out_tree = flatten_fun(f, in_tree)
    outs, jaxpr, consts = linearize_flat(f_flat, primals_flat)

    def f_vjp(ct):
        cts, tree = tree_flatten(ct)
        if tree != out_tree(): raise TypeError
        for y, ct in zip(outs, cts):
            if get_aval(y).shape != get_aval(ct).shape:
                raise TypeError(f"output and cotangent shapes differ: "
                                f"{get_aval(y).shape} and {get_aval(ct).shape}")
        args = [*consts, *(Linear(tangent_aval(x)) for x in primals_flat)]
        return tree_unflatten(in_tree, backward_pass(jaxpr, args, cts))
    return tree_unflatten(out_tree(), outs), f_vjp

def value_and_grad(f):
    """The value and the gradient of a scalar valued `f`, w.r.t. its first argument (a pytree)."""
    def value_and_grad_f(x, *args):
        y, f_vjp = vjp(lambda x: f(x, *args), x)
        if tree_flatten(y)[1] is not leaf or get_aval(y).shape != ():
            raise TypeError("grad requires a function with a scalar output")
        x_ct, = f_vjp(np.ones((), tangent_aval(y).dtype))
        return y, x_ct
    return value_and_grad_f

def grad(f):
    """
    The gradient of a scalar valued `f`, w.r.t. its first argument (a pytree).
    Reverse mode: costs a small multiple of `f`, whatever the size of the input.
    """
    return lambda x, *args: value_and_grad(f)(x, *args)[1]

def jacrev(f):
    """The Jacobian of an array valued `f`, with shape (*out, *in). A vjp per output element."""
    def jac_f(x):
        y, f_vjp = vjp(f, x)
        pull = lambda ct: f_vjp(ct)[0]
        for _ in get_aval(y).shape:
            pull = vmap(pull)
        return pull(basis_like(y))
    return jac_f

def hessian(f):
    """Forward over reverse: a jvp of `grad(f)` per input element."""
    return jacfwd(grad(f))
