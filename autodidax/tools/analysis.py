"""Questions about programs, that are answered without running them."""
from autodidax.interpreters.degree import Degree, degree_of, degrees_jaxpr
from autodidax.interpreters.flops import count_flops
from autodidax.tools.jaxprog import make_jaxpr
from autodidax.utils.tree import tree_unflatten

def flops_by_primitive(f):
    """flops_by_primitive(f)(*args) returns a Counter, {name of primitive: number of operations}"""
    return lambda *args: count_flops(make_jaxpr(f, *args)[0])

def flops(f):
    """flops(f)(*args) returns the number of operations. args can be arrays or ShapedArrays."""
    return lambda *args: sum(flops_by_primitive(f)(*args).values())

def degree(f):
    """
    Is f linear, quadratic, ...? degree(f)(*args) returns a `Degree` for each output of f,
    as a polynomial in all of the args together. (Of the args, only the shapes matter.)
    str() of a Degree is a description, e.g. "affine".
    """
    def degree_f(*args):
        jaxpr, consts, out_tree = make_jaxpr(f, *args)
        n_args = len(jaxpr.in_binders) - len(consts)
        outs = degrees_jaxpr(jaxpr, [*consts, *[Degree(1, 1)] * n_args])
        return tree_unflatten(out_tree, list(map(degree_of, outs)))
    return degree_f
