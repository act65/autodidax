"""Questions about programs, that are answered without running them."""
from autodidax.core.array import get_aval
from autodidax.interpreters.abstract import interpret_abstractly
from autodidax.interpreters.convexity import Curvature, convexity_rules, curvature_of, known
from autodidax.interpreters.degree import Degree, degree_of, degrees_jaxpr
from autodidax.interpreters.flops import count_flops
from autodidax.interpreters.symmetry import Symmetry, constant, input_symmetry, symmetry_rules
from autodidax.tools.jaxprog import make_jaxpr
from autodidax.utils.tree import tree_flatten, tree_unflatten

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

def convexity(f, domain=None):
    """
    Is f convex? convexity(f)(*args) returns a `Curvature` for each output of f, as a function
    of all of the args together. str() of it is "affine", "convex", "concave" or "unknown".
    (Of the args, only the shapes matter.)

    domain: for each of the args "positive" (>= 0), "negative" (<= 0) or None. For example,
    x^3 is only convex for positive x.
    """
    def convexity_f(*args):
        jaxpr, consts, out_tree = make_jaxpr(f, *args)
        signs = domain or (None,) * len(args)
        if len(signs) != len(args): raise TypeError(f"the domain is for {len(signs)} arguments, not {len(args)}")
        inputs = []
        for arg, sign in zip(args, signs):
            if sign not in (None, "positive", "negative"): raise ValueError(f"unknown domain {sign}")
            inputs += [known(get_aval(x).shape, True, True, sign == "positive", sign == "negative")
                       for x in tree_flatten(arg)[0]]
        outs = interpret_abstractly(jaxpr, [*consts, *inputs], convexity_rules, Curvature)
        return tree_unflatten(out_tree, list(map(curvature_of, outs)))
    return convexity_f

def symmetry(f, argnum=0):
    """
    What happens to f if you flip the sign of an argument, scale it, or permute its first axis?
    symmetry(f)(*args) returns a `Symmetry` for each output. str() of it is a description.
    The other arguments stay the same. (Of the args, only the shapes matter.)
    """
    def symmetry_f(*args):
        jaxpr, consts, out_tree = make_jaxpr(f, *args)
        shape = get_aval(args[argnum]).shape  # one array, not a pytree
        n = shape[0] if shape and shape[0] > 1 else 0
        inputs = [input_symmetry(get_aval(x).shape, i == argnum, n)
                  for i, arg in enumerate(args) for x in tree_flatten(arg)[0]]
        outs = interpret_abstractly(jaxpr, [*consts, *inputs], symmetry_rules, Symmetry)
        return tree_unflatten(out_tree, [x if isinstance(x, Symmetry) else constant(x, n) for x in outs])
    return symmetry_f
