from autodidax.core.tracer import new_main
from autodidax.core.utils import full_raise
from autodidax.interpreters.exact import PI, ExactTrace, ExactTracer, Real, Undecided, real_array
from autodidax.utils.tree import tree_flatten, tree_unflatten, flatten_fun

def exact(f):
    """
    Evaluate `f` without rounding errors. exact(f)(*args) returns a `Real` for each scalar
    output, and an array of them for an array. x.decimals(100) gives as many digits as you want.

    Floats, in the arguments and in f, are read as decimals: 0.1 is 1/10. Arguments can also be
    a `Real` or a `Fraction` (or arrays of those), such as PI.
    """
    def exact_f(*args):
        args_flat, in_tree = tree_flatten(args)
        f_flat, out_tree = flatten_fun(f, in_tree)
        with new_main(ExactTrace) as main:
            trace = ExactTrace(main)
            outs = f_flat(*(ExactTracer(trace, real_array(x)) for x in args_flat))
            outs = [full_raise(trace, out).val[()] for out in outs]
        return tree_unflatten(out_tree(), outs)
    return exact_f
