import autodidax.core.tracer as at
from autodidax.core.tracer import new_dynamic, new_main
from autodidax.core.utils import full_raise

from autodidax.utils.tree import tree_flatten, flatten_fun, tree_unflatten

from autodidax.interpreters.tropical import TropicalTracer, TropicalEvalTrace

def tropical(f):
    """
    Evaluate `f` in the (min, +) semiring: + means min, * means +.
    Constants are tropical numbers too, so `2. * x` adds 2.
    """
    def tropical_f(*args):
        args_flat, in_tree = tree_flatten(args)
        f_flat, out_tree = flatten_fun(f, in_tree)
        # dynamic, so that operations on constants are tropical as well
        with new_main(TropicalEvalTrace, at.dynamic_trace) as main, new_dynamic(main):
            trace = TropicalEvalTrace(main)
            outs = f_flat(*(TropicalTracer(trace, x) for x in args_flat))
            outs = [full_raise(trace, out).val for out in outs]
        return tree_unflatten(out_tree(), outs)
    return tropical_f
