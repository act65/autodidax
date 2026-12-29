from autodidax.core.tracer import new_main
from autodidax.core.utils import full_raise
from autodidax.interpreters.units import Quantity, Unit, UnitError, UnitTrace, UnitTracer, dimensionless
from autodidax.utils.tree import tree_flatten, tree_unflatten, flatten_fun

m, kg, s, A, K = (Unit({name: 1}) for name in ('m', 'kg', 's', 'A', 'K'))
N = kg * m / s**2
J = N * m

def units(f):
    """
    Evaluate `f` on Quantities, e.g. units(f)(3. * m, 2. * s), and check the units.
    Arguments that are not a Quantity are dimensionless. Raises a UnitError if they don't fit.
    """
    def units_f(*args):
        args_flat, in_tree = tree_flatten(args)
        f_flat, out_tree = flatten_fun(f, in_tree)
        with new_main(UnitTrace) as main:
            trace = UnitTrace(main)
            outs = f_flat(*(UnitTracer(trace, *x) if isinstance(x, Quantity) else trace.pure(x)
                            for x in args_flat))
            outs = [full_raise(trace, out) for out in outs]
            outs = [Quantity(t.val, dimensionless if t.unit is None else t.unit) for t in outs]
        return tree_unflatten(out_tree(), outs)
    return units_f
