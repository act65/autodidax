import numpy as np

import autodidax.core.tracer as at
from autodidax.core.array import get_aval
from autodidax.core.tracer import new_dynamic, new_main
from autodidax.core.utils import full_raise

from autodidax.utils.tree import tree_flatten, flatten_fun, tree_unflatten

from autodidax.interpreters.semiring import (
    BOOLEAN, INTEGERS_MOD, MAX_TIMES, MIN_PLUS, POLYNOMIALS, REAL, SOFTMIN,
    Polynomial, Semiring, SemiringTrace, SemiringTracer)

def semiring(f, R: Semiring):
    """
    Evaluate `f` with the + and * of the semiring R.
    Constants are elements of R too: in MIN_PLUS, `2. * x` adds 2.
    """
    def semiring_f(*args):
        args_flat, in_tree = tree_flatten(args)
        f_flat, out_tree = flatten_fun(f, in_tree)
        # dynamic, so that operations on constants are in R as well
        with new_main(SemiringTrace, (R, at.dynamic_trace)) as main, new_dynamic(main):
            trace = SemiringTrace(main)
            outs = f_flat(*(SemiringTracer(trace, R.convert(x)) for x in args_flat))
            outs = [full_raise(trace, out).val for out in outs]
        return tree_unflatten(out_tree(), outs)
    return semiring_f

def tropical(f):
    """Evaluate `f` in the (min, +) semiring: + means min, * means +."""
    return semiring(f, MIN_PLUS)

def variables(names):
    """An array of variables for POLYNOMIALS, from an array of names. An empty name is zero."""
    names = np.asarray(names)
    out = np.empty(names.shape, object)
    for i in np.ndindex(names.shape):
        out[i] = Polynomial.variable(str(names[i])) if names[i] else Polynomial()
    return out

def same_polynomial(f, g, seed=None):
    """
    Do f and g compute the same polynomial (or ratio of polynomials)? Returns a function of
    example arguments, of which only the shapes matter.

    Evaluates both in random points, but with exact arithmetic: integers modulo a prime. If the
    answer is False then they differ for sure. True is wrong with a probability of at most
    degree / 10^9 per prime (Schwartz-Zippel), if the coefficients don't happen to be equal
    modulo both of the primes. Constants are taken to be exactly the float that they are:
    0.1 + 0.2 is not 0.3.
    """
    def same(*args):
        rng = np.random.default_rng(seed)
        leaves, tree = tree_flatten(args)
        for p in (2**31 - 1, 2**31 - 19):
            point = [np.asarray(rng.integers(0, p, get_aval(x).shape)) for x in leaves]
            (y1, tree1), (y2, tree2) = (tree_flatten(semiring(h, INTEGERS_MOD(p))(*tree_unflatten(tree, point)))
                                        for h in (f, g))
            if tree1 != tree2 or not all(np.array_equal(a, b) for a, b in zip(y1, y2)):
                return False
        return True
    return same
