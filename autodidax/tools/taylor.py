import math

import numpy as np

from autodidax.core.array import get_aval
from autodidax.core.primitives import mul
from autodidax.core.tracer import new_main
from autodidax.core.utils import full_raise
from autodidax.interpreters.fgrad import zeros_like
from autodidax.interpreters.taylor import TaylorTrace, TaylorTracer
from autodidax.utils.tree import tree_flatten, tree_unflatten, flatten_fun

def jet(f, *series):
    """
    Push power series through `f`. Each argument of `f` is an array, given as the list of
    its coefficients [x_0, ..., x_K]. Returns the coefficients [y_0, ..., y_K] of
    f(x_0 + x_1 t + ... + x_K t^K). (If f returns a pytree, then one such list per leaf.)
    """
    lengths = {len(s) for s in series}
    if len(lengths) != 1:
        raise ValueError(f"series need to have the same length, got {sorted(lengths)}")
    for s in series:
        if len({get_aval(c).shape for c in s}) != 1:
            raise TypeError("the coefficients of a series need to have the same shape")
    _, in_tree = tree_flatten(tuple(s[0] for s in series))
    f_flat, out_tree = flatten_fun(f, in_tree)
    with new_main(TaylorTrace, lengths.pop() - 1) as main:
        trace = TaylorTrace(main)
        outs = f_flat(*(TaylorTracer(trace, list(s)) for s in series))
        coeffs = [full_raise(trace, out).coeffs for out in outs]
    return tree_unflatten(out_tree(), coeffs)

def taylor(f, order):
    """
    taylor(f, K)(x) returns [c_0, ..., c_K] such that f(x + t) = sum_k c_k t^k + O(t^(K+1)).
    For arrays, t is added to all elements.
    """
    def coeffs(x):
        zeros = zeros_like(x) if np.issubdtype(get_aval(x).dtype, np.floating) else np.zeros(get_aval(x).shape)
        return jet(f, ([x, zeros + 1] + [zeros] * order)[:order + 1])
    return coeffs

def derivatives(f, order):
    """[f(x), f'(x), ..., f^(K)(x)]"""
    return lambda x: [mul(float(math.factorial(k)), c) for k, c in enumerate(taylor(f, order)(x))]
