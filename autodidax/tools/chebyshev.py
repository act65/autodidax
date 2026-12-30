import numpy as np
from numpy.polynomial import chebyshev as C

from autodidax.core.tracer import new_main
from autodidax.core.utils import full_raise
from autodidax.interpreters.chebyshev import ChebTrace, ChebTracer, Unresolved, evaluate, find_roots
from autodidax.utils.tree import tree_flatten, tree_unflatten, flatten_fun

class Series:
    """A function of x, for x in `domain`: the sum of coeffs[k] T_k, with x rescaled to [-1, 1]"""
    def __init__(self, coeffs, domain):
        self.coeffs, self.domain = coeffs, domain

    @property
    def degree(self): return len(self.coeffs) - 1
    @property
    def shape(self): return self.coeffs.shape[1:]
    @property
    def half_width(self): return (self.domain[1] - self.domain[0]) / 2

    def __call__(self, x):
        a, b = self.domain
        x = np.asarray(x, float)
        if np.any((x < a) | (x > b)): raise ValueError(f"this function is only known between {a:g} and {b:g}")
        return evaluate(self.coeffs, np.clip((x - (a + b) / 2) / self.half_width, -1., 1.))[()]

    def derivative(self):
        return Series(C.chebder(self.coeffs) / self.half_width, self.domain)

    def antiderivative(self):
        """the one that is 0 at the start of the domain"""
        return Series(C.chebint(self.coeffs, lbnd=-1) * self.half_width, self.domain)

    def integral(self):
        """over the domain"""
        k = np.arange(0, len(self.coeffs), 2)
        return np.tensordot(2. / (1. - k ** 2), self.coeffs[::2], 1)[()] * self.half_width

    def roots(self):
        """where it is 0. From small to large, and without repeats"""
        if self.shape: raise TypeError("the roots of an array? Take one of its elements")
        if not np.any(self.coeffs): raise ValueError("this function is 0 everywhere")
        return (self.domain[0] + self.domain[1]) / 2 + self.half_width * find_roots(self.coeffs)

    def extremes(self):
        """((x, y), (x, y)) of the minimum and the maximum"""
        slope = self.derivative()
        x = np.array([*self.domain, *(slope.roots() if np.any(slope.coeffs) else [])])
        y = self(np.clip(x, *self.domain))
        low, high = np.argmin(y), np.argmax(y)
        return (x[low], y[low]), (x[high], y[high])

    def __repr__(self): return f"Series(degree {self.degree}, between {self.domain[0]:g} and {self.domain[1]:g})"

def chebyshev(f, domain=(-1., 1.)):
    """
    Evaluate f(x) for every x in the domain, in one run. Returns a `Series` for each output of f,
    that you can evaluate, integrate, differentiate and find the roots of. The error is about
    1e-13, relative to the largest values in the program.
    """
    a, b = map(float, domain)
    if not (np.isfinite([a, b]).all() and a < b): raise ValueError(f"({a}, {b}) is not an interval")
    f_flat, out_tree = flatten_fun(f, tree_flatten((0.,))[1])
    with new_main(ChebTrace, (a, b)) as main:
        trace = ChebTrace(main)
        outs = f_flat(ChebTracer(trace, np.array([(a + b) / 2, (b - a) / 2])))
        outs = [Series(full_raise(trace, out).coeffs, (a, b)) for out in outs]
    return tree_unflatten(out_tree(), outs)
