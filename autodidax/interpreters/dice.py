"""
Numbers that are not known yet: the roll of a die. Each value in the program is a random number, and the
answer is its exact distribution. No sampling.

A distribution alone is not enough. If x is a die then x + x is even, but the sum of two dice is not
always even, though all four have the same distribution. So a tracer does not hold a distribution. It
holds a recipe: which operation, on which other random numbers.

At the end, `Joint` follows the recipe. It keeps a table with the probability of each combination of
values, for the numbers that are still needed. Numbers that were never combined are independent, so
they have separate tables. A number that is not needed anymore is summed out. That is why the sum of
100 dice is easy: after each step, all that matters is the total so far.
"""
import math
from collections import Counter
from fractions import Fraction

import numpy as np

from autodidax.core.array import ConcreteArray, ShapedArray
from autodidax.core.primitives import (
    add_p, mul_p, neg_p, div_p, pow_p, matmul_p, sin_p, cos_p, exp_p, log_p, min_p, reduce_min_p,
    reduce_sum_p, transpose_p, broadcast_p, greater_p, less_p, where_p, matmul_operands)
from autodidax.core.tracer import Trace, Tracer
from autodidax.interpreters.eval import impl_rules

LIMIT = 10 ** 6

class TooManyOutcomes(ValueError):
    """There are too many combinations to keep track of"""

class Distribution:
    """
    Distribution({value: weight}). The weights don't need to add up to 1. If they are integers or
    fractions, then the probabilities are exact fractions.
    """
    def __init__(self, weights):
        weights = {plain(v): exact_weight(w) for v, w in dict(weights).items()}
        total = sum(weights.values())
        if not weights or any(w < 0 for w in weights.values()) or not total > 0:
            raise ValueError("a distribution needs weights that are 0 or more, and not all 0")
        self.weights = {v: w for v, w in sorted(weights.items()) if w}
        divide = Fraction if isinstance(total, (int, Fraction)) else lambda w, t: w / t
        self.probabilities = {v: divide(w, total) for v, w in self.weights.items()}

    def __call__(self, value): return self.probabilities.get(plain(value), 0)
    def mean(self): return float(sum(p * v for v, p in self.probabilities.items()))
    def variance(self):
        mean = self.mean()
        return float(sum(float(p) * (v - mean) ** 2 for v, p in self.probabilities.items()))
    def std(self): return math.sqrt(self.variance())

    def __eq__(self, other): return isinstance(other, Distribution) and self.probabilities == other.probabilities
    __hash__ = None

    def __repr__(self):
        show = [f"{v}: {p}" for v, p in self.probabilities.items()]
        return "{" + ", ".join(show if len(show) <= 8 else [*show[:4], "...", *show[-3:]]) + "}"

def plain(v):
    """a python number. Integers stay integers, so that they are easy to read. (And 2.0 == 2)"""
    v = np.asarray(v)[()]
    if isinstance(v, (bool, np.bool_)): return bool(v)
    if isinstance(v, (float, np.floating)):
        if np.isnan(v): raise ValueError("the result is undefined for some of the outcomes")
        return int(v) if float(v).is_integer() else float(v)
    return int(v)

def exact_weight(w): return int(w) if isinstance(w, (int, np.integer)) else w if isinstance(w, Fraction) else float(w)

# --- recipes

class Random:
    """One random number: an input (then `inputs` is empty), or f(*inputs)"""
    __slots__ = ("f", "inputs", "distribution")
    def __init__(self, f, inputs, distribution=None):
        self.f, self.inputs, self.distribution = f, inputs, distribution

def recipes(xs):
    """all that is needed for xs, with the inputs of an operation before the operation"""
    order, seen, stack = [], set(), [(x, False) for x in reversed(xs)]
    while stack:
        x, ready = stack.pop()
        if ready: order.append(x)
        elif id(x) not in seen:
            seen.add(id(x))
            stack += [(x, True), *((y, False) for y in x.inputs if isinstance(y, Random))]
    return order

class Joint:
    """
    A table for each group of numbers that depend on each other: {values: weight}, with one value for
    each of its `names`.
    """
    def __init__(self, wanted):
        todo, self.keep, self.table = recipes(wanted), {id(x) for x in wanted}, {}
        self.uses = Counter(id(y) for x in todo for y in unique(x))
        self.largest = 0
        inputs, todo = [x for x in todo if not x.inputs], [x for x in todo if x.inputs]
        self.sizes = {id(x): len(x.distribution.weights) for x in inputs}
        self.inputs = {id(x): x for x in inputs}
        while todo:
            # In any order, the answer is the same. Start with what gives the smallest table
            ready = [x for x in todo if all(id(y) in self.table or id(y) in self.inputs for y in unique(x))]
            x = min(ready, key=self.cost)
            todo.remove(x)
            self.step(x)
        for x in list(self.inputs): self.open(x)

    def open(self, name):
        """the table of an input, when it is needed for the first time"""
        if name in self.inputs:
            x = self.inputs.pop(name)
            self.table[name] = ([name], {(v,): w for v, w in x.distribution.weights.items()})
        return self.table[name]

    def cost(self, x):
        tables, size = {}, 1
        for y in unique(x):
            if id(y) in self.inputs: size *= self.sizes[id(y)]
            else: tables[id(self.table[id(y)])] = len(self.table[id(y)][1])
        return size * math.prod(tables.values())

    def step(self, x):
        size = self.cost(x)
        if size > LIMIT:
            raise TooManyOutcomes(f"this program needs a table of {size:,} combinations. That happens if many numbers "
                                  "are needed until the end, because each of them could still matter")
        self.largest = max(self.largest, size)
        names, rows = [], {(): 1}
        for table in {id(t): t for t in (self.open(id(y)) for y in unique(x))}.values():
            names = names + table[0]
            rows = {a + b: v * w for a, v in rows.items() for b, w in table[1].items()}
        for y in unique(x): self.uses[id(y)] -= 1
        read = [names.index(id(y)) if isinstance(y, Random) else None for y in x.inputs]
        stay = [i for i, name in enumerate(names) if self.uses[name] or name in self.keep]
        out = {}
        for row, w in rows.items():
            value = plain(x.f(*(y if i is None else as_input(row[i]) for i, y in zip(read, x.inputs))))
            key = (*(row[i] for i in stay), value)
            out[key] = out.get(key, 0) + w
        # they share one table, which is what makes them a group
        table = [*(names[i] for i in stay), id(x)], out
        for name in table[0]: self.table[name] = table

    def distribution(self, x):
        names, rows = self.open(id(x))
        i, out = names.index(id(x)), {}
        for row, w in rows.items(): out[row[i]] = out.get(row[i], 0) + w
        return Distribution(out)

def unique(x): return {id(y): y for y in x.inputs if isinstance(y, Random)}.values()

# --- the interpreter

class DiceTracer(Tracer):
    """val: an array with a number or a `Random` in each place"""
    def __init__(self, trace, val, dtype):
        self._trace = trace
        self.val, self.dtype_ = val, np.dtype(dtype)

    @property
    def known(self): return not any(isinstance(v, Random) for v in self.val.flat)

    @property
    def aval(self):
        # a program can only branch on what is not random
        if self.dtype_ == bool and self.known: return ConcreteArray(self.val.astype(bool))
        return ShapedArray(self.val.shape, self.dtype_)

def objects(x):
    out = np.empty(np.shape(x), object)
    out[...] = x
    return out

def concrete(x):
    if isinstance(x, Tracer):
        raise TypeError("distribution needs concrete values. Try distribution(grad(f)) instead of grad(distribution(f))")
    return x

class DiceTrace(Trace):
    def pure(self, val):
        val = np.asarray(concrete(val))
        return DiceTracer(self, objects(val), val.dtype)
    lift = pure

    def process_primitive(self, primitive, tracers, params):
        if primitive is reduce_sum_p and tracers[0].dtype_ == bool:
            tracers = [DiceTracer(self, as_numbers(tracers[0].val), float)]
        out = dice_rules[primitive](*(t.val for t in tracers), **params)
        dtypes = [t.dtype_ for t in tracers]
        if primitive in (greater_p, less_p): dtype = np.dtype(bool)
        elif primitive in (transpose_p, broadcast_p, reduce_min_p): dtype = dtypes[0]
        elif primitive is where_p: dtype = np.result_type(*dtypes[1:])
        elif primitive in (add_p, mul_p, min_p, matmul_p): dtype = np.result_type(*dtypes)
        else: dtype = np.dtype(float)
        return [DiceTracer(self, objects(out), dtype)]

def as_input(x): return x if isinstance(x, (Random, bool, np.bool_)) else float(x)

def elementwise(primitive):
    """f of numbers that are not random is just a number"""
    impl = impl_rules[primitive]
    def f(*xs):
        with np.errstate(all='ignore'): return np.asarray(impl(*xs)[0])[()]
    def make(*xs):
        # floats, because an int64 can overflow and 2 ** -1 is an error
        return Random(f, tuple(map(as_input, xs))) if any(isinstance(x, Random) for x in xs) else f(*xs)
    def rule(*arrays):
        shape = np.broadcast_shapes(*map(np.shape, arrays))
        arrays, out = [np.broadcast_to(a, shape) for a in arrays], np.empty(shape, object)
        for i in np.ndindex(shape): out[i] = make(*(a[i] for a in arrays))
        return out
    return rule

dice_rules = {p: elementwise(p) for p in [
    add_p, mul_p, neg_p, div_p, pow_p, sin_p, cos_p, exp_p, log_p, min_p, greater_p, less_p, where_p]}
dice_rules[transpose_p] = lambda x, *, perm: np.transpose(x, perm)
dice_rules[broadcast_p] = lambda x, *, shape, axes: impl_rules[broadcast_p](x, shape=shape, axes=axes)[0]

def count(x): return float(x)
def as_numbers(x):
    """True is 1, so that a sum of booleans counts them. (But True + True is True, in numpy)"""
    out = np.empty(x.shape, object)
    for i in np.ndindex(x.shape): out[i] = Random(count, (x[i],)) if isinstance(x[i], Random) else float(x[i])
    return out

def fold(primitive):
    """one by one, so that the total so far is all there is to remember"""
    two = dice_rules[primitive]
    def rule(x, *, axis):
        if not axis: return x
        x = np.moveaxis(x, axis, range(len(axis)))
        terms = x.reshape(-1, *x.shape[len(axis):])
        if len(terms) == 0:
            if primitive is add_p: return np.zeros(terms.shape[1:])
            raise ValueError("the minimum of nothing")
        total = terms[0]
        for term in terms[1:]: total = two(total, term)
        return total
    return rule
dice_rules[reduce_sum_p], dice_rules[reduce_min_p] = fold(add_p), fold(min_p)

def matmul_rule(x, y):
    a, b, axes = matmul_operands(x, y)
    return dice_rules[reduce_sum_p](dice_rules[mul_p](a, b), axis=axes)
dice_rules[matmul_p] = matmul_rule
