"""
Only recompute what changed, like a spreadsheet. Every number in every array is a cell.

This remembers the results of all operations. If you call it again, it compares the arguments to
the previous ones, and follows the differences through the program. That stops where nothing
changes, for example at a minimum(x, y) if the larger one changed.

In a neural network every result of W @ x depends on every number of x. That does not mean that all of
it has to be computed again, see `SumTree`.
"""
import numpy as np

from autodidax.core.primitives import (
    add_p, mul_p, neg_p, div_p, pow_p, matmul_p, sin_p, cos_p, exp_p, log_p,
    reduce_sum_p, transpose_p, broadcast_p, greater_p, less_p, min_p, reduce_min_p, where_p)
from autodidax.interpreters.eval import impl_rules
from autodidax.interpreters.flops import count_flops
from autodidax.tools.jaxprog import make_jaxpr
from autodidax.utils.prog import Jaxpr, Lit
from autodidax.utils.tree import tree_flatten, tree_unflatten

def differs(x, y):
    """elementwise. nan is the same as nan"""
    return np.not_equal(x, y) & ~(np.not_equal(x, x) & np.not_equal(y, y))

# (primitive, inputs, which elements of them changed, params, the old output)
#   -> the new output, which elements were computed again, and the number of operations
def elementwise(p, xs, changed, params, old):
    todo = np.logical_or.reduce(np.broadcast_arrays(np.zeros(old.shape, bool), *changed))
    new = old.copy()
    new[todo] = impl_rules[p](*(np.broadcast_to(x, old.shape)[todo] for x in xs))[0]
    return new, todo, 0 if p is where_p else int(todo.sum())

def moves_data(p, xs, changed, params, old):
    return np.array(impl_rules[p](*xs, **params)[0]), np.array(impl_rules[p](*changed, **params)[0]), 0

# --- Sums. The matrix product W @ x is one too: every result needs all of x. But if one number of x
# changes, then only one term of each sum does.

def reduction_terms(shape, x, *, axis):
    kept = [i for i in range(x.ndim) if i not in axis]
    return [np.transpose(x, kept + list(axis)).reshape(*shape, -1)]

def matmul_terms(shape, x, y):
    a, b = x, np.swapaxes(y, -1, -2) if y.ndim > 1 else y
    if x.ndim > 1 and y.ndim > 1: a, b = a[..., :, None, :], b[..., None, :, :]
    return [np.broadcast_to(v, (*shape, x.shape[-1])) for v in (a, b)]

# primitive -> (function to arrange the inputs, how to combine two terms). The function returns arrays
# of shape (*shape of the output, n). The product of those has the n terms of each result.
sums = {
    reduce_sum_p: (reduction_terms, np.add),
    reduce_min_p: (reduction_terms, np.minimum),
    matmul_p: (matmul_terms, np.add),
}

class SumTree:
    """
    The terms of a sum, the sums of pairs of terms, the sums of pairs of those, and so on. If one of n
    terms changes, then only the log2(n) sums above it do.

    Why not add the difference to the old sum? That is even less work, but it leaves a rounding error
    each time, and those pile up. This gives exactly what you would get if you start over.
    """
    def __init__(self, factors, combine, dtype):
        self.combine = combine
        self.levels = [np.array(np.multiply.reduce(factors) if len(factors) > 1 else factors[0], dtype)]
        while self.levels[-1].shape[-1] > 1:
            below = self.levels[-1]
            n = below.shape[-1] // 2
            # if the number is odd, then the last one has to wait
            self.levels.append(np.concatenate([combine(below[..., :2 * n:2], below[..., 1::2]), below[..., 2 * n:]], -1))

    @property
    def total(self): return self.levels[-1][..., 0]

    @staticmethod
    def size(shape, n): return 2 * int(np.prod(shape)) * n  # about

    def update(self, factors, todo):
        """`todo`: which terms could be different. Returns the number of operations"""
        terms = self.levels[0]
        old = terms[todo]
        picked = [f[todo] for f in factors]
        terms[todo] = np.multiply(*picked) if len(factors) > 1 else picked[0]
        operations = len(old) if len(factors) > 1 else 0
        changed = np.zeros(terms.shape, bool)
        changed[todo] = differs(terms[todo], old)
        for below, level in zip(self.levels, self.levels[1:]):
            n = below.shape[-1] // 2
            todo = changed[..., :2 * n:2] | changed[..., 1::2]
            pairs = level[..., :n]  # a view
            old = pairs[todo]
            pairs[todo] = self.combine(below[..., :2 * n:2][todo], below[..., 1::2][todo])
            operations += len(old)
            above = np.zeros(level.shape, bool)
            above[..., :n][todo] = differs(pairs[todo], old)
            if below.shape[-1] % 2:
                level[..., n] = below[..., -1]
                above[..., n] = changed[..., -1]
            changed = above
        return operations

BLOCK = 10 ** 6

def totals(factors, combine, dtype, todo):
    """
    The sums at `todo`, without remembering their parts. In blocks, to not need the memory for all of
    the terms. np.matmul is faster, but it rounds in another way, and then an update would not give
    the same answer as a fresh start.
    """
    if todo.ndim == 0: factors, todo = [f[None] for f in factors], todo[None]
    where, step = np.nonzero(todo), max(1, BLOCK // factors[0].shape[-1])
    blocks = [tuple(i[k:k + step] for i in where) for k in range(0, len(where[0]), step)]
    return np.concatenate([np.zeros(0, dtype), *(SumTree([f[block] for f in factors], combine, dtype).total for block in blocks)])

def start_over(p, xs, changed, params, old):
    """for a sum with so many terms that we don't remember them. Only the ones with a term that changed"""
    arrange, combine = sums[p]
    factors = arrange(old.shape, *xs, **params)
    todo = np.logical_or.reduce(arrange(old.shape, *changed, **params))
    n, todo = todo.shape[-1], np.asarray(np.any(todo, -1))
    new = old.copy()
    if n: new[todo] = totals(factors, combine, old.dtype, todo)
    return new, todo, int(todo.sum()) * max(len(factors) * n - 1, 0)

update_rules = {
    **{p: elementwise for p in [add_p, mul_p, neg_p, div_p, pow_p, sin_p, cos_p, exp_p, log_p, greater_p, less_p, min_p, where_p]},
    **{p: moves_data for p in [transpose_p, broadcast_p]},
    **{p: start_over for p in sums},
}

class Incremental:
    """
    run = incremental(f). Then run(*args) returns f(*args), and after that:
      run.operations   how many floating point operations it took
      run.total        how many f itself takes
      run.changed      for each operation, a boolean array: which of its results are different now
      run.work         for each operation, how many of run.operations it took
      run.trees        {variable: SumTree}, the sums that it remembers the parts of

    memory: how many numbers to remember for the parts of sums, at most. For the product of an m x n and
    an n x p matrix, that is about 2 m n p. A sum that does not fit is computed again as a whole.

    f can't have control flow that depends on the values, since it is only traced once.
    """
    def __init__(self, f, memory=10 ** 7):
        self.f, self.memory, self.signature = f, memory, None

    def __call__(self, *args):
        flat, tree = tree_flatten(args)
        flat = [np.array(x) for x in flat]  # a copy, in case the caller changes them in place
        signature = tree, [(x.shape, x.dtype) for x in flat]
        if signature != self.signature:
            self.start(signature, args, flat)
        else:
            self.update(flat)
        read = lambda x: x.val if isinstance(x, Lit) else self.env[x]
        return tree_unflatten(self.out_tree, [np.array(read(x))[()] for x in self.jaxpr.outs])

    def start(self, signature, args, flat):
        self.jaxpr, consts, self.out_tree = make_jaxpr(self.f, *args)
        self.signature, self.inputs = signature, self.jaxpr.in_binders[len(consts):]
        self.env = dict(zip(self.jaxpr.in_binders, [*map(np.asarray, consts), *flat]))
        self.changed, self.work, self.trees, memory = [], [], {}, self.memory
        for eqn in self.jaxpr.eqns:
            v, = eqn.out_binders
            xs = [np.asarray(x.val if isinstance(x, Lit) else self.env[x]) for x in eqn.inputs]
            out = None
            if eqn.primitive in sums:
                arrange, combine = sums[eqn.primitive]
                factors = arrange(v.aval.shape, *xs, **eqn.params)
                n = factors[0].shape[-1]
                if n and SumTree.size(v.aval.shape, n) <= memory:
                    memory -= SumTree.size(v.aval.shape, n)
                    self.trees[v] = SumTree(factors, combine, v.aval.dtype)
                    out = np.array(self.trees[v].total)
                elif n:
                    out = totals(factors, combine, v.aval.dtype, np.ones(v.aval.shape, bool)).reshape(v.aval.shape)
            if out is None: out = np.array(impl_rules[eqn.primitive](*xs, **eqn.params)[0])
            self.env[v] = out
            self.changed.append(np.ones(out.shape, bool))
            self.work.append(sum(count_flops(Jaxpr([], [eqn], [])).values()))
        self.operations = self.total = sum(self.work)

    def update(self, flat):
        self.changed, self.work = [], []
        changed = {}  # only of the variables where something did
        def store(v, new):
            diff = np.asarray(differs(new, self.env[v]))
            if diff.any(): changed[v] = diff
            self.env[v] = new
            return diff
        for v, x in zip(self.inputs, flat): store(v, x)
        for eqn in self.jaxpr.eqns:
            v, = eqn.out_binders
            if not any(x in changed for x in eqn.inputs):
                self.changed.append(np.zeros(self.env[v].shape, bool))
                self.work.append(0)
                continue
            xs = [np.asarray(x.val if isinstance(x, Lit) else self.env[x]) for x in eqn.inputs]
            diffs = [changed[x] if x in changed else np.zeros(np.shape(val), bool) for x, val in zip(eqn.inputs, xs)]
            if v in self.trees:
                arrange, _ = sums[eqn.primitive]
                tree = self.trees[v]
                todo = np.logical_or.reduce(arrange(v.aval.shape, *diffs, **eqn.params))
                operations = tree.update(arrange(v.aval.shape, *xs, **eqn.params), todo)
                new = np.array(tree.total)
            else:
                new, _, operations = update_rules[eqn.primitive](eqn.primitive, xs, diffs, eqn.params, self.env[v])
            self.work.append(operations)
            self.changed.append(store(v, new))
        self.operations = sum(self.work)

incremental = Incremental
