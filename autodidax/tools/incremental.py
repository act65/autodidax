"""
Only recompute what changed, like a spreadsheet. Every number in every array is a cell.

This remembers the results of all operations. If you call it again, it compares the arguments to
the previous ones, and follows the differences through the program. That stops where nothing
changes, for example at a minimum(x, y) if the larger one changed.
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

def reduction(p, xs, changed, params, old):
    (x,), axis = xs, params['axis']
    todo = np.any(changed[0], axis)
    rows = np.transpose(x, [i for i in range(x.ndim) if i not in axis] + list(axis)).reshape(*old.shape, -1)
    new = old.copy()
    new[todo] = impl_rules[p](rows[todo], axis=(1,))[0]
    return new, todo, int(todo.sum()) * max(rows.shape[-1] - 1, 0)

def matmul(p, xs, changed, params, old):
    x, y = xs
    row = np.any(changed[0], -1)                      # (..., i), or () for a vector
    column = np.any(changed[1], -2 if y.ndim > 1 else -1)
    if x.ndim > 1 and y.ndim > 1: row, column = row[..., :, None], column[..., None, :]
    elif x.ndim == 1 and y.ndim > 1: pass
    elif y.ndim == 1: column = column[..., None] if x.ndim > 1 else column
    todo = np.array(np.broadcast_to(row | column, old.shape))
    # the rows and the columns that belong to those elements
    a = x[..., :, None, :] if x.ndim > 1 and y.ndim > 1 else x
    b = np.swapaxes(y, -1, -2) if y.ndim > 1 else y
    if x.ndim > 1 and y.ndim > 1: b = b[..., None, :, :]
    n = x.shape[-1]
    a, b = (np.broadcast_to(v, (*old.shape, n))[todo] for v in (a, b))
    new = old.copy()
    new[todo] = np.sum(a * b, -1, dtype=old.dtype)
    return new, todo, int(todo.sum()) * max(2 * n - 1, 0)

update_rules = {
    **{p: elementwise for p in [add_p, mul_p, neg_p, div_p, pow_p, sin_p, cos_p, exp_p, log_p, greater_p, less_p, min_p, where_p]},
    **{p: moves_data for p in [transpose_p, broadcast_p]},
    **{p: reduction for p in [reduce_sum_p, reduce_min_p]},
    matmul_p: matmul,
}

class Incremental:
    """
    run = incremental(f). Then run(*args) returns f(*args), and after that:
      run.operations   how many floating point operations it took
      run.total        how many f itself takes
      run.changed      for each operation, a boolean array: which of its results are different now
    f can't have control flow that depends on the values, since it is only traced once.
    """
    def __init__(self, f):
        self.f, self.signature = f, None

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
        self.changed = []
        for eqn in self.jaxpr.eqns:
            xs = [x.val if isinstance(x, Lit) else self.env[x] for x in eqn.inputs]
            out = np.array(impl_rules[eqn.primitive](*xs, **eqn.params)[0])
            self.env[eqn.out_binders[0]] = out
            self.changed.append(np.ones(out.shape, bool))
        self.operations = self.total = sum(count_flops(Jaxpr([], self.jaxpr.eqns, [])).values())

    def update(self, flat):
        self.operations, self.changed = 0, []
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
                continue
            xs = [x.val if isinstance(x, Lit) else self.env[x] for x in eqn.inputs]
            diffs = [changed[x] if x in changed else np.zeros(np.shape(val), bool) for x, val in zip(eqn.inputs, xs)]
            new, _, operations = update_rules[eqn.primitive](eqn.primitive, xs, diffs, eqn.params, self.env[v])
            self.operations += operations
            self.changed.append(store(v, new))

incremental = Incremental
