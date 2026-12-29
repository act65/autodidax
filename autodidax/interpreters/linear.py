"""
Reverse mode, in two steps (see "You Only Linearize Once", https://arxiv.org/abs/2204.10923).

1. Linearize: jvp maps (x, t) to (f(x), df(x) t). Record only the operations on t. What is
   left is a jaxpr that is linear in t, with everything that depends on x as a constant.
2. Transpose: run that jaxpr backwards. Every linear operation t -> A t becomes ct -> A^T ct.

There are no derivatives here, those are all in the jvp rules. Only linear primitives need
a transpose rule: jvp rules never apply sin to a tangent.
"""
from typing import Any, List, NamedTuple

import numpy as np

from autodidax.core.array import ShapedArray, get_aval
from autodidax.core.primitives import (
    add_p, mul_p, neg_p, div_p, matmul_p, reduce_sum_p, transpose_p, broadcast_p, where_p,
    add, mul, neg, div, matmul, reduce_sum, transpose, broadcast, where, bind, expand_dims)
from autodidax.tools.jaxprog import make_jaxpr_v1
from autodidax.tools.jvp import jvp_flat
from autodidax.utils.prog import Jaxpr, Var

def linearize_flat(f, primals):
    """
    Returns (outs, jaxpr, consts), with jaxpr: (*consts, *tangents) -> out tangents.

    Why this works: the tangents are tracers and the primals are not, or they are tracers of
    a lower level. So operations on primals only are not seen by the JaxprTrace. They are
    just evaluated, and the results are captured as constants.
    """
    outs = []
    def f_jvp(*tangents):
        primals_out, tangents_out = jvp_flat(f, primals, tangents)
        outs.extend(primals_out)
        return tangents_out
    jaxpr, consts, _ = make_jaxpr_v1(f_jvp, *map(tangent_aval, primals))
    return outs, jaxpr, consts

def tangent_aval(x) -> ShapedArray:
    aval = get_aval(x)
    return ShapedArray(aval.shape, aval.dtype if np.issubdtype(aval.dtype, np.floating) else np.float64)

class Linear(NamedTuple):
    """Stands in for an input that we transpose with respect to: it has a type, but no value."""
    aval: ShapedArray

def backward_pass(jaxpr: Jaxpr, args: List[Any], cts: List[Any]) -> List[Any]:
    """The cotangents of the args that are `Linear`, given those of the outputs."""
    env = {v: x for v, x in zip(jaxpr.in_binders, args) if not isinstance(x, Linear)}
    linear_in = [v for v, x in zip(jaxpr.in_binders, args) if isinstance(x, Linear)]
    linear_vars = set(linear_in)
    ct_env = {}

    def is_linear(atom): return type(atom) is Var and atom in linear_vars
    def read(atom):
        if is_linear(atom): return Linear(atom.aval)
        return env[atom] if type(atom) is Var else atom.val
    def accumulate(atom, ct):
        # A variable that is used twice, gets a cotangent from each use.
        # (Constants are dropped. If the program is linear, then those are zeros.)
        if ct is not None and is_linear(atom):
            ct_env[atom] = add(ct_env[atom], ct) if atom in ct_env else ct

    linear_eqns = []
    for eqn in jaxpr.eqns:
        if any(map(is_linear, eqn.inputs)):
            linear_vars.update(eqn.out_binders)
            linear_eqns.append(eqn)
        else:
            env.update(zip(eqn.out_binders, bind(eqn.primitive, *map(read, eqn.inputs), **eqn.params)))

    for atom, ct in zip(jaxpr.outs, cts):
        accumulate(atom, ct)
    for eqn in reversed(linear_eqns):
        cts_out = [ct_env.pop(v, None) for v in eqn.out_binders]
        if all(ct is None for ct in cts_out):
            continue  # the output does not depend on this
        cts_in = transpose_rules[eqn.primitive](cts_out, list(map(read, eqn.inputs)), **eqn.params)
        for atom, ct in zip(eqn.inputs, cts_in):
            accumulate(atom, ct)
    return [ct_env[v] if v in ct_env else np.zeros(v.aval.shape, v.aval.dtype) for v in linear_in]

# Rules take the cotangents of the outputs, and the inputs (some of which are Linear).
# They return a cotangent for each input that is Linear, and None for the others.
transpose_rules = {}

def unbroadcast(ct, shape):
    """The transpose of broadcasting an array of this shape: sum over the copies."""
    ct_shape = get_aval(ct).shape
    n_new = len(ct_shape) - len(shape)
    ones = tuple(i for i, d in enumerate(shape) if d == 1 and ct_shape[n_new + i] != 1)
    axes = tuple(range(n_new)) + tuple(n_new + i for i in ones)
    return expand_dims(reduce_sum(ct, axes), ones) if axes else ct

def elementwise_transpose(*partials):
    def rule(cts, inputs):
        ct, = cts
        return [unbroadcast(partial(ct, *inputs), x.aval.shape) if isinstance(x, Linear) else None
                for x, partial in zip(inputs, partials)]
    return rule

def not_linear(ct, *inputs):
    raise TypeError("this operation is not linear in all of its linear inputs")

def times(ct, other):
    return not_linear(ct) if isinstance(other, Linear) else mul(ct, other)

transpose_rules[add_p] = elementwise_transpose(lambda ct, x, y: ct, lambda ct, x, y: ct)
transpose_rules[neg_p] = elementwise_transpose(lambda ct, x: neg(ct))
transpose_rules[mul_p] = elementwise_transpose(lambda ct, x, y: times(ct, y), lambda ct, x, y: times(ct, x))
transpose_rules[div_p] = elementwise_transpose(
    lambda ct, x, y: not_linear(ct) if isinstance(y, Linear) else div(ct, y), not_linear)
transpose_rules[where_p] = elementwise_transpose(
    not_linear, lambda ct, cond, x, y: where(cond, ct, 0.), lambda ct, cond, x, y: where(cond, 0., ct))

def matmul_transpose(cts, inputs):
    # Z = X Y, so X_ct = Z_ct Y^T and Y_ct = X^T Z_ct
    (ct,), (x, y) = cts, inputs
    x_aval, y_aval = (v.aval if isinstance(v, Linear) else get_aval(v) for v in inputs)
    x_vec, y_vec = x_aval.ndim == 1, y_aval.ndim == 1
    ndim = get_aval(ct).ndim + x_vec + y_vec
    ct = expand_dims(ct, (ndim - 2,) * x_vec + (ndim - 1,) * y_vec)

    def T(m):
        n = get_aval(m).ndim
        return transpose(m, (*range(n - 2), n - 1, n - 2))

    if isinstance(x, Linear):
        if isinstance(y, Linear): not_linear(ct)
        out = matmul(ct, T(expand_dims(y, (1,)) if y_vec else y))
        out = unbroadcast(out, (1, *x_aval.shape) if x_vec else x_aval.shape)
        return [reduce_sum(out, 0) if x_vec else out, None]
    else:
        out = matmul(T(expand_dims(x, (0,)) if x_vec else x), ct)
        out = unbroadcast(out, (*y_aval.shape, 1) if y_vec else y_aval.shape)
        return [None, reduce_sum(out, 1) if y_vec else out]
transpose_rules[matmul_p] = matmul_transpose

transpose_rules[reduce_sum_p] = lambda cts, inputs, *, axis: [
    broadcast(cts[0], inputs[0].aval.shape, axis)]
transpose_rules[transpose_p] = lambda cts, inputs, *, perm: [
    transpose(cts[0], tuple(perm.index(i) for i in range(len(perm))))]
transpose_rules[broadcast_p] = lambda cts, inputs, *, shape, axes: [
    unbroadcast(reduce_sum(cts[0], axes) if axes else cts[0], inputs[0].aval.shape)]
