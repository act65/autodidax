"""
jit: compile a jaxpr with XLA.

This used to build HLO with xla_client.XlaBuilder, which jaxlib has removed. Instead,
evaluate our jaxpr with jax.numpy inside of jax.jit: only public API, and JAX does the
lowering. Needs jax (`pip install autodidax[jit]`), so only import this if you use it.
"""
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np

from autodidax.core.array import raise_to_shaped, get_aval
from autodidax.core.primitives import (
    reduce_sum_p, add_p, mul_p, neg_p, sin_p, cos_p, greater_p, less_p, broadcast_p,
    div_p, pow_p, matmul_p, exp_p, log_p, transpose_p,
    min_p, reduce_min_p, where_p, bind, Primitive)
from autodidax.interpreters.batch import vmap_rules
from autodidax.interpreters.eval import impl_rules
from autodidax.interpreters.fgrad import jvp_rules
from autodidax.interpreters.jaxprs import split_list
from autodidax.interpreters.linear import Linear, backward_pass, linearize_flat, transpose_rules
from autodidax.tools.jaxprog import make_jaxpr
from autodidax.tools.vmap import vmap
from autodidax.utils.prog import Jaxpr, Var, abstract_eval_rules, jaxpr_as_fun, typecheck_jaxpr
from autodidax.utils.tree import tree_flatten, tree_unflatten

xla_call_p = Primitive('xla_call')

def jit(f):
    """Like in JAX, `f` is traced once per input type. So it needs to be pure."""
    @lru_cache()
    def trace(in_tree, *avals_in):
        return make_jaxpr(f, *tree_unflatten(in_tree, avals_in))

    def f_jitted(*args):
        args_flat, in_tree = tree_flatten(args)
        avals_in = [raise_to_shaped(get_aval(x)) for x in args_flat]
        jaxpr, consts, out_tree = trace(in_tree, *avals_in)
        outs = bind(xla_call_p, *consts, *args_flat, jaxpr=jaxpr)
        return tree_unflatten(out_tree, outs)
    return f_jitted

# --- evaluation

def xla_call_impl(*args, jaxpr: Jaxpr):
    # without x64, jax would silently turn our float64s into float32s
    with jax.enable_x64(True):
        outs = xla_callable(jaxpr)(*args)
    return [np.array(out) for out in outs]
impl_rules[xla_call_p] = xla_call_impl

@lru_cache()  # keyed on the identity of the jaxpr
def xla_callable(jaxpr: Jaxpr):
    typecheck_jaxpr(jaxpr)
    return jax.jit(partial(jaxpr_subcomp, jaxpr))

def jaxpr_subcomp(jaxpr: Jaxpr, *args):
    # like eval_jaxpr, but args are jax's tracers instead of ours
    env = dict(zip(jaxpr.in_binders, args))
    read = lambda x: env[x] if type(x) is Var else x.val

    for eqn in jaxpr.eqns:
        in_vals = [jnp.asarray(read(x), x.aval.dtype) for x in eqn.inputs]
        out_avals = [v.aval for v in eqn.out_binders]
        out_vals = xla_translations[eqn.primitive](out_avals, *in_vals, **eqn.params)
        env.update(zip(eqn.out_binders, out_vals))
    return [jnp.asarray(read(x), x.aval.dtype) for x in jaxpr.outs]

xla_translations = {}

def direct_translation(op, out_avals, *in_vals):
    # jax and numpy promote dtypes differently, so do it explicitly
    out_aval, = out_avals
    return [op(*(x.astype(out_aval.dtype) for x in in_vals))]

xla_translations[add_p] = partial(direct_translation, jnp.add)
xla_translations[mul_p] = partial(direct_translation, jnp.multiply)
xla_translations[div_p] = partial(direct_translation, jnp.divide)
xla_translations[pow_p] = partial(direct_translation, jnp.power)
xla_translations[matmul_p] = partial(direct_translation, jnp.matmul)
xla_translations[neg_p] = partial(direct_translation, jnp.negative)
xla_translations[sin_p] = partial(direct_translation, jnp.sin)
xla_translations[cos_p] = partial(direct_translation, jnp.cos)
xla_translations[exp_p] = partial(direct_translation, jnp.exp)
xla_translations[log_p] = partial(direct_translation, jnp.log)
xla_translations[min_p] = partial(direct_translation, jnp.minimum)
xla_translations[reduce_min_p] = lambda out_avals, x, *, axis: [jnp.min(x, axis)]
xla_translations[where_p] = lambda out_avals, cond, x, y: [
    jnp.where(cond, x.astype(out_avals[0].dtype), y.astype(out_avals[0].dtype))]

def compare_translation(op, out_avals, x, y):
    dtype = np.promote_types(x.dtype, y.dtype)
    return [op(x.astype(dtype), y.astype(dtype))]
xla_translations[greater_p] = partial(compare_translation, jnp.greater)
xla_translations[less_p] = partial(compare_translation, jnp.less)

xla_translations[reduce_sum_p] = lambda out_avals, x, *, axis: [
    jnp.sum(x, axis, dtype=out_avals[0].dtype)]
xla_translations[transpose_p] = lambda out_avals, x, *, perm: [jnp.transpose(x, perm)]
xla_translations[broadcast_p] = lambda out_avals, x, *, shape, axes: [
    jnp.broadcast_to(jnp.expand_dims(x, axes), shape)]
xla_translations[xla_call_p] = lambda out_avals, *in_vals, jaxpr: jaxpr_subcomp(jaxpr, *in_vals)

# --- the other interpreters: transform the jaxpr, and call the result
# (This is why jit is a primitive, instead of an interpreter. Then grad and vmap can
# reach inside of it, and the result is still compiled.)

abstract_eval_rules[xla_call_p] = lambda *in_types, jaxpr: typecheck_jaxpr(jaxpr).out_types

@lru_cache()
def linearize_jaxpr(jaxpr: Jaxpr):
    """
    Split the jvp in two programs, one for the primals and one for the tangents:
        forward: primals -> (outs, residuals),  linear: (residuals, tangents) -> out tangents
    Compiled as one, the primal outputs would seem to depend on the tangents, and
    reverse mode has to evaluate the primals before it knows any (co)tangents.
    """
    linear = []
    def forward(*primals):
        outs, linear_jaxpr, residuals = linearize_flat(jaxpr_as_fun(jaxpr), primals)
        linear.append(linear_jaxpr)
        return outs + residuals
    forward_jaxpr, consts, _ = make_jaxpr(forward, *(v.aval for v in jaxpr.in_binders))
    return forward_jaxpr, consts, linear[0]

def xla_call_jvp(primals, tangents, *, jaxpr):
    forward_jaxpr, consts, linear_jaxpr = linearize_jaxpr(jaxpr)
    outs = bind(xla_call_p, *consts, *primals, jaxpr=forward_jaxpr)
    outs, residuals = split_list(outs, len(jaxpr.outs))
    return outs, bind(xla_call_p, *residuals, *tangents, jaxpr=linear_jaxpr)
jvp_rules[xla_call_p] = xla_call_jvp

@lru_cache()
def transpose_jaxpr(jaxpr: Jaxpr, is_linear):
    in_avals = [v.aval for v in jaxpr.in_binders]
    def transposed(known, cts):
        known = iter(known)
        args = [Linear(aval) if lin else next(known) for aval, lin in zip(in_avals, is_linear)]
        return backward_pass(jaxpr, args, cts)
    known_avals = [aval for aval, lin in zip(in_avals, is_linear) if not lin]
    new_jaxpr, consts, _ = make_jaxpr(transposed, known_avals, [x.aval for x in jaxpr.outs])
    return new_jaxpr, consts

def xla_call_transpose(cts, inputs, *, jaxpr):
    is_linear = tuple(isinstance(x, Linear) for x in inputs)
    new_jaxpr, consts = transpose_jaxpr(jaxpr, is_linear)
    cts = [np.zeros(x.aval.shape, x.aval.dtype) if ct is None else ct for x, ct in zip(jaxpr.outs, cts)]
    known = [x for x in inputs if not isinstance(x, Linear)]
    cts_in = iter(bind(xla_call_p, *consts, *known, *cts, jaxpr=new_jaxpr))
    return [next(cts_in) if lin else None for lin in is_linear]
transpose_rules[xla_call_p] = xla_call_transpose

@lru_cache()
def vmap_jaxpr(jaxpr: Jaxpr, axis_size: int, bdims_in):
    def batched_aval(aval, bdim):
        if bdim is None: return aval
        shape = list(aval.shape)
        shape.insert(bdim, axis_size)
        return type(aval)(tuple(shape), aval.dtype)
    in_avals = [batched_aval(v.aval, d) for v, d in zip(jaxpr.in_binders, bdims_in)]
    new_jaxpr, new_consts, _ = make_jaxpr(vmap(jaxpr_as_fun(jaxpr), bdims_in), *in_avals)
    return new_jaxpr, new_consts

def xla_call_vmap(axis_size, vals_in, dims_in, *, jaxpr):
    new_jaxpr, new_consts = vmap_jaxpr(jaxpr, axis_size, tuple(dims_in))
    outs = bind(xla_call_p, *new_consts, *vals_in, jaxpr=new_jaxpr)
    return outs, [0] * len(outs)
vmap_rules[xla_call_p] = xla_call_vmap
