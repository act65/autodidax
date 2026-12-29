"""
https://jax.readthedocs.io/en/latest/notebooks/Writing_custom_interpreters_in_Jax.html

An interpreter that runs a jaxpr backwards.
"""
from autodidax.core.array import get_aval, sub
from autodidax.core.primitives import (
    bind, add_p, mul_p, neg_p, div_p, exp_p, log_p, mul, neg, div, exp, log)
from autodidax.tools.jaxprog import make_jaxpr
from autodidax.utils.prog import Var

# out -> x
inverse_registry = {neg_p: neg, exp_p: log, log_p: exp}

# (out, other operand) -> x. A pair, for when x is the left and the right operand.
binary_inverse_registry = {
    add_p: (sub, sub),
    mul_p: (div, div),
    div_p: (mul, lambda z, a: div(a, z)),
}

def inverse_jaxpr(jaxpr, consts, out):
    x_var = jaxpr.in_binders[-1]
    env = dict(zip(jaxpr.in_binders, consts))

    def known(atom): return type(atom) is not Var or atom in env
    def read(atom): return env[atom] if type(atom) is Var else atom.val

    # Forwards, for everything that does not depend on x
    dependent = []
    for eqn in jaxpr.eqns:
        if all(map(known, eqn.inputs)):
            env.update(zip(eqn.out_binders, bind(eqn.primitive, *map(read, eqn.inputs), **eqn.params)))
        else:
            dependent.append(eqn)

    # Looping backward, the outputs of each equation are known and its input is not
    out_atom, = jaxpr.outs
    if known(out_atom):
        raise ValueError("a constant function has no inverse")
    env[out_atom] = out
    for eqn in dependent[::-1]:
        z_var, = eqn.out_binders
        if not known(z_var):
            continue  # computed, but not used for the output
        unknown = [i for i, atom in enumerate(eqn.inputs) if not known(atom)]
        if len(unknown) != 1:
            raise NotImplementedError("x is used more than once, can't solve for it")
        i, = unknown
        if eqn.inputs[i].aval.shape != z_var.aval.shape:
            raise NotImplementedError("x is broadcast")
        if eqn.primitive in inverse_registry:
            x = inverse_registry[eqn.primitive](read(z_var))
        elif eqn.primitive in binary_inverse_registry:
            x = binary_inverse_registry[eqn.primitive][i](read(z_var), read(eqn.inputs[1 - i]))
        else:
            raise NotImplementedError(
                f"{eqn.primitive} does not have registered inverse.")
        env[eqn.inputs[i]] = x
    return env[x_var]

def inverse(fun):
    """The inverse of an elementwise function of a single array, that uses its input once."""
    def wrapped(out):
        # elementwise, so the input has the shape of the output
        jaxpr, consts, _ = make_jaxpr(fun, get_aval(out))
        return inverse_jaxpr(jaxpr, consts, out)
    return wrapped
