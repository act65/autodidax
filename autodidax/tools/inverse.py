inverse_registry = {}

inverse_registry[exp_p] = np.log
inverse_registry[tanh_p] = np.arctanh

"""
https://jax.readthedocs.io/en/latest/notebooks/Writing_custom_interpreters_in_Jax.html


"""

# inverse_registry[mul_p] = lambda z: x / y

def inverse_jaxpr(jaxpr, *args):
    env = {}

    def read(var):
        if type(var) is core.Literal:
            return var.val
        return env[var]

    def write(var, val):
        env[var] = val
    # Args now correspond to Jaxpr outvars
    map(write, jaxpr.outvars, args)

    # Looping backward
    for eqn in jaxpr.eqns[::-1]:
        #  outvars are now invars
        invals = map(read, eqn.outvars)
        if eqn.primitive not in inverse_registry:
            raise NotImplementedError(
                f"{eqn.primitive} does not have registered inverse.")
        # Assuming a unary function
        outval = inverse_registry[eqn.primitive](*invals)
        map(write, eqn.invars, [outval])
    return map(read, jaxpr.invars)

def inverse(fun):
    def wrapped(*args, **kwargs):
        closed_jaxpr = make_jaxpr(fun)(*args, **kwargs)
        out = inverse_jaxpr(closed_jaxpr.jaxpr, *args)
        return out[0]
    return wrapped

