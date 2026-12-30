"""Abstract interpretation: run a jaxpr on descriptions of the values, not on the values."""
from typing import Any, List

from autodidax.core.primitives import bind
from autodidax.utils.prog import Jaxpr, Var

def interpret_abstractly(jaxpr: Jaxpr, args: List[Any], rules, kind: type) -> List[Any]:
    """
    args are descriptions (instances of `kind`), or values. A rule gets those as well, and at
    least one description. What only depends on values is computed, because a description of
    2 * x may need to know the 2. An input that is used twice is the same object both times.
    """
    env = dict(zip(jaxpr.in_binders, args))
    read = lambda x: env[x] if type(x) is Var else x.val
    for eqn in jaxpr.eqns:
        inputs = list(map(read, eqn.inputs))
        if not any(isinstance(x, kind) for x in inputs):
            outs = bind(eqn.primitive, *inputs, **eqn.params)
        elif 'jaxpr' in eqn.params:  # e.g. jit
            outs = interpret_abstractly(eqn.params['jaxpr'], inputs, rules, kind)
        else:
            outs = [rules[eqn.primitive](*inputs, **eqn.params)]
        env.update(zip(eqn.out_binders, outs))
    return list(map(read, jaxpr.outs))
