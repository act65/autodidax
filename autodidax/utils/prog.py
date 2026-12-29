import numpy as np
from typing import Set, Any, Dict, List, NamedTuple, Union

from autodidax.core.array import ShapedArray, get_aval, raise_to_shaped
from autodidax.core.primitives import Primitive, bind

abstract_eval_rules = {}

class Var:
    aval: ShapedArray
    def __init__(self, aval): self.aval = aval

class Lit:
    val: Any
    aval: ShapedArray

    def __init__(self, val):
        self.aval = aval = raise_to_shaped(get_aval(val))
        self.val = np.array(val, aval.dtype)

Atom = Union[Var, Lit]

class JaxprEqn(NamedTuple):
    primitive: Primitive
    inputs: List[Atom]
    params: Dict[str, Any]
    out_binders: List[Var]

class Jaxpr(NamedTuple):
    in_binders: List[Var]
    eqns: List[JaxprEqn]
    outs: List[Atom]

    def __hash__(self): return id(self)
    def __eq__(self, other): return self is other

class JaxprType(NamedTuple):
    in_types:  List[ShapedArray]
    out_types: List[ShapedArray]

    def __repr__(self):
        in_types = ', '.join(aval.str_short() for aval in self.in_types)
        out_types = ', '.join(aval.str_short() for aval in self.out_types)
        return f'({in_types}) -> ({out_types})'

def typecheck_jaxpr(jaxpr: Jaxpr) -> JaxprType:
    env: Set[Var] = set()

    # check that the input variables are unique
    # aka only bound once
    for v in jaxpr.in_binders:
        if v in env: raise TypeError
        env.add(v)

    # 
    for eqn in jaxpr.eqns:
        in_types = [typecheck_atom(env, x) for x in eqn.inputs]
        out_types = abstract_eval_rules[eqn.primitive](*in_types, **eqn.params)
        if len(out_types) != len(eqn.out_binders): raise TypeError
        for out_binder, out_type in zip(eqn.out_binders, out_types):
            if not out_type == out_binder.aval: raise TypeError
        for out_binder in eqn.out_binders:
            if out_binder in env: raise TypeError
            env.add(out_binder)

    in_types = [v.aval for v in jaxpr.in_binders]
    out_types = [typecheck_atom(env, x) for x in jaxpr.outs]
    return JaxprType(in_types, out_types)

def typecheck_atom(env: Set[Var], x: Atom) -> ShapedArray:
    if isinstance(x, Var):
        if x not in env: raise TypeError("unbound variable")
        return x.aval
    elif isinstance(x, Lit):
        return raise_to_shaped(get_aval(x.val))
    else:
        assert False

def eval_jaxpr(jaxpr: Jaxpr, args: List[Any]) -> List[Any]:
    """
    An interpreter for JAX PRs. This function evaluates a JAX PR with a list of arguments.
    Based on a 'memory tape' model.

    NOTE `args` must match `jaxpr.in_binders`. `make_jaxpr` puts captured constants
    first, so for its output this is `eval_jaxpr(jaxpr, [*consts, *args])`.
    """
    if len(args) != len(jaxpr.in_binders):
        raise TypeError(f"expected {len(jaxpr.in_binders)} arguments, got {len(args)}")
    # BUG hotfix
    map_ = lambda *args: list(map(*args))
    env: Dict[Var, Any] = {}

    def read(x: Atom) -> Any:
        return env[x] if type(x) is Var else x.val

    def write(v: Var, val: Any) -> None:
        assert v not in env  # single-assignment
        env[v] = val

    map_(write, jaxpr.in_binders, args)
    for eqn in jaxpr.eqns:
        in_vals = map_(read, eqn.inputs)
        outs = bind(eqn.primitive, *in_vals, **eqn.params)
        map_(write, eqn.out_binders, outs)
    return map_(read, jaxpr.outs)

def jaxpr_as_fun(jaxpr: Jaxpr):
    return lambda *args: eval_jaxpr(jaxpr, args)