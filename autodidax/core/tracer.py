import numpy as np
from contextlib import contextmanager
from typing import Type, List, Tuple, Sequence, Optional, Any, NamedTuple

class MainTrace(NamedTuple):
    level: int
    trace_type: Type['Trace']
    global_data: Optional[Any]

trace_stack: List[MainTrace] = []
dynamic_trace: Optional[MainTrace] = None

class Trace:
    main: MainTrace

    def __init__(self, main: MainTrace) -> None:
        self.main = main

    def pure(self, val): assert False  # must override
    def lift(self, val): assert False  # must override

    def process_primitive(self, primitive, tracers, params):
        assert False  # must override

class Tracer:
    _trace: Trace

    # Makes `ndarray + tracer` defer to Tracer.__radd__, and `np.sin(tracer)` a
    # clear TypeError: numpy functions bypass `bind`, so no interpreter sees them.
    __array_ufunc__ = None

    @property
    def aval(self):
        assert False  # must override

    def full_lower(self):
        return self  # default implementation

    def __neg__(self): return self.aval._neg(self)
    def __add__(self, other): return self.aval._add(self, other)
    def __radd__(self, other): return self.aval._radd(self, other)
    def __mul__(self, other): return self.aval._mul(self, other)
    def __rmul__(self, other): return self.aval._rmul(self, other)
    def __gt__(self, other): return self.aval._gt(self, other)
    def __lt__(self, other): return self.aval._lt(self, other)
    def __bool__(self): return self.aval._bool(self)
    def __nonzero__(self): return self.aval._nonzero(self)
    
    
    def __truediv__(self, other): return self.aval._div(self, other)
    def __rtruediv__(self, other): return self.aval._rdiv(self, other)
    def __pow__(self, other): return self.aval._pow(self, other)
    def __rpow__(self, other): return self.aval._rpow(self, other)
    def __sub__(self, other): return self.aval._sub(self, other)
    def __rsub__(self, other): return self.aval._rsub(self, other)
    def __matmul__(self, other): return self.aval._matmul(self, other)
    def __rmatmul__(self, other): return self.aval._rmatmul(self, other)

    def __getattr__(self, name):
        try:
            return getattr(self.aval, name)
        except AttributeError:
            raise AttributeError(f"{self.__class__.__name__} has no attribute {name}")
        
@contextmanager
def new_main(trace_type: Type['Trace'], global_data=None):
    level = len(trace_stack)
    main = MainTrace(level, trace_type, global_data)
    trace_stack.append(main)

    try:
        yield main
    finally:
        trace_stack.pop()

@contextmanager
def new_dynamic(main: MainTrace):
    global dynamic_trace
    prev_dynamic_trace, dynamic_trace = dynamic_trace, main
    try:
        yield
    finally:
        dynamic_trace = prev_dynamic_trace
