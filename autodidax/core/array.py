import numpy as np
from typing import Tuple
from autodidax.core.primitives import neg, add, mul, greater, less, div, pow, matmul
from autodidax.core.tracer import Tracer
from autodidax.core.utils import jax_types

def swap(f): return lambda x, y: f(y, x)
def sub(x, y): return add(x, neg(y))

class ShapedArray:
    array_abstraction_level = 1
    shape: Tuple[int, ...]
    dtype: np.dtype

    def __init__(self, shape, dtype):
        self.shape = shape
        self.dtype = np.dtype(dtype) # Ensure dtype is an np.dtype instance

    @property
    def ndim(self):
        return len(self.shape)

    _neg = staticmethod(neg)
    _add = staticmethod(add)
    _radd = staticmethod(swap(add))
    _mul = staticmethod(mul)
    _rmul = staticmethod(swap(mul))
    _gt = staticmethod(greater)
    _lt = staticmethod(less)

    _div = staticmethod(div)
    _rdiv = staticmethod(swap(div))
    _sub = staticmethod(sub)
    _rsub = staticmethod(swap(sub))
    _pow = staticmethod(pow)
    _rpow = staticmethod(swap(pow))
    _matmul = staticmethod(matmul)
    _rmatmul = staticmethod(swap(matmul))

    @staticmethod
    def _bool(tracer):
        raise Exception("ShapedArray can't be unambiguously converted to bool")

    @staticmethod
    def _nonzero(tracer):
        raise Exception("ShapedArray can't be unambiguously converted to bool")

    def str_short(self):
        return f'{self.dtype.name}[{",".join(str(d) for d in self.shape)}]'

    def __hash__(self):
        return hash((self.shape, self.dtype))

    def __eq__(self, other):
        return (type(self) is type(other) and
            self.shape == other.shape and self.dtype == other.dtype)

    def __repr__(self):
        return f"ShapedArray(shape={self.shape}, dtype={self.dtype})"

class ConcreteArray(ShapedArray):
    array_abstraction_level = 2
    val: np.ndarray

    def __init__(self, val):
        self.val = val
        self.shape = val.shape
        self.dtype = np.dtype(val.dtype) # Ensure dtype is an np.dtype instance

    @staticmethod
    def _bool(tracer):
        return bool(tracer.aval.val)

    @staticmethod
    def _nonzero(tracer):
        return bool(tracer.aval.val)
    
def get_aval(x):
    if isinstance(x, Tracer):
        return x.aval
    elif type(x) in jax_types:
        return ConcreteArray(np.asarray(x))
    else:
        raise TypeError(x)

def raise_to_shaped(aval):
  return ShapedArray(aval.shape, aval.dtype)