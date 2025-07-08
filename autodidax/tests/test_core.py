import pytest
import numpy as np
from autodidax.core import array as ad_array
from autodidax.core import primitives as ad_primitives
from autodidax.core import tracer as ad_tracer

def test_shaped_array():
    shape = (2, 3)
    dtype = np.float32
    arr = ad_array.ShapedArray(shape, dtype)
    assert arr.shape == shape
    assert arr.dtype == dtype
    assert arr.ndim == 2
    assert arr.str_short() == "float32[2,3]"

def test_concrete_array():
    val = np.array([[1, 2], [3, 4]], dtype=np.int32)
    arr = ad_array.ConcreteArray(val)
    assert arr.shape == val.shape
    assert arr.dtype == val.dtype
    np.testing.assert_array_equal(arr.val, val)

def test_get_aval():
    concrete_val = np.array([1, 2, 3])
    aval_concrete = ad_array.get_aval(concrete_val)
    assert isinstance(aval_concrete, ad_array.ConcreteArray)
    np.testing.assert_array_equal(aval_concrete.val, concrete_val)

    # Mock a Tracer
    class MockTracer(ad_tracer.Tracer):
        def __init__(self, aval):
            self._aval = aval
        @property
        def aval(self):
            return self._aval

    shaped_aval = ad_array.ShapedArray((3,), np.float32)
    mock_tracer = MockTracer(shaped_aval)
    aval_tracer = ad_array.get_aval(mock_tracer)
    assert aval_tracer == shaped_aval

    with pytest.raises(TypeError):
        ad_array.get_aval("not a valid type")

def test_raise_to_shaped():
    concrete_val = np.array([1.0, 2.0, 3.0])
    concrete_aval = ad_array.ConcreteArray(concrete_val)
    shaped_aval = ad_array.raise_to_shaped(concrete_aval)
    assert isinstance(shaped_aval, ad_array.ShapedArray)
    assert shaped_aval.shape == concrete_aval.shape
    assert shaped_aval.dtype == concrete_aval.dtype

# Basic primitive tests
def test_add_primitive():
    # This is a placeholder as primitives are deeply tied with tracers and evaluation
    # A full test would require an evaluation context
    assert ad_primitives.add_p.name == "add"

def test_mul_primitive():
    assert ad_primitives.mul_p.name == "mul"

def test_neg_primitive():
    assert ad_primitives.neg_p.name == "neg"

# Tracer context manager tests
def test_new_main_context():
    # Ensure trace_stack is clear before starting and after finishing
    original_trace_stack = list(ad_tracer.trace_stack)
    ad_tracer.trace_stack.clear()
    try:
        assert len(ad_tracer.trace_stack) == 0
        class MyTrace(ad_tracer.Trace):
            pass

        with ad_tracer.new_main(MyTrace) as main:
            assert len(ad_tracer.trace_stack) == 1
            assert ad_tracer.trace_stack[0] is main
            assert main.level == 0
            assert main.trace_type is MyTrace
        # Check that the trace_stack is empty after the context
        assert len(ad_tracer.trace_stack) == 0

    finally:
        ad_tracer.trace_stack.clear()
        ad_tracer.trace_stack.extend(original_trace_stack)


# Add a separate test for the nested case
def test_nested_new_main_context():
    original_trace_stack = list(ad_tracer.trace_stack)
    ad_tracer.trace_stack.clear()
    try:
        class MyTrace(ad_tracer.Trace):
            pass
        with ad_tracer.new_main(MyTrace) as main1:
            assert len(ad_tracer.trace_stack) == 1
            assert main1.level == 0
            with ad_tracer.new_main(MyTrace) as main2:
                assert len(ad_tracer.trace_stack) == 2
                assert main2.level == 1
            assert len(ad_tracer.trace_stack) == 1 # Back to outer context
        assert len(ad_tracer.trace_stack) == 0 # Empty after all contexts
    finally:
        ad_tracer.trace_stack.clear()
        ad_tracer.trace_stack.extend(original_trace_stack)


def test_new_dynamic_context():
    original_dynamic_trace = ad_tracer.dynamic_trace
    ad_tracer.dynamic_trace = None # Clear before test
    try:
        assert ad_tracer.dynamic_trace is None
        class MyTrace(ad_tracer.Trace):
            pass

        main_trace = ad_tracer.MainTrace(0, MyTrace, None)

        with ad_tracer.new_dynamic(main_trace):
            assert ad_tracer.dynamic_trace is main_trace
        assert ad_tracer.dynamic_trace is None
    finally:
        ad_tracer.dynamic_trace = original_dynamic_trace # Restore after test
