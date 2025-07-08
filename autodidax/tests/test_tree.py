import pytest
import numpy as np
from autodidax.tools.jvp import jvp
from autodidax.core.primitives import sin, cos, mul, add, neg # Assuming these are autodidax primitives
from autodidax.utils.tree import tree_flatten, tree_unflatten, PyTreeDef, Leaf, register_pytree_node, node_types
from autodidax.core.tracer import trace_stack


@pytest.fixture(autouse=True)
def clean_trace_stack_fixture():
    original_trace_stack = list(trace_stack)
    trace_stack.clear()
    yield
    trace_stack.clear()
    trace_stack.extend(original_trace_stack)

def test_tree_flatten_unflatten_basic():
    pytree = {'a': (1, np.array([2., 3.])), 'b': [4, {'c': 5}]}
    flat, treedef = tree_flatten(pytree)

    expected_flat = [1, np.array([2., 3.]), 4, 5]
    assert len(flat) == len(expected_flat)
    for x, y in zip(flat, expected_flat):
        if isinstance(x, np.ndarray):
            assert np.array_equal(x, y)
        else:
            assert x == y

    unflattened = tree_unflatten(treedef, flat)
    assert isinstance(unflattened, dict)
    assert 'a' in unflattened and 'b' in unflattened
    assert isinstance(unflattened['a'], tuple)
    assert unflattened['a'][0] == 1
    assert np.array_equal(unflattened['a'][1], np.array([2.,3.]))
    assert isinstance(unflattened['b'], list)
    assert unflattened['b'][0] == 4
    assert isinstance(unflattened['b'][1], dict)
    assert unflattened['b'][1]['c'] == 5

def test_jvp_with_dict_input_scalar_output():
    # def f(inputs):
    #     x = inputs['x']
    #     y = sin(x) * 2.
    #     z = - y + x
    #     return z
    def f(inputs_dict):
        x_val = inputs_dict['x']
        # Using autodidax primitives
        y_val = mul(sin(x_val), 2.0)
        z_val = add(neg(y_val), x_val)
        return z_val

    primals = {'x': 3.0}
    tangents = {'x': 1.0} # Corresponds to dx

    # jvp returns (primal_out, tangent_out)
    # primal_out = f(primals)
    # tangent_out = (d_f / d_inputs) * tangents

    primal_out, tangent_out = jvp(f, (primals,), (tangents,))

    # Manual calculation for f(x) = x - 2*sin(x)
    # f(3.0) = 3.0 - 2 * sin(3.0)
    expected_primal_out = 3.0 - 2.0 * np.sin(3.0)
    assert np.isclose(primal_out, expected_primal_out)

    # f'(x) = 1 - 2*cos(x)
    # tangent_out = f'(primals) * tangents['x'] (since only one input variable)
    # tangent_out = (1 - 2*cos(3.0)) * 1.0
    expected_tangent_out = (1.0 - 2.0 * np.cos(3.0)) * tangents['x']
    assert np.isclose(tangent_out, expected_tangent_out)


def test_jvp_scalar_input_dict_list_output():
    # def f(x):
    #     y = sin(x) * 2.
    #     z = -y + x
    #     return {'hi': z, 'there': [x, y]}
    def f(x_val):
        y_val = mul(sin(x_val), 2.0)
        z_val = add(neg(y_val), x_val)
        return {'hi': z_val, 'there': [x_val, y_val]}

    primal_x = 3.0
    tangent_x_dot = 1.0

    # Call jvp
    # Output should be: (f(primal_x), jvp_result_for_output_structure)
    primal_outputs, tangent_outputs = jvp(f, (primal_x,), (tangent_x_dot,))

    # Expected primal outputs:
    # y_val_exp = sin(3.0) * 2.0
    # z_val_exp = -y_val_exp + 3.0
    # expected_primal_outputs = {'hi': z_val_exp, 'there': [3.0, y_val_exp]}

    expected_y_val = np.sin(primal_x) * 2.0
    expected_z_val = -expected_y_val + primal_x

    assert isinstance(primal_outputs, dict)
    assert np.isclose(primal_outputs['hi'], expected_z_val)
    assert isinstance(primal_outputs['there'], list)
    assert np.isclose(primal_outputs['there'][0], primal_x)
    assert np.isclose(primal_outputs['there'][1], expected_y_val)

    # Expected tangent outputs (derivatives of outputs w.r.t x, multiplied by tangent_x_dot):
    # Let f_hi(x) = x - 2*sin(x) => f_hi'(x) = 1 - 2*cos(x)
    # Let f_there0(x) = x => f_there0'(x) = 1
    # Let f_there1(x) = 2*sin(x) => f_there1'(x) = 2*cos(x)
    # All multiplied by tangent_x_dot (which is 1.0)

    expected_tangent_hi = (1.0 - 2.0 * np.cos(primal_x)) * tangent_x_dot
    expected_tangent_there0 = 1.0 * tangent_x_dot
    expected_tangent_there1 = (2.0 * np.cos(primal_x)) * tangent_x_dot

    assert isinstance(tangent_outputs, dict)
    assert np.isclose(tangent_outputs['hi'], expected_tangent_hi)
    assert isinstance(tangent_outputs['there'], list)
    assert np.isclose(tangent_outputs['there'][0], expected_tangent_there0)
    assert np.isclose(tangent_outputs['there'][1], expected_tangent_there1)

# Test custom pytree node if any are defined or needed.
# For now, assuming standard dict, list, tuple are covered.
class MyCustomNode:
    def __init__(self, a, b):
        self.a = a
        self.b = b

    def __repr__(self):
        return f"MyCustomNode(a={self.a}, b={self.b})"

def my_custom_to_iter(node):
    return (None, [node.a, node.b])

def my_custom_from_iter(metadata, children_iter): # Renamed to children_iter for clarity
    # children_iter is an iterator yielding the child values
    return MyCustomNode(next(children_iter), next(children_iter))

def test_custom_pytree_node():
    # Register, then unregister to keep tests isolated if node_types is global
    original_node_types = node_types.copy()
    try:
        register_pytree_node(MyCustomNode, my_custom_to_iter, my_custom_from_iter)

        custom_obj = MyCustomNode(10, MyCustomNode(20, 30))
        pytree = {'custom': custom_obj, 'other': 40}

        flat, treedef = tree_flatten(pytree)
        expected_flat = [10, 20, 30, 40]
        assert flat == expected_flat, f"Expected {expected_flat}, got {flat}"

        unflattened = tree_unflatten(treedef, flat)
        
        assert isinstance(unflattened['custom'], MyCustomNode)
        assert unflattened['custom'].a == 10
        assert isinstance(unflattened['custom'].b, MyCustomNode)
        assert unflattened['custom'].b.a == 20
        assert unflattened['custom'].b.b == 30
        assert unflattened['other'] == 40

    finally:
        # Unregister by restoring original node_types
        node_types.clear()
        node_types.update(original_node_types)

def test_jvp_with_custom_pytree_output():
    original_node_types = node_types.copy()
    try:
        register_pytree_node(MyCustomNode, my_custom_to_iter, my_custom_from_iter)

        def f_custom_out(x):
            return MyCustomNode(mul(x, 2.0), sin(x))

        primal_x = 1.5
        tangent_x_dot = 1.0

        primal_out_custom, tangent_out_custom = jvp(f_custom_out, (primal_x,), (tangent_x_dot,))

        # Expected primal: MyCustomNode(1.5*2, sin(1.5))
        assert isinstance(primal_out_custom, MyCustomNode)
        assert np.isclose(primal_out_custom.a, primal_x * 2.0)
        assert np.isclose(primal_out_custom.b, np.sin(primal_x))

        # Expected tangent: MyCustomNode(d(2x)/dx * x_dot, d(sin(x))/dx * x_dot)
        # MyCustomNode(2.0 * x_dot, cos(x) * x_dot)
        assert isinstance(tangent_out_custom, MyCustomNode)
        assert np.isclose(tangent_out_custom.a, 2.0 * tangent_x_dot)
        assert np.isclose(tangent_out_custom.b, np.cos(primal_x) * tangent_x_dot)

    finally:
        node_types.clear()
        node_types.update(original_node_types)
