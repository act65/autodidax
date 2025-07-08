import numpy as np
# from functools import partial # Not used
# from typing import List # Not used

from autodidax.core.primitives import add_p, add
from autodidax.core.tracer import new_main
# from autodidax.utils.prog import typecheck_jaxpr, eval_jaxpr # Not used
# from autodidax.core.array import ConcreteArray, ShapedArray, get_aval, raise_to_shaped # Not used

from autodidax.tools.vmap import vmap
# from autodidax.tools.eval import evalf # Not used
from autodidax.interpreters.batch import BatchTrace, BatchTracer, vmap_rules, binop_batching_rule # Removed not_mapped as it's not used


def test_batch_add():
    x_val = np.array([1., 2., 3.])
    y_val = np.array([4., 5., 6.])
    expected_z = np.array([5., 7., 9.])

    with new_main(BatchTrace) as main:
        # Assuming BatchTrace needs no global_data, or it's handled by new_main default
        trace = BatchTrace(main) # main.trace_type(main) might be more robust if new_main evolves
        x_tracer = BatchTracer(trace, x_val, 0) # Map over axis 0
        y_tracer = BatchTracer(trace, y_val, 0) # Map over axis 0

        # Assuming `add_p` is the primitive for `add`
        # The '1' for num_carry seems to be related to how many non-batched results there are.
        # For typical element-wise ops, results are batched if inputs are.
        # The vmap_rule for add_p should handle this.
        # Let's assume (batched_outputs,), (axes_for_batched_outputs,) = rule(...)
        # The vmap_rule (partial(binop_batching_rule, add)) expects (axis_size, vals_in, dims_in)
        # vals_in are the actual numpy arrays, not tracers.
        # axis_size is the size of the batched dimension.
        axis_size = x_val.shape[0]
        (z_val,), (z_axis,) = vmap_rules[add_p](axis_size, [x_tracer.val, y_tracer.val], [x_tracer.batch_dim, y_tracer.batch_dim])

    assert z_axis == 0 # Expecting the output to be batched along axis 0
    assert np.allclose(z_val, expected_z) # z_val is the direct output value


def test_batch_add_alone():
    x_val = np.array([1., 2., 3.])
    y_val = np.array([4., 5., 6.])
    expected_z = np.array([5., 7., 9.])

    # The `add` here is the Python function `autodidax.core.primitives.add`
    # binop_batching_rule expects (op, axis_size, vals_in, dims_in)
    axis_size = x_val.shape[0]
    (z_val,), (z_axis,) = binop_batching_rule(add, axis_size, [x_val, y_val], [0, 0])

    assert z_axis == 0 # Expecting the output to be batched along axis 0
    assert np.allclose(z_val, expected_z)


def test_vmap_add_one_to_scalar():
    def add_one_to_a_scalar(scalar_arg):
        # This assertion is inside the mapped function, will run for each element
        assert np.ndim(scalar_arg) == 0
        return 1 + scalar_arg

    vector_in = np.arange(3.) # array([0., 1., 2.])
    expected_vector_out = np.array([1., 2., 3.])

    # vmap maps add_one_to_a_scalar over vector_in, taking elements from axis 0
    vector_out = vmap(add_one_to_a_scalar, in_axes=(0,))(vector_in)

    assert np.allclose(vector_out, expected_vector_out)


from autodidax.core.primitives import reduce_sum # Import reduce_sum

def test_vmap_sum_rows_of_matrix(): # Renamed for clarity
    def sum_row_plus_one(row_vector): # Changed parameter name for clarity
        # This assertion is inside the mapped function
        assert np.ndim(row_vector) == 1
        # Use the system's reduce_sum primitive
        return reduce_sum(1 + row_vector, axis=0)

    matrix_in = np.ones((3,3 ))
    # matrix_in:
    # [[1., 1., 1.],
    #  [1., 1., 1.],
    #  [1., 1., 1.]]
    # After (1 + row_vector):
    # [[2., 2., 2.], sum = 6
    #  [2., 2., 2.], sum = 6
    #  [2., 2., 2.]] sum = 6
    expected_vector_out = np.array([6., 6., 6.])

    # vmap maps sum_row_plus_one over matrix_in, taking rows (axis 0)
    vector_out = vmap(sum_row_plus_one, in_axes=(0,))(matrix_in)

    assert np.allclose(vector_out, expected_vector_out)
