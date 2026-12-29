from autodidax.core.array import get_aval
from autodidax.core.primitives import normalize_axes
from autodidax.core.tracer import new_main
from autodidax.core.utils import full_raise, unzip2
from autodidax.utils.tree import tree_flatten, tree_unflatten, flatten_fun
from autodidax.interpreters.batch import move_batch_axis, BatchTrace, BatchTracer, not_mapped

def vmap_flat(f, in_axes, *args):
    in_axes = [ax if ax is not_mapped else normalize_axes((ax,), get_aval(x).ndim)[0]
               for x, ax in zip(args, in_axes)]
    sizes = {get_aval(x).shape[ax] for x, ax in zip(args, in_axes) if ax is not not_mapped}
    if len(sizes) != 1:
        raise ValueError(f"vmap needs exactly one size for the mapped axes, got {sorted(sizes)}")
    axis_size, = sizes
    with new_main(BatchTrace, axis_size) as main:
        trace = BatchTrace(main)
        tracers_in = [BatchTracer(trace, x, ax) if ax is not not_mapped else x
                        for x, ax in zip(args, in_axes)]
        outs = f(*tracers_in)
        tracers_out = [full_raise(trace, out) for out in outs]
        vals_out, bdims_out = unzip2((t.val, t.batch_dim) for t in tracers_out)
        outs_transposed = [move_batch_axis(axis_size, bdim, 0, val_out)
                            for val_out, bdim in zip(vals_out, bdims_out)]
    return outs_transposed

def vmap(f, in_axes=0):
    """
    in_axes: an int for every argument, or a pytree that matches the arguments,
    with None for the ones that are not mapped.
    """
    def batched_f(*args):
        args_flat, in_tree = tree_flatten(args)
        if isinstance(in_axes, int):
            in_axes_flat = [in_axes] * len(args_flat)
        else:
            in_axes_flat, in_tree2 = tree_flatten(in_axes)
            if in_tree != in_tree2: raise TypeError
        f_flat, out_tree = flatten_fun(f, in_tree)
        outs_flat = vmap_flat(f_flat, in_axes_flat, *args_flat)
        return tree_unflatten(out_tree(), outs_flat)
    return batched_f
