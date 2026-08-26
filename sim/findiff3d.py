import warp as wp

from sim.interp import idx_valid_3d_func, lookup3d_func


@wp.func
def fst_central_func(f0: float, f2: float):
    return f2 - f0


@wp.func
def fst_forward_func(f0: float, f1: float, f2: float):
    return 4.0 * f1 - 3.0 * f0 - f2


@wp.func
def fst_backward_func(f0: float, f1: float, f2: float):
    return 3.0 * f2 - 4.0 * f1 + f0


@wp.func
def offindex_func(
    f: wp.array3d(dtype=wp.float32),
    idx: wp.vec3i,
    axis: int,
    offset: int,
):
    idx1 = idx
    idx1[axis] += offset
    return f[idx1.x, idx1.y, idx1.z]


@wp.func
def fst_drv_func(
    f: wp.array3d(dtype=wp.float32),
    idx: wp.vec3i,
    axis: int,
    dx: float,
):
    if idx[axis] == 0:
        return (
            fst_forward_func(
                offindex_func(f, idx, axis, 0),
                offindex_func(f, idx, axis, 1),
                offindex_func(f, idx, axis, 2),
            )
            / dx
            * 0.5
        )
    elif idx[axis] == f.shape[axis] - 1:
        return (
            fst_backward_func(
                offindex_func(f, idx, axis, -2),
                offindex_func(f, idx, axis, -1),
                offindex_func(f, idx, axis, 0),
            )
            / dx
            * 0.5
        )
    else:
        return (
            fst_central_func(
                offindex_func(f, idx, axis, -1),
                offindex_func(f, idx, axis, 1),
            )
            / dx
            * 0.5
        )


@wp.func
def grad_func(
    f: wp.array3d(dtype=wp.float32),
    idx: wp.vec3i,
    dx: float,
):
    grad = wp.vec3f(
        fst_drv_func(f, idx, 0, dx),
        fst_drv_func(f, idx, 1, dx),
        fst_drv_func(f, idx, 2, dx),
    )
    return wp.normalize(grad)
