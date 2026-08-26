import warp as wp

from typing import Any


@wp.kernel
def add_array3d_kernel(
    a: wp.array3d(dtype=Any),
    b: wp.array3d(dtype=Any),
    c: wp.array3d(dtype=Any),
    t: float,
):
    i, j, k = wp.tid()
    c[i, j, k] = a[i, j, k] + b[i, j, k] * t


def add_array3d(a, b, c, t):
    wp.launch(
        kernel=add_array3d_kernel,
        dim=a.shape,
        inputs=[a, b, c, t],
    )


@wp.kernel
def add_array2d_kernel(
    a: wp.array2d(dtype=Any),
    b: wp.array2d(dtype=Any),
    c: wp.array2d(dtype=Any),
    t: float,
):
    i, j = wp.tid()
    c[i, j] = a[i, j] + b[i, j] * t


def add_array2d(a, b, c, t):
    wp.launch(
        kernel=add_array2d_kernel,
        dim=a.shape,
        inputs=[a, b, c, t],
    )


@wp.kernel
def scale_array2d_kernel(
    a: wp.array2d(dtype=Any),
    b: wp.array2d(dtype=Any),
    t: float,
):
    i, j = wp.tid()
    b[i, j] = a[i, j] * t


def scale_array2d(a, b, t):
    wp.launch(
        kernel=scale_array2d_kernel,
        dim=a.shape,
        inputs=[a, b, t],
    )


@wp.kernel
def add_const_3d_kernel(
    a: wp.array3d(dtype=Any),
    b: wp.array3d(dtype=Any),
    c: Any,
):
    i, j, k = wp.tid()
    b[i, j, k] = a[i, j, k] + c


def add_const_3d(a, b, c):
    wp.launch(
        kernel=add_const_3d_kernel,
        dim=a.shape,
        inputs=[a, b, c],
    )
