import warp as wp

import numpy as np

import torch

from sim.interp import *


@wp.kernel
def conv2d_periodic_kernel(
    a: wp.array2d(dtype=wp.float32),
    b: wp.array2d(dtype=wp.float32),
    c: wp.array2d(dtype=wp.float32),
):
    i, j = wp.tid()
    Na = a.shape
    Nb = b.shape
    oft = wp.vec2i(Na[0] - (Nb[0] - 1) // 2, Na[1] - (Nb[1] - 1) // 2)
    s = wp.float32(0)
    for ii in range(Nb[0]):
        for jj in range(Nb[1]):
            x = (i + ii + oft[0]) % Na[0]
            y = (j + jj + oft[1]) % Na[1]
            s += a[x, y] * b[ii, jj]
    c[i, j] = s


def conv2d_periodic_wp(a, b, c):
    wp.launch(
        kernel=conv2d_periodic_kernel,
        dim=a.shape,
        inputs=[a, b, c],
    )


@wp.kernel
def conv2d_pad_kernel(
    a: wp.array2d(dtype=wp.float32),
    b: wp.array2d(dtype=wp.float32),
    c: wp.array2d(dtype=wp.float32),
    padval: float,
):
    i, j = wp.tid()
    Na = a.shape
    Nb = b.shape
    oft = wp.vec2i(-(Nb[0] - 1) // 2, -(Nb[1] - 1) // 2)
    s = wp.float32(0)
    for ii in range(Nb[0]):
        for jj in range(Nb[1]):
            x = i + ii + oft[0]
            y = j + jj + oft[1]
            if idx_valid_2d_func(Na, wp.vec2i(x, y)):
                s += a[x, y] * b[ii, jj]
            else:
                s += padval * b[ii, jj]
    c[i, j] = s


def conv2d_pad_wp(a, b, c, padval=0.0):
    wp.launch(
        kernel=conv2d_pad_kernel,
        dim=a.shape,
        inputs=[a, b, c, padval],
    )


@wp.kernel
def conv2d_replicate_kernel(
    a: wp.array2d(dtype=wp.float32),
    b: wp.array2d(dtype=wp.float32),
    c: wp.array2d(dtype=wp.float32),
):
    i, j = wp.tid()
    Na = a.shape
    Nb = b.shape
    oft = wp.vec2i(-(Nb[0] - 1) // 2, -(Nb[1] - 1) // 2)
    s = wp.float32(0)
    for ii in range(Nb[0]):
        for jj in range(Nb[1]):
            x = i + ii + oft[0]
            y = j + jj + oft[1]
            val = lookup2d_func(a, x, y)
            s += val * b[ii, jj]
    c[i, j] = s


def conv2d_replicate_wp(a, b, c):
    wp.launch(
        kernel=conv2d_replicate_kernel,
        dim=a.shape,
        inputs=[a, b, c],
    )


def conv2d_gaussian_filter(size, sigma=1.0):
    x = np.arange(size) - size // 2
    kernel = np.exp(-(x**2) / (2 * sigma**2))
    kernel /= np.sum(kernel)
    kernel = np.outer(kernel, kernel)
    return kernel.astype(np.float32)
