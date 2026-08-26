import warp as wp

from typing import Any


@wp.func
def N_1_func(x: wp.float32):
    abs_x = wp.abs(x)
    return wp.where(abs_x < 1.0, 1.0 - abs_x, 0.0)


@wp.func
def dN_1_func(x: wp.float32):
    return wp.where(x < 0.0, 1.0, -1.0)


@wp.func
def N_2_func(x: wp.float32):
    ret = 0.0
    abs_x = wp.abs(x)
    if abs_x < 0.5:
        ret = 0.75 - abs_x * abs_x
    elif abs_x < 1.5:
        ret = 0.5 * (abs_x - 1.5) * (abs_x - 1.5)
    return ret


@wp.func
def dN_2_func(x: wp.float32):
    ret = 0.0
    abs_x = wp.abs(x)
    if abs_x < 0.5:
        ret = -2.0 * abs_x
    elif abs_x < 1.5:
        ret = abs_x - 1.5
    return wp.where(x < 0.0, -ret, ret)


@wp.func
def lookup2d_func(f: Any, i: int, j: int):
    size = f.shape
    ic = wp.clamp(i, 0, size[0] - 1)
    jc = wp.clamp(j, 0, size[1] - 1)
    return f[ic, jc]


@wp.func
def lookup3d_func(f: Any, i: int, j: int, k: int):
    size = f.shape
    ic = wp.clamp(i, 0, size[0] - 1)
    jc = wp.clamp(j, 0, size[1] - 1)
    kc = wp.clamp(k, 0, size[2] - 1)
    return f[ic, jc, kc]


@wp.func
def interp_1_3d_func(
    f: Any, pos: wp.vec3f, dx: float, gridoff: wp.vec3f, globoff: wp.vec3f
):
    eps = 1e-5
    size = f.shape

    uvw = pos / dx - gridoff - globoff
    u = uvw.x
    v = uvw.y
    w = uvw.z
    u = wp.clamp(u, 0.0, float(size[0]) - 1.0 - eps)
    v = wp.clamp(v, 0.0, float(size[1]) - 1.0 - eps)
    w = wp.clamp(w, 0.0, float(size[2]) - 1.0 - eps)
    uf = wp.floor(u)
    vf = wp.floor(v)
    wf = wp.floor(w)
    ui = int(uf + eps)
    vi = int(vf + eps)
    wi = int(wf + eps)

    ret = 0.0 * f[0, 0, 0]

    for ii in range(wp.static(2)):
        for jj in range(wp.static(2)):
            for kk in range(wp.static(2)):
                x_p_x_i = u - float(ui + ii)
                y_p_y_i = v - float(vi + jj)
                z_p_z_i = w - float(wi + kk)
                value = lookup3d_func(f, ui + ii, vi + jj, wi + kk)
                ret += value * N_1_func(x_p_x_i) * N_1_func(y_p_y_i) * N_1_func(z_p_z_i)

    return ret


@wp.func
def interp_1_2d_func(
    f: Any, pos: wp.vec2f, dx: float, gridoff: wp.vec2f, globoff: wp.vec2f
):
    eps = 1e-5
    size = f.shape

    uvw = pos / dx - gridoff - globoff
    u = uvw.x
    v = uvw.y
    u = wp.clamp(u, 0.0, float(size[0]) - 1.0 - eps)
    v = wp.clamp(v, 0.0, float(size[1]) - 1.0 - eps)
    uf = wp.floor(u)
    vf = wp.floor(v)
    ui = int(uf + eps)
    vi = int(vf + eps)

    ret = 0.0 * f[0, 0]

    for ii in range(wp.static(2)):
        for jj in range(wp.static(2)):
            x_p_x_i = u - float(ui + ii)
            y_p_y_i = v - float(vi + jj)
            value = lookup2d_func(f, ui + ii, vi + jj)
            ret += value * N_1_func(x_p_x_i) * N_1_func(y_p_y_i)

    return ret


@wp.func
def interp_2_3d_func(
    f: Any, pos: wp.vec3f, dx: float, gridoff: wp.vec3f, globoff: wp.vec3f
):
    eps = 1e-5
    size = f.shape

    uvw = pos / dx - gridoff - globoff
    u = uvw.x
    v = uvw.y
    w = uvw.z
    u = wp.clamp(u, 0.5 + eps, float(size[0]) - 1.5 - eps)
    v = wp.clamp(v, 0.5 + eps, float(size[1]) - 1.5 - eps)
    w = wp.clamp(w, 0.5 + eps, float(size[2]) - 1.5 - eps)
    uf = wp.floor(u + 0.5)
    vf = wp.floor(v + 0.5)
    wf = wp.floor(w + 0.5)
    ui = int(uf + eps)
    vi = int(vf + eps)
    wi = int(wf + eps)

    ret = 0.0 * f[0, 0, 0]

    for ii in range(wp.static(3)):
        for jj in range(wp.static(3)):
            for kk in range(wp.static(3)):
                x_p_x_i = u - float(ui + ii - 1)
                y_p_y_i = v - float(vi + jj - 1)
                z_p_z_i = w - float(wi + kk - 1)
                value = lookup3d_func(f, ui + ii - 1, vi + jj - 1, wi + kk - 1)
                ret += value * N_2_func(x_p_x_i) * N_2_func(y_p_y_i) * N_2_func(z_p_z_i)

    return ret


@wp.func
def interp_umac_1_3d_func(
    ux: wp.array3d(dtype=wp.float32),
    uy: wp.array3d(dtype=wp.float32),
    uz: wp.array3d(dtype=wp.float32),
    pos: wp.vec3f,
    dx: float,
    globoff: wp.vec3f,
):
    ux_ = interp_1_3d_func(ux, pos, dx, wp.vec3f(0.0, 0.5, 0.5), globoff)
    uy_ = interp_1_3d_func(uy, pos, dx, wp.vec3f(0.5, 0.0, 0.5), globoff)
    uz_ = interp_1_3d_func(uz, pos, dx, wp.vec3f(0.5, 0.5, 0.0), globoff)
    return wp.vec3f(ux_, uy_, uz_)


@wp.func
def interp_umac_2_3d_func(
    ux: wp.array3d(dtype=wp.float32),
    uy: wp.array3d(dtype=wp.float32),
    uz: wp.array3d(dtype=wp.float32),
    pos: wp.vec3f,
    dx: float,
    globoff: wp.vec3f,
):
    ux_ = interp_2_3d_func(ux, pos, dx, wp.vec3f(0.0, 0.5, 0.5), globoff)
    uy_ = interp_2_3d_func(uy, pos, dx, wp.vec3f(0.5, 0.0, 0.5), globoff)
    uz_ = interp_2_3d_func(uz, pos, dx, wp.vec3f(0.5, 0.5, 0.0), globoff)
    return wp.vec3f(ux_, uy_, uz_)


@wp.func
def idx_valid_3d_func(
    res: Any,
    idx: wp.vec3i,
):
    return (
        idx.x >= 0
        and idx.x < res[0]
        and idx.y >= 0
        and idx.y < res[1]
        and idx.z >= 0
        and idx.z < res[2]
    )


@wp.func
def idx_valid_2d_func(
    res: Any,
    idx: wp.vec2i,
):
    return idx.x >= 0 and idx.x < res[0] and idx.y >= 0 and idx.y < res[1]
