import warp as wp

import numpy as np
import torch
from expio import Exporter

from sim.common import *

from sim.interp import *

from sim.fluid3d import cal_laplace_2d

from sim.wave_solver import WaveSolver

from sim.conv import *
from sim.spectrum import *

PI = wp.constant(3.14159265358979)


@wp.kernel
def sample_phi_kernel(
    phi: wp.array3d(dtype=wp.float32),
    height: wp.array2d(dtype=wp.float32),
    grid_globoff: wp.vec3f,
    wave_globoff: wp.vec2f,
    grid_dx: float,
    wave_dx: float,
):
    i, j, k = wp.tid()
    pos = (
        wp.vec3f(float(i), float(j), float(k)) + wp.vec3f(0.5, 0.5, 0.5) + grid_globoff
    ) * grid_dx
    h = interp_1_2d_func(
        height,
        wp.vec2f(pos.x, pos.z),
        wave_dx,
        wp.vec2f(0.5, 0.5),
        wave_globoff,
    )
    phi[i, j, k] = pos.y - h


def sample_phi(wave, fluid):
    wp.launch(
        kernel=sample_phi_kernel,
        dim=fluid._levelset._phi.shape,
        inputs=[
            fluid._levelset._phi,
            wp.from_torch(wave._height),
            fluid._globoff,
            wave._globoff,
            float(fluid._dx),
            float(wave._dx),
        ],
    )


@wp.kernel
def sample_phi_fab_kernel(
    phi: wp.array3d(dtype=wp.float32),
    cell_type: wp.array3d(dtype=wp.uint8),
    height: wp.array2d(dtype=wp.float32),
    grid_globoff: wp.vec3f,
    wave_globoff: wp.vec2f,
    grid_dx: float,
    wave_dx: float,
):
    i, j, k = wp.tid()
    if cell_type[i, j, k] == CellType.FAB:
        pos = (
            wp.vec3f(float(i), float(j), float(k))
            + wp.vec3f(0.5, 0.5, 0.5)
            + grid_globoff
        ) * grid_dx
        h = interp_1_2d_func(
            height,
            wp.vec2f(pos.x, pos.z),
            wave_dx,
            wp.vec2f(0.5, 0.5),
            wave_globoff,
        )
        phi[i, j, k] = pos.y - h


def sample_phi_fab(wave, fluid):
    wp.launch(
        kernel=sample_phi_fab_kernel,
        dim=fluid._levelset._phi.shape,
        inputs=[
            fluid._levelset._phi,
            fluid._cell_type,
            wp.from_torch(wave._height),
            fluid._globoff,
            wave._globoff,
            float(fluid._dx),
            float(wave._dx),
        ],
    )


@wp.kernel
def blend_fab_phi_export_kernel(
    phi_src: wp.array3d(dtype=wp.float32),
    phi_dst: wp.array3d(dtype=wp.float32),
    cell_type: wp.array3d(dtype=wp.uint8),
    wave_height: wp.array2d(dtype=wp.float32),
    fluid_height: wp.array2d(dtype=wp.float32),
    grid_globoff: wp.vec3f,
    wave_globoff: wp.vec2f,
    grid_dx: float,
    wave_dx: float,
    fab_bandwidth: int,
):
    i, j, k = wp.tid()
    if cell_type[i, j, k] != CellType.FAB:
        phi_dst[i, j, k] = phi_src[i, j, k]
    else:
        pos = (
            wp.vec3f(float(i), float(j), float(k))
            + wp.vec3f(0.5, 0.5, 0.5)
            + grid_globoff
        ) * grid_dx
        h_wave = interp_1_2d_func(
            wave_height,
            wp.vec2f(pos.x, pos.z),
            wave_dx,
            wp.vec2f(0.5, 0.5),
            wave_globoff,
        )
        # Layer index in the xz FAB ring: 0 = outermost, fab_bandwidth-1 = innermost.
        nx = cell_type.shape[0]
        nz = cell_type.shape[2]
        d = wp.min(wp.min(i, nx - 1 - i), wp.min(k, nz - 1 - k))
        denom = float(fab_bandwidth - 1)
        if denom < 1.0:
            denom = 1.0
        t = float(d) / denom
        if t < 0.0:
            t = 0.0
        if t > 1.0:
            t = 1.0
        alpha = 0.5 * (1.0 - wp.cos(PI * t))
        # Clamp to FLUID interior columns so fluid_height isn't read from the
        # outer FAB ring (those entries are stale wave-reflected values).
        i_f = wp.clamp(i, fab_bandwidth, nx - 1 - fab_bandwidth)
        k_f = wp.clamp(k, fab_bandwidth, nz - 1 - fab_bandwidth)
        h_fluid = fluid_height[i_f, k_f]
        h = (1.0 - alpha) * h_wave + alpha * h_fluid
        phi_dst[i, j, k] = pos.y - h


def blend_fab_phi_export(wave, fluid, phi_dst):
    wp.launch(
        kernel=blend_fab_phi_export_kernel,
        dim=fluid._levelset._phi.shape,
        inputs=[
            fluid._levelset._phi,
            phi_dst,
            fluid._cell_type,
            wp.from_torch(wave._height),
            fluid._height,
            fluid._globoff,
            wave._globoff,
            float(fluid._dx),
            float(wave._dx),
            int(fluid._fab_bandwidth),
        ],
    )


@wp.func
def interp_depth_1_2d_func(
    f: wp.array3d(dtype=wp.float32),
    pos: wp.vec2f,
    dx: float,
    gridoff: wp.vec2f,
    globoff: wp.vec2f,
    l: int,
):
    eps = 1e-5
    size = f.shape

    uvw = pos / dx - gridoff - globoff
    u = uvw.x
    v = uvw.y
    u = wp.clamp(u, 0.0, float(size[1]) - 1.0 - eps)
    v = wp.clamp(v, 0.0, float(size[2]) - 1.0 - eps)
    uf = wp.floor(u)
    vf = wp.floor(v)
    ui = int(uf + eps)
    vi = int(vf + eps)

    ret = 0.0

    for ii in range(wp.static(2)):
        for jj in range(wp.static(2)):
            x_p_x_i = u - float(ui + ii)
            y_p_y_i = v - float(vi + jj)
            value = lookup3d_func(f, l, ui + ii, vi + jj)
            ret += value * N_1_func(x_p_x_i) * N_1_func(y_p_y_i)

    return ret


@wp.kernel
def sample_uaxis_kernel(
    cell_type: wp.array3d(dtype=wp.uint8),
    uaxis: wp.array3d(dtype=wp.float32),
    ctype: int,
    height: wp.array2d(dtype=wp.float32),
    duaxis: wp.array3d(dtype=wp.float32),
    grid_globoff: wp.vec3f,
    wave_globoff: wp.vec2f,
    grid_dx: float,
    wave_dx: float,
    dx_depth: float,
    bandwidth: float,
    axis: int,
):
    eps = 1e-5
    i, j, k = wp.tid()
    idx = wp.vec3i(i, j, k)
    idx1 = wp.vec3i(i, j, k)
    idx1[axis] -= 1
    flag = False
    if idx_valid_3d_func(cell_type.shape, idx):
        if cell_type[idx.x, idx.y, idx.z] == ctype:
            flag = True
    if idx_valid_3d_func(cell_type.shape, idx1):
        if cell_type[idx1.x, idx1.y, idx1.z] == ctype:
            flag = True
    if flag:
        gridoff = wp.vec3f(0.5, 0.5, 0.5)
        gridoff[axis] = 0.0
        pos = (
            wp.vec3f(float(i), float(j), float(k)) + gridoff + grid_globoff
        ) * grid_dx
        depth = (
            interp_1_2d_func(
                height,
                wp.vec2f(pos.x, pos.z),
                wave_dx,
                wp.vec2f(0.5, 0.5),
                wave_globoff,
            )
            - pos.y
        )

        if depth > -bandwidth * grid_dx:
            d = depth / dx_depth
            d = wp.clamp(d, 0.0, float(duaxis.shape[0]) - 1.0 - eps)

            df = wp.floor(d)
            di = int(df + eps)
            fact = d - df

            u0 = interp_depth_1_2d_func(
                duaxis,
                wp.vec2f(pos.x, pos.z),
                wave_dx,
                wp.vec2f(0.5, 0.5),
                wave_globoff,
                di,
            )
            u1 = interp_depth_1_2d_func(
                duaxis,
                wp.vec2f(pos.x, pos.z),
                wave_dx,
                wp.vec2f(0.5, 0.5),
                wave_globoff,
                di + 1,
            )
            u = (1.0 - fact) * u0 + fact * u1
            uaxis[i, j, k] = u
        else:
            uaxis[i, j, k] = 0.0


@wp.kernel
def blend_height_kernel(
    grid_height: wp.array2d(dtype=wp.float32),
    wave_height: wp.array2d(dtype=wp.float32),
    grid_globoff: wp.vec3f,
    wave_globoff: wp.vec2f,
    grid_dx: float,
    wave_dx: float,
    fab_bandwidth: int,
    blend_bandwidth: int,
    height_coef: float,
    blend_mode: int,
):
    i, k = wp.tid()

    pos = (wp.vec2f(float(i), float(k)) + wp.vec2f(0.5, 0.5) + wave_globoff) * wave_dx

    fidx = pos / grid_dx - wp.vec2f(0.5, 0.5) - wp.vec2f(grid_globoff.x, grid_globoff.z)

    u = fidx.x
    v = fidx.y

    if (
        u >= float(fab_bandwidth)
        and u <= float(grid_height.shape[0] - 1 - fab_bandwidth)
        and v >= float(fab_bandwidth)
        and v <= float(grid_height.shape[1] - 1 - fab_bandwidth)
    ):
        if u < float(blend_bandwidth + fab_bandwidth):
            il = u - float(fab_bandwidth)
            if blend_mode == 0:
                coefi = float(il) / float(blend_bandwidth)
            else:
                coefi = 0.5 * (1.0 - wp.cos(PI * float(il) / float(blend_bandwidth)))
        elif u >= float(grid_height.shape[0] - blend_bandwidth - fab_bandwidth):
            ir = float(grid_height.shape[0] - fab_bandwidth - 1) - u
            if blend_mode == 0:
                coefi = float(ir) / float(blend_bandwidth)
            else:
                coefi = 0.5 * (1.0 - wp.cos(PI * float(ir) / float(blend_bandwidth)))
        else:
            coefi = 1.0
        if v < float(blend_bandwidth + fab_bandwidth):
            kl = v - float(fab_bandwidth)
            if blend_mode == 0:
                coefk = float(kl) / float(blend_bandwidth)
            else:
                coefk = 0.5 * (1.0 - wp.cos(PI * float(kl) / float(blend_bandwidth)))
        elif v >= float(grid_height.shape[1] - blend_bandwidth - fab_bandwidth):
            kr = float(grid_height.shape[1] - fab_bandwidth - 1) - v
            if blend_mode == 0:
                coefk = float(kr) / float(blend_bandwidth)
            else:
                coefk = 0.5 * (1.0 - wp.cos(PI * float(kr) / float(blend_bandwidth)))
        else:
            coefk = 1.0
        coef = wp.min(coefi, coefk)
        coef = wp.clamp(coef, 0.0, 1.0)
        gh = interp_1_2d_func(
            grid_height,
            pos,
            grid_dx,
            wp.vec2f(0.5, 0.5),
            wp.vec2f(grid_globoff.x, grid_globoff.z),
        )
        h = (1.0 - coef) * wave_height[i, k] + coef * gh
        wave_height[i, k] = (1.0 - height_coef) * h + wave_height[i, k] * height_coef


@wp.kernel
def blend_vel_kernel(
    grid_height: wp.array2d(dtype=wp.float32),
    wave_height: wp.array2d(dtype=wp.float32),
    grid_uy: wp.array2d(dtype=wp.float32),
    wave_uy: wp.array2d(dtype=wp.float32),
    grid_globoff: wp.vec3f,
    wave_globoff: wp.vec2f,
    grid_dx: float,
    wave_dx: float,
    fab_bandwidth: int,
    blend_bandwidth: int,
    vel_coef: float,
    blend_mode: int,
):
    i, k = wp.tid()

    pos = (wp.vec2f(float(i), float(k)) + wp.vec2f(0.5, 0.5) + wave_globoff) * wave_dx

    fidx = pos / grid_dx - wp.vec2f(0.5, 0.5) - wp.vec2f(grid_globoff.x, grid_globoff.z)

    u = fidx.x
    v = fidx.y

    if (
        u >= float(fab_bandwidth)
        and u <= float(grid_height.shape[0] - 1 - fab_bandwidth)
        and v >= float(fab_bandwidth)
        and v <= float(grid_height.shape[1] - 1 - fab_bandwidth)
    ):
        if u < float(blend_bandwidth + fab_bandwidth):
            il = u - float(fab_bandwidth)
            if blend_mode == 0:
                coefi = float(il) / float(blend_bandwidth)
            else:
                coefi = 0.5 * (1.0 - wp.cos(PI * float(il) / float(blend_bandwidth)))
        elif u >= float(grid_height.shape[0] - blend_bandwidth - fab_bandwidth):
            ir = float(grid_height.shape[0] - fab_bandwidth - 1) - u
            if blend_mode == 0:
                coefi = float(ir) / float(blend_bandwidth)
            else:
                coefi = 0.5 * (1.0 - wp.cos(PI * float(ir) / float(blend_bandwidth)))
        else:
            coefi = 1.0
        if v < float(blend_bandwidth + fab_bandwidth):
            kl = v - float(fab_bandwidth)
            if blend_mode == 0:
                coefk = float(kl) / float(blend_bandwidth)
            else:
                coefk = 0.5 * (1.0 - wp.cos(PI * float(kl) / float(blend_bandwidth)))
        elif v >= float(grid_height.shape[1] - blend_bandwidth - fab_bandwidth):
            kr = float(grid_height.shape[1] - fab_bandwidth - 1) - v
            if blend_mode == 0:
                coefk = float(kr) / float(blend_bandwidth)
            else:
                coefk = 0.5 * (1.0 - wp.cos(PI * float(kr) / float(blend_bandwidth)))
        else:
            coefk = 1.0
        coef = wp.min(coefi, coefk)
        coef = wp.clamp(coef, 0.0, 1.0)
        gvel = interp_1_2d_func(
            grid_uy,
            pos,
            grid_dx,
            wp.vec2f(0.5, 0.5),
            wp.vec2f(grid_globoff.x, grid_globoff.z),
        )
        vel = (1.0 - coef) * wave_uy[i, k] + coef * gvel
        wave_uy[i, k] = (1.0 - vel_coef) * vel + wave_uy[i, k] * vel_coef


# ---------------------------------------------------------------
# Generic 2D field interpolation: fluid grid → wave grid
# ---------------------------------------------------------------

@wp.kernel
def interp_field_to_wave_kernel(
    src: wp.array2d(dtype=wp.float32),
    dst: wp.array2d(dtype=wp.float32),
    src_globoff_xz: wp.vec2f,
    src_dx: float,
    dst_globoff: wp.vec2f,
    dst_dx: float,
):
    """Bilinearly interpolate a 2D fluid-grid field onto the wave grid."""
    i, k = wp.tid()
    pos = (wp.vec2f(float(i), float(k)) + wp.vec2f(0.5, 0.5) + dst_globoff) * dst_dx
    val = interp_1_2d_func(
        src, pos, src_dx, wp.vec2f(0.5, 0.5), src_globoff_xz
    )
    dst[i, k] = val


# ---------------------------------------------------------------
# Relaxation zone: sample fluid targets and build σ(x) mask
# ---------------------------------------------------------------

@wp.kernel
def sample_relax_targets_kernel(
    grid_height: wp.array2d(dtype=wp.float32),
    grid_uy: wp.array2d(dtype=wp.float32),
    target_h: wp.array2d(dtype=wp.float32),
    target_v: wp.array2d(dtype=wp.float32),
    sigma: wp.array2d(dtype=wp.float32),
    grid_globoff: wp.vec3f,
    wave_globoff: wp.vec2f,
    grid_dx: float,
    wave_dx: float,
    fab_bandwidth: int,
    blend_bandwidth: int,
    sigma_max: float,
    blend_mode: int,
    transition_only: int,
):
    """Sample fluid η/v onto wave grid and compute relaxation weight σ(x).

    Supports two modes controlled by transition_only:
      transition_only=0 (pure relaxation):
        σ = 0           outside box
        σ = 0→σ_max     transition band
        σ = σ_max       core
      transition_only=1 (hybrid blend+relax):
        σ = 0           outside box
        σ = 0→σ_max     transition band
        σ = 0           core (handled by legacy blend instead)

    target_h, target_v are always set to interpolated fluid values
    inside the box footprint (needed by both modes).
    """
    i, k = wp.tid()

    pos = (wp.vec2f(float(i), float(k)) + wp.vec2f(0.5, 0.5) + wave_globoff) * wave_dx
    fidx = pos / grid_dx - wp.vec2f(0.5, 0.5) - wp.vec2f(grid_globoff.x, grid_globoff.z)

    u = fidx.x
    v = fidx.y

    # Check if inside the box footprint (excluding FAB boundary cells)
    if (
        u >= float(fab_bandwidth)
        and u <= float(grid_height.shape[0] - 1 - fab_bandwidth)
        and v >= float(fab_bandwidth)
        and v <= float(grid_height.shape[1] - 1 - fab_bandwidth)
    ):
        # Compute blending coefficient (transition band ramp)
        if u < float(blend_bandwidth + fab_bandwidth):
            il = u - float(fab_bandwidth)
            if blend_mode == 0:
                coefi = float(il) / float(blend_bandwidth)
            else:
                coefi = 0.5 * (1.0 - wp.cos(PI * float(il) / float(blend_bandwidth)))
        elif u >= float(grid_height.shape[0] - blend_bandwidth - fab_bandwidth):
            ir = float(grid_height.shape[0] - fab_bandwidth - 1) - u
            if blend_mode == 0:
                coefi = float(ir) / float(blend_bandwidth)
            else:
                coefi = 0.5 * (1.0 - wp.cos(PI * float(ir) / float(blend_bandwidth)))
        else:
            coefi = 1.0

        if v < float(blend_bandwidth + fab_bandwidth):
            kl = v - float(fab_bandwidth)
            if blend_mode == 0:
                coefk = float(kl) / float(blend_bandwidth)
            else:
                coefk = 0.5 * (1.0 - wp.cos(PI * float(kl) / float(blend_bandwidth)))
        elif v >= float(grid_height.shape[1] - blend_bandwidth - fab_bandwidth):
            kr = float(grid_height.shape[1] - fab_bandwidth - 1) - v
            if blend_mode == 0:
                coefk = float(kr) / float(blend_bandwidth)
            else:
                coefk = 0.5 * (1.0 - wp.cos(PI * float(kr) / float(blend_bandwidth)))
        else:
            coefk = 1.0

        coef = wp.min(coefi, coefk)
        coef = wp.clamp(coef, 0.0, 1.0)

        # In hybrid mode: σ only in transition band (coef < 1), not in core
        if transition_only > 0 and coef >= 1.0:
            sigma[i, k] = 0.0
        elif transition_only < 0:
            # Sharp mode: σ = σ_max everywhere inside box, no transition ramp
            sigma[i, k] = sigma_max
        else:
            sigma[i, k] = coef * sigma_max

        # Interpolate fluid values onto wave grid (always, for both modes)
        gh = interp_1_2d_func(
            grid_height, pos, grid_dx,
            wp.vec2f(0.5, 0.5), wp.vec2f(grid_globoff.x, grid_globoff.z),
        )
        gv = interp_1_2d_func(
            grid_uy, pos, grid_dx,
            wp.vec2f(0.5, 0.5), wp.vec2f(grid_globoff.x, grid_globoff.z),
        )
        target_h[i, k] = gh
        target_v[i, k] = gv
    else:
        sigma[i, k] = 0.0


@wp.func
def conv2d_replicate_func(
    a: wp.array2d(dtype=wp.float32),
    b: wp.array2d(dtype=wp.float32),
    i: int,
    j: int,
):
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
    return s


@wp.kernel
def smooth_q_boundary_kernel(
    grid_height: wp.array2d(dtype=wp.float32),
    q: wp.array2d(dtype=wp.float32),
    q_tmp: wp.array2d(dtype=wp.float32),
    gs_filter: wp.array2d(dtype=wp.float32),
    grid_dx: float,
    wave_dx: float,
    grid_globoff: wp.vec3f,
    wave_globoff: wp.vec2f,
    bandwidth: int,
):
    i, k = wp.tid()

    pos = (wp.vec2f(float(i), float(k)) + wp.vec2f(0.5, 0.5) + wave_globoff) * wave_dx

    fidx = pos / grid_dx - wp.vec2f(0.5, 0.5) - wp.vec2f(grid_globoff.x, grid_globoff.z)

    u = fidx.x
    v = fidx.y

    if (
        u >= float(bandwidth) and u <= float(grid_height.shape[0] - 1 - bandwidth)
    ) and (v >= float(bandwidth) and v <= float(grid_height.shape[1] - 1 - bandwidth)):
        h = conv2d_replicate_func(q_tmp, gs_filter, i, k)
        q[i, k] = h


@wp.kernel
def smooth_q_boundary_poisson_rb_kernel(
    grid_height: wp.array2d(dtype=wp.float32),
    x: wp.array2d(dtype=wp.float32),
    g: wp.array2d(dtype=wp.float32),
    grid_dx: float,
    wave_dx: float,
    grid_globoff: wp.vec3f,
    wave_globoff: wp.vec2f,
    bandwidth: int,
    phase: int,
    ps_coef: float,
):
    i, k = wp.tid()
    irb = i * 2 + (k + phase) % 2
    krb = k

    pos = (
        wp.vec2f(float(irb), float(krb)) + wp.vec2f(0.5, 0.5) + wave_globoff
    ) * wave_dx

    fidx = pos / grid_dx - wp.vec2f(0.5, 0.5) - wp.vec2f(grid_globoff.x, grid_globoff.z)

    u = fidx.x
    v = fidx.y

    # if (
    #     u >= float(-bandwidth) and u <= float(grid_height.shape[0] - 1 + bandwidth)
    # ) and (v >= float(-bandwidth) and v <= float(grid_height.shape[1] - 1 + bandwidth)):
    # if (u >= 0.0 and u <= float(grid_height.shape[0] - 1)) and (
    #     v >= 0.0 and v <= float(grid_height.shape[1] - 1)
    # ):
    if (
        u >= float(-bandwidth) * 0.5
        and u <= float(grid_height.shape[0] - 1 + bandwidth / 2)
    ) and (
        v >= float(-bandwidth) * 0.5
        and v <= float(grid_height.shape[1] - 1 + bandwidth / 2)
    ):
        if (
            u <= float(bandwidth)
            or u >= float(grid_height.shape[0] - 1 - bandwidth)
            or (
                v <= float(bandwidth)
                or v >= float(grid_height.shape[1] - 1 - bandwidth)
            )
        ):
            s = 0.0
            s += x[wp.clamp(irb + 1, 0, x.shape[0] - 1), krb]
            s += x[wp.clamp(irb - 1, 0, x.shape[0] - 1), krb]
            s += x[irb, wp.clamp(krb + 1, 0, x.shape[1] - 1)]
            s += x[irb, wp.clamp(krb - 1, 0, x.shape[1] - 1)]
            s -= g[irb, krb] * ps_coef
            x[irb, krb] = s * 0.25


def smooth_q_boundary_poisson_rb(wave, fluid, x, g, bandwidth, phase, ps_coef=0.5):
    sx, sy = wave._height.shape
    shape = [(sx + 1) // 2, sy]
    wp.launch(
        kernel=smooth_q_boundary_poisson_rb_kernel,
        dim=shape,
        inputs=[
            fluid._height,
            x,
            g,
            fluid._dx,
            wave._dx,
            fluid._globoff,
            wave._globoff,
            bandwidth,
            (phase + 0) % 2,
            ps_coef,
        ],
    )
    wp.launch(
        kernel=smooth_q_boundary_poisson_rb_kernel,
        dim=shape,
        inputs=[
            fluid._height,
            x,
            g,
            fluid._dx,
            wave._dx,
            fluid._globoff,
            wave._globoff,
            bandwidth,
            (phase + 1) % 2,
            ps_coef,
        ],
    )


def smooth_q_boundary_poisson(wave, fluid, x, g, bandwidth, num_iter=16, ps_coef=0.5):
    num_iter_2 = num_iter // 2
    for i in range(num_iter_2):
        smooth_q_boundary_poisson_rb(wave, fluid, x, g, bandwidth, 0, ps_coef)
        smooth_q_boundary_poisson_rb(wave, fluid, x, g, bandwidth, 1, ps_coef)


@wp.kernel
def smooth_q_boundary_laplace_rb_kernel(
    grid_height: wp.array2d(dtype=wp.float32),
    x: wp.array2d(dtype=wp.float32),
    grid_dx: float,
    wave_dx: float,
    grid_globoff: wp.vec3f,
    wave_globoff: wp.vec2f,
    bandwidth: int,
    phase: int,
):
    i, k = wp.tid()
    irb = i * 2 + (k + phase) % 2
    krb = k

    pos = (
        wp.vec2f(float(irb), float(krb)) + wp.vec2f(0.5, 0.5) + wave_globoff
    ) * wave_dx

    fidx = pos / grid_dx - wp.vec2f(0.5, 0.5) - wp.vec2f(grid_globoff.x, grid_globoff.z)

    u = fidx.x
    v = fidx.y

    if (
        u >= float(-bandwidth) * 0.5
        and u <= float(grid_height.shape[0] - 1 + bandwidth / 2)
    ) and (
        v >= float(-bandwidth) * 0.5
        and v <= float(grid_height.shape[1] - 1 + bandwidth / 2)
    ):
        if (
            u <= float(bandwidth)
            or u >= float(grid_height.shape[0] - 1 - bandwidth)
            or (
                v <= float(bandwidth)
                or v >= float(grid_height.shape[1] - 1 - bandwidth)
            )
        ):
            s = 0.0
            s += x[wp.clamp(irb + 1, 0, x.shape[0] - 1), krb]
            s += x[wp.clamp(irb - 1, 0, x.shape[0] - 1), krb]
            s += x[irb, wp.clamp(krb + 1, 0, x.shape[1] - 1)]
            s += x[irb, wp.clamp(krb - 1, 0, x.shape[1] - 1)]
            x[irb, krb] = s * 0.25


def smooth_q_boundary_laplace_rb(wave, fluid, x, bandwidth, phase):
    sx, sy = wave._height.shape
    shape = [(sx + 1) // 2, sy]
    wp.launch(
        kernel=smooth_q_boundary_laplace_rb_kernel,
        dim=shape,
        inputs=[
            fluid._height,
            x,
            fluid._dx,
            wave._dx,
            fluid._globoff,
            wave._globoff,
            bandwidth,
            (phase + 0) % 2,
        ],
    )
    wp.launch(
        kernel=smooth_q_boundary_laplace_rb_kernel,
        dim=shape,
        inputs=[
            fluid._height,
            x,
            fluid._dx,
            wave._dx,
            fluid._globoff,
            wave._globoff,
            bandwidth,
            (phase + 1) % 2,
        ],
    )


def smooth_q_boundary_laplace(wave, fluid, x, bandwidth, num_iter=16):
    num_iter_2 = num_iter // 2
    for i in range(num_iter_2):
        smooth_q_boundary_laplace_rb(wave, fluid, x, bandwidth, 0)
        smooth_q_boundary_laplace_rb(wave, fluid, x, bandwidth, 1)


@wp.kernel
def extrapolate_q_solid_kernel(
    q: wp.array2d(dtype=wp.float32),
    q_tmp: wp.array2d(dtype=wp.float32),
    valid: wp.array2d(dtype=wp.bool),
    valid_tmp: wp.array2d(dtype=wp.bool),
):
    i, j = wp.tid()
    idx = wp.vec2i(i, j)

    q_tmp[i, j] = q[i, j]
    valid_tmp[i, j] = valid[i, j]
    if not valid[i, j]:
        val = 0.0
        cnt = 0
        for d in range(wp.static(2)):
            for s in range(wp.static(2)):
                # [-1, 1]
                sn = s * 2 - 1
                offset = wp.vec2i(0, 0)
                offset[d] = sn
                idx1 = idx + offset
                if idx_valid_2d_func(q.shape, idx1):
                    if valid[idx1.x, idx1.y]:
                        val += q[idx1.x, idx1.y]
                        cnt += 1
        if cnt > 0:
            q_tmp[i, j] = val / float(cnt)
            valid_tmp[i, j] = True
        else:
            q_tmp[i, j] = 0.0


def extrapolate_q_solid(q, qtmp, valid, valid_tmp, num_iter=8):
    for i in range(num_iter):
        wp.launch(
            kernel=extrapolate_q_solid_kernel,
            dim=q.shape,
            inputs=[
                q,
                qtmp,
                valid,
                valid_tmp,
            ],
        )
        q.assign(qtmp)
        valid.assign(valid_tmp)


class WaveCoupleSolver(WaveSolver):
    def __init__(
        self,
        res,
        dx,
        globoff,
        depth,
        sample_depth=1,
        res_depth=16,
        hdt=1 / 80,
        padding_mode=None,
        height_coef=0.95,
        vel_coef=0.95,
        h_smooth_iter=16,
        v_smooth_iter=16,
        hps_coef=0.5,
        vps_coef=0.5,
        gs_smooth=False,
        cosine_bld=False,
        name="[WAVE]",
    ):
        super().__init__(res, dx, globoff, depth, hdt, padding_mode, name)

        self._blend_mode = 1 if cosine_bld else 0
        self._sample_depth = sample_depth
        self._res_depth = res_depth
        self._dx_depth = sample_depth / (res_depth - 1)

        self._filter_buffer = torch.zeros((res[0], res[1]), dtype=torch.float32)
        self._gs_filter = None
        self._gs_smooth = gs_smooth
        self._hps_coef = hps_coef
        self._vps_coef = vps_coef

        self._h_smooth_iter = h_smooth_iter
        self._v_smooth_iter = v_smooth_iter

        self._height_coef = height_coef
        self._vel_coef = vel_coef

        res = self._res
        self._duy = torch.zeros((res_depth, res[0], res[1]), dtype=torch.float32)
        self._dux = torch.zeros((res_depth, res[0], res[1]), dtype=torch.float32)
        self._duz = torch.zeros((res_depth, res[0], res[1]), dtype=torch.float32)

        kx, ky, dk, kmag = get_k_vector(res, self._domain_length)
        fx, fy = get_v_spec(kx, ky, kmag)
        if padding_mode is None:
            self._fux_spec = torch.from_numpy(fx).to(torch.complex32).cuda()
            self._fuy_spec = torch.from_numpy(fy).to(torch.complex32).cuda()
        else:
            M, N = self._res
            res_pad = self._res_pad
            fux_space = np.zeros(res_pad, dtype=np.float32)
            fuy_space = np.zeros(res_pad, dtype=np.float32)
            fux_space[-M:, -N:] = spec2conv(fx, shift=True)
            fuy_space[-M:, -N:] = spec2conv(fy, shift=True)
            fux_spec = np.fft.fft2(np.fft.ifftshift(fux_space[::-1, ::-1]))
            fuy_spec = np.fft.fft2(np.fft.ifftshift(fuy_space[::-1, ::-1]))
            self._fux_spec = torch.from_numpy(fux_spec).to(torch.complex32).cuda()
            self._fuy_spec = torch.from_numpy(fuy_spec).to(torch.complex32).cuda()
        self._kmag_spec = torch.from_numpy(kmag).float().cuda()

    def step(self, dt):
        t = 0
        while t < dt:
            dt_ = self.get_dt()
            if t + dt_ >= dt:
                dt_ = dt - t
            elif t + dt_ * 2 > dt:
                dt_ = (dt - t) * 0.5

            self.substep(dt_)
            t += dt_

    def step_solid(self, dt):
        t = 0
        while t < dt:
            dt_ = self.get_dt()
            if t + dt_ >= dt:
                dt_ = dt - t
            elif t + dt_ * 2 > dt:
                dt_ = (dt - t) * 0.5

            self.substep_solid(dt_)
            t += dt_

    def set_solid_mask(self, solid_mask):
        res = self._res
        self._solid_mask = torch.from_numpy(solid_mask).to(torch.bool).cuda()
        self._solid_valid = torch.zeros(res, dtype=torch.bool)
        self._solid_valid_tmp = torch.zeros(res, dtype=torch.bool)

    def extrapolate_height_solid(self):
        Exporter.tick(f"{self._name} extrapolate height solid")
        self._solid_valid.copy_(self._solid_mask)
        extrapolate_q_solid(
            wp.from_torch(self._height),
            wp.from_torch(self._filter_buffer),
            wp.from_torch(self._solid_valid),
            wp.from_torch(self._solid_valid_tmp),
            16,
        )
        Exporter.tock(f"{self._name} extrapolate height solid", 2)

    def extrapolate_vel_solid(self):
        Exporter.tick(f"{self._name} extrapolate vel solid")
        self._solid_valid.copy_(self._solid_mask)
        extrapolate_q_solid(
            wp.from_torch(self._uy),
            wp.from_torch(self._filter_buffer),
            wp.from_torch(self._solid_valid),
            wp.from_torch(self._solid_valid_tmp),
            16,
        )
        Exporter.tock(f"{self._name} extrapolate vel solid", 2)

    def substep_solid(self, dt):
        Exporter.tick(f"{self._name} substep solid")
        self.extrapolate_height_solid()
        self.extrapolate_vel_solid()
        self.update_height(dt)
        Exporter.tock(f"{self._name} substep solid", 2)

    def update_vel_horizontal(self):
        Exporter.tick(f"{self._name} update vel")
        uy_spec = torch.fft.fft2(self._uy)
        if self._padding_mode is None:
            ux_spec = uy_spec * self._fux_spec
            uz_spec = uy_spec * self._fuy_spec

        else:
            M, N = self._res
            uy_pad = torch.nn.functional.pad(
                self._uy.unsqueeze(0).unsqueeze(0),
                (
                    (N - 1) // 2,
                    N - (N - 1) // 2,
                    (M - 1) // 2,
                    M - (M - 1) // 2,
                ),
                mode=self._padding_mode,
            ).squeeze()
            uy_pad_spec = torch.fft.fft2(uy_pad)
            ux_spec = uy_pad_spec * self._fux_spec
            uz_spec = uy_pad_spec * self._fuy_spec
            ux_spec = torch.fft.fft2(torch.fft.ifft2(ux_spec).real[:M, :N])
            uz_spec = torch.fft.fft2(torch.fft.ifft2(uz_spec).real[:M, :N])

        for i in range(self._res_depth):
            depth_i = i * self._dx_depth
            ux_spec_i = ux_spec * torch.exp(-self._kmag_spec * depth_i)
            uz_spec_i = uz_spec * torch.exp(-self._kmag_spec * depth_i)
            uy_spec_i = uy_spec * torch.exp(-self._kmag_spec * depth_i)
            self._duy[i] = torch.fft.ifft2(uy_spec_i).real
            self._dux[i] = torch.fft.ifft2(ux_spec_i).real
            self._duz[i] = torch.fft.ifft2(uz_spec_i).real
        Exporter.tock(f"{self._name} update vel", 2)

    def sample_phi(self, fluid):
        sample_phi(self, fluid)

    def sample_phi_fab(self, fluid):
        Exporter.tick(f"{self._name} sample phi fab")
        sample_phi_fab(self, fluid)
        Exporter.tock(f"{self._name} sample phi fab", 2)

    def sample_vel(self, fluid, ctype, bc=False, bandwidth=4):
        Exporter.tick(f"{self._name} sample vel ({int(ctype)})")
        uy = fluid._uy_bc if bc else fluid._uy
        ux = fluid._ux_bc if bc else fluid._ux
        uz = fluid._uz_bc if bc else fluid._uz

        wp.launch(
            kernel=sample_uaxis_kernel,
            dim=fluid._uy.shape,
            inputs=[
                fluid._cell_type,
                uy,
                ctype,
                wp.from_torch(self._height),
                wp.from_torch(self._duy),
                fluid._globoff,
                self._globoff,
                fluid._dx,
                self._dx,
                self._dx_depth,
                float(bandwidth),
                1,
            ],
        )
        wp.launch(
            kernel=sample_uaxis_kernel,
            dim=fluid._ux.shape,
            inputs=[
                fluid._cell_type,
                ux,
                ctype,
                wp.from_torch(self._height),
                wp.from_torch(self._dux),
                fluid._globoff,
                self._globoff,
                fluid._dx,
                self._dx,
                self._dx_depth,
                float(bandwidth),
                0,
            ],
        )
        wp.launch(
            kernel=sample_uaxis_kernel,
            dim=fluid._uz.shape,
            inputs=[
                fluid._cell_type,
                uz,
                ctype,
                wp.from_torch(self._height),
                wp.from_torch(self._duz),
                fluid._globoff,
                self._globoff,
                fluid._dx,
                self._dx,
                self._dx_depth,
                float(bandwidth),
                2,
            ],
        )
        Exporter.tock(f"{self._name} sample vel ({int(ctype)})")

    def blend_height(self, fluid, coef=None):
        if coef is None:
            coef = self._height_coef
        Exporter.tick(f"{self._name} blend height")
        wp.launch(
            kernel=blend_height_kernel,
            dim=self._height.shape,
            inputs=[
                fluid._height,
                wp.from_torch(self._height),
                fluid._globoff,
                self._globoff,
                fluid._dx,
                self._dx,
                fluid._fab_bandwidth,
                fluid._blend_bandwidth,
                coef,
                self._blend_mode,
            ],
        )
        Exporter.tock(f"{self._name} blend height", 2)

    def blend_vel(self, fluid, coef=None):
        if coef is None:
            coef = self._vel_coef
        Exporter.tick(f"{self._name} blend vel")
        wp.launch(
            kernel=blend_vel_kernel,
            dim=self._height.shape,
            inputs=[
                fluid._height,
                wp.from_torch(self._height),
                fluid._huy,
                wp.from_torch(self._uy),
                fluid._globoff,
                self._globoff,
                fluid._dx,
                self._dx,
                fluid._fab_bandwidth,
                fluid._blend_bandwidth,
                coef,
                self._blend_mode,
            ],
        )

        Exporter.tock(f"{self._name} blend vel", 2)

    def compute_relax_targets(self, fluid, sigma_max, transition_only=0):
        """Sample fluid η/v onto wave grid and compute σ(x) for relaxation.

        Creates/updates:
            self._relax_target_h  : fluid η interpolated onto wave grid
            self._relax_target_v  : fluid dη/dt interpolated onto wave grid
            self._relax_sigma     : relaxation weight σ(x) on wave grid

        Args:
            transition_only: if 1, σ is nonzero only in the transition band
                (core = 0). Used by hybrid blend+relax mode.
        """
        M, N = self._res
        if not hasattr(self, '_relax_target_h') or self._relax_target_h is None:
            self._relax_target_h = torch.zeros((M, N), dtype=torch.float32).cuda()
            self._relax_target_v = torch.zeros((M, N), dtype=torch.float32).cuda()
            self._relax_sigma = torch.zeros((M, N), dtype=torch.float32).cuda()

        wp.launch(
            kernel=sample_relax_targets_kernel,
            dim=(M, N),
            inputs=[
                fluid._height,
                fluid._huy,
                wp.from_torch(self._relax_target_h),
                wp.from_torch(self._relax_target_v),
                wp.from_torch(self._relax_sigma),
                fluid._globoff,
                self._globoff,
                fluid._dx,
                self._dx,
                fluid._fab_bandwidth,
                fluid._blend_bandwidth,
                sigma_max,
                self._blend_mode,
                transition_only,
            ],
        )

    def smooth_q_box(self, fluid, q, size=5):
        if self._gs_filter is None:
            self._gs_filter = wp.from_numpy(
                conv2d_gaussian_filter(size), dtype=wp.float32
            )
        self._filter_buffer.copy_(q)
        wp.launch(
            kernel=smooth_q_boundary_kernel,
            dim=self._height.shape,
            inputs=[
                fluid._height,
                wp.from_torch(q),
                wp.from_torch(self._filter_buffer),
                self._gs_filter,
                fluid._dx,
                self._dx,
                fluid._globoff,
                self._globoff,
                -fluid._fab_bandwidth,
            ],
        )

    def smooth_height_box(self, fluid, size=5):
        if self._gs_smooth:
            Exporter.tick(f"{self._name} smooth height box")
            self.smooth_q_box(fluid, self._height, size)
            Exporter.tock(f"{self._name} smooth height box", 2)

    def smooth_vel_box(self, fluid, size=5):
        if self._gs_smooth:
            Exporter.tick(f"{self._name} smooth vel box")
            self.smooth_q_box(fluid, self._uy, size)
            Exporter.tock(f"{self._name} smooth vel box", 2)

    def cal_height_laplace(self):
        if self._hps_coef < 1e-3 or self._h_smooth_iter < 1:
            return
        padding = wp.vec2i(1, 1)
        cal_laplace_2d(self._height, self._filter_buffer, padding)

    def cal_vel_laplace(self):
        if self._vps_coef < 1e-3 or self._v_smooth_iter < 1:
            return
        padding = wp.vec2i(1, 1)
        cal_laplace_2d(self._uy, self._filter_buffer, padding)

    def smooth_height_box_poisson(self, fluid):
        Exporter.tick(f"{self._name} smooth height box poisson")
        if self._hps_coef < 1e-3:
            smooth_q_boundary_laplace(
                self,
                fluid,
                wp.from_torch(self._height),
                fluid._fab_bandwidth + fluid._blend_bandwidth,
                self._h_smooth_iter,
            )
        else:
            smooth_q_boundary_poisson(
                self,
                fluid,
                wp.from_torch(self._height),
                wp.from_torch(self._filter_buffer),
                fluid._fab_bandwidth + fluid._blend_bandwidth,
                self._h_smooth_iter,
                self._hps_coef,
            )
        Exporter.tock(f"{self._name} smooth height box poisson", 2)

    def smooth_vel_box_poisson(self, fluid):
        Exporter.tick(f"{self._name} smooth vel box poisson")
        if self._vps_coef < 1e-3:
            smooth_q_boundary_laplace(
                self,
                fluid,
                wp.from_torch(self._uy),
                fluid._fab_bandwidth + fluid._blend_bandwidth * 2,
                self._v_smooth_iter,
            )
        else:
            smooth_q_boundary_poisson(
                self,
                fluid,
                wp.from_torch(self._uy),
                wp.from_torch(self._filter_buffer),
                fluid._fab_bandwidth + fluid._blend_bandwidth * 2,
                self._v_smooth_iter,
                self._vps_coef,
            )
        Exporter.tock(f"{self._name} smooth vel box poisson", 2)

    def export_height_solid(self, name="ocean", frame=None):
        height = self._height.cpu().numpy()
        mask = self._solid_mask.cpu().numpy()
        mask = np.logical_not(mask)
        height[mask] = 0.0
        Exporter.export_height(height, name, frame, self._origin, self._dx)
