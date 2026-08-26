import warp as wp

from sim.interp import *

from utils.wp_utils import add_array3d


@wp.func
def advance_3d_2_func(
    ux: wp.array3d(dtype=wp.float32),
    uy: wp.array3d(dtype=wp.float32),
    uz: wp.array3d(dtype=wp.float32),
    pos: wp.vec3f,
    dx: float,
    dt: float,
    globoff: wp.vec3f,
):
    u0 = interp_umac_1_3d_func(ux, uy, uz, pos, dx, globoff)
    p1 = pos + dt * u0 * 0.5
    u1 = interp_umac_1_3d_func(ux, uy, uz, p1, dx, globoff)
    ret = pos + dt * u1
    return ret
    

@wp.func
def advance_3d_4_func(
    ux: wp.array3d(dtype=wp.float32),
    uy: wp.array3d(dtype=wp.float32),
    uz: wp.array3d(dtype=wp.float32),
    pos: wp.vec3f,
    dx: float,
    dt: float,
    globoff: wp.vec3f,
):
    u0 = interp_umac_1_3d_func(ux, uy, uz, pos, dx, globoff)
    p1 = pos + dt * u0 * 0.5
    u1 = interp_umac_1_3d_func(ux, uy, uz, p1, dx, globoff)
    p2 = pos + dt * u1 * 0.5
    u2 = interp_umac_1_3d_func(ux, uy, uz, p2, dx, globoff)
    p3 = pos + dt * u2
    u3 = interp_umac_1_3d_func(ux, uy, uz, p3, dx, globoff)
    ret = pos + dt * (u0 + 2.0 * u1 + 2.0 * u2 + u3) / 6.0
    return ret

@wp.kernel
def advect_ptcl_3d_kernel(
    ux: wp.array3d(dtype=wp.float32),
    uy: wp.array3d(dtype=wp.float32),
    uz: wp.array3d(dtype=wp.float32),
    ptcl_mask: wp.array1d(dtype=wp.bool),
    ptcl_pos: wp.array1d(dtype=wp.vec3f),
    ptcl_vel: wp.array1d(dtype=wp.vec3f),
    dx: float,
    dt: float,
    globoff: wp.vec3f,
    grid_length: wp.vec3f,
):
    i = wp.tid()
    if ptcl_mask[i]:
        pos = ptcl_pos[i]

        bbox_min = globoff * dx
        bbox_max = bbox_min + grid_length

        flag = True
        if pos.x < bbox_min.x or pos.x > bbox_max.x:
            flag = False
        if pos.y < bbox_min.y or pos.y > bbox_max.y:
            flag = False
        if pos.z < bbox_min.z or pos.z > bbox_max.z:
            flag = False

        if flag:
            pos = advance_3d_2_func(ux, uy, uz, pos, dx, dt, globoff)
        else:
            pvel = ptcl_vel[i]
            pos = pos + dt * pvel
        ptcl_pos[i] = pos


def advect_ptcl_3d(
    ux, uy, uz, ptcl_mask, ptcl_pos, ptcl_vel, dx, dt, globoff, grid_length
):
    wp.launch(
        kernel=advect_ptcl_3d_kernel,
        dim=ptcl_mask.shape,
        inputs=[
            ux,
            uy,
            uz,
            ptcl_mask,
            ptcl_pos,
            ptcl_vel,
            dx,
            float(dt),
            wp.vec3f(globoff),
            wp.vec3f(grid_length),
        ],
    )


@wp.kernel
def advect_q_sl_3d_kernel(
    ux: wp.array3d(dtype=wp.float32),
    uy: wp.array3d(dtype=wp.float32),
    uz: wp.array3d(dtype=wp.float32),
    q: Any,
    q_tmp: Any,
    dx: float,
    dt: float,
    gridoff: wp.vec3f,
    globoff: wp.vec3f,
):
    i, j, k = wp.tid()
    pos = (wp.vec3f(float(i), float(j), float(k)) + gridoff + globoff) * dx
    pos_ = advance_3d_4_func(ux, uy, uz, pos, dx, -dt, globoff)
    q_tmp[i, j, k] = interp_1_3d_func(q, pos_, dx, gridoff, globoff)


def advect_q_sl_3d_launch(ux, uy, uz, q, q_tmp, dx, dt, gridoff, globoff):
    wp.launch(
        kernel=advect_q_sl_3d_kernel,
        dim=q.shape,
        inputs=[
            ux,
            uy,
            uz,
            q,
            q_tmp,
            dx,
            float(dt),
            gridoff,
            globoff,
        ],
    )


def advect_q_sl_3d(ux, uy, uz, q, q_tmp, dx, dt, gridoff, globoff):
    advect_q_sl_3d_launch(ux, uy, uz, q, q_tmp, dx, dt, gridoff, globoff)
    q.assign(q_tmp)


def advect_u_sl_3d(ux, uy, uz, ux_tmp, uy_tmp, uz_tmp, dx, dt, globoff):
    advect_q_sl_3d_launch(
        ux, uy, uz, ux, ux_tmp, dx, dt, wp.vec3f(0.0, 0.5, 0.5), globoff
    )
    advect_q_sl_3d_launch(
        ux, uy, uz, uy, uy_tmp, dx, dt, wp.vec3f(0.5, 0.0, 0.5), globoff
    )
    advect_q_sl_3d_launch(
        ux, uy, uz, uz, uz_tmp, dx, dt, wp.vec3f(0.5, 0.5, 0.0), globoff
    )
    ux.assign(ux_tmp)
    uy.assign(uy_tmp)
    uz.assign(uz_tmp)


def advect_q_mc_3d(ux, uy, uz, q, q_tmp, q_tmp2, dx, dt, gridoff, globoff):
    advect_q_sl_3d_launch(ux, uy, uz, q, q_tmp, dx, dt, gridoff, globoff)
    advect_q_sl_3d_launch(ux, uy, uz, q_tmp, q_tmp2, dx, -dt, gridoff, globoff)
    add_array3d(q, q_tmp2, q_tmp2, -1.0)
    add_array3d(q_tmp, q_tmp2, q, 0.5)


def advect_u_mc_3d(
    ux, uy, uz, ux_tmp, uy_tmp, uz_tmp, ux_tmp2, uy_tmp2, uz_tmp2, dx, dt, globoff
):
    advect_q_sl_3d_launch(
        ux, uy, uz, ux, ux_tmp, dx, dt, wp.vec3f(0.0, 0.5, 0.5), globoff
    )
    advect_q_sl_3d_launch(
        ux, uy, uz, uy, uy_tmp, dx, dt, wp.vec3f(0.5, 0.0, 0.5), globoff
    )
    advect_q_sl_3d_launch(
        ux, uy, uz, uz, uz_tmp, dx, dt, wp.vec3f(0.5, 0.5, 0.0), globoff
    )
    advect_q_sl_3d_launch(
        ux, uy, uz, ux_tmp, ux_tmp2, dx, -dt, wp.vec3f(0.0, 0.5, 0.5), globoff
    )
    advect_q_sl_3d_launch(
        ux, uy, uz, uy_tmp, uy_tmp2, dx, -dt, wp.vec3f(0.5, 0.0, 0.5), globoff
    )
    advect_q_sl_3d_launch(
        ux, uy, uz, uz_tmp, uz_tmp2, dx, -dt, wp.vec3f(0.5, 0.5, 0.0), globoff
    )
    add_array3d(ux, ux_tmp2, ux_tmp2, -1.0)
    add_array3d(uy, uy_tmp2, uy_tmp2, -1.0)
    add_array3d(uz, uz_tmp2, uz_tmp2, -1.0)
    add_array3d(ux_tmp, ux_tmp2, ux, 0.5)
    add_array3d(uy_tmp, uy_tmp2, uy, 0.5)
    add_array3d(uz_tmp, uz_tmp2, uz, 0.5)
