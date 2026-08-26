import warp as wp

from typing import Any

from sim.common import *

from sim.interp import *

from sim.ptcl3d import *

from sim.findiff3d import grad_func

from sim.fluid3d import extrapolate_q


@wp.func
def scatter_1_3d_func(
    f: wp.array3d(dtype=wp.float32),
    weight: wp.array3d(dtype=wp.float32),
    pos: wp.vec3f,
    val: float,
    dx: float,
    gridoff: wp.vec3f,
    globoff: wp.vec3f,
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

    for ii in range(wp.static(2)):
        for jj in range(wp.static(2)):
            for kk in range(wp.static(2)):
                idx = wp.vec3i(ui + ii, vi + jj, wi + kk)
                if idx_valid_3d_func(f.shape, idx):
                    x_p_x_i = u - float(ui + ii)
                    y_p_y_i = v - float(vi + jj)
                    z_p_z_i = w - float(wi + kk)
                    wval = N_1_func(x_p_x_i) * N_1_func(y_p_y_i) * N_1_func(z_p_z_i)
                    wp.atomic_add(f, idx.x, idx.y, idx.z, wval * val)
                    wp.atomic_add(weight, idx.x, idx.y, idx.z, wval)


@wp.kernel
def p2g_scatter_1_3d_kernel(
    ptcl_mask: wp.array1d(dtype=wp.bool),
    ptcl_pos: wp.array1d(dtype=wp.vec3f),
    ptcl_vel: wp.array1d(dtype=wp.vec3f),
    ux: wp.array3d(dtype=wp.float32),
    uy: wp.array3d(dtype=wp.float32),
    uz: wp.array3d(dtype=wp.float32),
    ux_weight: wp.array3d(dtype=wp.float32),
    uy_weight: wp.array3d(dtype=wp.float32),
    uz_weight: wp.array3d(dtype=wp.float32),
    dx: float,
    globoff: wp.vec3f,
):
    i = wp.tid()
    if ptcl_mask[i]:
        pos = ptcl_pos[i]
        pvel = ptcl_vel[i]
        scatter_1_3d_func(
            ux, ux_weight, pos, pvel.x, dx, wp.vec3f(0.0, 0.5, 0.5), globoff
        )
        scatter_1_3d_func(
            uy, uy_weight, pos, pvel.y, dx, wp.vec3f(0.5, 0.0, 0.5), globoff
        )
        scatter_1_3d_func(
            uz, uz_weight, pos, pvel.z, dx, wp.vec3f(0.5, 0.5, 0.0), globoff
        )


@wp.kernel
def p2g_normalize_axis_3d_kernel(
    u: wp.array3d(dtype=wp.float32),
    u_weight: wp.array3d(dtype=wp.float32),
):
    i, j, k = wp.tid()
    eps = 1e-12
    if u_weight[i, j, k] > eps:
        u[i, j, k] = u[i, j, k] / u_weight[i, j, k]
    else:
        u[i, j, k] = 0.0


def p2g_1_3d(
    ptcl_mask,
    ptcl_pos,
    ptcl_vel,
    ux,
    uy,
    uz,
    ux_weight,
    uy_weight,
    uz_weight,
    dx,
    globoff,
):
    ux.fill_(0.0)
    uy.fill_(0.0)
    uz.fill_(0.0)
    ux_weight.fill_(0.0)
    uy_weight.fill_(0.0)
    uz_weight.fill_(0.0)
    wp.launch(
        kernel=p2g_scatter_1_3d_kernel,
        dim=ptcl_mask.shape,
        inputs=[
            ptcl_mask,
            ptcl_pos,
            ptcl_vel,
            ux,
            uy,
            uz,
            ux_weight,
            uy_weight,
            uz_weight,
            dx,
            globoff,
        ],
    )
    wp.launch(
        kernel=p2g_normalize_axis_3d_kernel,
        dim=ux.shape,
        inputs=[ux, ux_weight],
    )
    wp.launch(
        kernel=p2g_normalize_axis_3d_kernel,
        dim=uy.shape,
        inputs=[uy, uy_weight],
    )
    wp.launch(
        kernel=p2g_normalize_axis_3d_kernel,
        dim=uz.shape,
        inputs=[uz, uz_weight],
    )


@wp.kernel
def mark_u_valid_weight_kernel(
    u_weight: wp.array3d(dtype=wp.float32),
    valid: wp.array3d(dtype=wp.bool),
    eps: float,
):
    i, j, k = wp.tid()
    weight = u_weight[i, j, k]
    if weight > eps:
        valid[i, j, k] = True


def extrapolate_u_weight(
    ux_weight,
    uy_weight,
    uz_weight,
    ux,
    uy,
    uz,
    ux_tmp,
    uy_tmp,
    uz_tmp,
    valid,
    valid_tmp,
    num_iter=2,
    eps=1e-3,
):
    valid.fill_(False)
    wp.launch(
        kernel=mark_u_valid_weight_kernel,
        dim=ux.shape,
        inputs=[ux_weight, valid, eps],
    )
    extrapolate_q(ux, ux_tmp, valid, valid_tmp, num_iter)

    valid.fill_(False)
    wp.launch(
        kernel=mark_u_valid_weight_kernel,
        dim=uy.shape,
        inputs=[uy_weight, valid, eps],
    )
    extrapolate_q(uy, uy_tmp, valid, valid_tmp, num_iter)

    valid.fill_(False)
    wp.launch(
        kernel=mark_u_valid_weight_kernel,
        dim=uz.shape,
        inputs=[uz_weight, valid, eps],
    )
    extrapolate_q(uz, uz_tmp, valid, valid_tmp, num_iter)


@wp.kernel
def g2p_flip_1_3d_kernel(
    ptcl_mask: wp.array1d(dtype=wp.bool),
    ptcl_pos: wp.array1d(dtype=wp.vec3f),
    ptcl_vel: wp.array1d(dtype=wp.vec3f),
    ux: wp.array3d(dtype=wp.float32),
    uy: wp.array3d(dtype=wp.float32),
    uz: wp.array3d(dtype=wp.float32),
    ux_delta: wp.array3d(dtype=wp.float32),
    uy_delta: wp.array3d(dtype=wp.float32),
    uz_delta: wp.array3d(dtype=wp.float32),
    flip_ratio: float,
    dx: float,
    globoff: wp.vec3f,
    domain_length: wp.vec3f,
):
    i = wp.tid()
    if ptcl_mask[i]:
        pos = ptcl_pos[i]
        pvel = ptcl_vel[i]

        bbox_min = globoff * dx
        bbox_max = bbox_min + domain_length

        flag = True
        if pos.x < bbox_min.x or pos.x > bbox_max.x:
            flag = False
        if pos.y < bbox_min.y or pos.y > bbox_max.y:
            flag = False
        if pos.z < bbox_min.z or pos.z > bbox_max.z:
            flag = False

        if flag:
            vel_delta = interp_umac_1_3d_func(
                ux_delta, uy_delta, uz_delta, pos, dx, globoff
            )
            vel_pic = interp_umac_1_3d_func(ux, uy, uz, pos, dx, globoff)
            vel = flip_ratio * (pvel + vel_delta) + (1.0 - flip_ratio) * vel_pic
            ptcl_vel[i] = vel


def g2p_flip_1_3d(
    ptcl_mask,
    ptcl_pos,
    ptcl_vel,
    ux,
    uy,
    uz,
    ux_delta,
    uy_delta,
    uz_delta,
    flip_ratio,
    dx,
    globoff,
    domain_length,
):
    wp.launch(
        kernel=g2p_flip_1_3d_kernel,
        dim=ptcl_mask.shape,
        inputs=[
            ptcl_mask,
            ptcl_pos,
            ptcl_vel,
            ux,
            uy,
            uz,
            ux_delta,
            uy_delta,
            uz_delta,
            flip_ratio,
            dx,
            globoff,
            domain_length,
        ],
    )


@wp.kernel
def g2p_ctype_1_3d_kernel(
    cell_type: wp.array3d(dtype=wp.uint8),
    ctype: int,
    ptcl_mask: wp.array1d(dtype=wp.bool),
    ptcl_pos: wp.array1d(dtype=wp.vec3f),
    ptcl_vel: wp.array1d(dtype=wp.vec3f),
    ux: wp.array3d(dtype=wp.float32),
    uy: wp.array3d(dtype=wp.float32),
    uz: wp.array3d(dtype=wp.float32),
    dx: float,
    globoff: wp.vec3f,
):
    i = wp.tid()
    if ptcl_mask[i]:
        pos = ptcl_pos[i]
        pidxf = pos / dx - wp.vec3f(0.5, 0.5, 0.5) - globoff

        pidx = wp.vec3i(
            int(wp.floor(pidxf.x)), int(wp.floor(pidxf.y)), int(wp.floor(pidxf.z))
        )
        if idx_valid_3d_func(cell_type.shape, pidx):
            if cell_type[pidx.x, pidx.y, pidx.z] == ctype:
                ptcl_vel[i] = interp_umac_1_3d_func(ux, uy, uz, pos, dx, globoff)


def g2p_ctype_1_3d(
    cell_type,
    ctype,
    ptcl_mask,
    ptcl_pos,
    ptcl_vel,
    ux,
    uy,
    uz,
    dx,
    globoff,
):
    wp.launch(
        kernel=g2p_ctype_1_3d_kernel,
        dim=ptcl_mask.shape,
        inputs=[
            cell_type,
            ctype,
            ptcl_mask,
            ptcl_pos,
            ptcl_vel,
            ux,
            uy,
            uz,
            dx,
            globoff,
        ],
    )


@wp.kernel
def push_ptcl_domain_3d_kernel(
    ptcl_mask: wp.array1d(dtype=wp.bool),
    ptcl_pos: wp.array1d(dtype=wp.vec3f),
    ptcl_vel: wp.array1d(dtype=wp.vec3f),
    dx: float,
    globoff: wp.vec3f,
    domain_length: wp.vec3f,
):
    eps = 1e-8
    i = wp.tid()
    if ptcl_mask[i]:
        pos = ptcl_pos[i]
        pvel = ptcl_vel[i]

        bbox_min = globoff * dx
        bbox_max = bbox_min + domain_length

        if pos.x < bbox_min.x:
            pos.x = bbox_min.x + eps
            if pvel.x < 0.0:
                pvel.x = 0.0
        if pos.x > bbox_max.x:
            pos.x = bbox_max.x - eps
            if pvel.x > 0.0:
                pvel.x = 0.0
        if pos.y < bbox_min.y:
            pos.y = bbox_min.y + eps
            if pvel.y < 0.0:
                pvel.y = 0.0
        if pos.y > bbox_max.y:
            pos.y = bbox_max.y - eps
            if pvel.y > 0.0:
                pvel.y = 0.0
        if pos.z < bbox_min.z:
            pos.z = bbox_min.z + eps
            if pvel.z < 0.0:
                pvel.z = 0.0
        if pos.z > bbox_max.z:
            pos.z = bbox_max.z - eps
            if pvel.z > 0.0:
                pvel.z = 0.0

        ptcl_pos[i] = pos
        ptcl_vel[i] = pvel


def push_ptcl_domain_3d(
    ptcl_mask,
    ptcl_pos,
    ptcl_vel,
    dx,
    globoff,
    domain_length,
):
    wp.launch(
        kernel=push_ptcl_domain_3d_kernel,
        dim=ptcl_mask.shape,
        inputs=[
            ptcl_mask,
            ptcl_pos,
            ptcl_vel,
            dx,
            globoff,
            domain_length,
        ],
    )


@wp.kernel
def delete_ptcl_domain_kernel(
    ptcl_mask: wp.array1d(dtype=wp.bool),
    ptcl_avail: wp.array1d(dtype=wp.int32),
    ptcl_avail_size: wp.array1d(dtype=wp.int32),
    ptcl_pos: wp.array1d(dtype=wp.vec3f),
    dx: float,
    globoff: wp.vec3f,
    domain_length: wp.vec3f,
):
    i = wp.tid()
    if ptcl_mask[i]:
        pos = ptcl_pos[i]

        bbox_min = globoff * dx
        bbox_max = bbox_min + domain_length
        flag = False

        if pos.x < bbox_min.x or pos.x > bbox_max.x:
            flag = True
        if pos.y < bbox_min.y or pos.y > bbox_max.y:
            flag = True
        if pos.z < bbox_min.z or pos.z > bbox_max.z:
            flag = True

        if flag:
            delete_ptcl(i, ptcl_mask, ptcl_avail, ptcl_avail_size)


def delete_ptcl_domain(
    ptcl_mask,
    ptcl_avail,
    ptcl_avail_size,
    ptcl_pos,
    dx,
    globoff,
    domain_length,
):
    wp.launch(
        kernel=delete_ptcl_domain_kernel,
        dim=ptcl_mask.shape,
        inputs=[
            ptcl_mask,
            ptcl_avail,
            ptcl_avail_size,
            ptcl_pos,
            dx,
            globoff,
            domain_length,
        ],
    )


@wp.kernel
def cal_u_max_ptcl_3d_kernel(
    ptcl_mask: wp.array1d(dtype=wp.bool),
    ptcl_vel: wp.array1d(dtype=wp.vec3f),
    umax: wp.array1d(dtype=wp.float32),
):
    i = wp.tid()
    if ptcl_mask[i]:
        vel = wp.length(ptcl_vel[i])
        wp.atomic_max(umax, 0, vel)


def cal_u_max_ptcl_3d(ptcl_mask, ptcl_vel, umax):
    umax.fill_(1e-3)
    wp.launch(
        kernel=cal_u_max_ptcl_3d_kernel,
        dim=ptcl_mask.shape,
        inputs=[ptcl_mask, ptcl_vel, umax],
    )


@wp.kernel
def apply_gravity_ptcl_kernel(
    ptcl_mask: wp.array1d(dtype=wp.bool),
    ptcl_vel: wp.array1d(dtype=wp.vec3f),
    g: float,
    dt: float,
):
    i = wp.tid()
    if ptcl_mask[i]:
        ptcl_vel[i].y -= g * dt


def apply_gravity_ptcl(ptcl_mask, ptcl_vel, g, dt):
    wp.launch(
        kernel=apply_gravity_ptcl_kernel,
        dim=ptcl_mask.shape,
        inputs=[ptcl_mask, ptcl_vel, g, dt],
    )


@wp.kernel
def count_ptcl_kernel(
    ptcl_mask: wp.array1d(dtype=wp.bool),
    ptcl_pos: wp.array1d(dtype=wp.vec3f),
    ptcl_count: wp.array3d(dtype=wp.int32),
    dx: float,
    globoff: wp.vec3f,
):
    i = wp.tid()
    if ptcl_mask[i]:
        pos = ptcl_pos[i]
        pidxf = pos / dx - globoff
        pidx = wp.vec3i(
            int(wp.floor(pidxf.x)), int(wp.floor(pidxf.y)), int(wp.floor(pidxf.z))
        )
        if idx_valid_3d_func(ptcl_count.shape, pidx):
            wp.atomic_add(ptcl_count, pidx.x, pidx.y, pidx.z, 1)


def count_ptcl(ptcl_mask, ptcl_pos, ptcl_count, dx, globoff):
    ptcl_count.fill_(0)
    wp.launch(
        kernel=count_ptcl_kernel,
        dim=ptcl_mask.shape,
        inputs=[ptcl_mask, ptcl_pos, ptcl_count, dx, globoff],
    )


@wp.kernel
def delete_dense_ptcl_ctype_kernel(
    phi: wp.array3d(dtype=wp.float32),
    cell_type: wp.array3d(dtype=wp.uint8),
    ctype: int,
    ptcl_mask: wp.array1d(dtype=wp.bool),
    ptcl_avail: wp.array1d(dtype=wp.int32),
    ptcl_avail_size: wp.array1d(dtype=wp.int32),
    ptcl_pos: wp.array1d(dtype=wp.vec3f),
    ptcl_count: wp.array3d(dtype=wp.int32),
    max_num: int,
    dx: float,
    globoff: wp.vec3f,
    nb_width: float,
):
    i = wp.tid()
    if ptcl_mask[i]:
        pos = ptcl_pos[i]
        pidxf = pos / dx - globoff
        pidx = wp.vec3i(
            int(wp.floor(pidxf.x)), int(wp.floor(pidxf.y)), int(wp.floor(pidxf.z))
        )
        if idx_valid_3d_func(ptcl_count.shape, pidx):
            if cell_type[pidx.x, pidx.y, pidx.z] == ctype:
                pphi = interp_1_3d_func(phi, pos, dx, wp.vec3f(0.5, 0.5, 0.5), globoff)
                if pphi < -nb_width:
                    delete_ptcl(i, ptcl_mask, ptcl_avail, ptcl_avail_size)
                else:
                    cnt = wp.atomic_add(ptcl_count, pidx.x, pidx.y, pidx.z, 1)
                    if cnt >= max_num:
                        delete_ptcl(i, ptcl_mask, ptcl_avail, ptcl_avail_size)


def delete_dense_ptcl_ctype(
    phi,
    cell_type,
    ctype,
    ptcl_mask,
    ptcl_avail,
    ptcl_avail_size,
    ptcl_pos,
    ptcl_count,
    max_num,
    dx,
    globoff,
    nb_width=1e20,
):
    ptcl_count.fill_(0)
    wp.launch(
        kernel=delete_dense_ptcl_ctype_kernel,
        dim=ptcl_mask.shape,
        inputs=[
            phi,
            cell_type,
            ctype,
            ptcl_mask,
            ptcl_avail,
            ptcl_avail_size,
            ptcl_pos,
            ptcl_count,
            int(max_num),
            dx,
            globoff,
            nb_width,
        ],
    )


@wp.kernel
def delete_out_ptcl_fab_kernel(
    height: wp.array2d(dtype=wp.float32),
    cell_type: wp.array3d(dtype=wp.uint8),
    ptcl_mask: wp.array1d(dtype=wp.bool),
    ptcl_avail: wp.array1d(dtype=wp.int32),
    ptcl_avail_size: wp.array1d(dtype=wp.int32),
    ptcl_pos: wp.array1d(dtype=wp.vec3f),
    ptcl_radius: float,
    fab_bandwidth: int,
    bandwidth: int,
    dx: float,
    globoff: wp.vec3f,
):
    i = wp.tid()
    if ptcl_mask[i]:
        pos = ptcl_pos[i]
        pidxf = pos / dx - wp.vec3f(0.5, 0.5, 0.5) - globoff
        pidx = wp.vec3i(
            int(wp.floor(pidxf.x)), int(wp.floor(pidxf.y)), int(wp.floor(pidxf.z))
        )
        if idx_valid_3d_func(cell_type.shape, pidx):
            if (
                pidx.x < fab_bandwidth or pidx.x >= cell_type.shape[0] - fab_bandwidth
            ) or (
                pidx.z < fab_bandwidth or pidx.z >= cell_type.shape[2] - fab_bandwidth
            ):
                h = height[pidx.x, pidx.z]
                if pos.y >= h - ptcl_radius:
                    delete_ptcl(i, ptcl_mask, ptcl_avail, ptcl_avail_size)
            elif (pidx.x < bandwidth or pidx.x >= cell_type.shape[0] - bandwidth) or (
                pidx.z < bandwidth or pidx.z >= cell_type.shape[2] - bandwidth
            ):
                h = height[pidx.x, pidx.z]
                if pos.y >= h + ptcl_radius:
                    delete_ptcl(i, ptcl_mask, ptcl_avail, ptcl_avail_size)
            elif pidx.y >= cell_type.shape[1] - bandwidth:
                delete_ptcl(i, ptcl_mask, ptcl_avail, ptcl_avail_size)


def delete_out_ptcl_fab(
    height,
    cell_type,
    ptcl_mask,
    ptcl_avail,
    ptcl_avail_size,
    ptcl_pos,
    ptcl_radius,
    fab_bandwidth,
    bandwidth,
    dx,
    globoff,
):
    wp.launch(
        kernel=delete_out_ptcl_fab_kernel,
        dim=ptcl_mask.shape,
        inputs=[
            height,
            cell_type,
            ptcl_mask,
            ptcl_avail,
            ptcl_avail_size,
            ptcl_pos,
            ptcl_radius,
            fab_bandwidth,
            bandwidth,
            dx,
            globoff,
        ],
    )


@wp.kernel
def fill_sparse_ptcl_ctype_kernel(
    phi: wp.array3d(dtype=wp.float32),
    cell_type: wp.array3d(dtype=wp.uint8),
    ctype: int,
    ptcl_count: wp.array3d(dtype=wp.int32),
    ptcl_mask: wp.array1d(dtype=wp.bool),
    ptcl_mask_size: wp.array1d(dtype=wp.int32),
    ptcl_avail: wp.array1d(dtype=wp.int32),
    ptcl_avail_size: wp.array1d(dtype=wp.int32),
    ptcl_pos: wp.array1d(dtype=wp.vec3f),
    ptcl_vel: wp.array1d(dtype=wp.vec3f),
    ux: wp.array3d(dtype=wp.float32),
    uy: wp.array3d(dtype=wp.float32),
    uz: wp.array3d(dtype=wp.float32),
    target_num: int,
    dx: float,
    globoff: wp.vec3f,
    surf_width: float,
    nb_width: float,
):
    i, j, k = wp.tid()
    if cell_type[i, j, k] == ctype:
        cnt = ptcl_count[i, j, k]
        if cnt < target_num:
            pidx = (
                (i + int(globoff.x)) * phi.shape[1] * phi.shape[2]
                + (j + int(globoff.y)) * phi.shape[2]
                + (k + int(globoff.z))
            )
            pos = (
                wp.vec3f(float(i) + 0.5, float(j) + 0.5, float(k) + 0.5) + globoff
            ) * dx
            rnd_state = wp.rand_init(42, pidx * 3 * target_num)
            for c in range(target_num - cnt):
                offset = (
                    wp.vec3f(
                        wp.randf(rnd_state) - 0.5,
                        wp.randf(rnd_state) - 0.5,
                        wp.randf(rnd_state) - 0.5,
                    )
                    * dx
                )
                ppos = pos + offset
                pphi = interp_1_3d_func(phi, ppos, dx, wp.vec3f(0.5, 0.5, 0.5), globoff)
                if pphi <= -surf_width and pphi > -nb_width:
                    idx = allocate_ptcl(
                        ptcl_mask, ptcl_mask_size, ptcl_avail, ptcl_avail_size
                    )
                    vel = interp_umac_1_3d_func(ux, uy, uz, ppos, dx, globoff)
                    ptcl_pos[idx] = ppos
                    ptcl_vel[idx] = vel


def fill_sparse_ptcl_ctype(
    phi,
    cell_type,
    ctype,
    ptcl_count,
    ptcl_mask,
    ptcl_mask_size,
    ptcl_avail,
    ptcl_avail_size,
    ptcl_pos,
    ptcl_vel,
    ux,
    uy,
    uz,
    target_num,
    dx,
    globoff,
    surf_width,
    nb_width=1e20,
):
    count_ptcl(ptcl_mask, ptcl_pos, ptcl_count, dx, globoff)
    wp.launch(
        kernel=fill_sparse_ptcl_ctype_kernel,
        dim=phi.shape,
        inputs=[
            phi,
            cell_type,
            ctype,
            ptcl_count,
            ptcl_mask,
            ptcl_mask_size,
            ptcl_avail,
            ptcl_avail_size,
            ptcl_pos,
            ptcl_vel,
            ux,
            uy,
            uz,
            int(target_num),
            dx,
            globoff,
            surf_width,
            nb_width,
        ],
    )


@wp.kernel
def blend_u_nb_axis_kernel(
    phi: wp.array3d(dtype=wp.float32),
    u: wp.array3d(dtype=wp.float32),
    u_ptcl: wp.array3d(dtype=wp.float32),
    axis: int,
    u_width: float,
):
    i, j, k = wp.tid()
    idx = wp.vec3i(i, j, k)
    idx1 = wp.vec3i(i, j, k)
    idx1[axis] = idx[axis] - 1
    if idx[axis] == 0:
        gphi = phi[i, j, k]
    elif idx[axis] == u.shape[axis] - 1:
        gphi = phi[idx1.x, idx1.y, idx1.z]
    else:
        gphi = (phi[i, j, k] + phi[idx1.x, idx1.y, idx1.z]) * 0.5
    if gphi > -u_width:
        u[i, j, k] = u_ptcl[i, j, k]


def blend_u_nb(phi, ux, uy, uz, ux_ptcl, uy_ptcl, uz_ptcl, u_width):
    wp.launch(
        kernel=blend_u_nb_axis_kernel,
        dim=ux.shape,
        inputs=[phi, ux, ux_ptcl, 0, u_width],
    )
    wp.launch(
        kernel=blend_u_nb_axis_kernel,
        dim=uy.shape,
        inputs=[phi, uy, uy_ptcl, 1, u_width],
    )
    wp.launch(
        kernel=blend_u_nb_axis_kernel,
        dim=uz.shape,
        inputs=[phi, uz, uz_ptcl, 2, u_width],
    )
