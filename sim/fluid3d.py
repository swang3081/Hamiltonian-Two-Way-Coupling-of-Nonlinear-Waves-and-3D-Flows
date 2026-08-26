import warp as wp

from sim.interp import idx_valid_3d_func, lookup2d_func, interp_1_3d_func
from sim.common import *


@wp.kernel
def cal_u_center_3d__kernel(
    u: wp.array3d(dtype=wp.vec3f),
    ux: wp.array3d(dtype=wp.float32),
    uy: wp.array3d(dtype=wp.float32),
    uz: wp.array3d(dtype=wp.float32),
):
    i, j, k = wp.tid()
    ux_ = ux[i, j, k] + ux[i + 1, j, k]
    uy_ = uy[i, j, k] + uy[i, j + 1, k]
    uz_ = uz[i, j, k] + uz[i, j, k + 1]
    u[i, j, k] = wp.vec3f(ux_, uy_, uz_) * 0.5


def cal_u_center_3d(u, ux, uy, uz):
    wp.launch(
        kernel=cal_u_center_3d__kernel,
        dim=u.shape,
        inputs=[u, ux, uy, uz],
    )


@wp.kernel
def cal_vorticity_mag_cell_3d__kernel(
    omag: wp.array3d(dtype=wp.float32),
    ux: wp.array3d(dtype=wp.float32),
    uy: wp.array3d(dtype=wp.float32),
    uz: wp.array3d(dtype=wp.float32),
    dx: wp.float32,
):
    i, j, k = wp.tid()
    nx = omag.shape[0]
    ny = omag.shape[1]
    nz = omag.shape[2]

    im = wp.max(i - 1, 0)
    ip = wp.min(i + 1, nx - 1)
    jm = wp.max(j - 1, 0)
    jp = wp.min(j + 1, ny - 1)
    km = wp.max(k - 1, 0)
    kp = wp.min(k + 1, nz - 1)

    inv_x = 1.0 / (wp.float32(ip - im) * dx)
    inv_y = 1.0 / (wp.float32(jp - jm) * dx)
    inv_z = 1.0 / (wp.float32(kp - km) * dx)

    u_jp = 0.5 * (ux[i, jp, k] + ux[i + 1, jp, k])
    u_jm = 0.5 * (ux[i, jm, k] + ux[i + 1, jm, k])
    u_kp = 0.5 * (ux[i, j, kp] + ux[i + 1, j, kp])
    u_km = 0.5 * (ux[i, j, km] + ux[i + 1, j, km])

    v_ip = 0.5 * (uy[ip, j, k] + uy[ip, j + 1, k])
    v_im = 0.5 * (uy[im, j, k] + uy[im, j + 1, k])
    v_kp = 0.5 * (uy[i, j, kp] + uy[i, j + 1, kp])
    v_km = 0.5 * (uy[i, j, km] + uy[i, j + 1, km])

    w_ip = 0.5 * (uz[ip, j, k] + uz[ip, j, k + 1])
    w_im = 0.5 * (uz[im, j, k] + uz[im, j, k + 1])
    w_jp = 0.5 * (uz[i, jp, k] + uz[i, jp, k + 1])
    w_jm = 0.5 * (uz[i, jm, k] + uz[i, jm, k + 1])

    dwdy = (w_jp - w_jm) * inv_y
    dvdz = (v_kp - v_km) * inv_z
    dudz = (u_kp - u_km) * inv_z
    dwdx = (w_ip - w_im) * inv_x
    dvdx = (v_ip - v_im) * inv_x
    dudy = (u_jp - u_jm) * inv_y

    ox = dwdy - dvdz
    oy = dudz - dwdx
    oz = dvdx - dudy
    omag[i, j, k] = wp.sqrt(ox * ox + oy * oy + oz * oz)


def cal_vorticity_mag_cell_3d(omag, ux, uy, uz, dx):
    wp.launch(
        kernel=cal_vorticity_mag_cell_3d__kernel,
        dim=omag.shape,
        inputs=[omag, ux, uy, uz, dx],
    )


@wp.kernel
def cal_u_split_axis_3d_kernel(
    u: wp.array3d(dtype=wp.vec3f),
    uaxis: wp.array3d(dtype=wp.float32),
    axis: int,
):
    i, j, k = wp.tid()
    idx = wp.vec3i(i, j, k)
    idx1 = wp.vec3i(i, j, k)
    idx1[axis] -= 1
    if idx[axis] == 0:
        uaxis[i, j, k] = u[i, j, k][axis]
    elif idx[axis] == uaxis.shape[axis] - 1:
        uaxis[i, j, k] = u[idx1.x, idx1.y, idx1.z][axis]
    else:
        uaxis[i, j, k] = (u[i, j, k][axis] + u[idx1.x, idx1.y, idx1.z][axis]) * 0.5


def cal_u_split_3d(u, ux, uy, uz):
    wp.launch(
        kernel=cal_u_split_axis_3d_kernel,
        dim=ux.shape,
        inputs=[u, ux, 0],
    )
    wp.launch(
        kernel=cal_u_split_axis_3d_kernel,
        dim=uy.shape,
        inputs=[u, uy, 1],
    )
    wp.launch(
        kernel=cal_u_split_axis_3d_kernel,
        dim=uz.shape,
        inputs=[u, uz, 2],
    )


@wp.kernel
def cal_u_max_3d_kernel(
    ux: wp.array3d(dtype=wp.float32),
    uy: wp.array3d(dtype=wp.float32),
    uz: wp.array3d(dtype=wp.float32),
    umax: wp.array1d(dtype=wp.float32),
):
    i, j, k = wp.tid()
    ux_ = 0.5 * (ux[i, j, k] + ux[i + 1, j, k])
    uy_ = 0.5 * (uy[i, j, k] + uy[i, j + 1, k])
    uz_ = 0.5 * (uz[i, j, k] + uz[i, j, k + 1])
    vel = wp.sqrt(ux_ * ux_ + uy_ * uy_ + uz_ * uz_)
    wp.atomic_max(umax, 0, vel)


def cal_u_max_3d(ux, uy, uz, umax, res):
    umax.fill_(1e-3)
    wp.launch(
        kernel=cal_u_max_3d_kernel,
        dim=res,
        inputs=[ux, uy, uz, umax],
    )


@wp.kernel
def cal_u_max_cell_3d_kernel(
    cell_type: wp.array3d(dtype=wp.uint8),
    ux: wp.array3d(dtype=wp.float32),
    uy: wp.array3d(dtype=wp.float32),
    uz: wp.array3d(dtype=wp.float32),
    umax: wp.array1d(dtype=wp.float32),
):
    i, j, k = wp.tid()
    if cell_type[i, j, k] == CellType.FLUID:
        ux_ = 0.5 * (ux[i, j, k] + ux[i + 1, j, k])
        uy_ = 0.5 * (uy[i, j, k] + uy[i, j + 1, k])
        uz_ = 0.5 * (uz[i, j, k] + uz[i, j, k + 1])
        vel = wp.sqrt(ux_ * ux_ + uy_ * uy_ + uz_ * uz_)
        wp.atomic_max(umax, 0, vel)


def cal_u_max_cell_3d(cell_type, ux, uy, uz, umax):
    umax.fill_(1e-3)
    wp.launch(
        kernel=cal_u_max_cell_3d_kernel,
        dim=cell_type.shape,
        inputs=[cell_type, ux, uy, uz, umax],
    )


@wp.kernel
def cal_u_max_solid_cell_3d_kernel(
    cell_type: wp.array3d(dtype=wp.uint8),
    ux: wp.array3d(dtype=wp.float32),
    uy: wp.array3d(dtype=wp.float32),
    uz: wp.array3d(dtype=wp.float32),
    umax: wp.array1d(dtype=wp.float32),
):
    i, j, k = wp.tid()
    if cell_type[i, j, k] == CellType.SOLID:
        ux_ = 0.5 * (ux[i, j, k] + ux[i + 1, j, k])
        uy_ = 0.5 * (uy[i, j, k] + uy[i, j + 1, k])
        uz_ = 0.5 * (uz[i, j, k] + uz[i, j, k + 1])
        vel = wp.sqrt(ux_ * ux_ + uy_ * uy_ + uz_ * uz_)
        wp.atomic_max(umax, 0, vel)


def cal_u_max_solid_cell_3d(cell_type, ux_bc, uy_bc, uz_bc, umax):
    umax.fill_(1e-3)
    wp.launch(
        kernel=cal_u_max_solid_cell_3d_kernel,
        dim=cell_type.shape,
        inputs=[cell_type, ux_bc, uy_bc, uz_bc, umax],
    )


@wp.func
def is_fluid_cell_func(cell_type: wp.array3d(dtype=wp.uint8), idx: wp.vec3i):
    ret = False
    if idx_valid_3d_func(cell_type.shape, idx):
        ret = cell_type[idx.x, idx.y, idx.z] == CellType.FLUID
    return ret


@wp.func
def is_air_cell_func(cell_type: wp.array3d(dtype=wp.uint8), idx: wp.vec3i):
    ret = False
    if idx_valid_3d_func(cell_type.shape, idx):
        ret = cell_type[idx.x, idx.y, idx.z] == CellType.AIR
    return ret


@wp.func
def is_solid_cell_func(cell_type: wp.array3d(dtype=wp.uint8), idx: wp.vec3i):
    ret = True
    if idx_valid_3d_func(cell_type.shape, idx):
        ret = cell_type[idx.x, idx.y, idx.z] == CellType.SOLID
    return ret


@wp.func
def is_fab_cell_func(cell_type: wp.array3d(dtype=wp.uint8), idx: wp.vec3i):
    ret = True
    if idx_valid_3d_func(cell_type.shape, idx):
        ret = cell_type[idx.x, idx.y, idx.z] == CellType.FAB
    return ret


@wp.kernel
def mark_cell_type_phi_kernel(
    phi: wp.array3d(dtype=wp.float32),
    cell_type: wp.array3d(dtype=wp.uint8),
):
    i, j, k = wp.tid()
    if cell_type[i, j, k] != CellType.SOLID and cell_type[i, j, k] != CellType.FAB:
        if phi[i, j, k] < 0.0:
            cell_type[i, j, k] = CellType.FLUID
        else:
            cell_type[i, j, k] = CellType.AIR


def mark_cell_type_phi(phi, cell_type):
    wp.launch(
        kernel=mark_cell_type_phi_kernel,
        dim=phi.shape,
        inputs=[phi, cell_type],
    )


@wp.kernel
def mark_u_valid_cell_kernel(
    cell_type: wp.array3d(dtype=wp.uint8),
    valid: wp.array3d(dtype=wp.bool),
    axis: int,
):
    i, j, k = wp.tid()
    idx = wp.vec3i(i, j, k)
    idx1 = wp.vec3i(i, j, k)
    idx1[axis] -= 1
    if (
        is_fluid_cell_func(cell_type, idx)
        or is_fluid_cell_func(cell_type, idx1)
        or is_fab_cell_func(cell_type, idx)
        or is_fab_cell_func(cell_type, idx1)
    ):
        valid[i, j, k] = True


@wp.kernel
def extrapolate_q_kernel(
    q: wp.array3d(dtype=wp.float32),
    q_tmp: wp.array3d(dtype=wp.float32),
    valid: wp.array3d(dtype=wp.bool),
    valid_tmp: wp.array3d(dtype=wp.bool),
):
    i, j, k = wp.tid()
    idx = wp.vec3i(i, j, k)

    q_tmp[i, j, k] = q[i, j, k]
    valid_tmp[i, j, k] = valid[i, j, k]
    if not valid[i, j, k]:
        val = 0.0
        cnt = 0
        for d in range(wp.static(3)):
            for s in range(wp.static(2)):
                # [-1, 1]
                sn = s * 2 - 1
                offset = wp.vec3i(0, 0, 0)
                offset[d] = sn
                idx1 = idx + offset
                if idx_valid_3d_func(q.shape, idx1):
                    if valid[idx1.x, idx1.y, idx1.z]:
                        val += q[idx1.x, idx1.y, idx1.z]
                        cnt += 1
        if cnt > 0:
            q_tmp[i, j, k] = val / float(cnt)
            valid_tmp[i, j, k] = True


def extrapolate_q(grid, grid_tmp, valid, valid_tmp, num_iter=4):
    for i in range(num_iter):
        wp.launch(
            kernel=extrapolate_q_kernel,
            dim=grid.shape,
            inputs=[grid, grid_tmp, valid, valid_tmp],
        )
        grid.assign(grid_tmp)
        valid.assign(valid_tmp)


def extrapolate_u_cell(
    cell_type, ux, uy, uz, ux_tmp, uy_tmp, uz_tmp, valid, valid_tmp, num_iter=4
):
    valid.fill_(False)
    wp.launch(
        kernel=mark_u_valid_cell_kernel,
        dim=ux.shape,
        inputs=[cell_type, valid, 0],
    )
    extrapolate_q(ux, ux_tmp, valid, valid_tmp, num_iter)

    valid.fill_(False)
    wp.launch(
        kernel=mark_u_valid_cell_kernel,
        dim=uy.shape,
        inputs=[cell_type, valid, 1],
    )
    extrapolate_q(uy, uy_tmp, valid, valid_tmp, num_iter)

    valid.fill_(False)
    wp.launch(
        kernel=mark_u_valid_cell_kernel,
        dim=uz.shape,
        inputs=[cell_type, valid, 2],
    )
    extrapolate_q(uz, uz_tmp, valid, valid_tmp, num_iter)


@wp.kernel
def apply_gravity_kernel(
    u: wp.array3d(dtype=wp.float32),
    g: float,
    dt: float,
):
    i, j, k = wp.tid()
    u[i, j, k] -= g * dt


def apply_gravity(u, g, dt):
    wp.launch(
        kernel=apply_gravity_kernel,
        dim=u.shape,
        inputs=[u, float(g), float(dt)],
    )


@wp.kernel
def sample_height_cell_kernel(
    cell_type: wp.array3d(dtype=wp.uint8),
    phi: wp.array3d(dtype=wp.float32),
    height: wp.array2d(dtype=wp.float32),
    dx: float,
    globoff: wp.vec3f,
    air_thresh: int,
):
    i, k = wp.tid()
    cnt = int(0)
    flag = bool(False)
    for j in range(cell_type.shape[1]):
        if cell_type[i, j, k] == CellType.FAB:
            if idx_valid_3d_func(phi.shape, wp.vec3i(i, j + 1, k)):
                if phi[i, j + 1, k] >= 0.0:
                    height[i, k] = ((float(j) + 0.5) + globoff.y) * dx - phi[i, j, k]
                    flag = True
                    break

        if cell_type[i, j, k] == CellType.AIR or cell_type[i, j, k] == CellType.SOLID:
            cnt += 1
        else:
            cnt = 0
        if cnt >= air_thresh:
            cj = j - air_thresh
            height[i, k] = ((float(cj) + 0.5) + globoff.y) * dx - phi[i, cj, k]
            flag = True
            break
    if not flag:
        height[i, k] = (float(cell_type.shape[1]) + globoff.y) * dx


def sample_height_cell(cell_type, phi, height, dx, globoff, air_thresh=3):
    wp.launch(
        kernel=sample_height_cell_kernel,
        dim=height.shape,
        inputs=[cell_type, phi, height, float(dx), globoff, air_thresh],
    )


@wp.kernel
def sample_height_fab_cell_kernel(
    cell_type: wp.array3d(dtype=wp.uint8),
    phi: wp.array3d(dtype=wp.float32),
    height: wp.array2d(dtype=wp.float32),
    dx: float,
    globoff: wp.vec3f,
    fab_bandwidth: int,
    air_thresh: int,
):
    i, k = wp.tid()
    cnt = int(0)
    flag = bool(False)
    for j in range(cell_type.shape[1]):
        if j > fab_bandwidth and cell_type[i, j, k] == CellType.FAB:
            if idx_valid_3d_func(phi.shape, wp.vec3i(i, j + 1, k)):
                if phi[i, j + 1, k] >= 0.0:
                    height[i, k] = ((float(j) + 0.5) + globoff.y) * dx - phi[i, j, k]
                    flag = True
                    break

        if cell_type[i, j, k] == CellType.AIR or cell_type[i, j, k] == CellType.SOLID:
            cnt += 1
        else:
            cnt = 0
        if cnt >= air_thresh:
            cj = j - air_thresh
            height[i, k] = ((float(cj) + 0.5) + globoff.y) * dx - phi[i, cj, k]
            flag = True
            break
    if not flag:
        height[i, k] = (float(cell_type.shape[1]) + globoff.y) * dx


def sample_height_fab_cell(
    cell_type, phi, height, dx, globoff, fab_bandwidth, air_thresh=3
):
    wp.launch(
        kernel=sample_height_fab_cell_kernel,
        dim=height.shape,
        inputs=[cell_type, phi, height, float(dx), globoff, fab_bandwidth, air_thresh],
    )


@wp.kernel
def sample_surface_hvel_fab_cell_kernel(
    cell_type: wp.array3d(dtype=wp.uint8),
    phi: wp.array3d(dtype=wp.float32),
    ux: wp.array3d(dtype=wp.float32),
    uz: wp.array3d(dtype=wp.float32),
    hux: wp.array2d(dtype=wp.float32),
    huz: wp.array2d(dtype=wp.float32),
    dx: float,
    globoff: wp.vec3f,
    fab_bandwidth: int,
    air_thresh: int,
):
    """Sample horizontal velocities (ux, uz) at the free surface."""
    i, k = wp.tid()
    cnt = int(0)
    flag = bool(False)
    for j in range(cell_type.shape[1]):
        if j > fab_bandwidth and cell_type[i, j, k] == CellType.FAB:
            if idx_valid_3d_func(phi.shape, wp.vec3i(i, j + 1, k)):
                if phi[i, j + 1, k] >= 0.0:
                    surface_y = ((float(j) + 0.5) + globoff.y) * dx - phi[i, j, k]
                    pos = wp.vec3f(
                        (float(i) + 0.5 + globoff.x) * dx,
                        surface_y,
                        (float(k) + 0.5 + globoff.z) * dx,
                    )
                    hux[i, k] = interp_1_3d_func(
                        ux, pos, dx, wp.vec3f(0.0, 0.5, 0.5), globoff
                    )
                    huz[i, k] = interp_1_3d_func(
                        uz, pos, dx, wp.vec3f(0.5, 0.5, 0.0), globoff
                    )
                    flag = True
                    break

        if cell_type[i, j, k] == CellType.AIR or cell_type[i, j, k] == CellType.SOLID:
            cnt += 1
        else:
            cnt = 0
        if cnt >= air_thresh:
            cj = j - air_thresh
            surface_y = ((float(cj) + 0.5) + globoff.y) * dx - phi[i, cj, k]
            pos = wp.vec3f(
                (float(i) + 0.5 + globoff.x) * dx,
                surface_y,
                (float(k) + 0.5 + globoff.z) * dx,
            )
            hux[i, k] = interp_1_3d_func(
                ux, pos, dx, wp.vec3f(0.0, 0.5, 0.5), globoff
            )
            huz[i, k] = interp_1_3d_func(
                uz, pos, dx, wp.vec3f(0.5, 0.5, 0.0), globoff
            )
            flag = True
            break
    if not flag:
        hux[i, k] = 0.0
        huz[i, k] = 0.0


def sample_surface_hvel_fab_cell(
    cell_type, phi, ux, uz, hux, huz, dx, globoff, fab_bandwidth, air_thresh=3
):
    wp.launch(
        kernel=sample_surface_hvel_fab_cell_kernel,
        dim=hux.shape,
        inputs=[cell_type, phi, ux, uz, hux, huz, float(dx), globoff,
                fab_bandwidth, air_thresh],
    )


@wp.kernel
def sample_height_fab_merged_solid_cell_kernel(
    cell_type: wp.array3d(dtype=wp.uint8),
    phi: wp.array3d(dtype=wp.float32),
    height: wp.array2d(dtype=wp.float32),
    dx: float,
    globoff: wp.vec3f,
    fab_bandwidth: int,
    air_thresh: int,
):
    i, k = wp.tid()
    cnt = int(0)
    flag = bool(False)
    for j in range(cell_type.shape[1]):
        if j > fab_bandwidth and cell_type[i, j, k] == CellType.FAB:
            if idx_valid_3d_func(phi.shape, wp.vec3i(i, j + 1, k)):
                if phi[i, j + 1, k] >= 0.0:
                    height[i, k] = ((float(j) + 0.5) + globoff.y) * dx - phi[i, j, k]
                    flag = True
                    break

        if cell_type[i, j, k] == CellType.AIR:
            cnt += 1
        else:
            cnt = 0
        if cnt >= air_thresh:
            cj = j - air_thresh
            if cell_type[i, cj, k] == CellType.FLUID:
                height[i, k] = ((float(cj) + 0.5) + globoff.y) * dx - phi[i, cj, k]
            else:
                height[i, k] = 0.0
            flag = True
            break
    if not flag:
        height[i, k] = (float(cell_type.shape[1]) + globoff.y) * dx


def sample_height_fab_merged_solid_cell(
    cell_type, phi, height, dx, globoff, fab_bandwidth, air_thresh=3
):
    wp.launch(
        kernel=sample_height_fab_merged_solid_cell_kernel,
        dim=height.shape,
        inputs=[cell_type, phi, height, float(dx), globoff, fab_bandwidth, air_thresh],
    )


@wp.kernel
def copy_grid_offset_kernel(
    grid_old: wp.array3d(dtype=wp.float32),
    grid_new: wp.array3d(dtype=wp.float32),
    offset: wp.vec3i,
):
    i, j, k = wp.tid()
    idx = wp.vec3i(i, j, k)
    idx1 = idx + offset
    if idx_valid_3d_func(grid_old.shape, idx1):
        grid_new[i, j, k] = grid_old[idx1.x, idx1.y, idx1.z]


def copy_grid_offset(grid_old, grid_new, offset):
    wp.launch(
        kernel=copy_grid_offset_kernel,
        dim=grid_new.shape,
        inputs=[grid_old, grid_new, offset],
    )


@wp.kernel
def conv2d_replicate_padding_kernel(
    a: wp.array2d(dtype=wp.float32),
    b: wp.array2d(dtype=wp.float32),
    c: wp.array2d(dtype=wp.float32),
    padding: wp.vec2i,
):
    i, j = wp.tid()
    flag = False
    if i < padding[0] or i >= a.shape[0] - padding[0]:
        flag = True
    if j < padding[1] or j >= a.shape[1] - padding[1]:
        flag = True
    if not flag:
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
    else:
        c[i, j] = a[i, j]


def conv2d_replicate_padding_wp(a, b, c, padding):
    wp.launch(
        kernel=conv2d_replicate_padding_kernel,
        dim=a.shape,
        inputs=[a, b, c, padding],
    )


@wp.kernel
def cal_laplace_2d_kernel(
    x: wp.array2d(dtype=wp.float32),
    g: wp.array2d(dtype=wp.float32),
    padding: wp.vec2i,
):
    i, j = wp.tid()
    il = padding[0]
    ir = x.shape[0] - 1 - padding[0]
    jl = padding[1]
    jr = x.shape[1] - 1 - padding[1]
    if i >= il and i <= ir and j >= jl and j <= jr:
        s = 0.0
        s += x[wp.clamp(i + 1, il, ir), j]
        s += x[wp.clamp(i - 1, il, ir), j]
        s += x[i, wp.clamp(j + 1, jl, jr)]
        s += x[i, wp.clamp(j - 1, jl, jr)]
        s -= 4.0 * x[i, j]
        g[i, j] = s


def cal_laplace_2d(x, g, padding):
    wp.launch(
        kernel=cal_laplace_2d_kernel,
        dim=x.shape,
        inputs=[x, g, padding],
    )


@wp.kernel
def smooth_poisson_rb_kernel(
    x: wp.array2d(dtype=wp.float32),
    g: wp.array2d(dtype=wp.float32),
    padding: wp.vec2i,
    phase: int,
):
    i, j = wp.tid()
    irb = i * 2 + (j + phase) % 2
    jrb = j
    il = padding[0]
    ir = x.shape[0] - 1 - padding[0]
    jl = padding[1]
    jr = x.shape[1] - 1 - padding[1]
    if irb >= il and irb <= ir and jrb >= jl and jrb <= jr:
        s = 0.0
        s += x[wp.clamp(irb + 1, 0, x.shape[0] - 1), jrb]
        s += x[wp.clamp(irb - 1, 0, x.shape[0] - 1), jrb]
        s += x[irb, wp.clamp(jrb + 1, 0, x.shape[1] - 1)]
        s += x[irb, wp.clamp(jrb - 1, 0, x.shape[1] - 1)]
        s -= g[irb, jrb]
        x[irb, jrb] = s * 0.25


def smooth_poisson_rb(x, g, padding, phase):
    sx, sy = x.shape
    shape = [(sx + 1) // 2, sy]

    wp.launch(
        kernel=smooth_poisson_rb_kernel,
        dim=shape,
        inputs=[x, g, padding, (phase + 0) % 2],
    )

    wp.launch(
        kernel=smooth_poisson_rb_kernel,
        dim=shape,
        inputs=[x, g, padding, (phase + 1) % 2],
    )


def smooth_poisson(x, g, padding, num_iter=20):
    num_iter_2 = num_iter // 2
    padding = wp.vec2i(padding[0], padding[1])
    cal_laplace_2d(x, g, padding)
    for i in range(num_iter_2):
        smooth_poisson_rb(x, g, padding, 0)
        smooth_poisson_rb(x, g, padding, 1)


@wp.kernel
def smooth_laplace_rb_kernel(
    x: wp.array2d(dtype=wp.float32),
    padding: wp.vec2i,
    phase: int,
):
    i, j = wp.tid()
    irb = i * 2 + (j + phase) % 2
    jrb = j
    il = padding[0]
    ir = x.shape[0] - 1 - padding[0]
    jl = padding[1]
    jr = x.shape[1] - 1 - padding[1]
    if irb >= il and irb <= ir and jrb >= jl and jrb <= jr:
        s = 0.0
        s += x[wp.clamp(irb + 1, 0, x.shape[0] - 1), jrb]
        s += x[wp.clamp(irb - 1, 0, x.shape[0] - 1), jrb]
        s += x[irb, wp.clamp(jrb + 1, 0, x.shape[1] - 1)]
        s += x[irb, wp.clamp(jrb - 1, 0, x.shape[1] - 1)]
        x[irb, jrb] = s * 0.25


def smooth_lapalce_rb(x, padding, phase):
    sx, sy = x.shape
    shape = [(sx + 1) // 2, sy]

    wp.launch(
        kernel=smooth_laplace_rb_kernel,
        dim=shape,
        inputs=[x, padding, (phase + 0) % 2],
    )

    wp.launch(
        kernel=smooth_laplace_rb_kernel,
        dim=shape,
        inputs=[x, padding, (phase + 1) % 2],
    )


def smooth_laplace(x, padding, num_iter=16):
    num_iter_2 = num_iter // 2
    padding = wp.vec2i(padding[0], padding[1])
    for i in range(num_iter_2):
        smooth_lapalce_rb(x, padding, 0)
        smooth_lapalce_rb(x, padding, 1)
