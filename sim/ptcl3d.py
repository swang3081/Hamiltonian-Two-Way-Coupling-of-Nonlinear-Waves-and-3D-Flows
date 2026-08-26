import warp as wp

from sim.interp import *

from utils.wp_utils import add_const_3d


@wp.func
def allocate_ptcl(
    ptcl_mask: wp.array1d(dtype=wp.bool),
    ptcl_mask_size: wp.array1d(dtype=wp.int32),
    ptcl_avail: wp.array1d(dtype=wp.int32),
    ptcl_avail_size: wp.array1d(dtype=wp.int32),
):
    idx = -1
    psize = wp.atomic_add(ptcl_mask_size, 0, 1)
    if psize >= ptcl_mask.shape[0]:
        avail_idx = wp.atomic_sub(ptcl_avail_size, 0, 1)
        avail_idx = avail_idx - 1
        if avail_idx >= 0:
            idx = ptcl_avail[avail_idx]
            ptcl_mask[idx] = True
    else:
        idx = psize
        ptcl_mask[idx] = True
    assert idx != -1, "No available particle slot!"
    return idx


@wp.func
def delete_ptcl(
    idx: int,
    ptcl_mask: wp.array1d(dtype=wp.bool),
    ptcl_avail: wp.array1d(dtype=wp.int32),
    ptcl_avail_size: wp.array1d(dtype=wp.int32),
):
    ptcl_mask[idx] = False
    avail_idx = wp.atomic_add(ptcl_avail_size, 0, 1)
    assert avail_idx < ptcl_avail.shape[0], "ptcl_avail is full!"
    if avail_idx < ptcl_avail.shape[0]:
        ptcl_avail[avail_idx] = idx


def limit_mask_size(ptcl_mask, ptcl_mask_size):
    size = ptcl_mask_size.numpy()[0]
    if size > ptcl_mask.shape[0]:
        size = ptcl_mask.shape[0] + 1
        ptcl_mask_size.fill_(size)


@wp.kernel
def init_ptcl_phi_kernel(
    phi: wp.array3d(dtype=wp.float32),
    ptcl_mask: wp.array1d(dtype=wp.bool),
    ptcl_mask_size: wp.array1d(dtype=wp.int32),
    ptcl_avail: wp.array1d(dtype=wp.int32),
    ptcl_avail_size: wp.array1d(dtype=wp.int32),
    ptcl_pos: wp.array1d(dtype=wp.vec3f),
    ptcl_per_cell: int,
    ptcl_radius: float,
    dx: float,
    globoff: wp.vec3f,
    nb_width: float,
):
    i, j, k = wp.tid()
    pidx = (
        (i + int(globoff.x)) * phi.shape[1] * phi.shape[2]
        + (j + int(globoff.y)) * phi.shape[2]
        + (k + int(globoff.z))
    )

    pos = (wp.vec3f(float(i) + 0.5, float(j) + 0.5, float(k) + 0.5) + globoff) * dx
    rnd_state = wp.rand_init(42, pidx * 3 * ptcl_per_cell)
    for c in range(ptcl_per_cell):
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
        if pphi <= 0 and pphi >= -nb_width:
            idx = allocate_ptcl(ptcl_mask, ptcl_mask_size, ptcl_avail, ptcl_avail_size)
            ptcl_pos[idx] = ppos


def init_ptcl_phi(
    phi,
    ptcl_mask,
    ptcl_mask_size,
    ptcl_avail,
    ptcl_avail_size,
    ptcl_pos,
    ptcl_per_cell,
    ptcl_radius,
    dx,
    globoff,
    nb_width=1e20,
):
    wp.launch(
        kernel=init_ptcl_phi_kernel,
        dim=phi.shape,
        inputs=[
            phi,
            ptcl_mask,
            ptcl_mask_size,
            ptcl_avail,
            ptcl_avail_size,
            ptcl_pos,
            ptcl_per_cell,
            ptcl_radius,
            dx,
            globoff,
            nb_width,
        ],
    )


@wp.kernel
def merge_phi_ptcl_kernel(
    phi: wp.array3d(dtype=wp.float32),
    ptcl_mask: wp.array1d(dtype=wp.bool),
    ptcl_pos: wp.array1d(dtype=wp.vec3f),
    ptcl_radius: float,
    dx: float,
    globoff: wp.vec3f,
):
    eps = 1e-5
    size = phi.shape

    i = wp.tid()
    if ptcl_mask[i]:
        pos = ptcl_pos[i]
        uvw = pos / dx - wp.vec3f(0.5, 0.5, 0.5) - globoff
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
                    if idx_valid_3d_func(phi.shape, idx):
                        pgrid = (
                            wp.vec3f(
                                float(idx.x) + 0.5,
                                float(idx.y) + 0.5,
                                float(idx.z) + 0.5,
                            )
                            + globoff
                        ) * dx
                        val = wp.length(pos - pgrid) - ptcl_radius
                        wp.atomic_min(phi, idx.x, idx.y, idx.z, val)


def merge_phi_ptcl(phi, ptcl_mask, ptcl_pos, ptcl_radius, dx, globoff, phi_width=1.0):
    add_const_3d(phi, phi, phi_width * dx)
    wp.launch(
        kernel=merge_phi_ptcl_kernel,
        dim=ptcl_mask.shape,
        inputs=[
            phi,
            ptcl_mask,
            ptcl_pos,
            ptcl_radius,
            dx,
            globoff,
        ],
    )


def ptcl_sys_info(ptcl_mask, ptcl_mask_size, ptcl_avail, ptcl_avail_size):
    ptcl_mask_np = ptcl_mask.numpy()
    ptcl_mask_size_np = ptcl_mask_size.numpy()
    ptcl_avail_np = ptcl_avail.numpy()
    ptcl_avail_size_np = ptcl_avail_size.numpy()

    info = {}
    info["ptcl_total"] = ptcl_mask_np.shape[0]
    info["avail_total"] = ptcl_avail_np.shape[0]
    info["ptcl_count"] = ptcl_mask_np.sum()
    info["avail_count"] = ptcl_avail_size_np[0]
    info["mask_size"] = ptcl_mask_size_np[0]

    return info
