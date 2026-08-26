import warp as wp

init_dist = wp.float32(1e20)


@wp.kernel
def target_surface_kernel(
    phi: wp.array3d(dtype=wp.float32),
    phi_tmp: wp.array3d(dtype=wp.float32),
    valid: wp.array3d(dtype=wp.bool),
    dx: float,
):
    i, j, k = wp.tid()
    idx = wp.vec3i(i, j, k)
    sign_change = False
    phi0 = phi[idx.x, idx.y, idx.z]
    est = init_dist * wp.sign(phi0)
    for d in range(wp.static(3)):
        for s in range(wp.static(2)):
            # [-1, 1]
            sn = s * 2 - 1
            offset = wp.vec3i(0, 0, 0)
            offset[d] = sn
            idx1 = idx + offset
            if (idx1[d] >= 0) and (idx1[d] < phi.shape[d]):
                phi1 = phi[idx1.x, idx1.y, idx1.z]
                if wp.sign(phi0) != wp.sign(phi1):
                    sign_change = True
                    theta = phi0 / (phi0 - phi1)
                    est0 = theta * dx * wp.sign(phi0)
                    est = wp.where(wp.abs(est0) < wp.abs(est), est0, est)

    if sign_change:
        valid[idx.x, idx.y, idx.z] = True
    phi_tmp[idx.x, idx.y, idx.z] = est


@wp.func
def update_from_nb(
    phi_tmp: wp.array3d(dtype=wp.float32),
    idx: wp.vec3i,
    dx: float,
):
    nb = wp.vec3f(0.0, 0.0, 0.0)
    for d in range(wp.static(3)):
        offset = wp.vec3i(0, 0, 0)
        offset[d] = 1
        idx1 = idx + offset
        idx2 = idx - offset
        if idx[d] == 0:
            nb[d] = wp.abs(phi_tmp[idx1.x, idx1.y, idx1.z])
        elif idx[d] == phi_tmp.shape[d] - 1:
            nb[d] = wp.abs(phi_tmp[idx2.x, idx2.y, idx2.z])
        else:
            nb[d] = wp.min(
                wp.abs(phi_tmp[idx1.x, idx1.y, idx1.z]),
                wp.abs(phi_tmp[idx2.x, idx2.y, idx2.z]),
            )

    # sort
    if nb[0] > nb[1]:
        tmp = nb[0]
        nb[0] = nb[1]
        nb[1] = tmp
    if nb[0] > nb[2]:
        tmp = nb[0]
        nb[0] = nb[2]
        nb[2] = tmp
    if nb[1] > nb[2]:
        tmp = nb[1]
        nb[1] = nb[2]
        nb[2] = tmp

    dist = nb[0] + dx
    if dist > nb[1]:
        dist = 0.5 * (
            nb[0] + nb[1] + wp.sqrt(2.0 * dx * dx - (nb[1] - nb[0]) * (nb[1] - nb[0]))
        )
        if dist > nb[2]:
            nbsum = nb[0] + nb[1] + nb[2]
            dist = (
                nbsum
                + wp.sqrt(
                    wp.max(
                        0.0,
                        nbsum * nbsum
                        - 3.0
                        * (nb[0] * nb[0] + nb[1] * nb[1] + nb[2] * nb[2] - dx * dx),
                    )
                )
            ) / 3.0

    return dist


@wp.kernel
def propagate_rb_kernel(
    phi: wp.array3d(dtype=wp.float32),
    phi_tmp: wp.array3d(dtype=wp.float32),
    valid: wp.array3d(dtype=wp.bool),
    dx: float,
    axis: int,
    dir: int,
    phase: int,
):
    i, j = wp.tid()
    irb = i * 2 + (j + phase) % 2
    jrb = j
    idx = wp.vec3i()
    in_bound = True
    if axis == 0:
        idx = wp.vec3i(0, irb, jrb)
        in_bound = irb < phi.shape[1]
    elif axis == 1:
        idx = wp.vec3i(irb, 0, jrb)
        in_bound = irb < phi.shape[0]
    elif axis == 2:
        idx = wp.vec3i(irb, jrb, 0)
        in_bound = irb < phi.shape[0]
    if in_bound:
        size = phi.shape[axis]
        if dir == -1:
            idx[axis] = size - 1

        for k in range(size):
            if not valid[idx.x, idx.y, idx.z]:
                dist = update_from_nb(phi_tmp, idx, dx)
                if wp.abs(dist) < wp.abs(phi_tmp[idx.x, idx.y, idx.z]):
                    phi_tmp[idx.x, idx.y, idx.z] = dist * wp.sign(
                        phi[idx.x, idx.y, idx.z]
                    )
            idx[axis] += dir


def propagate_rb(phi, phi_tmp, valid, dx, phase):
    sx, sy, sz = phi.shape
    dims = [[(sy + 1) // 2, sz], [(sx + 1) // 2, sz], [(sx + 1) // 2, sy]]
    for axis in range(3):
        wp.launch(
            kernel=propagate_rb_kernel,
            dim=dims[axis],
            inputs=[phi, phi_tmp, valid, dx, axis, 1, (phase + 0) % 2],
        )
        wp.launch(
            kernel=propagate_rb_kernel,
            dim=dims[axis],
            inputs=[phi, phi_tmp, valid, dx, axis, 1, (phase + 1) % 2],
        )
        wp.launch(
            kernel=propagate_rb_kernel,
            dim=dims[axis],
            inputs=[phi, phi_tmp, valid, dx, axis, -1, (phase + 0) % 2],
        )
        wp.launch(
            kernel=propagate_rb_kernel,
            dim=dims[axis],
            inputs=[phi, phi_tmp, valid, dx, axis, -1, (phase + 1) % 2],
        )


class FSMLevelSet3D:
    def __init__(self, res, dx):
        self._res = res
        self._dx = dx

        self._valid = wp.zeros(res, wp.bool)
        self._phi = wp.zeros(res, wp.float32)
        self._phi_tmp = wp.zeros(res, wp.float32)

    def solve(self, num_iter=1):
        self._valid.fill_(False)
        wp.launch(
            kernel=target_surface_kernel,
            dim=self._res,
            inputs=[self._phi, self._phi_tmp, self._valid, self._dx],
        )
        for i in range(num_iter):
            propagate_rb(self._phi, self._phi_tmp, self._valid, self._dx, i % 2)
        self._phi.assign(self._phi_tmp)
