import warp as wp

import numpy as np

from sim.common import *

from sim.interp import *
from sim.fluid3d import *


@wp.func
def world_to_local_func(p_world: wp.vec3f, spos: wp.vec3f, quat: wp.quatf):
    return wp.quat_rotate(wp.quat_inverse(quat), p_world - spos)


@wp.func
def sample_vol_by_pos_func(
    vol_id: wp.uint64, spos: wp.vec3f, quat: wp.quatf, p_world: wp.vec3f
):
    p_local = world_to_local_func(p_world, spos, quat)
    q = wp.volume_world_to_index(vol_id, p_local)
    f = wp.volume_sample(vol_id, q, wp.Volume.LINEAR, dtype=float)
    return f


@wp.func
def sample_vol_grad_by_pos_func(
    vol_id: wp.uint64, spos: wp.vec3f, quat: wp.quatf, p_world: wp.vec3f, dx: float
):
    p_local = world_to_local_func(p_world, spos, quat)
    q = wp.volume_world_to_index(vol_id, p_local)
    grad = wp.vec3f(0.0, 0.0, 0.0)
    f = wp.volume_sample_grad(vol_id, q, wp.Volume.LINEAR, grad, dtype=float)
    grad = grad / dx
    grad = wp.quat_rotate(quat, grad)
    return f, grad


def integrate_rigid_body_host(
    q,
    qd,
    f,
    com,
    inertia,
    inv_mass,
    inv_inertia,
    gravity,
    dt,
):
    # unpack transform
    x0 = wp.transform_get_translation(q)
    r0 = wp.transform_get_rotation(q)
    # unpack spatial twist
    w0 = wp.spatial_top(qd)
    v0 = wp.spatial_bottom(qd)
    # unpack spatial wrench
    t0 = wp.spatial_top(f)
    f0 = wp.spatial_bottom(f)
    x_com = x0 + wp.quat_rotate(r0, com)
    # linear part
    v1 = v0 + (f0 * inv_mass + gravity * wp.nonzero(inv_mass)) * dt
    x1 = x_com + v1 * dt
    # angular part (compute in body frame)
    wb = wp.quat_rotate_inv(r0, w0)
    tb = wp.quat_rotate_inv(r0, t0) - wp.cross(wb, inertia * wb)  # coriolis forces

    w1 = wp.quat_rotate(r0, wb + inv_inertia * tb * dt)
    r1 = wp.normalize(r0 + wp.quat(w1[0], w1[1], w1[2], 0.0) * r0 * 0.5 * dt)

    q_new = wp.transform(x1 - wp.quat_rotate(r1, com), r1)
    qd_new = wp.spatial_vector(w1[0], w1[1], w1[2], v1[0], v1[1], v1[2])

    return q_new, qd_new


@wp.func
def sample_vel_by_pos_func(
    spos: wp.vec3f,
    quat: wp.quatf,
    com: wp.vec3f,
    vel: wp.vec3f,
    w: wp.vec3f,
    p_world: wp.vec3f,
):
    x_com = spos + wp.quat_rotate(quat, com)
    r = p_world - x_com
    v = vel + wp.cross(w, r)
    return v


@wp.kernel
def cal_u_bc_by_rb_axis_kernel(
    uaxis_bc: wp.array3d(dtype=wp.float32),
    cell_type: wp.array3d(dtype=wp.uint8),
    spos: wp.vec3f,
    quat: wp.quatf,
    com: wp.vec3f,
    vel: wp.vec3f,
    w: wp.vec3f,
    dx: wp.float32,
    axis: int,
    globoff: wp.vec3f,
):
    i, j, k = wp.tid()
    idx = wp.vec3i(i, j, k)
    idx1 = wp.vec3i(i, j, k)
    idx1[axis] -= 1

    if idx_valid_3d_func(cell_type.shape, idx) and idx_valid_3d_func(
        cell_type.shape, idx1
    ):
        if (
            cell_type[idx.x, idx.y, idx.z] == CellType.SOLID
            or cell_type[idx1.x, idx1.y, idx1.z] == CellType.SOLID
        ):
            face_center_pos = (
                wp.vec3f(float(i), float(j), float(k))
                + wp.vec3f(0.5, 0.5, 0.5)
                + globoff
            ) * dx
            face_center_pos[axis] -= 0.5 * dx

            x_com = spos + wp.quat_rotate(quat, com)
            r = face_center_pos - x_com
            v = vel + wp.cross(w, r)
            uaxis_bc[i, j, k] = v[axis]


def cal_u_bc_by_rb(
    spos,
    quat,
    com,
    vel,
    w,
    ux_bc,
    uy_bc,
    uz_bc,
    cell_type,
    dx,
    globoff,
):
    wp.launch(
        kernel=cal_u_bc_by_rb_axis_kernel,
        dim=ux_bc.shape,
        inputs=[ux_bc, cell_type, spos, quat, com, vel, w, dx, 0, globoff],
    )
    wp.launch(
        kernel=cal_u_bc_by_rb_axis_kernel,
        dim=uy_bc.shape,
        inputs=[uy_bc, cell_type, spos, quat, com, vel, w, dx, 1, globoff],
    )
    wp.launch(
        kernel=cal_u_bc_by_rb_axis_kernel,
        dim=uz_bc.shape,
        inputs=[uz_bc, cell_type, spos, quat, com, vel, w, dx, 2, globoff],
    )


@wp.kernel
def mark_cell_type_solid_phi_kernel(
    vol_idx: wp.uint64,
    spos: wp.vec3f,
    quat: wp.quatf,
    phi: wp.array3d(dtype=wp.float32),
    cell_type: wp.array3d(dtype=wp.uint8),
    dx: wp.float32,
    globoff: wp.vec3f,
):
    i, j, k = wp.tid()
    p = (
        wp.vec3f(float(i), float(j), float(k)) + wp.vec3f(0.5, 0.5, 0.5) + globoff
    ) * dx

    center_ls_value = phi[i, j, k]
    center_solid_phi_value = sample_vol_by_pos_func(vol_idx, spos, quat, p)

    if cell_type[i, j, k] != CellType.FAB:
        if center_solid_phi_value < 0:
            cell_type[i, j, k] = CellType.SOLID
            if center_ls_value < 0:
                phi[i, j, k] = wp.max(0.5 * dx, -center_solid_phi_value)
        else:
            cell_type[i, j, k] = CellType.AIR
            if center_ls_value < 0:
                cell_type[i, j, k] = CellType.FLUID
                for d in range(wp.static(3)):
                    for s in range(wp.static(2)):
                        # [-1, 1]
                        sn = s * 2 - 1
                        offset = wp.vec3i(0, 0, 0)
                        offset[d] = sn
                        idx1 = wp.vec3i(i, j, k) + offset
                        if idx_valid_3d_func(cell_type.shape, idx1):
                            if cell_type[idx1.x, idx1.y, idx1.z] == CellType.SOLID:
                                phi[i, j, k] = -0.5 * dx


def mark_cell_type_solid_phi(vol_idx, spos, quat, phi, cell_type, dx, globoff):
    wp.launch(
        kernel=mark_cell_type_solid_phi_kernel,
        dim=cell_type.shape,
        inputs=[vol_idx, spos, quat, phi, cell_type, dx, globoff],
    )


@wp.kernel
def push_ptcl_solid_3d_kernel(
    vol_idx: wp.uint64,
    cell_type: wp.array3d(dtype=wp.uint8),
    ptcl_mask: wp.array1d(dtype=wp.bool),
    ptcl_pos: wp.array1d(dtype=wp.vec3f),
    ptcl_vel: wp.array1d(dtype=wp.vec3f),
    ptcl_radius: float,
    spos: wp.vec3f,
    quat: wp.quatf,
    com: wp.vec3f,
    vel: wp.vec3f,
    w: wp.vec3f,
    grid_dx: float,
    sdx: float,
    globoff: wp.vec3f,
):
    i = wp.tid()
    if ptcl_mask[i]:
        ppos = ptcl_pos[i]
        pvel = ptcl_vel[i]
        pidxf = ppos / grid_dx + wp.vec3f(0.5, 0.5, 0.5) - globoff
        pidx = wp.vec3i(
            int(wp.floor(pidxf.x)), int(wp.floor(pidxf.y)), int(wp.floor(pidxf.z))
        )
        if idx_valid_3d_func(cell_type.shape, pidx):
            if cell_type[pidx.x, pidx.y, pidx.z] == CellType.SOLID:
                pphi, pgrad = sample_vol_grad_by_pos_func(
                    vol_idx, spos, quat, ppos, sdx
                )
                if pphi < ptcl_radius:
                    pgrad = pgrad / (wp.length(pgrad) + 1e-8)
                    ppos = ppos - (pphi - ptcl_radius) * pgrad * 1.05

                    svel = sample_vel_by_pos_func(spos, quat, com, vel, w, ppos)
                    svel_n = wp.dot(svel, pgrad)
                    pvel_n = wp.dot(pvel, pgrad)
                    if pvel_n < svel_n:
                        pvel = pvel + (svel_n - pvel_n) * pgrad
                    ptcl_pos[i] = ppos
                    ptcl_vel[i] = pvel


def push_ptcl_solid_3d(
    vol_idx,
    cell_type,
    ptcl_mask,
    ptcl_pos,
    ptcl_vel,
    ptcl_radius,
    spos,
    quat,
    com,
    vel,
    w,
    grid_dx,
    sdx,
    globoff,
):
    wp.launch(
        kernel=push_ptcl_solid_3d_kernel,
        dim=ptcl_mask.shape,
        inputs=[
            vol_idx,
            cell_type,
            ptcl_mask,
            ptcl_pos,
            ptcl_vel,
            ptcl_radius,
            spos,
            quat,
            com,
            vel,
            w,
            grid_dx,
            sdx,
            globoff,
        ],
    )


@wp.kernel
def cal_pressure_kernel(
    cell_type: wp.array3d(dtype=wp.uint8),
    pseudo_pressure: wp.array3d(dtype=wp.float32),
    world_com: wp.vec3f,
    dx: float,
    dt: float,
    force_out: wp.array(dtype=wp.vec3f),
    torque_out: wp.array(dtype=wp.vec3f),
    globoff: wp.vec3f,
):
    i, j, k = wp.tid()
    idx = wp.vec3i(i, j, k)

    if cell_type[i, j, k] == CellType.SOLID:
        for d in range(wp.static(3)):
            for s in range(wp.static(2)):
                # [-1, 1]
                sn = s * 2 - 1
                offset = wp.vec3i(0, 0, 0)
                offset[d] = sn
                fdi = float(offset.x)
                fdj = float(offset.y)
                fdk = float(offset.z)
                idx1 = idx + offset

                if is_fluid_cell_func(cell_type, wp.vec3i(idx1.x, idx1.y, idx1.z)):
                    n_vec = wp.vec3f(fdi, fdj, fdk)
                    face_center = (
                        wp.vec3f(
                            float(i) + 0.5 * fdi,
                            float(j) + 0.5 * fdj,
                            float(k) + 0.5 * fdk,
                        )
                        + wp.vec3f(0.5, 0.5, 0.5)
                        + globoff
                    ) * dx

                    p_fluid = pseudo_pressure[idx1.x, idx1.y, idx1.z] * dx / dt * 1e3
                    f = -p_fluid * dx * dx * n_vec
                    r = face_center - world_com
                    tau = wp.cross(r, f)

                    wp.atomic_add(force_out, 0, f)
                    wp.atomic_add(torque_out, 0, tau)


class RigidBody:
    def __init__(
        self,
        sdf_np,
        dx,
        origin=wp.vec3f(0.0, 0.0, 0.0),
        pos=wp.vec3f(0.0, 0.0, 0.0),
        quat=wp.quatf(0.0, 0.0, 0.0, 1.0),
        v=wp.vec3f(0.0, 0.0, 0.0),
        w=wp.vec3f(0.0, 0.0, 0.0),
        com=wp.vec3f(0.0, 0.0, 0.0),
        density=None,
        gravity=wp.vec3f(0.0, -9.8, 0.0),
        bg_value=1e3,
    ):
        self._origin = wp.vec3f(origin)
        min_world = wp.vec3f(0.5, 0.5, 0.5) * float(dx) + self._origin
        self._sdf_np = sdf_np
        self._volume = wp.Volume.load_from_numpy(
            sdf_np, voxel_size=float(dx), min_world=min_world, bg_value=bg_value
        )
        self._dx = dx
        self._pos = pos
        self._quat = quat
        self._vel = v
        self._w = w
        self._com = com
        if density is not None:
            self._density = density
            self.cal_rbd_properties()
            self._force_buf = wp.zeros(1, dtype=wp.vec3f)
            self._torque_buf = wp.zeros(1, dtype=wp.vec3f)
            self._force = np.zeros(3, dtype=np.float32)
            self._torque = np.zeros(3, dtype=np.float32)

        self._gravity = gravity

    def update_fluid_info(self, fluid):
        mark_cell_type_solid_phi(
            self._volume.id,
            self._pos,
            self._quat,
            fluid._levelset._phi,
            fluid._cell_type,
            fluid._dx,
            fluid._globoff,
        )
        cal_u_bc_by_rb(
            self._pos,
            self._quat,
            self._com,
            self._vel,
            self._w,
            fluid._ux_bc,
            fluid._uy_bc,
            fluid._uz_bc,
            fluid._cell_type,
            fluid._dx,
            fluid._globoff,
        )
        if fluid._flip:
            push_ptcl_solid_3d(
                self._volume.id,
                fluid._cell_type,
                fluid._ptcl_mask,
                fluid._ptcl_pos,
                fluid._ptcl_vel,
                fluid._ptcl_radius,
                self._pos,
                self._quat,
                self._com,
                self._vel,
                self._w,
                fluid._dx,
                self._dx,
                fluid._globoff,
            )

    def update_by_vel(self, dt):
        dt = float(dt)
        x_com = self._pos + wp.quat_rotate(self._quat, self._com)
        x1 = x_com + self._vel * dt
        r1 = wp.normalize(
            self._quat
            + wp.quat(self._w.x, self._w.y, self._w.z, 0.0) * self._quat * 0.5 * dt
        )
        self._pos = x1 - wp.quat_rotate(r1, self._com)
        self._quat = r1

    def integrate_rbd(self, force, torque, dt):
        q = wp.transform(self._pos, self._quat)
        qd = wp.spatial_vector(
            self._w[0], self._w[1], self._w[2], self._vel[0], self._vel[1], self._vel[2]
        )
        f = wp.spatial_vector(
            torque[0], torque[1], torque[2], force[0], force[1], force[2]
        )

        q_new, qd_new = integrate_rigid_body_host(
            q,
            qd,
            f,
            self._com,
            self._Im,
            self._inv_mass,
            self._inv_Im,
            self._gravity,
            float(dt),
        )
        self._pos = wp.transform_get_translation(q_new)
        self._quat = wp.transform_get_rotation(q_new)

        self._w = wp.spatial_top(qd_new)
        self._vel = wp.spatial_bottom(qd_new)

    def get_mesh_local(self):
        from skimage import measure

        verts, faces, _, _ = measure.marching_cubes(self._sdf_np, level=0.0)
        verts = verts * self._dx + self._origin + 0.5 * self._dx

        return verts, faces

    def cal_rbd_properties(self):
        import trimesh

        verts, faces = self.get_mesh_local()
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        mesh.density = self._density
        mass_props = mesh.mass_properties

        self._mass = float(mass_props["mass"])
        self._inv_mass = float(1.0 / self._mass)
        self._Im = np.array(mass_props["inertia"])
        self._inv_Im = np.linalg.inv(self._Im)
        self._Im = wp.mat33f(self._Im)
        self._inv_Im = wp.mat33f(self._inv_Im)
        self._com = wp.vec3f(
            mass_props["center_mass"][0],
            mass_props["center_mass"][1],
            mass_props["center_mass"][2],
        )

    def get_transform(self):
        rot = wp.quat_to_matrix(self._quat)
        rot = np.array(rot).reshape(3, 3)
        trans = np.array(self._pos)
        transform = np.eye(4)
        transform[:3, :3] = rot
        transform[:3, 3] = trans

        return transform

    def get_mesh_world(self):
        verts, faces = self.get_mesh_local()
        transform = self.get_transform()
        rot = transform[:3, :3]
        trans = transform[:3, 3]
        verts = verts @ rot.T + trans

        return verts, faces

    def accumulate_fluid_forces(self, p, fluid, dt):
        self._force_buf.zero_()
        self._torque_buf.zero_()
        x_com = self._pos + wp.quat_rotate(self._quat, self._com)
        wp.launch(
            kernel=cal_pressure_kernel,
            dim=fluid._cell_type.shape,
            inputs=[
                fluid._cell_type,
                p,
                x_com,
                fluid._dx,
                dt,
                self._force_buf,
                self._torque_buf,
                fluid._globoff,
            ],
        )
        self._force += self._force_buf.numpy()[0]
        self._torque += self._torque_buf.numpy()[0]

    def accumulate_local_control(self, force, torque):
        force = wp.quat_rotate(self._quat, force)
        torque = wp.quat_rotate(self._quat, torque)

        self._force += np.array(force)
        self._torque += np.array(torque)

    def accumulate_global_control(self, force, torque):
        self._force += np.array(force)
        self._torque += np.array(torque)

    def update_by_rbd(self, dt):
        self.integrate_rbd(self._force, self._torque, dt)

    def clear_rbd_state(self):
        self._force = np.zeros(3, dtype=np.float32)
        self._torque = np.zeros(3, dtype=np.float32)
