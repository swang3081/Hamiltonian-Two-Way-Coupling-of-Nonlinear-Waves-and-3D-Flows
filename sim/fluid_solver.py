import warp as wp

import numpy as np
from expio import Exporter

from sim.common import CellType

from sim.levelset3d import FSMLevelSet3D

from sim.interp import *
from sim.fluid3d import *
from sim.advect3d import *

from sim.flip3d import *
from sim.ptcl3d import *

from sim.conv import *

from utils.wp_utils import *


class FluidGridSolver:
    def __init__(self, res, dx, globoff, cfl=1.0, name="[FLUID]"):
        self._name = name
        self._res = res
        self._dx = dx
        self._g = 9.8
        self._globoff = wp.vec3f(globoff)
        self._origin = [
            self._globoff[0] * self._dx,
            self._globoff[1] * self._dx,
            self._globoff[2] * self._dx,
        ]
        self._origin = wp.vec3f(self._origin)
        self._domain_length = [
            res[0] * self._dx,
            res[1] * self._dx,
            res[2] * self._dx,
        ]
        self._domain_length = wp.vec3f(self._domain_length)

        self._ux = wp.zeros((res[0] + 1, res[1], res[2]), dtype=wp.float32)
        self._uy = wp.zeros((res[0], res[1] + 1, res[2]), dtype=wp.float32)
        self._uz = wp.zeros((res[0], res[1], res[2] + 1), dtype=wp.float32)
        self._u_valid = wp.zeros([res[0] + 1, res[1] + 1, res[2] + 1], wp.bool)
        self._u_valid_tmp = wp.zeros([res[0] + 1, res[1] + 1, res[2] + 1], wp.bool)
        self._ux_tmp = wp.zeros([res[0] + 1, res[1], res[2]], wp.float32)
        self._uy_tmp = wp.zeros([res[0], res[1] + 1, res[2]], wp.float32)
        self._uz_tmp = wp.zeros([res[0], res[1], res[2] + 1], wp.float32)
        self._umax = wp.zeros([1], wp.float32)
        self._u = wp.zeros([res[0], res[1], res[2]], wp.vec3f)
        self._ux_bc = wp.zeros([res[0] + 1, res[1], res[2]], wp.float32)
        self._uy_bc = wp.zeros([res[0], res[1] + 1, res[2]], wp.float32)
        self._uz_bc = wp.zeros([res[0], res[1], res[2] + 1], wp.float32)

        self._levelset = FSMLevelSet3D(res, self._dx)

        self._cell_type = wp.zeros([res[0], res[1], res[2]], wp.uint8)
        self._cell_type.fill_(CellType.AIR)

        self._height = wp.zeros([res[0], res[2]], wp.float32)
        self._hbuffer = wp.zeros([res[0], res[2]], wp.float32)
        self._gs_filter = None

        self._cfl = cfl

        self._flip = False

    def get_grid_point(self):
        x_grid = (np.arange(self._res[0]) + 0.5 + self._globoff[0]) * self._dx
        y_grid = (np.arange(self._res[1]) + 0.5 + self._globoff[1]) * self._dx
        z_grid = (np.arange(self._res[2]) + 0.5 + self._globoff[2]) * self._dx
        xp, yp, zp = np.meshgrid(x_grid, y_grid, z_grid, indexing="ij")
        return xp, yp, zp

    def export_phi(self, name="phi", frame=None, smooth_phi_fab=False, wave=None):
        if smooth_phi_fab and wave is not None:
            from sim.couple_solver import blend_fab_phi_export

            if not hasattr(self, "_phi_export_buf"):
                self._phi_export_buf = wp.zeros_like(self._levelset._phi)
            blend_fab_phi_export(wave, self, self._phi_export_buf)
            phi = self._phi_export_buf.numpy()
        else:
            phi = self._levelset._phi.numpy()
        Exporter.export_volume_numpy(
            phi, name, frame, translation=self._origin, voxel_size=self._dx
        )

    def export_vel(self, name="u", frame=None):
        cal_u_center_3d(self._u, self._ux, self._uy, self._uz)
        u_np = self._u.numpy()
        Exporter.export_volume_numpy(
            u_np[:, :, :], name, frame, translation=self._origin, voxel_size=self._dx
        )

    def export_vorticity(self, name="vort", frame=None):
        if not hasattr(self, "_vort_mag"):
            self._vort_mag = wp.zeros(
                [self._res[0], self._res[1], self._res[2]], wp.float32
            )
        cal_vorticity_mag_cell_3d(
            self._vort_mag, self._ux, self._uy, self._uz, self._dx
        )
        omag_np = self._vort_mag.numpy()
        Exporter.export_volume_numpy(
            omag_np, name, frame, translation=self._origin, voxel_size=self._dx
        )

    def export_height(self, name="hbox", frame=None):
        height = self._height.numpy()
        translation = [self._origin[0], self._origin[2]]
        Exporter.export_height(
            height, name, frame, translation=translation, dx=self._dx
        )

    def sample_height_cell(self):
        Exporter.tick(f"{self._name} sample height")
        sample_height_cell(
            self._cell_type, self._levelset._phi, self._height, self._dx, self._globoff
        )
        Exporter.tock(f"{self._name} sample height", 2)

    def smooth_height(self, size=5):
        Exporter.tick(f"{self._name} smooth height")
        if self._gs_filter is None:
            self._gs_filter = wp.from_numpy(
                conv2d_gaussian_filter(size), dtype=wp.float32
            )
        conv2d_replicate_wp(self._height, self._gs_filter, self._hbuffer)
        self._height.assign(self._hbuffer)
        Exporter.tock(f"{self._name} smooth height", 2)

    def mark_cell_type_phi(self):
        mark_cell_type_phi(self._levelset._phi, self._cell_type)

    def get_udt(self):
        Exporter.tick(f"{self._name} umax grid")
        cal_u_max_cell_3d(self._cell_type, self._ux, self._uy, self._uz, self._umax)
        ufdt = self._cfl * self._dx / self._umax.numpy()[0]
        cal_u_max_solid_cell_3d(
            self._cell_type, self._ux_bc, self._uy_bc, self._uz_bc, self._umax
        )
        usdt = self._cfl * self._dx / self._umax.numpy()[0]
        udt = np.min([ufdt, usdt])
        Exporter.log(f"{self._name} udt fluid {ufdt:.3e} solid {usdt:.3e}")
        Exporter.tock(f"{self._name} umax grid", 2)
        return udt

    def advect(self, dt):
        Exporter.tick(f"{self._name} advect grid")
        advect_q_sl_3d(
            self._ux,
            self._uy,
            self._uz,
            self._levelset._phi,
            self._levelset._phi_tmp,
            self._dx,
            dt,
            wp.vec3f(0.5, 0.5, 0.5),
            self._globoff,
        )
        advect_u_sl_3d(
            self._ux,
            self._uy,
            self._uz,
            self._ux_tmp,
            self._uy_tmp,
            self._uz_tmp,
            self._dx,
            dt,
            self._globoff,
        )
        Exporter.tock(f"{self._name} advect grid", 2)

    def reinit(self):
        Exporter.tick(f"{self._name} reinit")
        self._levelset.solve()
        Exporter.tock(f"{self._name} reinit", 2)

    def clear_u_bc(self):
        self._ux_bc.zero_()
        self._uy_bc.zero_()
        self._uz_bc.zero_()

    def project(self, projector):
        Exporter.tick(f"{self._name} project")
        projector.set_grid()
        projector.build(self)
        projector.solve(self)
        Exporter.tock(f"{self._name} project", 2)

    def extrapolate_cell(self, num_iter=4):
        Exporter.tick(f"{self._name} extrap cell")
        extrapolate_u_cell(
            self._cell_type,
            self._ux,
            self._uy,
            self._uz,
            self._ux_tmp,
            self._uy_tmp,
            self._uz_tmp,
            self._u_valid,
            self._u_valid_tmp,
            num_iter=num_iter,
        )
        Exporter.tock(f"{self._name} extrap cell", 2)

    def apply_gravity(self, dt):
        apply_gravity(self._uy, self._g, dt)


class FluidFlipSolver(FluidGridSolver):
    def __init__(
        self,
        res,
        dx,
        globoff,
        ptcl_per_cell=8,
        max_ptcl_ratio=1.0,
        narrow_band=False,
        name="[FLUID]",
    ):
        super().__init__(res, dx, globoff, name)

        res = self._res
        self._ptcl_per_cell = ptcl_per_cell
        max_ptcl_ratio = min(max_ptcl_ratio, 1.0)
        if narrow_band:
            max_ptcl_ratio = min(max_ptcl_ratio, 0.125)
        self._max_num_ptcl = (
            self._ptcl_per_cell * res[0] * res[1] * res[2] * max_ptcl_ratio
        )

        self._ptcl_radius = self._dx * 0.5
        self._ptcl_mask = wp.zeros([self._max_num_ptcl], dtype=wp.bool)
        self._ptcl_mask_size = wp.zeros([1], dtype=wp.int32)
        self._ptcl_avail = wp.zeros([self._max_num_ptcl], dtype=wp.int32)
        self._ptcl_avail_size = wp.zeros([1], dtype=wp.int32)
        self._ptcl_pos = wp.zeros([self._max_num_ptcl], dtype=wp.vec3f)
        self._ptcl_vel = wp.zeros([self._max_num_ptcl], dtype=wp.vec3f)
        self._ptcl_count = wp.zeros([1], dtype=wp.int32)
        self._ptcl_count = wp.zeros([res[0], res[1], res[2]], wp.int32)

        self._ux_bak = wp.zeros([res[0] + 1, res[1], res[2]], wp.float32)
        self._uy_bak = wp.zeros([res[0], res[1] + 1, res[2]], wp.float32)
        self._uz_bak = wp.zeros([res[0], res[1], res[2] + 1], wp.float32)
        self._ux_weight = wp.zeros([res[0] + 1, res[1], res[2]], wp.float32)
        self._uy_weight = wp.zeros([res[0], res[1] + 1, res[2]], wp.float32)
        self._uz_weight = wp.zeros([res[0], res[1], res[2] + 1], wp.float32)

        self._flip_ratio = 0.95

        nb_width = 1e20
        if narrow_band:
            nb_width = self._dx * 3.0
        self._nb_width = nb_width
        self._narrow_band = narrow_band

        self._flip = True

    def export_ptcl(self, name="flip", frame=None):
        ptcl_pos_np = self._ptcl_pos.numpy()
        ptcl_mask_np = self._ptcl_mask.numpy()
        ptcl_pos_valid = ptcl_pos_np[ptcl_mask_np]
        Exporter.export_ptcl_ply(ptcl_pos_valid, name, frame)

    def get_udt(self):
        Exporter.tick(f"{self._name} umax ptcl")
        cal_u_max_ptcl_3d(self._ptcl_mask, self._ptcl_vel, self._umax)
        ufdt = self._cfl * self._dx / self._umax.numpy()[0]
        cal_u_max_solid_cell_3d(
            self._cell_type, self._ux_bc, self._uy_bc, self._uz_bc, self._umax
        )
        usdt = self._cfl * self._dx / self._umax.numpy()[0]
        udt = np.min([ufdt, usdt])
        if self._narrow_band:
            cal_u_max_cell_3d(self._cell_type, self._ux, self._uy, self._uz, self._umax)
            gufdt = self._cfl * self._dx / self._umax.numpy()[0]
            Exporter.log(
                f"{self._name} udt ptcl {ufdt:.3e} solid {usdt:.3e} grid {gufdt:.3e}"
            )
            udt = np.min([udt, gufdt])
        else:
            Exporter.log(f"{self._name} udt ptcl {ufdt:.3e} solid {usdt:.3e}")
        Exporter.tock(f"{self._name} umax ptcl", 2)
        return udt

    def advect(self, dt):
        Exporter.tick(f"{self._name} advect flip")
        advect_ptcl_3d(
            self._ux,
            self._uy,
            self._uz,
            self._ptcl_mask,
            self._ptcl_pos,
            self._ptcl_vel,
            self._dx,
            dt,
            self._globoff,
            self._domain_length,
        )
        advect_q_sl_3d(
            self._ux,
            self._uy,
            self._uz,
            self._levelset._phi,
            self._levelset._phi_tmp,
            self._dx,
            dt,
            wp.vec3f(0.5, 0.5, 0.5),
            self._globoff,
        )
        if self._narrow_band:
            advect_u_sl_3d(
                self._ux,
                self._uy,
                self._uz,
                self._ux_tmp,
                self._uy_tmp,
                self._uz_tmp,
                self._dx,
                dt,
                self._globoff,
            )
        Exporter.tock(f"{self._name} advect flip", 2)

    def push_ptcl_domain(self):
        push_ptcl_domain_3d(
            self._ptcl_mask,
            self._ptcl_pos,
            self._ptcl_vel,
            self._dx,
            self._globoff,
            self._domain_length,
        )

    def merge_phi_ptcl(self):
        Exporter.tick(f"{self._name} merge phi")
        merge_phi_ptcl(
            self._levelset._phi,
            self._ptcl_mask,
            self._ptcl_pos,
            self._ptcl_radius,
            self._dx,
            wp.vec3f(self._globoff),
        )
        Exporter.tock(f"{self._name} merge phi", 2)

    def extrapolate_weight(self):
        Exporter.tick(f"{self._name} extrap weight")
        ux = self._ux
        uy = self._uy
        uz = self._uz
        if self._narrow_band:
            ux = self._ux_tmp
            uy = self._uy_tmp
            uz = self._uz_tmp
        extrapolate_u_weight(
            self._ux_weight,
            self._uy_weight,
            self._uz_weight,
            ux,
            uy,
            uz,
            self._ux_tmp,
            self._uy_tmp,
            self._uz_tmp,
            self._u_valid,
            self._u_valid_tmp,
        )
        Exporter.tock(f"{self._name} extrap weight", 2)

    def apply_gravity(self, dt):
        apply_gravity_ptcl(self._ptcl_mask, self._ptcl_vel, self._g, dt)
        if self._narrow_band:
            apply_gravity(self._uy, self._g, dt)

    def project(self, projector):
        Exporter.tick(f"{self._name} project")
        projector.set_flip(self._narrow_band)
        projector.build(self)
        projector.solve(self)
        Exporter.tock(f"{self._name} project", 2)

    def init_ptcl_phi(self):
        init_ptcl_phi(
            self._levelset._phi,
            self._ptcl_mask,
            self._ptcl_mask_size,
            self._ptcl_avail,
            self._ptcl_avail_size,
            self._ptcl_pos,
            self._ptcl_per_cell,
            self._ptcl_radius,
            self._dx,
            self._globoff,
            self._nb_width,
        )

    def log_ptcl_info(self):
        info = ptcl_sys_info(
            self._ptcl_mask,
            self._ptcl_mask_size,
            self._ptcl_avail,
            self._ptcl_avail_size,
        )
        Exporter.log(
            f"{self._name} ptcl {info['ptcl_count']}/{info['ptcl_total']} avail {info['avail_count']}/{info['avail_total']} mask_size {info['mask_size']}"
        )

        count_ptcl(
            self._ptcl_mask,
            self._ptcl_pos,
            self._ptcl_count,
            self._dx,
            self._globoff,
        )
        cell_type_np = self._cell_type.numpy()
        mask = np.logical_or(
            cell_type_np == int(CellType.FLUID), cell_type_np == int(CellType.FAB)
        )
        ptcl_count_np = self._ptcl_count.numpy()
        Exporter.log(
            f"{self._name} ptcl max {ptcl_count_np.max()} min {ptcl_count_np[mask].min()} avg {ptcl_count_np[mask].mean()}"
        )

    def p2g(self):
        Exporter.tick(f"{self._name} p2g")
        ux = self._ux
        uy = self._uy
        uz = self._uz
        if self._narrow_band:
            ux = self._ux_tmp
            uy = self._uy_tmp
            uz = self._uz_tmp
        p2g_1_3d(
            self._ptcl_mask,
            self._ptcl_pos,
            self._ptcl_vel,
            ux,
            uy,
            uz,
            self._ux_weight,
            self._uy_weight,
            self._uz_weight,
            self._dx,
            self._globoff,
        )
        Exporter.tock(f"{self._name} p2g", 2)

    def backup_vel(self):
        self._ux_bak.assign(self._ux)
        self._uy_bak.assign(self._uy)
        self._uz_bak.assign(self._uz)

    def cal_dvel(self):
        add_array3d(self._ux, self._ux_bak, self._ux_bak, -1.0)
        add_array3d(self._uy, self._uy_bak, self._uy_bak, -1.0)
        add_array3d(self._uz, self._uz_bak, self._uz_bak, -1.0)

    def g2p(self):
        Exporter.tick(f"{self._name} g2p flip")
        g2p_flip_1_3d(
            self._ptcl_mask,
            self._ptcl_pos,
            self._ptcl_vel,
            self._ux,
            self._uy,
            self._uz,
            self._ux_bak,
            self._uy_bak,
            self._uz_bak,
            self._flip_ratio,
            self._dx,
            self._globoff,
            self._domain_length,
        )
        Exporter.tock(f"{self._name} g2p flip", 2)

    def g2p_ctype(self, ctype):
        Exporter.tick(f"{self._name} g2p ctype")
        g2p_ctype_1_3d(
            self._cell_type,
            ctype,
            self._ptcl_mask,
            self._ptcl_pos,
            self._ptcl_vel,
            self._ux,
            self._uy,
            self._uz,
            self._dx,
            self._globoff,
        )
        Exporter.tock(f"{self._name} g2p ctype", 2)

    def resample(self):
        Exporter.tick(f"{self._name} resample")
        delete_dense_ptcl_ctype(
            self._levelset._phi,
            self._cell_type,
            CellType.FLUID,
            self._ptcl_mask,
            self._ptcl_avail,
            self._ptcl_avail_size,
            self._ptcl_pos,
            self._ptcl_count,
            self._ptcl_per_cell * 1.5,
            self._dx,
            wp.vec3f(self._globoff),
            self._nb_width,
        )
        fill_sparse_ptcl_ctype(
            self._levelset._phi,
            self._cell_type,
            CellType.FLUID,
            self._ptcl_count,
            self._ptcl_mask,
            self._ptcl_mask_size,
            self._ptcl_avail,
            self._ptcl_avail_size,
            self._ptcl_pos,
            self._ptcl_vel,
            self._ux,
            self._uy,
            self._uz,
            self._ptcl_per_cell * 0.5,
            self._dx,
            wp.vec3f(self._globoff),
            self._dx,
            self._nb_width,
        )
        limit_mask_size(self._ptcl_mask, self._ptcl_mask_size)
        Exporter.tock(f"{self._name} resample", 2)

    def blend_u_nb(self):
        if self._narrow_band:
            blend_u_nb(
                self._levelset._phi,
                self._ux,
                self._uy,
                self._uz,
                self._ux_tmp,
                self._uy_tmp,
                self._uz_tmp,
                self._dx * 2,
            )


class FluidCoupleSolver(FluidFlipSolver):
    def __init__(
        self,
        res,
        dx,
        globoff=[0, 0, 0],
        ptcl_per_cell=8,
        max_ptcl_ratio=1.0,
        narrow_band=True,
        fab_bandwidth=4,
        blend_bandwidth=4,
        smooth_iter=16,
        cfl=1.0,
        name="[FLUID]",
    ):
        super().__init__(
            res, dx, globoff, ptcl_per_cell, max_ptcl_ratio, narrow_band, name
        )

        res = self._res

        self._cfl = cfl
        self._fab_bandwidth = fab_bandwidth
        self._blend_bandwidth = blend_bandwidth
        self._smooth_iter = smooth_iter

        self._huy = wp.zeros((res[0], res[2]), dtype=wp.float32)
        self._hux = wp.zeros((res[0], res[2]), dtype=wp.float32)
        self._huz = wp.zeros((res[0], res[2]), dtype=wp.float32)
        self._height_old = wp.zeros((res[0], res[2]), dtype=wp.float32)

        self._vbox_center = self._origin + self._domain_length * 0.5
        self._vbox_vel = wp.vec3f(0.0, 0.0, 0.0)

        self._cell_type_tmp = wp.zeros([res[0], res[1], res[2]], wp.uint8)

        if fab_bandwidth > 0:
            initial_mask = np.zeros([res[0], res[1], res[2]], dtype=np.uint8)
            initial_mask.fill(CellType.AIR)
            initial_mask[:fab_bandwidth, :, :] = CellType.FAB
            initial_mask[-fab_bandwidth:, :, :] = CellType.FAB
            initial_mask[:, :fab_bandwidth, :] = CellType.FAB
            initial_mask[:, -fab_bandwidth:, :] = CellType.FAB
            initial_mask[:, :, :fab_bandwidth] = CellType.FAB
            initial_mask[:, :, -fab_bandwidth:] = CellType.FAB
            self._cell_type.assign(initial_mask)

    def backup_pressure(self, p):
        if not hasattr(self, "_pressure"):
            self._pressure = wp.zeros(
                [self._res[0], self._res[1], self._res[2]], wp.float32
            )
        self._pressure.assign(p)

    def sample_height_cell(self, merged_solid=False):
        Exporter.tick(f"{self._name} sample height")
        self._height_old.assign(self._height)
        if not merged_solid:
            sample_height_fab_cell(
                self._cell_type,
                self._levelset._phi,
                self._height,
                self._dx,
                self._globoff,
                self._fab_bandwidth,
            )
        else:
            sample_height_fab_merged_solid_cell(
                self._cell_type,
                self._levelset._phi,
                self._height,
                self._dx,
                self._globoff,
                self._fab_bandwidth,
            )
        Exporter.tock(f"{self._name} sample height", 2)

    def sample_vel_cell(self, dt):
        add_array2d(self._height, self._height_old, self._huy, -1.0)
        scale_array2d(self._huy, self._huy, float(1.0 / dt))

    def set_vbox_center(self, center):
        self._vbox_center = wp.vec3f(center)
        new_globoff = (self._vbox_center - self._domain_length * 0.5) / self._dx
        new_globoff.x = wp.floor(new_globoff.x + 1e-5)
        new_globoff.y = wp.floor(new_globoff.y + 1e-5)
        new_globoff.z = wp.floor(new_globoff.z + 1e-5)
        self._globoff = new_globoff
        self._origin = [
            self._globoff[0] * self._dx,
            self._globoff[1] * self._dx,
            self._globoff[2] * self._dx,
        ]

    def get_udt(self):
        Exporter.tick(f"{self._name} umax ptcl")
        cal_u_max_ptcl_3d(self._ptcl_mask, self._ptcl_vel, self._umax)
        ufdt = self._cfl * self._dx / self._umax.numpy()[0]
        cal_u_max_solid_cell_3d(
            self._cell_type, self._ux_bc, self._uy_bc, self._uz_bc, self._umax
        )
        usdt = self._cfl * self._dx / self._umax.numpy()[0]
        vbox_dt = (
            np.max([self._fab_bandwidth, 1])
            * self._dx
            / (np.linalg.norm(np.array(self._vbox_vel)) + 1e-12)
        )
        udt = np.min([ufdt, usdt, vbox_dt])
        if self._narrow_band:
            cal_u_max_cell_3d(self._cell_type, self._ux, self._uy, self._uz, self._umax)
            gufdt = self._cfl * self._dx / self._umax.numpy()[0]
            Exporter.log(
                f"{self._name} udt ptcl {ufdt:.3e} solid {usdt:.3e} vbox {vbox_dt:.3e} grid {gufdt:.3e}"
            )
            udt = np.min([udt, gufdt])
        else:
            Exporter.log(
                f"{self._name} udt ptcl {ufdt:.3e} solid {usdt:.3e} vbox {vbox_dt:.3e}"
            )
        Exporter.tock(f"{self._name} umax ptcl", 2)
        return udt

    def update_vbox_info(self, new_globoff):
        diff = new_globoff - self._globoff
        offset = wp.vec3i(int(diff.x), int(diff.y), int(diff.z))
        if offset.x != 0 or offset.y != 0 or offset.z != 0:
            Exporter.log(
                f"{self._name} vbox update [{self._vbox_center.x:.3f}, {self._vbox_center.y:.3f}, {self._vbox_center.z:.3f}]"
            )
            Exporter.tick(f"{self._name} update vbox")
            self._ux_tmp.assign(self._ux)
            copy_grid_offset(self._ux_tmp, self._ux, offset)
            self._uy_tmp.assign(self._uy)
            copy_grid_offset(self._uy_tmp, self._uy, offset)
            self._uz_tmp.assign(self._uz)
            copy_grid_offset(self._uz_tmp, self._uz, offset)

            self._levelset._phi_tmp.assign(self._levelset._phi)
            copy_grid_offset(self._levelset._phi_tmp, self._levelset._phi, offset)

            self._globoff = new_globoff
            self._origin = [
                self._globoff[0] * self._dx,
                self._globoff[1] * self._dx,
                self._globoff[2] * self._dx,
            ]

            Exporter.tock(f"{self._name} update vbox", 2)

    def smooth_hvel_padding(self, size=5):
        Exporter.tick(f"{self._name} smooth hvel padding")
        if self._gs_filter is None:
            self._gs_filter = wp.from_numpy(
                conv2d_gaussian_filter(size), dtype=wp.float32
            )
        conv2d_replicate_padding_wp(
            self._huy,
            self._gs_filter,
            self._hbuffer,
            [self._fab_bandwidth, self._fab_bandwidth],
        )
        self._huy.assign(self._hbuffer)
        Exporter.tock(f"{self._name} smooth hvel padding", 2)

    def smooth_height_padding(self, size=5):
        Exporter.tick(f"{self._name} smooth height padding")
        if self._gs_filter is None:
            self._gs_filter = wp.from_numpy(
                conv2d_gaussian_filter(size), dtype=wp.float32
            )
        conv2d_replicate_padding_wp(
            self._height,
            self._gs_filter,
            self._hbuffer,
            [self._fab_bandwidth, self._fab_bandwidth],
        )
        self._height.assign(self._hbuffer)
        Exporter.tock(f"{self._name} smooth height padding", 2)

    def smooth_height_poisson(self):
        Exporter.tick(f"{self._name} smooth height poisson")
        smooth_poisson(
            self._height,
            self._hbuffer,
            [self._fab_bandwidth, self._fab_bandwidth],
            self._smooth_iter,
        )
        Exporter.tock(f"{self._name} smooth height poisson", 2)

    def smooth_hvel_poisson(self):
        Exporter.tick(f"{self._name} smooth hvel poisson")
        smooth_poisson(
            self._huy,
            self._hbuffer,
            [self._fab_bandwidth, self._fab_bandwidth],
            self._smooth_iter,
        )
        Exporter.tock(f"{self._name} smooth hvel poisson", 2)

    def smooth_height_laplace(self):
        Exporter.tick(f"{self._name} smooth height laplace")
        smooth_laplace(
            self._height,
            [self._fab_bandwidth, self._fab_bandwidth],
            self._smooth_iter,
        )
        Exporter.tock(f"{self._name} smooth height laplace", 2)

    def smooth_hvel_laplace(self):
        Exporter.tick(f"{self._name} smooth hvel laplace")
        smooth_laplace(
            self._huy,
            [self._fab_bandwidth, self._fab_bandwidth],
            self._smooth_iter,
        )
        Exporter.tock(f"{self._name} smooth hvel laplace", 2)

    def sample_surface_hvel_cell(self):
        """Sample horizontal velocities (ux, uz) at the free surface."""
        Exporter.tick(f"{self._name} sample surface hvel")
        sample_surface_hvel_fab_cell(
            self._cell_type, self._levelset._phi,
            self._ux, self._uz, self._hux, self._huz,
            self._dx, self._globoff, self._fab_bandwidth,
        )
        Exporter.tock(f"{self._name} sample surface hvel", 2)

    def smooth_surface_hvel_padding(self, size=5):
        Exporter.tick(f"{self._name} smooth surface hvel padding")
        if self._gs_filter is None:
            self._gs_filter = wp.from_numpy(
                conv2d_gaussian_filter(size), dtype=wp.float32
            )
        conv2d_replicate_padding_wp(
            self._hux, self._gs_filter, self._hbuffer,
            [self._fab_bandwidth, self._fab_bandwidth],
        )
        self._hux.assign(self._hbuffer)
        conv2d_replicate_padding_wp(
            self._huz, self._gs_filter, self._hbuffer,
            [self._fab_bandwidth, self._fab_bandwidth],
        )
        self._huz.assign(self._hbuffer)
        Exporter.tock(f"{self._name} smooth surface hvel padding", 2)

    def smooth_surface_hvel_laplace(self):
        Exporter.tick(f"{self._name} smooth surface hvel laplace")
        smooth_laplace(
            self._hux,
            [self._fab_bandwidth, self._fab_bandwidth],
            self._smooth_iter,
        )
        smooth_laplace(
            self._huz,
            [self._fab_bandwidth, self._fab_bandwidth],
            self._smooth_iter,
        )
        Exporter.tock(f"{self._name} smooth surface hvel laplace", 2)

    def update_vbox_by_vel(self, dt):
        dt = float(dt)
        self._vbox_center += self._vbox_vel * dt
        new_globoff = (self._vbox_center - self._domain_length * 0.5) / self._dx
        new_globoff.x = wp.floor(new_globoff.x + 1e-5)
        new_globoff.y = wp.floor(new_globoff.y + 1e-5)
        new_globoff.z = wp.floor(new_globoff.z + 1e-5)
        self.update_vbox_info(new_globoff)

    def update_vbox_center(self, center):
        self._vbox_center = center
        new_globoff = (self._vbox_center - self._domain_length * 0.5) / self._dx
        new_globoff.x = wp.floor(new_globoff.x + 1e-5)
        new_globoff.y = wp.floor(new_globoff.y + 1e-5)
        new_globoff.z = wp.floor(new_globoff.z + 1e-5)
        self.update_vbox_info(new_globoff)

    def export_huy(self, name="huybox", frame=None):
        huy = self._huy.numpy()
        translation = [self._origin[0], self._origin[2]]
        Exporter.export_height(huy, name, frame, translation=translation, dx=self._dx)

    def resample_fab(self):
        Exporter.tick(f"{self._name} resample fab")
        fill_sparse_ptcl_ctype(
            self._levelset._phi,
            self._cell_type,
            CellType.FAB,
            self._ptcl_count,
            self._ptcl_mask,
            self._ptcl_mask_size,
            self._ptcl_avail,
            self._ptcl_avail_size,
            self._ptcl_pos,
            self._ptcl_vel,
            self._ux,
            self._uy,
            self._uz,
            self._ptcl_per_cell * 2.0,
            self._dx,
            wp.vec3f(self._globoff),
            0.0,
            self._nb_width,
        )
        limit_mask_size(self._ptcl_mask, self._ptcl_mask_size)
        Exporter.tock(f"{self._name} resample fab", 2)

    def delete_ptcl_domain(self):
        Exporter.tick(f"{self._name} delete ptcl domain")
        delete_ptcl_domain(
            self._ptcl_mask,
            self._ptcl_avail,
            self._ptcl_avail_size,
            self._ptcl_pos,
            self._dx,
            self._globoff,
            self._domain_length,
        )
        Exporter.tock(f"{self._name} delete ptcl domain", 2)

    def delete_ptcl_boundary(self):
        delete_out_ptcl_fab(
            self._height,
            self._cell_type,
            self._ptcl_mask,
            self._ptcl_avail,
            self._ptcl_avail_size,
            self._ptcl_pos,
            self._ptcl_radius,
            self._fab_bandwidth,
            self._fab_bandwidth + 6,
            self._dx,
            self._globoff,
        )
