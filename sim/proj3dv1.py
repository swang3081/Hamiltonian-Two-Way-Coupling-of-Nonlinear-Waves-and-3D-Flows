import warp as wp

from sim.fluid3d import *
from sim.common import *
from amgpcg_pybind.warp import AMGPCGWarp


@wp.kernel
def enforce_bc_separate_axis_kernel(
    cell_type: wp.array3d(dtype=wp.uint8),
    uaxis: wp.array3d(dtype=wp.float32),
    uaxis_bc: wp.array3d(dtype=wp.float32),
    axis: int,
):
    i, j, k = wp.tid()
    idx = wp.vec3i(i, j, k)
    idx1 = wp.vec3i(i, j, k)
    idx1[axis] -= 1
    flag = False
    side = 0
    if idx[axis] == 0:
        flag = True
        if cell_type[idx.x, idx.y, idx.z] == CellType.FLUID:
            side = 1
    elif idx[axis] == uaxis.shape[axis] - 1:
        flag = True
        if cell_type[idx1.x, idx1.y, idx1.z] == CellType.FLUID:
            side = -1
    elif cell_type[idx.x, idx.y, idx.z] == CellType.SOLID:
        flag = True
        if cell_type[idx1.x, idx1.y, idx1.z] == CellType.FLUID:
            side = -1
    elif cell_type[idx.x, idx.y, idx.z] == CellType.FAB:
        flag = True
        side = 0
    elif cell_type[idx1.x, idx1.y, idx1.z] == CellType.SOLID:
        flag = True
        if cell_type[idx.x, idx.y, idx.z] == CellType.FLUID:
            side = 1
    elif cell_type[idx1.x, idx1.y, idx1.z] == CellType.FAB:
        flag = True
        side = 0

    if flag:
        if side == 0:
            uaxis[i, j, k] = uaxis_bc[i, j, k]
        elif side == 1:
            if uaxis[i, j, k] < uaxis_bc[i, j, k]:
                uaxis[i, j, k] = uaxis_bc[i, j, k]
        elif side == -1:
            if uaxis[i, j, k] > uaxis_bc[i, j, k]:
                uaxis[i, j, k] = uaxis_bc[i, j, k]


@wp.kernel
def enforce_bc_mix_separate_axis_kernel(
    cell_type: wp.array3d(dtype=wp.uint8),
    uaxis: wp.array3d(dtype=wp.float32),
    uaxis_bc: wp.array3d(dtype=wp.float32),
    axis: int,
):
    i, j, k = wp.tid()
    idx = wp.vec3i(i, j, k)
    idx1 = wp.vec3i(i, j, k)
    idx1[axis] -= 1
    flag = False
    side = 0
    if idx[axis] == 0:
        flag = True
        side = 0
    elif idx[axis] == uaxis.shape[axis] - 1:
        flag = True
        side = 0
    elif cell_type[idx.x, idx.y, idx.z] == CellType.SOLID:
        flag = True
        if cell_type[idx1.x, idx1.y, idx1.z] == CellType.FLUID:
            side = -1
    elif cell_type[idx.x, idx.y, idx.z] == CellType.FAB:
        flag = True
        side = 0
    elif cell_type[idx1.x, idx1.y, idx1.z] == CellType.SOLID:
        flag = True
        if cell_type[idx.x, idx.y, idx.z] == CellType.FLUID:
            side = 1
    elif cell_type[idx1.x, idx1.y, idx1.z] == CellType.FAB:
        flag = True
        side = 0

    if flag:
        if side == 0:
            uaxis[i, j, k] = uaxis_bc[i, j, k]
        elif side == 1:
            if uaxis[i, j, k] < uaxis_bc[i, j, k]:
                uaxis[i, j, k] = uaxis_bc[i, j, k]
        elif side == -1:
            if uaxis[i, j, k] > uaxis_bc[i, j, k]:
                uaxis[i, j, k] = uaxis_bc[i, j, k]


@wp.kernel
def enforce_bc_stick_axis_kernel(
    cell_type: wp.array3d(dtype=wp.uint8),
    uaxis: wp.array3d(dtype=wp.float32),
    uaxis_bc: wp.array3d(dtype=wp.float32),
    axis: int,
):
    i, j, k = wp.tid()
    idx = wp.vec3i(i, j, k)
    idx1 = wp.vec3i(i, j, k)
    idx1[axis] -= 1
    flag = False
    if idx[axis] == 0:
        flag = True
    elif idx[axis] == uaxis.shape[axis] - 1:
        flag = True
    elif (
        cell_type[idx.x, idx.y, idx.z] == CellType.SOLID
        or cell_type[idx.x, idx.y, idx.z] == CellType.FAB
    ):
        flag = True
    elif (
        cell_type[idx1.x, idx1.y, idx1.z] == CellType.SOLID
        or cell_type[idx1.x, idx1.y, idx1.z] == CellType.FAB
    ):
        flag = True

    if flag:
        uaxis[i, j, k] = uaxis_bc[i, j, k]


def enforce_bc(
    cell_type,
    ux,
    uy,
    uz,
    ux_bc,
    uy_bc,
    uz_bc,
    separate_bc=0,
):
    if separate_bc == 0:
        # grid
        kernel = enforce_bc_stick_axis_kernel
    elif separate_bc == 1:
        # flip
        kernel = enforce_bc_mix_separate_axis_kernel
    elif separate_bc == 2:
        # nbflip
        kernel = enforce_bc_separate_axis_kernel
    wp.launch(
        kernel=kernel,
        dim=ux.shape,
        inputs=[cell_type, ux, ux_bc, 0],
    )
    wp.launch(
        kernel=kernel,
        dim=uy.shape,
        inputs=[cell_type, uy, uy_bc, 1],
    )
    wp.launch(
        kernel=kernel,
        dim=uz.shape,
        inputs=[cell_type, uz, uz_bc, 2],
    )


@wp.kernel
def set_lhs_kernel(
    phi: wp.array3d(dtype=wp.float32),
    cell_type: wp.array3d(dtype=wp.uint8),
    is_dof: wp.array3d(dtype=wp.uint8),
    a_diag: wp.array3d(dtype=wp.float32),
    a_x: wp.array3d(dtype=wp.float32),
    a_y: wp.array3d(dtype=wp.float32),
    a_z: wp.array3d(dtype=wp.float32),
    ghost: bool,
):
    i, j, k = wp.tid()

    if cell_type[i, j, k] == CellType.FLUID:
        is_dof[i, j, k] = wp.uint8(1)

        if is_fluid_cell_func(cell_type, wp.vec3i(i + 1, j, k)):
            a_x[i, j, k] = -1.0
        if is_fluid_cell_func(cell_type, wp.vec3i(i, j + 1, k)):
            a_y[i, j, k] = -1.0
        if is_fluid_cell_func(cell_type, wp.vec3i(i, j, k + 1)):
            a_z[i, j, k] = -1.0

        diag = 0.0
        if is_fluid_cell_func(cell_type, wp.vec3i(i - 1, j, k)):
            diag += 1.0
        elif is_air_cell_func(cell_type, wp.vec3i(i - 1, j, k)):
            if ghost:
                theta = phi[i, j, k] / (phi[i, j, k] - phi[i - 1, j, k])
                theta = wp.max(theta, 1e-2)
                diag += 1.0 / theta
            else:
                diag += 1.0
        if is_fluid_cell_func(cell_type, wp.vec3i(i + 1, j, k)):
            diag += 1.0
        elif is_air_cell_func(cell_type, wp.vec3i(i + 1, j, k)):
            if ghost:
                theta = phi[i, j, k] / (phi[i, j, k] - phi[i + 1, j, k])
                theta = wp.max(theta, 1e-2)
                diag += 1.0 / theta
            else:
                diag += 1.0
        if is_fluid_cell_func(cell_type, wp.vec3i(i, j - 1, k)):
            diag += 1.0
        elif is_air_cell_func(cell_type, wp.vec3i(i, j - 1, k)):
            if ghost:
                theta = phi[i, j, k] / (phi[i, j, k] - phi[i, j - 1, k])
                theta = wp.max(theta, 1e-2)
                diag += 1.0 / theta
            else:
                diag += 1.0
        if is_fluid_cell_func(cell_type, wp.vec3i(i, j + 1, k)):
            diag += 1.0
        elif is_air_cell_func(cell_type, wp.vec3i(i, j + 1, k)):
            if ghost:
                theta = phi[i, j, k] / (phi[i, j, k] - phi[i, j + 1, k])
                theta = wp.max(theta, 1e-2)
                diag += 1.0 / theta
            else:
                diag += 1.0
        if is_fluid_cell_func(cell_type, wp.vec3i(i, j, k - 1)):
            diag += 1.0
        elif is_air_cell_func(cell_type, wp.vec3i(i, j, k - 1)):
            if ghost:
                theta = phi[i, j, k] / (phi[i, j, k] - phi[i, j, k - 1])
                theta = wp.max(theta, 1e-2)
                diag += 1.0 / theta
            else:
                diag += 1.0
        if is_fluid_cell_func(cell_type, wp.vec3i(i, j, k + 1)):
            diag += 1.0
        elif is_air_cell_func(cell_type, wp.vec3i(i, j, k + 1)):
            if ghost:
                theta = phi[i, j, k] / (phi[i, j, k] - phi[i, j, k + 1])
                theta = wp.max(theta, 1e-2)
                diag += 1.0 / theta
            else:
                diag += 1.0
        a_diag[i, j, k] = diag


@wp.kernel
def set_rhs_kernel(
    is_dof: wp.array3d(dtype=wp.uint8),
    ux: wp.array3d(dtype=wp.float32),
    uy: wp.array3d(dtype=wp.float32),
    uz: wp.array3d(dtype=wp.float32),
    b: wp.array3d(dtype=wp.float32),
):
    i, j, k = wp.tid()
    if is_dof[i, j, k]:
        div = (
            ux[i + 1, j, k]
            - ux[i, j, k]
            + uy[i, j + 1, k]
            - uy[i, j, k]
            + uz[i, j, k + 1]
            - uz[i, j, k]
        )
        b[i, j, k] = -div


@wp.kernel
def apply_pressure_axis_kernel(
    phi: wp.array3d(dtype=wp.float32),
    is_dof: wp.array3d(dtype=wp.uint8),
    uaxis: wp.array3d(dtype=wp.float32),
    p: wp.array3d(dtype=wp.float32),
    axis: int,
    ghost: bool,
    zero_out: bool,
):
    i, j, k = wp.tid()
    idx = wp.vec3i(i, j, k)
    idx1 = wp.vec3i(i, j, k)
    idx1[axis] -= 1
    if not (idx[axis] == 0 or idx[axis] == uaxis.shape[axis] - 1):
        if is_dof[idx.x, idx.y, idx.z] and is_dof[idx1.x, idx1.y, idx1.z]:
            uaxis[i, j, k] -= p[idx.x, idx.y, idx.z] - p[idx1.x, idx1.y, idx1.z]
        elif is_dof[idx.x, idx.y, idx.z] and not is_dof[idx1.x, idx1.y, idx1.z]:
            if ghost:
                theta = phi[idx.x, idx.y, idx.z] / (
                    phi[idx.x, idx.y, idx.z] - phi[idx1.x, idx1.y, idx1.z]
                )
                theta = wp.max(theta, 1e-2)
                uaxis[i, j, k] -= p[idx.x, idx.y, idx.z] / theta
            else:
                uaxis[i, j, k] -= p[idx.x, idx.y, idx.z]
        elif not is_dof[idx.x, idx.y, idx.z] and is_dof[idx1.x, idx1.y, idx1.z]:
            if ghost:
                theta = phi[idx1.x, idx1.y, idx1.z] / (
                    phi[idx1.x, idx1.y, idx1.z] - phi[idx.x, idx.y, idx.z]
                )
                theta = wp.max(theta, 1e-2)
                uaxis[i, j, k] += p[idx1.x, idx1.y, idx1.z] / theta
            else:
                uaxis[i, j, k] += p[idx1.x, idx1.y, idx1.z]
        elif zero_out:
            uaxis[i, j, k] = 0.0


def apply_pressure(phi, is_dof, ux, uy, uz, p, ghost=False, zero_out=True):
    wp.launch(
        kernel=apply_pressure_axis_kernel,
        dim=ux.shape,
        inputs=[phi, is_dof, ux, p, 0, ghost, zero_out],
    )
    wp.launch(
        kernel=apply_pressure_axis_kernel,
        dim=uy.shape,
        inputs=[phi, is_dof, uy, p, 1, ghost, zero_out],
    )
    wp.launch(
        kernel=apply_pressure_axis_kernel,
        dim=uz.shape,
        inputs=[phi, is_dof, uz, p, 2, ghost, zero_out],
    )


# AIR, FLUID and SOLID cells
# Ghost Fluid Method
class Project3DV1:
    def __init__(
        self,
        res,
        ghost=True,
        zero_out=True,
        seperate_bc=0,
    ):
        self._ghost = ghost
        self._zero_out = zero_out
        self._separate_bc = seperate_bc

        self._solver = AMGPCGWarp(res, trim_info=True, verbose=True)

    def set_flip(self, narrow_band=False):
        self._ghost = True
        self._zero_out = False
        if narrow_band:
            self._separate_bc = 2
        else:
            self._separate_bc = 1

    def set_grid(self):
        self._ghost = True
        self._zero_out = True
        self._separate_bc = 0

    def build(self, fluid, default_a_diag=6, default_a_off_diag=-1):
        self._solver.clear()
        wp.launch(
            kernel=set_lhs_kernel,
            dim=fluid._cell_type.shape,
            inputs=[
                fluid._levelset._phi,
                fluid._cell_type,
                self._solver._is_dof,
                self._solver._a_diag,
                self._solver._a_x,
                self._solver._a_y,
                self._solver._a_z,
                self._ghost,
            ],
        )
        self._solver.load_coeff()
        self._solver.build(default_a_diag, default_a_off_diag)

    def solve(self, fluid):
        enforce_bc(
            fluid._cell_type,
            fluid._ux,
            fluid._uy,
            fluid._uz,
            fluid._ux_bc,
            fluid._uy_bc,
            fluid._uz_bc,
            self._separate_bc,
        )
        wp.launch(
            kernel=set_rhs_kernel,
            dim=fluid._cell_type.shape,
            inputs=[
                self._solver._is_dof,
                fluid._ux,
                fluid._uy,
                fluid._uz,
                self._solver._b,
            ],
        )
        self._solver.load_rhs()
        self._solver.solve(max_iter=50)

        apply_pressure(
            fluid._levelset._phi,
            self._solver._is_dof,
            fluid._ux,
            fluid._uy,
            fluid._uz,
            self._solver._x,
            self._ghost,
            self._zero_out,
        )

        enforce_bc(
            fluid._cell_type,
            fluid._ux,
            fluid._uy,
            fluid._uz,
            fluid._ux_bc,
            fluid._uy_bc,
            fluid._uz_bc,
            self._separate_bc,
        )
