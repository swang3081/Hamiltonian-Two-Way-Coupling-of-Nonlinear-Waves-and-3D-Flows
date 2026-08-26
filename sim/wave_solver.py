import warp as wp
from typing import Any

import numpy as np
from expio import Exporter
import torch

from sim.common import *

from sim.conv import *

from sim.interp import *

from sim.spectrum import *

from utils.wp_utils import *


class WaveSolver:
    def __init__(
        self, res, dx, globoff, depth, hdt=1 / 80, padding_mode=None, name="[WAVE]"
    ):
        self._name = name
        self._res = res
        self._dx = dx
        self._g = 9.8
        self._globoff = wp.vec2f(globoff)
        self._hdt = hdt
        self._padding_mode = padding_mode

        if depth < 0:
            raise ValueError("Depth must be specified")

        self._depth = depth

        self._origin = [
            self._globoff[0] * self._dx,
            self._globoff[1] * self._dx,
        ]
        self._domain_length = [
            res[0] * self._dx,
            res[1] * self._dx,
        ]
        self._domain_length = wp.vec2f(self._domain_length)

        self._height = torch.zeros((res[0], res[1]), dtype=torch.float32)
        self._uy = torch.zeros((res[0], res[1]), dtype=torch.float32)

        kx, ky, dk, kmag = get_k_vector(res, self._domain_length)
        w, dwdk = get_wave_spectrum(kmag, g=self._g, depth=self._depth)
        f = get_f_spec(w)

        if padding_mode is None:
            self._f_spec = torch.from_numpy(f).to(torch.complex32).cuda()
        else:
            M, N = self._res
            res_pad = [M * 2, N * 2]
            self._res_pad = res_pad
            f_space = np.zeros(res_pad, dtype=np.float32)
            f_space[-M:, -N:] = spec2conv(f, shift=True)
            f_spec = np.fft.fft2(np.fft.ifftshift(f_space[::-1, ::-1]))
            self._f_spec = torch.from_numpy(f_spec).to(torch.complex32).cuda()

    def get_dt(self):
        return self._hdt

    def get_grid_point(self):
        x_grid = (np.arange(self._res[0]) + 0.5 + self._globoff[0]) * self._dx
        y_grid = (np.arange(self._res[1]) + 0.5 + self._globoff[1]) * self._dx
        xp, yp = np.meshgrid(x_grid, y_grid, indexing="ij")
        return xp, yp

    def update_height(self, dt):
        Exporter.tick(f"{self._name} update height")
        if self._padding_mode is None:
            height_spec = torch.fft.fft2(self._height)
            accel_spec = self._f_spec * height_spec
            accel_space = torch.fft.ifft2(accel_spec).real
        else:
            M, N = self._res
            height_pad = torch.nn.functional.pad(
                self._height.unsqueeze(0).unsqueeze(0),
                (
                    (N - 1) // 2 + 1,
                    N - 1 - (N - 1) // 2,
                    (M - 1) // 2 + 1,
                    M - 1 - (M - 1) // 2,
                ),
                mode=self._padding_mode,
            ).squeeze()
            height_spec = torch.fft.fft2(height_pad)
            accel_spec = self._f_spec * height_spec
            accel_space = torch.fft.ifft2(accel_spec).real
            accel_space = accel_space[:M, :N]

        self._uy = self._uy + dt * accel_space
        self._height = self._height + dt * self._uy
        Exporter.tock(f"{self._name} update height", 2)

    def substep(self, dt):
        Exporter.tick(f"{self._name} substep")
        self.update_height(dt)
        Exporter.tock(f"{self._name} substep", 2)

    def init_spectrum(
        self,
        windspeed,
        wind_dir,
        fetch,
        swell,
        spreading_func=donelan_banner_directional_spreading,
    ):
        res = self._res

        kx, ky, dk, kmag = get_k_vector(res, self._domain_length)
        w, dwdk = get_wave_spectrum(kmag, g=self._g, depth=self._depth)

        theta = np.arctan2(ky, kx)
        theta = theta - np.arctan2(wind_dir[1], wind_dir[0])

        s = tma_spectrum(w, windspeed, fetch, self._depth, g=self._g)
        d = spreading_func(w, theta, windspeed, fetch, self._g, swell)
        s = s * d
        h0_spec = get_initial_state(s, dk, kmag, dwdk, self._res)
        self._height = torch.from_numpy(np.fft.ifft2(h0_spec).real).float().cuda()
        self._uy = torch.from_numpy(np.fft.ifft2(-1j * w * h0_spec).real).float().cuda()

    def init_stokes(
        self,
        amplitude,
        wave_number,
    ):
        res = self._res

        xp, yp = self.get_grid_point()

        k = wave_number * np.pi / self._domain_length[0]
        w = np.sqrt(self._g * k * np.tanh(k * self._depth))

        h = amplitude * np.cos(k * xp)
        v = w * amplitude * np.sin(k * xp)

        self._height = torch.from_numpy(h).float().cuda()
        self._uy = torch.from_numpy(v).float().cuda()

    def export_height(self, name="ocean", frame=None):
        height = self._height.cpu().numpy()
        Exporter.export_height(height, name, frame, self._origin, self._dx)

    def export_uy(self, name="uocean", frame=None):
        uy = self._uy.cpu().numpy()
        Exporter.export_height(uy, name, frame, self._origin, self._dx)
