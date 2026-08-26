"""1D Zakharov / HOS surface-wave solver (2D flow, 1D free surface).

This is the 1D analog of `sim/nonlinear_wave_solver.py` (`_HOSMixin`),
following Craig & Sulem (1993), "Numerical Simulation of Gravity Waves",
J. Comput. Phys. 108, 73-83.  In the paper's convention the fluid lives
in the (x, y) strip {y < eta(x, t)} (so y is vertical); we use (x, z)
in the rest of this codebase but the math is identical.

State variables (Zakharov canonical pair, eq 2.5a-b):
    eta(x, t)   -- free-surface elevation, shape (N,)
    psi(x, t)   -- surface velocity potential, psi = Phi|_{z=eta}, shape (N,)

Hamiltonian system (Craig & Sulem eq 2.5):
    eta_t  =  G(eta) psi
    psi_t  =  -g eta - 1/2 (1 + eta_x^2)^{-1} [psi_x^2 - (G(eta)psi)^2
                                              - 2 eta_x psi_x G(eta)psi]

DNO Taylor expansion (eq 2.10-2.14, restricted to 1D):
    G(eta)  =  G_0 + G_1(eta) + G_2(eta) + ...
    G_0     =  |D| tanh(h |D|)            symbol  |k| tanh(|k| h)
    G_1 psi =  D(eta D psi) - G_0(eta G_0 psi)
            =  -d/dx (eta d psi/dx) - G_0(eta G_0 psi)            (signs check)
    G_2 psi =  five-term expansion (matches `_compute_G2_psi` in 2D, with
              |grad eta|^2 -> (eta_x)^2)

All quadratic products are evaluated with 3/2-rule zero-padding for
de-aliasing, then masked by an order-8 super-Gaussian centered at 2/3 of
Nyquist (same as the 2D mixin). A separate state low-pass filter from
Craig-Sulem eq A(k_n) = 1/8 [5 + 4 cos(pi k_n / k_N) - cos(2 pi k_n / k_N)]
is applied to (eta, psi) after each step.

Time integration is classical 4-stage RK4. ε in [0, 1] dials the
nonlinearity: ε = 0 reduces exactly to the linear wave equation
eta_t = G_0 psi, psi_t = -g eta. ε = 1 is full HOS-2 / HOS-3.

Numpy-only, single-file, no torch / no CUDA — sized for 2D-flow demos
where N is a few hundred.
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Spectral helpers (1D)
# ---------------------------------------------------------------------------

def _k_vector_1d(N: int, L: float) -> np.ndarray:
    """Return signed wavenumber vector kx (radians per unit length).

    Matches the convention in sim/spectrum.py:get_k_vector but reduced to 1D.
    """
    kx = 2.0 * np.pi * np.fft.fftfreq(N) * (N / L)
    return kx


def _G0_spec_1d(kabs: np.ndarray, depth: float) -> np.ndarray:
    """Linear DNO symbol: G_0(k) = |k| tanh(|k| h)."""
    G0 = kabs * np.tanh(kabs * depth)
    G0[0] = 0.0
    return G0


def _G0_inv_spec_1d(kabs: np.ndarray, depth: float) -> np.ndarray:
    """Regularized 1/G_0 for inverting v -> psi."""
    G0 = kabs * np.tanh(kabs * depth)
    inv = np.zeros_like(G0)
    mask = G0 > 1e-12
    inv[mask] = 1.0 / G0[mask]
    return inv


# ---------------------------------------------------------------------------
# 1D Zakharov / HOS solver
# ---------------------------------------------------------------------------


class NonlinearWave1DSolver:
    """1D weakly nonlinear gravity-wave solver (Craig-Sulem 1993).

    Parameters
    ----------
    res : int
        Number of grid points along x (must be even for clean dealiasing pad).
    dx : float
        Grid spacing.  Domain length is N * dx, periodic.
    depth : float
        Still-water depth h.  Use a large value (e.g. 100 * dx) for deep water.
    g : float
        Gravity.
    epsilon : float
        Nonlinearity strength.  0 = pure linear, 1 = full HOS.
    hos_order : int
        2 = (G0 + G1) kinematic, exact-Bernoulli dynamic.
        3 = (G0 + G1 + G2) kinematic, exact-Bernoulli dynamic.
    use_paper_lowpass : bool
        Apply Craig-Sulem A(k) = 1/8[5 + 4cos(pi*k/kN) - cos(2pi*k/kN)] state
        filter after each RK4 step.

    Notes on signs
    --------------
    Paper writes G_1 = D eta D - G_0 eta G_0 with D = -i d/dx (so D's symbol
    is k, not |k|).  Worked out: D eta D psi = -d/dx (eta d psi/dx).  That
    matches the divergence form used in `_HOSMixin._compute_G1_psi`:
        G_1 psi = -G_0(eta G_0 psi) - d/dx(eta d psi/dx)
    """

    def __init__(
        self,
        res: int,
        dx: float,
        depth: float,
        g: float = 9.8,
        epsilon: float = 1.0,
        hos_order: int = 3,
        use_paper_lowpass: bool = True,
        padding_mode: str | None = None,
        name: str = "[NLWAVE1D]",
    ) -> None:
        if res % 2 != 0:
            raise ValueError("res must be even")
        if hos_order not in (2, 3):
            raise ValueError("hos_order must be 2 or 3")
        if padding_mode not in (None, "reflect"):
            raise ValueError(f"padding_mode must be None or 'reflect', got {padding_mode!r}")

        self._name = name
        self._N = int(res)
        self._dx = float(dx)
        self._L = self._N * self._dx
        self._depth = float(depth)
        self._g = float(g)
        self._epsilon = float(epsilon)
        self._hos_order = int(hos_order)
        self._padding_mode = padding_mode

        # Grid points (cell-centered)
        self._x = (np.arange(self._N) + 0.5) * self._dx

        # HOS grid: even-extended to size 2N over 2L when padding_mode='reflect',
        # so spectral operators see Neumann BC at the original [0, L] edges.
        if padding_mode == "reflect":
            self._hos_N = 2 * self._N
            self._hos_L = 2.0 * self._L
        else:
            self._hos_N = self._N
            self._hos_L = self._L

        # Spectral operators on the HOS (possibly extended) grid
        kx = _k_vector_1d(self._hos_N, self._hos_L)
        self._kx = kx
        kabs = np.abs(kx)
        self._kabs = kabs
        self._G0_spec = _G0_spec_1d(kabs, self._depth)
        self._G0_inv_spec = _G0_inv_spec_1d(kabs, self._depth)
        self._ikx_spec = 1j * kx
        self._B0_spec = kabs * kabs  # |k|^2

        # Linear angular frequency (used by analytic helpers)
        w_sq = self._g * kabs * np.tanh(kabs * self._depth)
        self._w_spec = np.sqrt(np.maximum(w_sq, 0.0))

        # 3/2-rule dealiasing buffers (operate on HOS grid)
        self._Np = 3 * self._hos_N // 2
        self._pad_scale = float(self._Np) / float(self._hos_N)

        # Order-8 super-Gaussian taper at 2/3 Nyquist for nonlinear products.
        # Nyquist is set by the *physical* dx (= 2*dx), independent of extension.
        kx_nyq = np.pi * self._N / self._L
        kx_cut = (2.0 / 3.0) * kx_nyq
        nl_filter = np.exp(-((kabs / kx_cut) ** 8))
        nl_filter[0] = 1.0
        self._nl_cutoff = nl_filter.astype(np.complex128)

        # Craig-Sulem A(k) state filter: 1/8 [5 + 4 cos - cos(2)] in normalized
        # wavenumber, applied to (eta, psi) after each RK4 step.
        r = np.clip(kabs / kx_nyq, 0.0, 1.0)
        A = 0.125 * (5.0 + 4.0 * np.cos(np.pi * r) - np.cos(2.0 * np.pi * r))
        A[0] = 1.0
        self._paper_lowpass_spec = A.astype(np.complex128)
        self._use_paper_lowpass = bool(use_paper_lowpass)

        # State (always on physical size N)
        self._height = np.zeros(self._N, dtype=np.float64)
        self._psi = np.zeros(self._N, dtype=np.float64)
        self._uy = np.zeros(self._N, dtype=np.float64)

    # ------------------------------------------------------------------
    # Even-extension helpers for reflect BC
    # ------------------------------------------------------------------

    def _to_hos(self, arr: np.ndarray) -> np.ndarray:
        """Whole-sample symmetric extension N -> 2N (or identity if periodic).

        Mirrors NonlinearWave2DSolver._to_hos: concat([f, f[::-1]]) makes the
        FFT see Neumann BC at the cell edges of the original [0, L] domain.
        """
        if self._padding_mode is None:
            return arr
        return np.concatenate([arr, arr[::-1]])

    def _from_hos(self, arr: np.ndarray) -> np.ndarray:
        """Crop 2N -> N (or identity)."""
        if self._padding_mode is None:
            return arr
        return arr[:self._N]

    # ------------------------------------------------------------------
    # Convenience: positions, dt suggestion
    # ------------------------------------------------------------------

    def get_grid_point(self) -> np.ndarray:
        return self._x

    def get_dt_cfl(self, cfl: float = 0.5) -> float:
        """Suggested dt: cfl * dx / c_max where c_max = sqrt(g h)."""
        c = np.sqrt(self._g * self._depth)
        return cfl * self._dx / c

    # ------------------------------------------------------------------
    # 3/2-rule de-aliased product (1D)
    # ------------------------------------------------------------------

    def _pad_spec(self, spec: np.ndarray) -> np.ndarray:
        N = self._hos_N
        Np = self._Np
        out = np.zeros(Np, dtype=np.complex128)
        kpos = N // 2
        out[:kpos] = spec[:kpos]
        out[Np - (N - kpos):] = spec[kpos:]
        return out

    def _truncate_spec(self, spec: np.ndarray) -> np.ndarray:
        N = self._hos_N
        Np = self._Np
        out = np.zeros(N, dtype=np.complex128)
        kpos = N // 2
        out[:kpos] = spec[:kpos]
        out[kpos:] = spec[Np - (N - kpos):]
        return out

    def _dealiased_product_spec(
        self, a_spec: np.ndarray, b_spec: np.ndarray
    ) -> np.ndarray:
        a_pad = self._pad_spec(a_spec)
        b_pad = self._pad_spec(b_spec)
        a_phys = np.fft.ifft(a_pad).real * self._pad_scale
        b_phys = np.fft.ifft(b_pad).real * self._pad_scale
        prod_spec = np.fft.fft(a_phys * b_phys) / self._pad_scale
        return self._truncate_spec(prod_spec)

    # ------------------------------------------------------------------
    # DNO terms
    # ------------------------------------------------------------------

    def _compute_G1_psi(
        self, h_spec: np.ndarray, psi_spec: np.ndarray
    ) -> np.ndarray:
        """G_1(eta) psi = -G_0(eta * G_0 psi) - d/dx (eta * d psi/dx).

        Craig-Sulem eq 2.14 with paper convention D = -i d/dx; the divergence
        form here matches `_HOSMixin._compute_G1_psi` reduced to 1D.
        """
        v_spec = self._G0_spec * psi_spec
        dpsi_dx_spec = self._ikx_spec * psi_spec

        h_v = self._dealiased_product_spec(h_spec, v_spec) * self._nl_cutoff
        h_dpsi = (
            self._dealiased_product_spec(h_spec, dpsi_dx_spec) * self._nl_cutoff
        )

        return -self._G0_spec * h_v - self._ikx_spec * h_dpsi

    def _compute_G2_psi(
        self,
        h_spec: np.ndarray,
        psi_spec: np.ndarray,
        v_spec: np.ndarray,
    ) -> np.ndarray:
        """G_2(eta) psi : five-term expansion (paper eq 2.14 plus recursion).

        Same structure as `_HOSMixin._compute_G2_psi` reduced to 1D
        (|grad eta|^2 -> (eta_x)^2).
        """
        B0_psi = self._B0_spec * psi_spec
        eta_v = self._dealiased_product_spec(h_spec, v_spec) * self._nl_cutoff

        # 1) G_0(eta * G_0(eta * v))
        G0_eta_v = self._G0_spec * eta_v
        h_G0etav = (
            self._dealiased_product_spec(h_spec, G0_eta_v) * self._nl_cutoff
        )
        t1 = self._G0_spec * h_G0etav

        # 2) -1/2 G_0(eta^2 * B_0 psi) = -1/2 G_0(eta * (eta * B_0 psi))
        h_B0psi = self._dealiased_product_spec(h_spec, B0_psi) * self._nl_cutoff
        h2_B0psi = (
            self._dealiased_product_spec(h_spec, h_B0psi) * self._nl_cutoff
        )
        t2 = -0.5 * self._G0_spec * h2_B0psi

        # 3) -eta * B_0(eta * v)
        B0_eta_v = self._B0_spec * eta_v
        t3 = -(self._dealiased_product_spec(h_spec, B0_eta_v) * self._nl_cutoff)

        # 4) 1/2 eta^2 * G_0(B_0 psi) = 1/2 eta * (eta * G_0(B_0 psi))
        G0_B0psi = self._G0_spec * B0_psi
        h_G0B0psi = (
            self._dealiased_product_spec(h_spec, G0_B0psi) * self._nl_cutoff
        )
        t4 = 0.5 * (
            self._dealiased_product_spec(h_spec, h_G0B0psi) * self._nl_cutoff
        )

        # 5) (eta_x)^2 * v
        dh_dx = self._ikx_spec * h_spec
        dh2 = self._dealiased_product_spec(dh_dx, dh_dx) * self._nl_cutoff
        t5 = self._dealiased_product_spec(dh2, v_spec) * self._nl_cutoff

        return t1 + t2 + t3 + t4 + t5

    # ------------------------------------------------------------------
    # Zakharov RHS
    # ------------------------------------------------------------------

    def _compute_rhs_zakharov(
        self, h: np.ndarray, psi: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute (F_eta, F_psi) for the canonical Zakharov system.

        Kinematic BC (DNO truncation by hos_order):
            order 2:  eta_t = G_0 psi + eps G_1 psi
            order 3:  eta_t = G_0 psi + eps G_1 psi + eps^2 G_2 psi
        Dynamic BC (exact Bernoulli; W uses same DNO truncation as kinematic):
            psi_t = -g eta + eps [-1/2 psi_x^2
                                  + 1/2 (1 + eps^2 eta_x^2) W^2]
            order 2:  W = (G_0 psi + eps G_1 psi + eps eta_x psi_x)
                          / (1 + eps^2 eta_x^2)
            order 3:  W = (G_0 psi + eps G_1 psi + eps^2 G_2 psi
                            + eps eta_x psi_x) / (1 + eps^2 eta_x^2)

        With padding_mode='reflect', h and psi are even-extended to 2N before
        FFT; F_h and F_psi are cropped back to N before return.
        """
        eps = self._epsilon
        order = self._hos_order

        h_ext = self._to_hos(h)
        psi_ext = self._to_hos(psi)

        h_spec = np.fft.fft(h_ext)
        psi_spec = np.fft.fft(psi_ext)
        v_spec = self._G0_spec * psi_spec

        # ----- Kinematic -----
        G1_psi_spec = self._compute_G1_psi(h_spec, psi_spec)
        if order >= 3:
            G2_psi_spec = self._compute_G2_psi(h_spec, psi_spec, v_spec)
            F_h_spec = v_spec + eps * G1_psi_spec + (eps * eps) * G2_psi_spec
        else:
            G2_psi_spec = None
            F_h_spec = v_spec + eps * G1_psi_spec
        F_h = self._from_hos(np.fft.ifft(F_h_spec).real)

        # ----- Dynamic (exact Bernoulli; W uses same truncation as kinematic) -----
        dpsi_dx_spec = self._ikx_spec * psi_spec
        dh_dx_spec = self._ikx_spec * h_spec

        v_phys = np.fft.ifft(v_spec).real
        G1_phys = np.fft.ifft(G1_psi_spec).real
        dpsi_dx = np.fft.ifft(dpsi_dx_spec).real
        dh_dx = np.fft.ifft(dh_dx_spec).real

        eta_x_sq = dh_dx * dh_dx
        eta_x_psi_x = dh_dx * dpsi_dx
        W_num = v_phys + eps * G1_phys + eps * eta_x_psi_x
        if G2_psi_spec is not None:
            G2_phys = np.fft.ifft(G2_psi_spec).real
            W_num = W_num + (eps * eps) * G2_phys
        W = W_num / (1.0 + eps * eps * eta_x_sq)
        bernoulli = 0.5 * (1.0 + eps * eps * eta_x_sq) * W * W
        psi_x_sq = dpsi_dx * dpsi_dx
        NL_phys = -0.5 * psi_x_sq + bernoulli

        NL_spec = np.fft.fft(NL_phys) * self._nl_cutoff
        F_psi_ext = -self._g * h_ext + np.fft.ifft(eps * NL_spec).real
        F_psi = self._from_hos(F_psi_ext)

        return F_h, F_psi

    # ------------------------------------------------------------------
    # Time integration (classical RK4)
    # ------------------------------------------------------------------

    def _apply_paper_lowpass(self) -> None:
        if not self._use_paper_lowpass:
            return
        filt = self._paper_lowpass_spec
        h_spec = np.fft.fft(self._to_hos(self._height)) * filt
        p_spec = np.fft.fft(self._to_hos(self._psi)) * filt
        self._height = self._from_hos(np.fft.ifft(h_spec).real)
        self._psi = self._from_hos(np.fft.ifft(p_spec).real)

    def step(self, dt: float) -> None:
        """Advance (eta, psi) by dt via classical 4-stage RK4."""
        h = self._height
        p = self._psi
        f = self._compute_rhs_zakharov

        k1_h, k1_p = f(h, p)
        k2_h, k2_p = f(h + 0.5 * dt * k1_h, p + 0.5 * dt * k1_p)
        k3_h, k3_p = f(h + 0.5 * dt * k2_h, p + 0.5 * dt * k2_p)
        k4_h, k4_p = f(h + dt * k3_h, p + dt * k3_p)

        self._height = h + (dt / 6.0) * (k1_h + 2.0 * k2_h + 2.0 * k3_h + k4_h)
        self._psi = p + (dt / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)

        self._apply_paper_lowpass()
        self._update_uy_from_psi()

    # ------------------------------------------------------------------
    # Surface kinematic velocity for coupling: v = d eta/dt
    # ------------------------------------------------------------------

    def _update_uy_from_psi(self) -> None:
        """Compute v = d eta/dt and store in self._uy.

        For coupling robustness the 2D code intentionally truncates the
        kinematic BC at G_1 even when hos_order = 3 (the G_2 term contains
        |k|^2 which amplifies non-wave perturbations).  We mirror that.
        """
        eps = self._epsilon
        psi_spec = np.fft.fft(self._to_hos(self._psi))
        v_spec = self._G0_spec * psi_spec
        if eps > 0:
            h_spec = np.fft.fft(self._to_hos(self._height))
            G1_spec = self._compute_G1_psi(h_spec, psi_spec)
            uy_spec = v_spec + eps * G1_spec
        else:
            uy_spec = v_spec
        self._uy = self._from_hos(np.fft.ifft(uy_spec).real)

    def _v_to_psi(
        self,
        h: np.ndarray,
        v: np.ndarray,
        max_iter: int = 8,
    ) -> np.ndarray:
        """Invert v = G(eta) psi  ->  psi by fixed-point iteration.

        psi^{(0)} = G_0^{-1} v
        psi^{(n+1)} = G_0^{-1} ( v - eps G_1 psi^{(n)} [- eps^2 G_2 psi^{(n)}] )
        """
        eps = self._epsilon
        order = self._hos_order
        v_spec = np.fft.fft(self._to_hos(v))
        h_spec = np.fft.fft(self._to_hos(h))

        psi_spec = self._G0_inv_spec * v_spec

        if eps <= 0:
            return self._from_hos(np.fft.ifft(psi_spec).real)

        for _ in range(max_iter):
            G1 = self._compute_G1_psi(h_spec, psi_spec)
            if order >= 3:
                v0 = self._G0_spec * psi_spec
                G2 = self._compute_G2_psi(h_spec, psi_spec, v0)
                corr = eps * G1 + (eps * eps) * G2
            else:
                corr = eps * G1
            rhs = v_spec - corr
            psi_spec = self._G0_inv_spec * rhs

        return self._from_hos(np.fft.ifft(psi_spec).real)

    # ------------------------------------------------------------------
    # Initial conditions
    # ------------------------------------------------------------------

    def set_state(self, height: np.ndarray, v: np.ndarray) -> None:
        """Initialize from physical (eta, v=d eta/dt).  v is converted to psi."""
        self._height = np.asarray(height, dtype=np.float64).copy()
        self._uy = np.asarray(v, dtype=np.float64).copy()
        self._psi = self._v_to_psi(self._height, self._uy)

    def init_stokes(self, amplitude: float, wave_number: int) -> None:
        """Initialize with 2nd-order Stokes wave (paper eq 4.1, traveling).

            eta(x, 0)  = a cos(kx) + k a^2 C cos(2 k x)
            v(x, 0)    = omega a sin(kx) + 2 omega k a^2 C sin(2 k x)

        with C = (3 - tanh^2 kh) / (4 tanh^3 kh).
        wave_number is the integer mode number m so that k = m * pi / L.
        Use wave_number = 2 m for periodic-image-free single-valued waves.
        """
        L = self._L
        k = wave_number * np.pi / L
        omega = np.sqrt(self._g * k * np.tanh(k * self._depth))
        tkd = np.tanh(k * self._depth)
        C2 = (3.0 - tkd ** 2) / (4.0 * tkd ** 3)
        a2 = k * amplitude * amplitude * C2

        theta = k * self._x
        h = amplitude * np.cos(theta) + a2 * np.cos(2.0 * theta)
        v = omega * amplitude * np.sin(theta) + 2.0 * omega * a2 * np.sin(2.0 * theta)
        self.set_state(h, v)

    def init_gaussian(self, amplitude: float, sigma: float, x0: float | None = None) -> None:
        """Initialize a Gaussian elevation hump at rest (psi = 0)."""
        if x0 is None:
            x0 = 0.5 * self._L
        h = amplitude * np.exp(-((self._x - x0) ** 2) / (2.0 * sigma * sigma))
        self.set_state(h, np.zeros_like(h))


# ---------------------------------------------------------------------------
# Stand-alone analytical helpers (handy for tests / plotting)
# ---------------------------------------------------------------------------

def stokes2_analytical(
    x: np.ndarray,
    t: float,
    amplitude: float,
    wave_number_k: float,
    depth: float,
    g: float = 9.8,
    use_stokes3_freq: bool = True,
) -> np.ndarray:
    """Analytical 2nd-order Stokes wave (matches demo_stokes_groundtruth.py).

    eta(x, t) = a cos(theta) + k a^2 C cos(2 theta)
    theta = k x - omega t

    With use_stokes3_freq=True the phase speed gets the third-order Stokes
    correction omega_NL = omega_lin * sqrt(1 + (ka)^2 f(kd)).
    """
    k = wave_number_k
    a = amplitude
    omega_lin = np.sqrt(g * k * np.tanh(k * depth))
    tkd = np.tanh(k * depth)
    C2 = (3.0 - tkd ** 2) / (4.0 * tkd ** 3)
    if use_stokes3_freq:
        sigma = tkd
        ka = k * a
        corr = ka * ka * (9.0 - 10.0 * sigma * sigma + 9.0 * sigma ** 4) / (8.0 * sigma ** 4)
        omega = omega_lin * np.sqrt(1.0 + corr)
    else:
        omega = omega_lin
    theta = k * x - omega * t
    return a * np.cos(theta) + k * a * a * C2 * np.cos(2.0 * theta)
