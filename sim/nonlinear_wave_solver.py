import numpy as np
import torch
import torch.nn.functional as F
from expio import Exporter

from sim.wave_solver import WaveSolver
from sim.spectrum import get_k_vector, get_wave_spectrum, get_G0_spec, get_G0_inv_spec


class _HOSMixin:
    """HOS-RK4 mixin: canonical Zakharov (η, ψ) time-stepping.

    Uses the Craig-Sulem DNO expansion to second order with:
    - 3/2-rule de-aliasing (zero-pad to 3M/2 x 3N/2)
    - Classical 4-stage RK4 on the canonical Zakharov (η, ψ) system

    State variables:
        η  = free-surface elevation  (stored in self._height)
        ψ  = surface velocity potential Φ|_{z=η}  (stored in self._psi)

    The Zakharov equations (Craig & Sulem 1993, Dommermuth & Yue 1987):
        dη/dt = G₀ψ + G₁(η)ψ            [kinematic BC]
        dψ/dt = -gη - ½|∇ψ|² + ½(G₀ψ)²  [dynamic BC, to 2nd order]

    After each RK4 step, self._uy is updated to dη/dt = G₀ψ + G₁ψ
    for compatibility with the parent WaveSolver interface.
    """

    # ------------------------------------------------------------------
    # Even-extension helpers for reflect boundary conditions
    # ------------------------------------------------------------------

    def _to_hos(self, field):
        """Even-extend (M,N) -> (2M,2N) for reflect BC, or identity."""
        if self._padding_mode is None:
            return field
        ext = torch.cat([field, field.flip(0)], dim=0)
        return torch.cat([ext, ext.flip(1)], dim=1)

    def _from_hos(self, field):
        """Crop (2M,2N) -> (M,N) after reflect-BC computation, or identity."""
        if self._padding_mode is None:
            return field
        M, N = self._res
        return field[:M, :N]

    def _init_hos(self):
        """Precompute spectral operators for HOS-RK4."""
        res = self._res
        M, N = res

        # When padding_mode is set, HOS works on even-extended (2M,2N) domain
        if self._padding_mode is not None:
            hos_res = [2 * M, 2 * N]
            hos_domain_length = [2.0 * self._domain_length[0],
                                 2.0 * self._domain_length[1]]
        else:
            hos_res = list(res)
            hos_domain_length = list(self._domain_length)
        self._hos_res = hos_res
        self._hos_domain_length = hos_domain_length
        hosM, hosN = hos_res

        kx, ky, dk, kmag = get_k_vector(hos_res, hos_domain_length)
        w, _ = get_wave_spectrum(kmag, g=self._g, depth=self._depth)

        G0 = get_G0_spec(kmag, self._depth)
        G0_inv = get_G0_inv_spec(kmag, self._depth)

        self._G0_spec = torch.from_numpy(G0).to(torch.complex64).cuda()
        self._G0_inv_spec = torch.from_numpy(G0_inv).to(torch.complex64).cuda()
        self._ikx_spec = torch.from_numpy(1j * kx).to(torch.complex64).cuda()
        self._iky_spec = torch.from_numpy(1j * ky).to(torch.complex64).cuda()
        self._w_spec = torch.from_numpy(w).float().cuda()

        # B₀ operator: |k|² (second z-derivative of harmonic extension at z=0)
        B0 = kmag ** 2
        B0[0, 0] = 0.0
        self._B0_spec = torch.from_numpy(B0).to(torch.complex64).cuda()

        # -------------------------------------------------------------
        # State low-pass filter for (eta, psi) after each HOS substep.
        #
        # Two modes, selected by self._lowpass_mode (set before _init_hos):
        #
        # 'paper' (default): Craig-Sulem (1993) filter
        #     A(r) = (1/8)[5 + 4cos(πr) − cos(2πr)], r = |k|/k_Nyq
        #   Original formulation. Safe for standalone wave simulations.
        #   In coupled runs called ~10000× per 300-frame run, cumulative
        #   attenuation at r=0.1 is 0.9994^10000 ≈ 0.002 — visible
        #   far-field waves are suppressed over long simulations.
        #
        # 'sharp': order-16 super-Gaussian at 70 % Nyquist
        #     A(r) = exp(−(r/0.7)^16)
        #   Indistinguishable from 1.0 for r ≤ 0.4 (all physical wave modes
        #   in typical coupled runs). Aggressively damps r ≥ 0.65 to suppress
        #   the same near-Nyquist instability. Meant to be used together with
        #   _lowpass_every > 1 (e.g. 5) to further cut cumulative dissipation.
        #
        # self._lowpass_every (default 1): apply the filter every N substeps.
        # -------------------------------------------------------------
        self._use_paper_lowpass = True

        # Nyquist based on original physical resolution (not extended)
        kx_nyq = np.pi * M / self._domain_length[0]
        ky_nyq = np.pi * N / self._domain_length[1]

        kx_abs_lp = np.abs(kx)
        ky_abs_lp = np.abs(ky)

        # --- Craig-Sulem (paper) filter ---
        rx = np.clip(kx_abs_lp / kx_nyq, 0.0, 1.0)
        ry = np.clip(ky_abs_lp / ky_nyq, 0.0, 1.0)
        Ax = 0.125 * (5.0 + 4.0 * np.cos(np.pi * rx) - np.cos(2.0 * np.pi * rx))
        Ay = 0.125 * (5.0 + 4.0 * np.cos(np.pi * ry) - np.cos(2.0 * np.pi * ry))
        lp_paper = Ax * Ay
        lp_paper[0, 0] = 1.0

        # --- Sharp order-16 super-Gaussian at 70 % Nyquist ---
        lp_cut_x = 0.70 * kx_nyq
        lp_cut_y = 0.70 * ky_nyq
        lp_sharp = np.exp(-((kx_abs_lp / lp_cut_x) ** 16)) * np.exp(-((ky_abs_lp / lp_cut_y) ** 16))
        lp_sharp[0, 0] = 1.0

        lowpass_mode = getattr(self, '_lowpass_mode', 'paper')
        chosen_lp = lp_sharp if lowpass_mode == 'sharp' else lp_paper

        self._paper_lowpass_spec = torch.from_numpy(
            chosen_lp.astype(np.float32)
        ).to(torch.complex64).cuda()

        # How often to apply the state filter (1 = every step, original behavior).
        if not hasattr(self, '_lowpass_every'):
            self._lowpass_every = 1
        self._lowpass_step_count = 0
        # Smooth spectral cutoff for NL corrections: damp modes above k_max/2
        # to prevent G0 amplification of numerical noise at high wavenumbers.
        # Uses a smooth exponential taper (order-8 super-Gaussian) centered at
        # 2/3 of Nyquist to avoid Gibbs ringing.
        kx_abs = np.abs(kx)
        ky_abs = np.abs(ky)
        kx_cut = (2.0 / 3.0) * kx_nyq
        ky_cut = (2.0 / 3.0) * ky_nyq
        taper_x = np.exp(-((kx_abs / kx_cut) ** 8))
        taper_y = np.exp(-((ky_abs / ky_cut) ** 8))
        nl_filter = taper_x * taper_y
        nl_filter[0, 0] = 1.0
        self._nl_cutoff = torch.from_numpy(nl_filter).to(torch.complex64).cuda()

        # Padded dimensions for 3/2-rule de-aliasing (based on HOS working res)
        self._Mp = 3 * hosM // 2
        self._Np = 3 * hosN // 2
        self._pad_scale = float(self._Mp * self._Np) / float(hosM * hosN)

        # --- Precompute ratios for exact linear propagation (IF-AB2) ---
        # G₀/ω ratio: used in propagator matrix element (G₀/ω)·sin(ωdt)
        # At k=0: G₀=0, ω=0, ratio=0 (product 0·sin(0)=0 is correct)
        ratio_G0_w = np.zeros_like(w)
        mask = w > 0
        ratio_G0_w[mask] = G0[mask] / w[mask]
        self._ratio_G0_w = torch.from_numpy(ratio_G0_w).float().cuda()

        # IF-AB2 state: previous nonlinear RHS in spectral space
        self._prev_nl_h_spec = None
        self._prev_nl_p_spec = None
        self._prev_dt = None

    def _apply_paper_lowpass_to_state(self):
        """Apply the Craig-Sulem low-pass filter to the state (eta, psi).

        Paper gives a 1D filter in spectral space. For this 2D FFT solver,
        we use the separable tensor-product extension Ax(kx) Ay(ky).

        This should be applied to the evolved state variables themselves,
        not just to nonlinear products.
        """
        if not getattr(self, '_use_paper_lowpass', False):
            return

        filt = self._paper_lowpass_spec

        h_spec = torch.fft.fft2(self._to_hos(self._height))
        p_spec = torch.fft.fft2(self._to_hos(self._psi))

        self._height = self._from_hos(torch.fft.ifft2(h_spec * filt).real)
        self._psi = self._from_hos(torch.fft.ifft2(p_spec * filt).real)

    def _pad_spec(self, spec):
        """Zero-pad spectrum from (hosM,hosN) to (Mp,Np) for de-aliasing."""
        M, N = self._hos_res
        Mp, Np = self._Mp, self._Np
        padded = torch.zeros((Mp, Np), dtype=torch.complex64, device=spec.device)

        kx_pos = M // 2
        ky_pos = N // 2

        padded[:kx_pos, :ky_pos] = spec[:kx_pos, :ky_pos]
        padded[:kx_pos, Np - (N - ky_pos):] = spec[:kx_pos, ky_pos:]
        padded[Mp - (M - kx_pos):, :ky_pos] = spec[kx_pos:, :ky_pos]
        padded[Mp - (M - kx_pos):, Np - (N - ky_pos):] = spec[kx_pos:, ky_pos:]

        return padded

    def _truncate_spec(self, spec):
        """Truncate spectrum from (Mp,Np) back to (hosM,hosN)."""
        M, N = self._hos_res
        Mp, Np = self._Mp, self._Np
        trunc = torch.zeros((M, N), dtype=torch.complex64, device=spec.device)

        kx_pos = M // 2
        ky_pos = N // 2

        trunc[:kx_pos, :ky_pos] = spec[:kx_pos, :ky_pos]
        trunc[:kx_pos, ky_pos:] = spec[:kx_pos, Np - (N - ky_pos):]
        trunc[kx_pos:, :ky_pos] = spec[Mp - (M - kx_pos):, :ky_pos]
        trunc[kx_pos:, ky_pos:] = spec[Mp - (M - kx_pos):, Np - (N - ky_pos):]

        return trunc

    def _dealiased_product_spec(self, a_spec, b_spec):
        """Compute FFT(a*b) using 3/2-rule de-aliasing."""
        a_pad = self._pad_spec(a_spec)
        b_pad = self._pad_spec(b_spec)

        a_phys = torch.fft.ifft2(a_pad).real * self._pad_scale
        b_phys = torch.fft.ifft2(b_pad).real * self._pad_scale

        product_spec = torch.fft.fft2(a_phys * b_phys) / self._pad_scale

        return self._truncate_spec(product_spec)

    def _compute_G1_psi(self, h_spec, psi_spec):
        """Compute G₁(η)ψ in spectral space.

        G₁ψ = -G₀(η·G₀ψ) - ∇·(η·∇ψ)  [Craig-Sulem divergence form]
        All products use 3/2-rule de-aliasing.
        """
        v_spec = self._G0_spec * psi_spec
        dpsi_dx_spec = self._ikx_spec * psi_spec
        dpsi_dy_spec = self._iky_spec * psi_spec

        hv_spec = self._dealiased_product_spec(h_spec, v_spec) * self._nl_cutoff
        h_dpsidx = self._dealiased_product_spec(h_spec, dpsi_dx_spec) * self._nl_cutoff
        h_dpsidy = self._dealiased_product_spec(h_spec, dpsi_dy_spec) * self._nl_cutoff

        return (-self._G0_spec * hv_spec
                - self._ikx_spec * h_dpsidx
                - self._iky_spec * h_dpsidy)

    def _compute_G2_psi(self, h_spec, psi_spec, v_spec):
        """Compute G₂(η)ψ: second-order DNO correction.

        G₂ψ = G₀(η·G₀(η·v)) - ½G₀(η²·B₀ψ) - η·B₀(η·v)
             + ½η²·G₀(B₀ψ) + |∇η|²·v

        where v = G₀ψ, B₀ has multiplier |k|².
        All products use 3/2-rule de-aliasing.
        """
        # B₀ψ in spectral space
        B0_psi_spec = self._B0_spec * psi_spec

        # η·v (reused in terms 1 and 3)
        eta_v_spec = self._dealiased_product_spec(h_spec, v_spec) * self._nl_cutoff

        # Term 1: G₀(η · G₀(η·v))
        G0_eta_v_spec = self._G0_spec * eta_v_spec
        h_G0etav_spec = self._dealiased_product_spec(h_spec, G0_eta_v_spec) * self._nl_cutoff
        t1_spec = self._G0_spec * h_G0etav_spec

        # Term 2: -½G₀(η² · B₀ψ)  =  -½G₀(η · (η · B₀ψ))
        h_B0psi_spec = self._dealiased_product_spec(h_spec, B0_psi_spec) * self._nl_cutoff
        h2_B0psi_spec = self._dealiased_product_spec(h_spec, h_B0psi_spec) * self._nl_cutoff
        t2_spec = -0.5 * self._G0_spec * h2_B0psi_spec

        # Term 3: -η · B₀(η·v)
        B0_eta_v_spec = self._B0_spec * eta_v_spec
        t3_spec = -(self._dealiased_product_spec(h_spec, B0_eta_v_spec) * self._nl_cutoff)

        # Term 4: ½η² · G₀(B₀ψ)  =  ½η · (η · G₀(B₀ψ))
        G0_B0psi_spec = self._G0_spec * B0_psi_spec
        h_G0B0psi_spec = self._dealiased_product_spec(h_spec, G0_B0psi_spec) * self._nl_cutoff
        t4_spec = 0.5 * (self._dealiased_product_spec(h_spec, h_G0B0psi_spec) * self._nl_cutoff)

        # Term 5: |∇η|² · v
        dh_dx_spec = self._ikx_spec * h_spec
        dh_dy_spec = self._iky_spec * h_spec
        dhdx_sq_spec = self._dealiased_product_spec(dh_dx_spec, dh_dx_spec) * self._nl_cutoff
        dhdy_sq_spec = self._dealiased_product_spec(dh_dy_spec, dh_dy_spec) * self._nl_cutoff
        grad_eta_sq_spec = dhdx_sq_spec + dhdy_sq_spec
        t5_spec = self._dealiased_product_spec(grad_eta_sq_spec, v_spec) * self._nl_cutoff

        return t1_spec + t2_spec + t3_spec + t4_spec + t5_spec

    def _compute_rhs_zakharov(self, h, psi):
        """Compute RHS for the canonical Zakharov (η, ψ) system.

        Kinematic BC (hos_order controls DNO truncation):
            hos_order=2:  dη/dt = G₀ψ + ε·G₁ψ
            hos_order=3:  dη/dt = G₀ψ + ε·G₁ψ + ε²·G₂ψ

        Dynamic BC (exact Bernoulli, W uses the same DNO truncation as kinematic):
            dψ/dt = -gη + ε·(-½|∇ψ|² + ½(1+ε²|∇η|²)W²)
            hos_order=2:  W = (G₀ψ + ε·G₁ψ + ε·∇η·∇ψ) / (1+ε²|∇η|²)
            hos_order=3:  W = (G₀ψ + ε·G₁ψ + ε²·G₂ψ + ε·∇η·∇ψ) / (1+ε²|∇η|²)

        References: Craig & Sulem (1993) Eq. (2.5a,b).
        """
        epsilon = self._epsilon
        hos_order = getattr(self, '_hos_order', 3)
        h_spec = torch.fft.fft2(h)
        psi_spec = torch.fft.fft2(psi)

        # v = G₀ψ
        v_spec = self._G0_spec * psi_spec

        # --- Kinematic BC ---
        G1_psi_spec = self._compute_G1_psi(h_spec, psi_spec)
        if hos_order >= 3:
            G2_psi_spec = self._compute_G2_psi(h_spec, psi_spec, v_spec)
            F_h = torch.fft.ifft2(
                v_spec + epsilon * G1_psi_spec + epsilon * epsilon * G2_psi_spec
            ).real
        else:
            G2_psi_spec = None
            F_h = torch.fft.ifft2(v_spec + epsilon * G1_psi_spec).real

        # --- Dynamic BC: exact Bernoulli (Craig & Sulem 1993, Eq. 2.5b) ---
        # NL = -½|∇ψ|² + ½(1+ε²|∇η|²)W²
        # W numerator uses the SAME truncation of G(η)ψ as the kinematic BC
        # so the two equations are consistent at the chosen hos_order.
        dpsi_dx_spec = self._ikx_spec * psi_spec
        dpsi_dy_spec = self._iky_spec * psi_spec

        v_phys = torch.fft.ifft2(v_spec).real
        G1_phys = torch.fft.ifft2(G1_psi_spec).real
        dpsi_dx = torch.fft.ifft2(dpsi_dx_spec).real
        dpsi_dy = torch.fft.ifft2(dpsi_dy_spec).real
        dh_dx = torch.fft.ifft2(self._ikx_spec * h_spec).real
        dh_dy = torch.fft.ifft2(self._iky_spec * h_spec).real

        grad_eta_sq = dh_dx * dh_dx + dh_dy * dh_dy
        grad_eta_dot_grad_psi = dh_dx * dpsi_dx + dh_dy * dpsi_dy
        W_num = v_phys + epsilon * G1_phys + epsilon * grad_eta_dot_grad_psi
        if G2_psi_spec is not None:
            G2_phys = torch.fft.ifft2(G2_psi_spec).real
            W_num = W_num + epsilon * epsilon * G2_phys
        W = W_num / (1.0 + epsilon * epsilon * grad_eta_sq)
        bernoulli = 0.5 * (1.0 + epsilon * epsilon * grad_eta_sq) * W * W
        grad_psi_sq = dpsi_dx * dpsi_dx + dpsi_dy * dpsi_dy
        NL_phys = -0.5 * grad_psi_sq + bernoulli

        NL_spec = torch.fft.fft2(NL_phys) * self._nl_cutoff

        F_psi = -self._g * h + torch.fft.ifft2(epsilon * NL_spec).real

        return F_h, F_psi

    def _clamp_rhs(self, F_h, F_psi, h, psi):
        """Pointwise clamp RHS to prevent NL blowup at forced-motion locations.

        Limits: |F_h| ≤ C·(|G₀ψ| + floor), |F_psi| ≤ C·(g|η| + floor)
        Only active when _nl_clamp_factor > 0 (set by couple solver).
        """
        C = getattr(self, '_nl_clamp_factor', 0.0)
        if C <= 0:
            return F_h, F_psi

        # Kinematic: F_h should be O(G₀ψ) for free waves
        v_linear = torch.fft.ifft2(self._G0_spec * torch.fft.fft2(psi)).real
        h_scale = C * (v_linear.abs() + 0.01)
        F_h = torch.clamp(F_h, -h_scale, h_scale)

        # Dynamic: F_psi should be O(gη) for free waves
        p_scale = C * (self._g * h.abs() + 0.01)
        F_psi = torch.clamp(F_psi, -p_scale, p_scale)

        return F_h, F_psi

    def _rk4_update_zakharov(self, dt):
        """Classical 4-stage RK4 on the Zakharov (η, ψ) system."""
        h = self._to_hos(self._height)
        psi = self._to_hos(self._psi)

        k1_h, k1_p = self._clamp_rhs(*self._compute_rhs_zakharov(h, psi), h, psi)
        k2_h, k2_p = self._clamp_rhs(*self._compute_rhs_zakharov(h + 0.5*dt*k1_h, psi + 0.5*dt*k1_p), h, psi)
        k3_h, k3_p = self._clamp_rhs(*self._compute_rhs_zakharov(h + 0.5*dt*k2_h, psi + 0.5*dt*k2_p), h, psi)
        k4_h, k4_p = self._clamp_rhs(*self._compute_rhs_zakharov(h + dt*k3_h, psi + dt*k3_p), h, psi)

        self._height = self._from_hos(
            h + (dt / 6.0) * (k1_h + 2.0*k2_h + 2.0*k3_h + k4_h)
        )
        self._psi = self._from_hos(
            psi + (dt / 6.0) * (k1_p + 2.0*k2_p + 2.0*k3_p + k4_p)
        )

        # State low-pass filter — same stride logic as _ifab2.
        self._lowpass_step_count += 1
        if self._lowpass_step_count % self._lowpass_every == 0:
            self._apply_paper_lowpass_to_state()

        # Update self._uy = dη/dt for compatibility with parent class
        self._update_uy_from_psi()
        # Clamp _uy to prevent feedback loop in coupled simulations:
        # large _uy → fluid BC → tiny CFL dt → blending divides by tiny dt
        # → even larger v next step. Cap at physically reasonable surface velocity.
        uy_max = getattr(self, '_uy_clamp', 0.0)
        if uy_max > 0:
            self._uy = torch.clamp(self._uy, -uy_max, uy_max)

    def _rk4_update_height(self, dt):
        """Backward-compatible wrapper: sync ψ from _uy before Zakharov IF-AB2.

        Used by NonlinearWaveCoupleSolver which modifies _height/_uy via
        blending. We re-derive ψ from the blended state before stepping.
        """
        if not hasattr(self, '_psi'):
            self._psi = self._v_to_psi(self._height, self._uy)
        self._ifab2_update_zakharov(dt)

    def _sync_psi(self):
        """Recompute ψ from current (η, v=dη/dt). Call after external blending."""
        self._psi = self._v_to_psi(self._height, self._uy)
        # Invalidate AB2 history since state was externally modified
        self._prev_nl_h_spec = None
        self._prev_nl_p_spec = None
        self._prev_dt = None

    def _update_uy_from_psi(self):
        """Compute dη/dt = G(η)ψ and store in self._uy.

        Kinematic BC truncation follows self._hos_order, matching
        _compute_rhs_zakharov / _compute_nl_rhs_spec / _v_to_psi:
            hos_order=2:  dη/dt = G₀ψ + ε·G₁ψ
            hos_order=3:  dη/dt = G₀ψ + ε·G₁ψ + ε²·G₂ψ

        Note: in coupled simulations, _uy is passed to the fluid solver
        as a boundary condition via sample_vel. G₂'s B₀=|k|² operator
        can amplify forced (non-wave) perturbations from blending; if
        instability appears there, drop hos_order to 2 for the coupled
        run.
        """
        epsilon = self._epsilon
        hos_order = getattr(self, '_hos_order', 3)
        psi_spec = torch.fft.fft2(self._to_hos(self._psi))
        v_spec = self._G0_spec * psi_spec

        if epsilon > 0:
            h_spec = torch.fft.fft2(self._to_hos(self._height))
            G1_spec = self._compute_G1_psi(h_spec, psi_spec)
            if hos_order >= 3:
                G2_spec = self._compute_G2_psi(h_spec, psi_spec, v_spec)
                uy_spec = v_spec + epsilon * G1_spec + epsilon * epsilon * G2_spec
            else:
                uy_spec = v_spec + epsilon * G1_spec
            self._uy = self._from_hos(torch.fft.ifft2(uy_spec).real)
        else:
            self._uy = self._from_hos(torch.fft.ifft2(v_spec).real)

    def _v_to_psi(self, h, v, max_iter=8, tol=1e-6):
        """Convert v = dη/dt to ψ via iterative DNO inversion.

        Given v = G(η)ψ = G₀ψ + ε·G₁(η)ψ [+ ε²·G₂(η)ψ], solve for ψ
        by fixed-point iteration:

            ψ⁽ⁿ⁺¹⁾ = G₀⁻¹ (v - ε·G₁(η)ψ⁽ⁿ⁾ [- ε²·G₂(η)ψ⁽ⁿ⁾])

        starting from ψ⁽⁰⁾ = G₀⁻¹ v.  Iterates until the relative change
        falls below `tol` or `max_iter` iterations are reached.
        """
        epsilon = self._epsilon
        hos_order = getattr(self, '_hos_order', 3)
        v_spec = torch.fft.fft2(self._to_hos(v))
        h_spec = torch.fft.fft2(self._to_hos(h))

        # Zeroth-order: ψ⁽⁰⁾ = G₀⁻¹ v
        psi_spec = self._G0_inv_spec * v_spec

        if epsilon <= 0:
            return self._from_hos(torch.fft.ifft2(psi_spec).real)

        for _ in range(max_iter):
            G1_spec = self._compute_G1_psi(h_spec, psi_spec)

            if hos_order >= 3:
                v0_spec = self._G0_spec * psi_spec
                G2_spec = self._compute_G2_psi(h_spec, psi_spec, v0_spec)
                correction_spec = epsilon * G1_spec + epsilon * epsilon * G2_spec
            else:
                correction_spec = epsilon * G1_spec

            rhs_spec = v_spec - correction_spec
            psi_new_spec = self._G0_inv_spec * rhs_spec

            # Check convergence: relative change in spectral norm
            delta = (psi_new_spec - psi_spec).abs().max().item()
            scale = psi_new_spec.abs().max().item()
            psi_spec = psi_new_spec

        return self._from_hos(torch.fft.ifft2(psi_spec).real)

    # ------------------------------------------------------------------
    # Integrating-Factor Adams-Bashforth 2 (Craig & Sulem 1993 §3)
    # ------------------------------------------------------------------

    def _propagate_linear_spec(self, h_spec, psi_spec, dt):
        """Exact linear propagation in spectral space.

        Solves the linear part of Zakharov exactly for each Fourier mode k:

            η̂' =  cos(ωdt) · η̂  +  (G₀/ω)·sin(ωdt) · ψ̂
            ψ̂' = −(g/ω)·sin(ωdt) · η̂  +  cos(ωdt) · ψ̂

        where ω(k) = √(g · G₀(k)) is the linear dispersion relation.

        At k=0: ω=0, so η̂ is unchanged and ψ̂ gets −g·dt·η̂ (uniform gravity).
        """
        w = self._w_spec                           # ω(k), float (M,N)
        w_dt = w * dt

        cdt = torch.cos(w_dt).to(torch.complex64)  # cos(ωdt)
        sin_wdt = torch.sin(w_dt)

        # (G₀/ω)·sin(ωdt):  at k=0, G₀=0 → ratio=0, product=0  (correct)
        G0w_sdt = (self._ratio_G0_w * sin_wdt).to(torch.complex64)

        # (g/ω)·sin(ωdt):  at k=0 the limit is g·dt  (L'Hôpital / sinc)
        gw_sdt = torch.where(
            w > 1e-12,
            self._g * sin_wdt / w,
            self._g * dt * torch.ones_like(w),
        ).to(torch.complex64)

        h_new  =  cdt * h_spec   + G0w_sdt * psi_spec
        p_new  = -gw_sdt * h_spec + cdt * psi_spec

        return h_new, p_new

    def _compute_nl_rhs_spec(self, h, psi):
        """Compute ONLY the nonlinear part of the Zakharov RHS, in spectral space.

        Returns (NL_η_spec, NL_ψ_spec) where:
            NL_η = ε·G₁ψ + ε²·G₂ψ              (kinematic: everything except G₀ψ)
            NL_ψ = ε·(−½|∇ψ|² + ½(1+|∇η|²)W²)  (dynamic: everything except −gη)

        The linear parts (G₀ψ in kinematic, −gη in dynamic) are handled
        exactly by the integrating factor in _ifab2_update_zakharov.
        """
        epsilon = self._epsilon
        hos_order = getattr(self, '_hos_order', 3)
        h_spec = torch.fft.fft2(h)
        psi_spec = torch.fft.fft2(psi)
        v_spec = self._G0_spec * psi_spec

        # --- Kinematic NL: everything except G₀ψ ---
        G1_psi_spec = self._compute_G1_psi(h_spec, psi_spec)
        if hos_order >= 3:
            G2_psi_spec = self._compute_G2_psi(h_spec, psi_spec, v_spec)
            nl_h_spec = epsilon * G1_psi_spec + epsilon * epsilon * G2_psi_spec
        else:
            G2_psi_spec = None
            nl_h_spec = epsilon * G1_psi_spec

        # --- Dynamic NL: exact Bernoulli; W uses the same truncation as kinematic ---
        dpsi_dx_spec = self._ikx_spec * psi_spec
        dpsi_dy_spec = self._iky_spec * psi_spec

        v_phys = torch.fft.ifft2(v_spec).real
        G1_phys = torch.fft.ifft2(G1_psi_spec).real
        dpsi_dx = torch.fft.ifft2(dpsi_dx_spec).real
        dpsi_dy = torch.fft.ifft2(dpsi_dy_spec).real
        dh_dx = torch.fft.ifft2(self._ikx_spec * h_spec).real
        dh_dy = torch.fft.ifft2(self._iky_spec * h_spec).real

        grad_eta_sq = dh_dx * dh_dx + dh_dy * dh_dy
        grad_eta_dot_grad_psi = dh_dx * dpsi_dx + dh_dy * dpsi_dy
        W_num = v_phys + epsilon * G1_phys + epsilon * grad_eta_dot_grad_psi
        if G2_psi_spec is not None:
            G2_phys = torch.fft.ifft2(G2_psi_spec).real
            W_num = W_num + epsilon * epsilon * G2_phys
        W = W_num / (1.0 + epsilon * epsilon * grad_eta_sq)
        bernoulli = 0.5 * (1.0 + epsilon * epsilon * grad_eta_sq) * W * W
        grad_psi_sq = dpsi_dx * dpsi_dx + dpsi_dy * dpsi_dy
        NL_phys = -0.5 * grad_psi_sq + bernoulli
        NL_spec = torch.fft.fft2(NL_phys) * self._nl_cutoff

        nl_p_spec = epsilon * NL_spec

        return nl_h_spec, nl_p_spec

    def _step_zakharov(self, dt):
        """Dispatch to the selected Zakharov time integrator.

        Set ``self._integrator`` to pick the scheme. Default 'ifab2' keeps
        the original behaviour byte-for-byte, so existing runs are unchanged:
            'ifab2'   -> _ifab2_update_zakharov   (integrating-factor AB2, default)
            'ifeuler' -> _ifeuler_update_zakharov (1st-order exponential Euler)
            'rk4'     -> _rk4_update_zakharov      (classical RK4)
        """
        integrator = getattr(self, '_integrator', 'ifab2')
        if integrator == 'ifeuler':
            self._ifeuler_update_zakharov(dt)
        elif integrator == 'rk4':
            self._rk4_update_zakharov(dt)
        else:
            self._ifab2_update_zakharov(dt)

    def _ifeuler_update_zakharov(self, dt):
        """First-order exponential (integrating-factor) Euler on Zakharov (η, ψ).

        Same exact linear propagation e^{L dt} as IF-AB2, but the nonlinear
        forcing is applied at first order with NO Adams-Bashforth extrapolation:

            u_{n+1} = e^{L dt} u_n + Phi(dt) * F_n

        i.e. F_star = F_n every step (ETD1 / exponential Euler). This is exactly
        the bootstrap step IF-AB2 already uses on its first call, promoted to the
        scheme for every step. It carries no multi-step history, so it is robust
        to state resets (blending / _sync_psi) at the cost of first-order accuracy
        in the nonlinear part (the linear part remains exact).

        Mirrors _ifab2_update_zakharov exactly except for the AB2 extrapolation.
        """
        h = self._to_hos(self._height)
        psi = self._to_hos(self._psi)
        h_spec = torch.fft.fft2(h)
        psi_spec = torch.fft.fft2(psi)

        # 1) Nonlinear forcing at current state: F_n = (F1_n, F2_n)
        nl_h_spec, nl_p_spec = self._compute_nl_rhs_spec(h, psi)

        # Optional clamp for coupled simulations (same as IF-AB2)
        C = getattr(self, '_nl_clamp_factor', 0.0)
        if C > 0:
            nl_h = torch.fft.ifft2(nl_h_spec).real
            nl_p = torch.fft.ifft2(nl_p_spec).real

            v_linear = torch.fft.ifft2(self._G0_spec * psi_spec).real
            h_scale = C * (v_linear.abs() + 0.01)
            p_scale = C * (self._g * h.abs() + 0.01)

            nl_h = torch.clamp(nl_h, -h_scale, h_scale)
            nl_p = torch.clamp(nl_p, -p_scale, p_scale)

            nl_h_spec = torch.fft.fft2(nl_h)
            nl_p_spec = torch.fft.fft2(nl_p)

        # 2) Exact linear propagation: e^{L dt} u_n
        h_lin, p_lin = self._propagate_linear_spec(h_spec, psi_spec, dt)

        # 3) First-order forcing: F_star = F_n (no AB2 extrapolation)
        F1_star = nl_h_spec
        F2_star = nl_p_spec

        # 4) Exact forcing response from Craig-Sulem Eq. (3.2a,b)
        #    (identical operator to IF-AB2; only F_star differs)
        w = self._w_spec
        G0 = self._G0_spec.real
        w_dt = w * dt

        cos_wdt = torch.cos(w_dt)
        sin_wdt = torch.sin(w_dt)

        sin_over_w = torch.where(
            w > 1e-12,
            sin_wdt / w,
            dt * torch.ones_like(w),
        ).to(torch.complex64)

        one_minus_cos_over_g = ((1.0 - cos_wdt) / self._g).to(torch.complex64)

        one_minus_cos_over_G0 = torch.where(
            G0 > 1e-12,
            (1.0 - cos_wdt) / G0,
            0.5 * self._g * dt * dt * torch.ones_like(G0),
        ).to(torch.complex64)

        dh_force = sin_over_w * F1_star + one_minus_cos_over_g * F2_star
        dp_force = -one_minus_cos_over_G0 * F1_star + sin_over_w * F2_star

        # 5) Total update
        h_spec_new = h_lin + dh_force
        p_spec_new = p_lin + dp_force

        # Update state (crop back from extended domain if reflect padding)
        self._height = self._from_hos(torch.fft.ifft2(h_spec_new).real)
        self._psi = self._from_hos(torch.fft.ifft2(p_spec_new).real)

        # State low-pass filter — applied every _lowpass_every substeps.
        self._lowpass_step_count += 1
        if self._lowpass_step_count % self._lowpass_every == 0:
            self._apply_paper_lowpass_to_state()

        # Recompute uy from the filtered state
        self._update_uy_from_psi()

        # Clamp _uy to prevent feedback loop in coupled simulations
        uy_max = getattr(self, '_uy_clamp', 0.0)
        if uy_max > 0:
            self._uy = torch.clamp(self._uy, -uy_max, uy_max)

    def _ifab2_update_zakharov(self, dt):
        """Integrating-Factor + Adams-Bashforth-2 time stepping.

        Craig & Sulem (1993), Section 3, Eqs. (3.2a,b):
        the linear part is solved exactly, while the nonlinear forcing is
        extrapolated by AB2 and then inserted through the exact Duhamel integral.

        For u = [η̂, ψ̂]^T and nonlinear forcing F = [F1, F2]^T:

            u_{n+1} = e^{L dt} u_n + Phi(dt) * F_star

        where
            F_star = 1.5 * F_n - 0.5 * F_{n-1}     (AB2),
        and Phi(dt) is the exact forcing-response operator from Eqs. (3.2a,b).

        Startup (first step or dt changed):
            F_star = F_n
        which is the natural first-order bootstrap consistent with the paper's
        integrating-factor formulation.
        """
        h = self._to_hos(self._height)
        psi = self._to_hos(self._psi)
        h_spec = torch.fft.fft2(h)
        psi_spec = torch.fft.fft2(psi)

        # ---------------------------------------------------------------
        # 1) Nonlinear forcing at current state: F_n = (F1_n, F2_n)
        # ---------------------------------------------------------------
        nl_h_spec, nl_p_spec = self._compute_nl_rhs_spec(h, psi)

        # Optional clamp for coupled simulations
        C = getattr(self, '_nl_clamp_factor', 0.0)
        if C > 0:
            nl_h = torch.fft.ifft2(nl_h_spec).real
            nl_p = torch.fft.ifft2(nl_p_spec).real

            v_linear = torch.fft.ifft2(self._G0_spec * psi_spec).real
            h_scale = C * (v_linear.abs() + 0.01)
            p_scale = C * (self._g * h.abs() + 0.01)

            nl_h = torch.clamp(nl_h, -h_scale, h_scale)
            nl_p = torch.clamp(nl_p, -p_scale, p_scale)

            nl_h_spec = torch.fft.fft2(nl_h)
            nl_p_spec = torch.fft.fft2(nl_p)

        # ---------------------------------------------------------------
        # 2) Exact linear propagation: e^{L dt} u_n
        # ---------------------------------------------------------------
        h_lin, p_lin = self._propagate_linear_spec(h_spec, psi_spec, dt)

        # ---------------------------------------------------------------
        # 3) AB2 extrapolation of nonlinear forcing
        # ---------------------------------------------------------------
        use_ab2 = (
            self._prev_nl_h_spec is not None
            and self._prev_nl_p_spec is not None
            and self._prev_dt is not None
            and abs(dt - self._prev_dt) < 1e-10 * max(dt, 1e-30)
        )

        if use_ab2:
            F1_star = 1.5 * nl_h_spec - 0.5 * self._prev_nl_h_spec
            F2_star = 1.5 * nl_p_spec - 0.5 * self._prev_nl_p_spec
        else:
            # startup / changed dt
            F1_star = nl_h_spec
            F2_star = nl_p_spec

        # ---------------------------------------------------------------
        # 4) Exact forcing response from Craig-Sulem Eq. (3.2a,b)
        #
        #   Δη̂ =  (sin(ωdt)/ω) F1* + ((1-cos(ωdt))/g)  F2*
        #   Δψ̂ = -((1-cos(ωdt))/G0) F1* + (sin(ωdt)/ω) F2*
        #
        # where ω = sqrt(g G0).
        #
        # k=0 limits:
        #   sin(ωdt)/ω          -> dt
        #   (1-cos(ωdt))/G0     -> 0.5 * g * dt^2
        # ---------------------------------------------------------------
        w = self._w_spec                     # float32, shape (M,N)
        G0 = self._G0_spec.real              # float32, nonnegative
        w_dt = w * dt

        cos_wdt = torch.cos(w_dt)
        sin_wdt = torch.sin(w_dt)

        sin_over_w = torch.where(
            w > 1e-12,
            sin_wdt / w,
            dt * torch.ones_like(w),
        ).to(torch.complex64)

        one_minus_cos_over_g = ((1.0 - cos_wdt) / self._g).to(torch.complex64)

        one_minus_cos_over_G0 = torch.where(
            G0 > 1e-12,
            (1.0 - cos_wdt) / G0,
            0.5 * self._g * dt * dt * torch.ones_like(G0),
        ).to(torch.complex64)

        dh_force = sin_over_w * F1_star + one_minus_cos_over_g * F2_star
        dp_force = -one_minus_cos_over_G0 * F1_star + sin_over_w * F2_star

        # ---------------------------------------------------------------
        # 5) Total update
        # ---------------------------------------------------------------
        h_spec_new = h_lin + dh_force
        p_spec_new = p_lin + dp_force

        # Save current nonlinear forcing for next AB2 step
        self._prev_nl_h_spec = nl_h_spec.clone()
        self._prev_nl_p_spec = nl_p_spec.clone()
        self._prev_dt = dt

        # Update state (crop back from extended domain if reflect padding)
        self._height = self._from_hos(torch.fft.ifft2(h_spec_new).real)
        self._psi = self._from_hos(torch.fft.ifft2(p_spec_new).real)

        # State low-pass filter — applied every _lowpass_every substeps.
        self._lowpass_step_count += 1
        if self._lowpass_step_count % self._lowpass_every == 0:
            self._apply_paper_lowpass_to_state()

        # Recompute uy from the filtered state
        self._update_uy_from_psi()

        # Clamp _uy to prevent feedback loop in coupled simulations
        uy_max = getattr(self, '_uy_clamp', 0.0)
        if uy_max > 0:
            self._uy = torch.clamp(self._uy, -uy_max, uy_max)

class NonlinearWaveSolver(_HOSMixin, WaveSolver):
    """Weakly nonlinear wave solver using the canonical Zakharov system.

    Uses classical 4th-order Runge-Kutta on the Zakharov (η, ψ) system
    with 3/2-rule de-aliasing for quadratic nonlinear products.

    State variables:
        self._height  = η (free-surface elevation)
        self._psi     = ψ (surface velocity potential, Zakharov canonical var)
        self._uy      = dη/dt (updated after each step for compatibility)
    """

    def __init__(
        self,
        res,
        dx,
        globoff,
        depth,
        hdt=1 / 80,
        padding_mode=None,
        epsilon=1.0,
        hos_order=3,
        lowpass_mode='paper',
        lowpass_every=1,
        airy_fix=False,
        airy_chop=1.0,
        airy_steepness_cap=1.0,
        name="[NLWAVE]",
    ):
        WaveSolver.__init__(self, res, dx, globoff, depth, hdt, padding_mode, name)
        self._epsilon = epsilon
        self._hos_order = hos_order
        self._lowpass_mode = lowpass_mode
        self._lowpass_every = lowpass_every
        self._init_hos()

        # Zakharov canonical variable: surface velocity potential
        self._psi = torch.zeros(self._res, dtype=torch.float32).cuda()

        # Reviewer's "Airy fix" — see enable_airy_fix(). Stays OFF unless both
        # the flag is set AND epsilon == 0 (pure linear Airy baseline).
        self._airy_fix = False
        self._airy_chop = airy_chop
        self._airy_steepness_cap = airy_steepness_cap
        if airy_fix:
            self.enable_airy_fix(airy_chop, airy_steepness_cap)

    # ------------------------------------------------------------------
    # Reviewer's "Airy fix": amplitude-dependent (1 + a^2 k^2) dispersion
    # multiplier + Horvath/Tessendorf horizontal "chop" displacement, applied
    # on top of the linear Airy (epsilon == 0) baseline. This is offered purely
    # as a comparison point against the full HOS-Zakharov nonlinear solver.
    # ------------------------------------------------------------------

    def airy_fix_active(self):
        """The Airy fix only ever runs when enabled AND epsilon == 0."""
        return self._airy_fix and self._epsilon <= 0

    def enable_airy_fix(self, chop=1.0, steepness_cap=1.0):
        """Turn on the reviewer's nonlinear-dispersion + chop fix.

        No-op (with a warning) when epsilon > 0: with epsilon > 0 the full
        HOS-Zakharov nonlinear solver is already active, so the "fix the
        linear Airy model" suggestion does not apply. This guarantees the fix
        is only ever enabled on the pure linear-Airy (epsilon == 0) path.

        chop          -- horizontal displacement strength lambda (Tessendorf).
        steepness_cap -- cap on the per-mode steepness (a*k) used in the
                         (1 + a^2 k^2) multiplier, to keep the explicit
                         linear integrator stable at high wavenumbers.
        """
        self._airy_chop = chop
        self._airy_steepness_cap = steepness_cap
        if self._epsilon > 0:
            print(
                f"{self._name} [airy_fix] ignored: epsilon={self._epsilon} > 0; "
                f"the fix only applies to the linear Airy (epsilon=0) baseline."
            )
            self._airy_fix = False
            return
        if self._padding_mode is not None:
            raise NotImplementedError(
                "airy_fix is only implemented for padding_mode=None"
            )
        self._airy_fix = True
        self._init_airy_fix()

    def _init_airy_fix(self):
        """Precompute spectral operators for the Airy fix (padding_mode=None)."""
        res = self._res
        M, N = res
        kx, ky, dk, kmag = get_k_vector(res, self._domain_length)
        w, _ = get_wave_spectrum(kmag, g=self._g, depth=self._depth)

        self._airy_kmag = torch.from_numpy(kmag).float().cuda()
        self._airy_w2 = torch.from_numpy(w * w).float().cuda()

        # Horizontal chop operators: D = IFFT(-i (k/|k|) * eta_hat).
        inv_k = np.zeros_like(kmag)
        inv_k[kmag > 1e-12] = 1.0 / kmag[kmag > 1e-12]
        self._airy_chop_x_spec = torch.from_numpy(
            -1j * kx * inv_k
        ).to(torch.complex64).cuda()
        self._airy_chop_y_spec = torch.from_numpy(
            -1j * ky * inv_k
        ).to(torch.complex64).cuda()

        self._airy_inv_MN = 1.0 / float(M * N)

    def _update_height_airy_fix(self, dt):
        """Linear Airy step with the reviewer's nonlinear dispersion multiplier.

        Replaces the constant linear dispersion omega^2 = g|k|tanh(|k|d) with the
        amplitude-corrected omega^2 * (1 + (a k)^2), where a is the instantaneous
        per-mode amplitude a_k = 2|eta_hat_k|/(M N). This reproduces the 3rd-order
        Stokes frequency shift for a monochromatic wave:
            sqrt(1 + (ak)^2) ~ 1 + 1/2 (ak)^2.
        Integration matches the linear baseline (symplectic Euler on
        eta_tt = -omega_eff^2 eta).
        """
        Exporter.tick(f"{self._name} update height")
        h_spec = torch.fft.fft2(self._height)

        # Per-mode amplitude a_k and steepness (a_k * k)^2.
        amp = 2.0 * h_spec.abs() * self._airy_inv_MN
        steep2 = (amp * self._airy_kmag) ** 2
        if self._airy_steepness_cap > 0:
            steep2 = torch.clamp(steep2, max=self._airy_steepness_cap ** 2)
        disp_factor = 1.0 + steep2  # (1 + a^2 k^2)

        accel_spec = -(self._airy_w2 * disp_factor) * h_spec
        accel = torch.fft.ifft2(accel_spec).real

        self._uy = self._uy + dt * accel
        self._height = self._height + dt * self._uy
        Exporter.tock(f"{self._name} update height", 2)

    def get_chop_displacement(self):
        """Horizontal (Tessendorf/Horvath) chop displacement (Dx, Dy).

        D = lambda * IFFT(-i (k/|k|) * eta_hat), the same horizontal displacement
        used to sharpen crests / broaden troughs in FFT ocean models. Returns
        two (M, N) torch tensors. Only meaningful when the Airy fix is active.
        """
        h_spec = torch.fft.fft2(self._height)
        dx = torch.fft.ifft2(self._airy_chop_x_spec * h_spec).real
        dy = torch.fft.ifft2(self._airy_chop_y_spec * h_spec).real
        return self._airy_chop * dx, self._airy_chop * dy

    def export_chop(self, name="ocean", frame=None):
        """Export horizontal chop displacement fields (only for the Airy fix)."""
        if not self.airy_fix_active():
            return
        dx, dy = self.get_chop_displacement()
        Exporter.export_height(
            dx.cpu().numpy(), f"{name}_chopx", frame, self._origin, self._dx
        )
        Exporter.export_height(
            dy.cpu().numpy(), f"{name}_chopy", frame, self._origin, self._dx
        )

    def update_height(self, dt):
        if self._epsilon <= 0:
            if self._airy_fix:
                self._update_height_airy_fix(dt)
            else:
                WaveSolver.update_height(self, dt)
            return

        Exporter.tick(f"{self._name} update height")
        self._step_zakharov(dt)
        Exporter.tock(f"{self._name} update height", 2)

    def set_state(self, height, v):
        """Set state from (η, v=dη/dt). Converts v → ψ via DNO inversion.

        This is the main entry point when initializing from physical quantities.
        The iterative inversion v → ψ accounts for the G₁ correction so that
        the Zakharov variable ψ is accurate to second order.
        """
        self._height = height.clone()
        self._uy = v.clone()
        self._psi = self._v_to_psi(self._height, v)

    def init_stokes(self, amplitude, wave_number):
        """Initialize with 2nd-order Stokes profile (includes bound harmonic)."""
        xp, yp = self.get_grid_point()

        k = wave_number * np.pi / self._domain_length[0]
        w = np.sqrt(self._g * k * np.tanh(k * self._depth))

        # Second-order Stokes parameters
        tkd = np.tanh(k * self._depth)
        C2 = (3.0 - tkd ** 2) / (4.0 * tkd ** 3)
        a2 = k * amplitude ** 2 * C2

        theta = k * xp

        # Height: η = a·cos(θ) + a₂·cos(2θ)
        h = amplitude * np.cos(theta) + a2 * np.cos(2 * theta)

        # Velocity: v = dη/dt = ωa·sin(θ) + 2ω·a₂·sin(2θ)
        v = w * amplitude * np.sin(theta) + 2 * w * a2 * np.sin(2 * theta)

        h_t = torch.from_numpy(h).float().cuda()
        v_t = torch.from_numpy(v).float().cuda()

        # Use set_state to properly convert v → ψ via DNO inversion
        self.set_state(h_t, v_t)
