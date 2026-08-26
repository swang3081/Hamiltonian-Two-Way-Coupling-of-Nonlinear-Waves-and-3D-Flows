import warp as wp
import torch
import numpy as np

from sim.couple_solver import WaveCoupleSolver, interp_field_to_wave_kernel
from sim.nonlinear_wave_solver import _HOSMixin
from sim.spectrum import get_k_vector
from expio import Exporter


class NonlinearWaveCoupleSolver(_HOSMixin, WaveCoupleSolver):
    """Weakly nonlinear coupled wave solver using HOS-Ocean framework.

    Inherits all coupling logic (blend_height, blend_vel, smooth, etc.)
    from WaveCoupleSolver. The HOS-Ocean mixin provides the nonlinear
    time-stepping with adaptive RK5(4); coupling code only touches
    _height and _uy which are updated in-place.
    """

    def __init__(
        self,
        res,
        dx,
        globoff,
        depth,
        sample_depth=1,
        res_depth=16,
        hdt=1 / 80,
        padding_mode=None,
        height_coef=0.95,
        vel_coef=0.95,
        h_smooth_iter=16,
        v_smooth_iter=16,
        hps_coef=0.5,
        vps_coef=0.5,
        gs_smooth=False,
        cosine_bld=False,
        epsilon=1.0,
        hos_order=2,
        lowpass_mode='paper',
        lowpass_every=1,
        name="[NLWAVE]",
    ):
        WaveCoupleSolver.__init__(
            self,
            res,
            dx,
            globoff,
            depth,
            sample_depth,
            res_depth,
            hdt,
            padding_mode,
            height_coef,
            vel_coef,
            h_smooth_iter,
            v_smooth_iter,
            hps_coef,
            vps_coef,
            gs_smooth,
            cosine_bld,
            name,
        )

        self._epsilon = epsilon
        self._hos_order = hos_order
        self._lowpass_mode = lowpass_mode
        self._lowpass_every = lowpass_every
        self._init_hos()

        # Zakharov canonical variable: surface velocity potential
        self._psi = torch.zeros(self._res, dtype=torch.float32).cuda()

    def _init_hos(self):
        """Extend parent _init_hos to build a tighter coupling filter."""
        super()._init_hos()
        # Build a tighter spectral filter for coupled simulations
        # on the HOS working grid (_hos_res).
        M, N = self._res
        kx, ky, _, _ = get_k_vector(self._hos_res, self._hos_domain_length)
        kx_abs = np.abs(kx)
        ky_abs = np.abs(ky)
        # Nyquist based on original physical resolution
        kx_nyq = np.pi * M / self._domain_length[0]
        ky_nyq = np.pi * N / self._domain_length[1]
        kx_cut = 0.5 * kx_nyq
        ky_cut = 0.5 * ky_nyq
        taper_x = np.exp(-((kx_abs / kx_cut) ** 8))
        taper_y = np.exp(-((ky_abs / ky_cut) ** 8))
        couple_filter = taper_x * taper_y
        couple_filter[0, 0] = 1.0
        self._couple_filter = torch.from_numpy(couple_filter).to(torch.complex64).cuda()

        # Precompute finite-depth transfer kernels C_i(k), S_i(k) used by the
        # NL 2D->3D velocity reconstruction in update_vel_horizontal below.
        self._build_depth_kernels()

    def _build_depth_kernels(self):
        """Precompute finite-depth potential-flow kernels per depth layer.

        For a velocity potential Φ harmonic on (x, z) × y ∈ [-d, 0] with
        zero-flux at y = -d, any Fourier mode decays as
            Φ̂(y, k) = Φ̂|₀ · cosh(|k|(y + d)) / cosh(|k|d)
        so the horizontal "continuation factor" and the vertical-derivative
        factor at depth y = -y_i (y_i ≥ 0) are
            C_i(k) = cosh(|k|(d − y_i)) / cosh(|k|d)
            S_i(k) = |k| · sinh(|k|(d − y_i)) / cosh(|k|d)
        At y_i = 0: C_0 = 1, S_0 = |k| tanh(|k|d) = G₀  (linear DNO).
        At y_i = d: C_d = 1/cosh(|k|d), S_d = 0          (bottom no-flux).

        Implemented via the stable exp(−…) form to avoid float32 overflow
        when |k|·d is large (e.g. high-k modes in shallow water).

        Uses HOS working grid so kernels match the spectral operators.
        """
        # Recompute kmag on HOS grid (may be extended for reflect padding)
        _, _, _, kmag_np = get_k_vector(self._hos_res, self._hos_domain_length)
        kmag = torch.from_numpy(kmag_np).float().cuda()
        d = float(self._depth)
        kd = kmag * d
        exp_m2kd = torch.exp(-2.0 * kd)
        denom = 1.0 + exp_m2kd

        C_list = []
        S_list = []
        for i in range(self._res_depth):
            y_i = float(i) * float(self._dx_depth)
            # Clamp to [0, d] — layers below the sea bed are unphysical, so
            # evaluate them as if sitting exactly on the bed (v = 0 there).
            y_eff = min(max(y_i, 0.0), d)
            kyi = kmag * y_eff
            k_2d_mi = kmag * (2.0 * d - y_eff)
            e_kyi = torch.exp(-kyi)
            e_k2dmi = torch.exp(-k_2d_mi)

            C_i = (e_kyi + e_k2dmi) / denom
            S_i = kmag * (e_kyi - e_k2dmi) / denom
            # DC mode: |k|=0 → C = 1, S = 0 (no horizontal or vertical flow
            # associated with the uniform mode). The exp form above is
            # well-defined at k=0 (gives 1, 0), but be explicit for safety.
            C_i[0, 0] = 1.0
            S_i[0, 0] = 0.0

            C_list.append(C_i.to(torch.complex64))
            S_list.append(S_i.to(torch.complex64))

        self._C_depth_kernels = C_list
        self._S_depth_kernels = S_list

        # Precompute |k|² for Helmholtz projection (on HOS grid)
        kx_np, ky_np, _, _ = get_k_vector(self._hos_res, self._hos_domain_length)
        kmag_sq = kx_np ** 2 + ky_np ** 2
        kmag_sq[0, 0] = 1.0  # avoid /0; DC mode set to 0 after projection
        self._kmag_sq_spec = torch.from_numpy(kmag_sq).to(torch.complex64).cuda()

        # Debug counter for sign validation
        self._helmholtz_debug_count = 0

    def init_spectrum(self, *args, **kwargs):
        """Initialize η, v from a directional wave spectrum, then sync ψ.

        Base WaveSolver.init_spectrum only sets (η, v=dη/dt). The Zakharov
        integrator evolves (η, ψ), so leaving ψ=0 after spectrum init yields
        a phase-inconsistent state (surface at rest, not a traveling wave).
        Invert v → ψ via DNO so the spectrum propagates correctly.
        """
        super().init_spectrum(*args, **kwargs)
        self._sync_psi()

    def _extract_psi_from_surface_vel(self, fluid):
        """Extract ψ_target from 3D fluid surface velocities via Helmholtz projection.

        Given horizontal velocities (ux, uz) at the free surface from the 3D NS
        solver, the irrotational part satisfies ∇_H ψ = (ux, uz), i.e.
            ikx · ψ̂ = ûx,   iky · ψ̂ = ûz
        Least-squares spectral inversion:
            ψ̂ = (conj(ikx)·ûx + conj(iky)·ûz) / |k|²
              = (-ikx·ûx - iky·ûz) / |k|²

        This naturally strips vortical (divergence-free) contamination from the
        3D NS velocity field, giving a clean velocity potential for the HOS solver.
        """
        M, N = self._res

        # Allocate wave-grid buffers if needed
        if not hasattr(self, '_wave_hux'):
            self._wave_hux = torch.zeros((M, N), dtype=torch.float32).cuda()
            self._wave_huz = torch.zeros((M, N), dtype=torch.float32).cuda()

        # Interpolate fluid surface velocities onto wave grid
        fluid_globoff_xz = wp.vec2f(float(fluid._globoff[0]),
                                     float(fluid._globoff[2]))
        wave_globoff = wp.vec2f(float(self._globoff[0]),
                                float(self._globoff[1]))

        wp.launch(
            kernel=interp_field_to_wave_kernel,
            dim=(M, N),
            inputs=[
                fluid._hux,
                wp.from_torch(self._wave_hux),
                fluid_globoff_xz,
                float(fluid._dx),
                wave_globoff,
                float(self._dx),
            ],
        )
        wp.launch(
            kernel=interp_field_to_wave_kernel,
            dim=(M, N),
            inputs=[
                fluid._huz,
                wp.from_torch(self._wave_huz),
                fluid_globoff_xz,
                float(fluid._dx),
                wave_globoff,
                float(self._dx),
            ],
        )

        # Helmholtz projection in spectral space (on HOS grid)
        ux_spec = torch.fft.fft2(self._to_hos(self._wave_hux))
        uz_spec = torch.fft.fft2(self._to_hos(self._wave_huz))

        # ψ̂ = (-ikx·ûx - iky·ûz) / |k|²  (conjugate projection)
        psi_spec = -(self._ikx_spec * ux_spec + self._iky_spec * uz_spec) / self._kmag_sq_spec
        psi_spec[0, 0] = 0.0  # zero mean

        self._relax_target_psi = self._from_hos(torch.fft.ifft2(psi_spec).real)

        # --- Debug: compare with old _v_to_psi approach (first 5 calls) ---
        if self._helmholtz_debug_count < 5:
            self._helmholtz_debug_count += 1
            # Compute old-style ψ from consecutive η for comparison
            if hasattr(self, '_prev_relax_target_h_dbg'):
                dt_v = 1.0 / 30.0  # approximate frame dt
                relax_v = (self._relax_target_h - self._prev_relax_target_h_dbg) / max(dt_v, 1e-6)
                psi_old = self._v_to_psi(self._relax_target_h, relax_v)
                psi_new = self._relax_target_psi

                print(f"  [HELMHOLTZ DEBUG #{self._helmholtz_debug_count}]")
                print(f"    psi_helmholtz: min={psi_new.min().item():.4e} max={psi_new.max().item():.4e} "
                      f"L2={psi_new.norm().item():.4e}")
                print(f"    psi_v_to_psi:  min={psi_old.min().item():.4e} max={psi_old.max().item():.4e} "
                      f"L2={psi_old.norm().item():.4e}")
                diff = (psi_new - psi_old).norm().item()
                print(f"    diff L2={diff:.4e}")
            self._prev_relax_target_h_dbg = self._relax_target_h.clone()

    def update_vel_horizontal(self):
        """NL-consistent 2D→3D velocity reconstruction (overrides linear path).

        The linear parent formula assumes Airy theory:
            v̂_surface → ĥorizontal velocity via (i·k_x/|k|) then deep-water
            depth decay exp(−|k|·d).
        That is (a) only valid at leading linear order and (b) deep-water.
        With the Zakharov/HOS solver, (η, ψ) are the canonical variables,
        and the bulk velocity potential Φ should be reconstructed from ψ
        via the Craig-Sulem Taylor expansion about y = 0:

            Φ⁽⁰⁾|₀ = ψ
            Φ⁽¹⁾|₀ = −η · G₀ψ                         (first-order correction)
            Φ⁽²⁾|₀ = −η · G₀(Φ⁽¹⁾|₀) − ½ η² · B₀ψ       (second-order)
            …

        We truncate at first order here (Φ⁽⁰⁾ + ε·Φ⁽¹⁾). Φ⁽²⁾ involves
        B₀ = |k|² which amplifies forced-boundary noise from blending/
        relaxation and destabilises the fluid pressure solve — the same
        reason `_update_uy_from_psi` drops G₂ for the coupling BC.

        Each Φ⁽ⁿ⁾|₀ is extended downward harmonically using finite-depth
        kernels C_i, S_i (built in `_build_depth_kernels`), so the velocity
        components at each depth layer y = −y_i are

            û_i = i·k_x · C_i · Φ̂|₀
            ŵ_i = i·k_z · C_i · Φ̂|₀        (2D y-axis ≡ world z)
            v̂_i =         S_i · Φ̂|₀

        Linear deep-water limit: ε=0 and |k|·d→∞ give
            C_i → e^{−|k|y_i}, S_i → |k|·e^{−|k|y_i}
        which reproduces the parent formula up to v̂ = |k|·ψ̂ = G₀ψ̂ at
        y=0 (i.e. the linearised surface vertical velocity).

        When padding_mode is set, fields are even-extended before FFT
        and velocities are cropped back, so the reconstruction respects
        reflect boundary conditions.
        """
        Exporter.tick(f"{self._name} update vel (NL)")

        epsilon = self._epsilon

        h_spec = torch.fft.fft2(self._to_hos(self._height))
        psi_spec = torch.fft.fft2(self._to_hos(self._psi))

        # --- Craig-Sulem boundary value Φ̂|₀ = Φ⁽⁰⁾|₀ + ε·Φ⁽¹⁾|₀ ---
        Phi_spec = psi_spec.clone()          # Φ⁽⁰⁾|₀ = ψ

        if epsilon > 0:
            # Phi^(1)|_0 = -eta * G0*psi  (dealiased via 3/2 rule)
            v_spec = self._G0_spec * psi_spec
            eta_G0psi_spec = self._dealiased_product_spec(h_spec, v_spec)
            Phi_spec = Phi_spec - epsilon * eta_G0psi_spec

        # Keep BC velocities bandlimited to the wave-state spectral support.
        Phi_spec = Phi_spec * self._couple_filter

        # --- Evaluate velocities at every depth layer ---
        # Layer i stores (u, v, w) at Eulerian y = −y_i where y_i = i·Δ.
        # The sampler in sample_uaxis_kernel then interprets layer index as
        # "depth below instantaneous η" (Lagrangian), introducing an O(k·η)
        # offset that is identical to the one the linear parent path has.
        for i in range(self._res_depth):
            C_i = self._C_depth_kernels[i]
            S_i = self._S_depth_kernels[i]

            Phi_i_spec = Phi_spec * C_i               # Φ̂ at y = −y_i
            ux_spec_i = self._ikx_spec * Phi_i_spec   # ∂Φ/∂x (world x)
            uz_spec_i = self._iky_spec * Phi_i_spec   # ∂Φ/∂z (world z)
            uy_spec_i = S_i * Phi_spec                # ∂Φ/∂y

            self._dux[i] = self._from_hos(torch.fft.ifft2(ux_spec_i).real)
            self._duz[i] = self._from_hos(torch.fft.ifft2(uz_spec_i).real)
            self._duy[i] = self._from_hos(torch.fft.ifft2(uy_spec_i).real)

        # Optional safety clamp on the wave→fluid velocity BC. Off by default
        # (cap = 0); set self._vel_bc_clamp > 0 to enable. Hard-bounds each
        # component of the depth-layered velocity field to ±cap, breaking
        # the positive feedback loop where a momentary boundary spike → giant
        # FAB BC → fluid pressure blowup → fluid η spike → wave relaxation
        # target spike → bigger boundary spike on the next substep.
        cap = getattr(self, '_vel_bc_clamp', 0.0)
        if cap > 0:
            self._dux.clamp_(-cap, cap)
            self._duy.clamp_(-cap, cap)
            self._duz.clamp_(-cap, cap)

        Exporter.tock(f"{self._name} update vel (NL)", 2)

    def step(self, dt):
        """Override step to sync ψ once before all wave substeps."""
        if self._epsilon > 0:
            self._sync_psi()
            self._epsilon_eff = self._epsilon
        else:
            self._epsilon_eff = 0.0

        super().step(dt)

    def prepare_relaxation(self, fluid, sigma_max=10.0,
                           transition_only=0, vdt=None, relax_v=False,
                           relax_psi=False):
        """Sample fluid η onto wave grid and build σ(x).

        Call this in substep BEFORE wave.step(dt).

        Args:
            fluid: the FluidCoupleSolver instance
            sigma_max: relaxation strength (1/s). Larger = faster nudging.
            transition_only: if 1, σ is nonzero only in transition band
                (core = 0). Used by hybrid blend+relax mode where legacy
                blend handles the core.
            relax_v: nudge wave._uy toward fluid's d(η)/dt. Mutually
                exclusive with relax_psi (relax_psi takes precedence).
            relax_psi: nudge wave._psi toward a ψ_target obtained via
                Helmholtz projection of the 3D fluid surface velocities
                (ux, uz). v is then re-derived from the relaxed (η, ψ).
        """
        fluid.sample_height_cell(merged_solid=True)
        fluid.smooth_height_padding()
        fluid.smooth_height_laplace()

        self.compute_relax_targets(fluid, sigma_max,
                                   transition_only=transition_only)

        # Simple rule:
        #   σ > 0 (inside box excl. FAB): target_h = fluid η, σ = σ_max
        #   σ == 0 (FAB + outside):       target_h = wave η,  σ = 0
        mask = (self._relax_sigma > 0).float()
        self._relax_target_h = mask * self._relax_target_h + (1.0 - mask) * self._height
        self._relax_sigma = mask * sigma_max
        self._relax_sigma_max = sigma_max

        # Compute target velocity from consecutive fluid η snapshots.
        # Uses the outer-step Δt (frame interval) so 1/dt is small → stable.
        if not hasattr(self, '_prev_relax_target_h'):
            self._prev_relax_target_h = self._relax_target_h.clone()
            self._relax_target_v = self._uy.clone()  # first frame: use wave's own v
        else:
            dt_v = vdt if vdt is not None else 1.0
            self._relax_target_v = (self._relax_target_h - self._prev_relax_target_h) / max(dt_v, 1e-6)
            self._prev_relax_target_h = self._relax_target_h.clone()

        # Optional ψ target via Helmholtz projection of fluid surface (ux, uz).
        # Same mask as η: only nudge inside σ>0 region; outside, target = current ψ.
        if relax_psi:
            # _hux/_huz are zero-init in fluid ctor and not touched by
            # sample_vel_cell (which only computes _huy = dη/dt). Must
            # explicitly sample the 3D MAC velocity at the free surface
            # before Helmholtz projection — otherwise ψ_target = 0.
            fluid.sample_surface_hvel_cell()
            fluid.smooth_surface_hvel_padding()
            fluid.smooth_surface_hvel_laplace()
            self._extract_psi_from_surface_vel(fluid)
            self._relax_target_psi = mask * self._relax_target_psi + (1.0 - mask) * self._psi
        else:
            self._relax_target_psi = None

        # Flags consumed by _apply_implicit_relaxation. Defaults preserve
        # original η-only relaxation (outgoing-wave-friendly). relax_psi
        # takes precedence over relax_v if both are set.
        self._relax_v_enabled = bool(relax_v)
        self._relax_psi_enabled = bool(relax_psi)

    def build_nl_epsilon_field(self, fluid):
        """Build spatial ε(x) field: 0 inside 3D box, 1 outside, smooth transition.

        Suppresses nonlinear terms (G₁, G₂, Bernoulli) inside the box where
        forced features (hull depression) are not free waves. NL terms applied
        to these features inject spurious energy.

        Uses the same blend_bandwidth geometry as σ(x) but inverted:
            σ(x) = 0 outside, ramps up inside   (for relaxation)
            ε(x) = 1 outside, ramps down inside  (for NL suppression)
        So ε(x) = 1 − σ(x)/σ_max when σ_max > 0.
        """
        # Use compute_relax_targets with sigma_max=1 to get normalized mask
        self.compute_relax_targets(fluid, sigma_max=1.0, transition_only=0)
        # _relax_sigma is now 0 outside, 0→1 in transition, 1 in core
        self._nl_epsilon_field = (1.0 - self._relax_sigma).clone()
        # Disable relaxation — set all to None together so
        # compute_relax_targets will reallocate them next time
        self._relax_sigma = None
        self._relax_target_h = None
        self._relax_target_v = None

    def clear_relaxation(self):
        """Disable relaxation."""
        self._relax_sigma = None
        self._relax_target_h = None
        self._relax_target_v = None
        self._relax_target_psi = None
        self._relax_psi_enabled = False

    def _apply_implicit_relaxation(self, dt):
        """Implicit η (and optionally v or ψ) relaxation with ψ consistency.

        Default (relax_v=False, relax_psi=False):
            Only η is pushed toward the fluid target. The wave velocity
            field (dη/dt = _uy) is preserved across the relaxation, so
            outgoing waves pass through the relaxation zone undamped.
            ψ is recomputed to satisfy v = G(η_new)ψ with preserved v.

        With relax_v=True (set via prepare_relaxation):
            Both η and v are relaxed toward their fluid targets with the
            same σ·dt decay. Used for incoming-wave scenarios (e.g. TMA
            spectrum driving the 3D box) where preserving wave's own _uy
            leaves (η, v) inconsistent inside the box — ψ recomputed from
            that mismatched pair yields wrong FAB velocity BC and the
            interior fails to follow the forcing wave.

        With relax_psi=True (takes precedence over relax_v):
            ψ is nudged toward ψ_target obtained via Helmholtz projection
            of the 3D fluid surface velocities (ux, uz). v is then
            re-derived from the relaxed (η, ψ) via the DNO operator. This
            sources the wave with the irrotational part of the fluid's
            surface flow directly, instead of going through dη/dt.
        """
        sigma = getattr(self, '_relax_sigma', None)
        if sigma is None:
            return

        decay = torch.exp(-sigma * dt)

        # Always relax η toward target
        self._height = self._relax_target_h + (self._height - self._relax_target_h) * decay

        relax_psi = getattr(self, '_relax_psi_enabled', False)
        relax_v = getattr(self, '_relax_v_enabled', False)

        if relax_psi and getattr(self, '_relax_target_psi', None) is not None:
            # Nudge ψ toward Helmholtz-derived target, then sync v from (η, ψ)
            self._psi = self._relax_target_psi + (self._psi - self._relax_target_psi) * decay
            self._update_uy_from_psi()
        elif relax_v and self._relax_target_v is not None:
            # Relax v toward fluid's target_v (same σ·dt decay as η)
            self._uy = self._relax_target_v + (self._uy - self._relax_target_v) * decay
            # ψ consistent with the relaxed (η, v) pair
            self._psi = self._v_to_psi(self._height, self._uy)
        else:
            # Original behaviour: preserve v, re-invert ψ for new η
            v_preserved = self._uy.clone()
            self._psi = self._v_to_psi(self._height, v_preserved)
            self._update_uy_from_psi()

    def update_height(self, dt):
        if self._epsilon <= 0:
            # Linear integrator: evolves (η, v) only. We still must apply
            # relaxation (if active) so wave couples to fluid — otherwise
            # --relaxation is a silent no-op for ε=0. Also, _apply_implicit_
            # relaxation re-syncs ψ from the evolved (η, v) so the later
            # update_vel_horizontal sees fresh ψ instead of the init-time
            # value frozen forever by WaveCoupleSolver.update_height.
            WaveCoupleSolver.update_height(self, dt)
            self._apply_implicit_relaxation(dt)
            # Safety net: if caller didn't set up relaxation,
            # _apply_implicit_relaxation returned early and ψ is still
            # stale. Sync from current (η, v) so FAB BC is correct.
            if getattr(self, '_relax_sigma', None) is None:
                self._psi = self._v_to_psi(self._height, self._uy)
            return

        Exporter.tick(f"{self._name} update height")
        self._step_zakharov(dt)
        self._apply_implicit_relaxation(dt)
        Exporter.tock(f"{self._name} update height", 2)
