"""Data-driven initialization for the analytic MCMC fit, so a blind fit needs no hand-supplied
``--init``.  Ported (leanly) from the deployed reference ``../timing/gsn069_timing_mcmc.py``:

  1. period_scan  -- P is sharply determined by phase connection across the gaps; a 1-D scan over
                     the P prior (profiling out t0 and the integer cycle numbers) finds it.
  2. find_map     -- a bounded least-squares MAP for the 9 params at the scan's fixed cycles,
                     optionally multi-started over the nodal period N_nod (the one badly-aliased
                     direction for gappy data; set n_nod_pts=1 for a single start).
  3. laplace_cov  -- the Gauss-Newton (J^T J)^-1 covariance at the MAP.  Seeding walkers from
                     N(MAP, cov) aligns the ensemble with the thin-P / broad-shape ridge, which is
                     what lets the affine-invariant sampler accept (fixes the pathological ~0.1%
                     acceptance seen with an isotropic prior-range ball).

All functions take/return the SAMPLING vector (beta, incl in DEGREES); `to_model_theta` converts to
the model's radians internally.
"""
import numpy as np

from .analytic import oc_of_n, assign_cycles, to_model_theta, spin, TWO_PI


def rms_at_P(t_obs, P, shape, full=True, niter=8):
    """rms timing residual [s] at trial period P, profiling out t0 and the cycle assignment.

    ``shape`` = (e, N_aps, omega0, beta[rad], incl[rad], N_nod, psi0).  full=False -> linear ephemeris.
    """
    n = np.rint((t_obs - t_obs[0]) / P)
    for _ in range(niter):
        oc = oc_of_n(n, P, *shape)[0] if full else np.zeros_like(n)
        t0 = np.median(t_obs - P * n - oc)
        n = np.rint((t_obs - t0 - oc) / P)
    oc = oc_of_n(n, P, *shape)[0] if full else np.zeros_like(n)
    t0 = np.median(t_obs - P * n - oc)
    resid = t_obs - (t0 + P * n + oc)
    return float(np.sqrt(np.mean(resid ** 2))), t0, n


def period_scan(t_obs, P_lo, P_hi, shape, npts=8000):
    """Scan P over [P_lo, P_hi] at a fixed shape guess; return (Pbest, t0_best, cycles)."""
    grid = np.linspace(P_lo, P_hi, npts)
    rms = np.array([rms_at_P(t_obs, P, shape, True)[0] for P in grid])
    Pbest = float(grid[int(np.argmin(rms))])
    _, t0_best, n_best = rms_at_P(t_obs, Pbest, shape, True)
    return Pbest, float(t0_best), n_best


def _resid_fn(t_obs, t_err, n_fixed, chi_bounds=None, penalty=200.0):
    """Weighted timing residuals.  If ``chi_bounds`` (lo, hi) is given, append a steep pseudo-residual
    for weak-field spin chi(N_aps, N_nod) outside the bounds, so the MAP search lands in the ALLOWED
    (e.g. sub-Kerr) region instead of seeding walkers where the MCMC's chi cut would reject them.  The
    penalty is flat below the boundary, so an interior MAP (chi well inside the bound) is unaffected."""
    def resid(th):
        tm = to_model_theta(th)                       # (t0,P,e,N_aps,om0,beta[rad],incl[rad],N_nod,psi0)
        oc = oc_of_n(n_fixed, *tm[1:])[0]
        r = (t_obs - (tm[0] + n_fixed * tm[1] + oc)) / t_err
        if chi_bounds is not None:
            c = float(spin(th[3], th[7]))             # N_aps=th[3], N_nod=th[7]
            viol = max(0.0, c - chi_bounds[1]) + max(0.0, chi_bounds[0] - c)
            r = np.append(r, penalty * viol)
        return r
    return resid


def find_map(t_obs, t_err, lo, hi, n_fixed, P0, t0_0, seed=42, n_nod_pts=12, starts=3, chi_bounds=None):
    """Bounded least-squares MAP at FIXED cycles.  If n_nod_pts>1, multi-start over a log grid of the
    nodal period N_nod (the aliased direction); otherwise a single start.  ``chi_bounds`` restricts
    the MAP to the allowed spin region (see _resid_fn).  Returns the best 9-vector.
    """
    from scipy.optimize import least_squares
    rng = np.random.default_rng(seed)
    resid = _resid_fn(t_obs, t_err, n_fixed, chi_bounds)
    N_lo, N_hi = max(lo[7], 25.0), min(hi[7], 20000.0)
    nodes = np.geomspace(N_lo, N_hi, n_nod_pts) if n_nod_pts > 1 else [np.sqrt(N_lo * N_hi)]
    best = (np.inf, None)
    for Nn in nodes:
        for _ in range(starts):
            x0 = np.array([t0_0, P0,
                           rng.uniform(0.05, 0.6),                          # e
                           np.clip(Nn / 11.0, lo[3] + 1e-3, hi[3] - 1e-3),  # N_aps ~ N_nod/(R-1), R~12
                           rng.uniform(0.0, TWO_PI),                        # omega0
                           rng.uniform(10.0, 70.0),                         # beta [deg]
                           rng.uniform(30.0, 150.0),                        # incl [deg]
                           Nn, rng.uniform(0.0, TWO_PI)])                   # N_nod, psi0
            x0 = np.clip(x0, lo + 1e-6, hi - 1e-6)
            try:
                s = least_squares(resid, x0, bounds=(lo, hi), max_nfev=2000)
                c = float(np.sum(s.fun ** 2))
                if c < best[0]:
                    best = (c, s.x)
            except Exception:
                pass
    return best[1]


def laplace_cov(theta_map, t_obs, t_err, lo, hi, n_fixed, chi_bounds=None):
    """Polish the MAP at fixed cycles; return (cov, sigma, x_polished) with cov = (J^T J)^-1 of the
    weighted residuals, floored/capped to [1e-5, 0.25]*prior-width while keeping the correlations."""
    from scipy.optimize import least_squares
    resid = _resid_fn(t_obs, t_err, n_fixed, chi_bounds)
    x0 = np.clip(np.asarray(theta_map, float), lo + 1e-9, hi - 1e-9)
    width = hi - lo
    cov, x_pol = np.diag((0.05 * width) ** 2), x0
    try:
        s = least_squares(resid, x0, bounds=(lo, hi), method="trf", x_scale="jac", max_nfev=5000)
        x_pol = s.x
        c = np.linalg.pinv(s.jac.T @ s.jac)
        c = 0.5 * (c + c.T)
        if np.all(np.isfinite(c)):
            cov = c
    except Exception:
        pass
    d = np.sqrt(np.clip(np.diag(cov), 1e-30, None))
    scale = np.clip(d, 1e-5 * width, 0.25 * width) / d
    cov = cov * np.outer(scale, scale) + np.diag((1e-6 * width) ** 2)   # keep correlations; ridge for PD
    return cov, np.sqrt(np.diag(cov)), x_pol


def auto_seed(t_obs, t_err, lo, hi, P_lo, P_hi, scan_pts=8000, n_nod_pts=12, starts=3, seed=42, chi_bounds=None):
    """Full data-driven seed: generic shape guess -> period scan -> (multi-start) MAP with the cycle
    assignment iterated to self-consistency -> Laplace covariance.  ``lo``/``hi`` are the 9 core
    bounds; ``chi_bounds`` (if set) keeps the MAP in the allowed spin region so walkers seed where the
    MCMC's chi cut accepts them.  Returns (theta_map[9], cov[9,9], sigma[9], n_fixed, Pbest)."""
    P_mid = 0.5 * (P_lo + P_hi)
    ncyc = (t_obs[-1] - t_obs[0]) / P_mid
    # measured errors can be tiny/uneven; a small floor (0.5% of P) keeps the seed from being pinned
    # by the most precise points (the systematic is fit in the MCMC proper).
    t_err_seed = np.sqrt(np.asarray(t_err, float) ** 2 + (0.005 * P_mid) ** 2)
    N_nod_g = float(np.clip(0.7 * ncyc, lo[7] + 1.0, hi[7] - 1.0))
    N_aps_g = float(np.clip(N_nod_g / 11.0, lo[3] + 1e-3, hi[3] - 1e-3))
    shape_g = (0.2, N_aps_g, 0.0, np.radians(45.0), np.radians(80.0), N_nod_g, 0.0)  # generic, source-agnostic

    Pbest, t0_best, n_scan = period_scan(t_obs, P_lo, P_hi, shape_g, scan_pts)
    n_fixed = n_scan.astype(float)
    theta_map = None
    for it in range(3):                      # iterate cycle assignment to self-consistency
        theta_map = find_map(t_obs, t_err_seed, lo, hi, n_fixed, Pbest, t0_best, seed + it,
                             n_nod_pts, starts, chi_bounds)
        if theta_map is None:
            raise RuntimeError("MAP search failed to find any finite solution")
        n_new = assign_cycles(t_obs, to_model_theta(theta_map))
        if np.array_equal(n_new, n_fixed):
            break
        n_fixed = n_new
    cov, sig, x_pol = laplace_cov(theta_map, t_obs, t_err_seed, lo, hi, n_fixed, chi_bounds)
    return x_pol, cov, sig, n_fixed, Pbest
