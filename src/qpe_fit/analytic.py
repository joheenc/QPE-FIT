"""Fast analytic QPE eruption-timing model (Mummery, ``nodal_oc_libration_note.pdf`` S6).

A drop-in alternative to the geodesic :mod:`qpe_fit.trajectory` forward model.  Instead of
integrating a post-Newtonian Kerr orbit and detecting disk crossings, the eruption times are
the closed form

    t_n = t0 + n*P  -  (e*P/pi) * sin(omega_n + chi_n)  -  (P / 2pi) * chi_n
    chi_n   = atan2( sin(beta) cos(psi_n),  cos(beta) sin(i) + sin(beta) cos(i) sin(psi_n) )
    omega_n = omega0 + 2*pi*n / N_aps          (argument-of-pericentre precession)
    psi_n   = psi0   - 2*pi*n / N_nod          (nodal precession)

so a full light curve of eruption times costs one ``atan2`` per eruption (~1e4x cheaper than the
geodesic integration).  The nodal term keeps its exact closed form (arcsin-nonlinear, skewed,
harmonic-rich) and the apsidal term is evaluated at the true crossing anomaly ``omega_n + chi_n``,
so the leading ``f_aps +/- f_nod`` beat is carried.  Dropped (note S5): O(e^2) Kepler harmonics,
the warp-gradient cross term, and the ~10% baseline growth of the nodal amplitude (frozen elements)
-- the last is absorbed by fitting a systematic error term in :mod:`qpe_fit.mcmc`.

Sampling vector (9 parameters):  (t0, P, e, N_aps, omega0, beta, incl, N_nod, psi0)
with ``beta``, ``incl`` in DEGREES (converted to radians by :func:`to_model_theta`), ``N_aps`` and
``N_nod`` the argument-of-pericentre and nodal precession periods in orbits, and ``P`` the mean
eruption recurrence [s] (not the azimuthal orbital period).  The model functions below take the
MODEL vector (angles in radians); the sampler works in the sampling vector and converts.
"""
import numpy as np

TWO_PI = 2.0 * np.pi
T_G = 4.926580927874239e-06     # GM_sun/c^3 [s]  (seconds per solar mass)

# Sampling-vector layout.  beta, incl carried in degrees for readable priors/corner.
PARAM_NAMES = ["t0", "P", "e", "N_aps", "omega0", "beta", "incl", "N_nod", "psi0"]
PARAM_UNITS = {"t0": "s", "P": "s", "e": "", "N_aps": "orb", "omega0": "rad",
               "beta": "deg", "incl": "deg", "N_nod": "orb", "psi0": "rad"}


def to_model_theta(theta):
    """Sampling vector (beta, incl in degrees) -> model vector (beta, incl in radians)."""
    t0, P, e, N_aps, omega0, beta, incl, N_nod, psi0 = theta[:9]
    return (t0, P, e, N_aps, omega0, np.radians(beta), np.radians(incl), N_nod, psi0)


def _chi_on_grid(n_grid, beta, incl, N_nod, psi0):
    """Nodal crossing shift chi_n on a CONTIGUOUS integer grid, unwrapped (angles in radians).

    In libration (sin beta < sin i) atan2 is single-valued in (-pi/2, pi/2) and the unwrap is a
    no-op.  In circulation (sin beta > sin i) the denominator changes sign and chi winds by 2*pi per
    nodal cycle; unwrapping over a contiguous, ordered grid (|d psi| = 2*pi/N_nod << pi) restores the
    continuous branch, and the observed (gappy) cycles are then indexed back out of it (note S3).
    """
    psi = psi0 - TWO_PI * n_grid / N_nod
    num = np.sin(beta) * np.cos(psi)
    den = np.cos(beta) * np.sin(incl) + np.sin(beta) * np.cos(incl) * np.sin(psi)
    return np.unwrap(np.arctan2(num, den))


def oc_of_n(n, P, e, N_aps, omega0, beta, incl, N_nod, psi0):
    """Non-linear O-C part [s] at integer cycle numbers ``n`` (array), and chi_n. Angles in radians.

    Returns ``OC_n = -(P/2pi) chi_n - (e P/pi) sin(omega_n + chi_n)`` so that ``t_n = t0 + n P + OC_n``.
    chi_n is evaluated pointwise in libration (fast, exact); in circulation it is unwrapped on a
    contiguous integer grid and indexed back out.
    """
    n = np.asarray(n, float)
    sb, si = np.sin(beta), np.sin(incl)
    psi = psi0 - TWO_PI * n / N_nod
    if sb < si:                                              # libration: pointwise
        chi = np.arctan2(sb * np.cos(psi), np.cos(beta) * si + sb * np.cos(incl) * np.sin(psi))
    else:                                                    # circulation: unwrap on a grid
        nmin, nmax = int(np.floor(n.min())), int(np.ceil(n.max()))
        grid = np.arange(nmin, nmax + 1)
        chi = _chi_on_grid(grid, beta, incl, N_nod, psi0)[np.rint(n).astype(int) - nmin]
    omega = omega0 + TWO_PI * n / N_aps
    oc = -(P / TWO_PI) * chi - (e * P / np.pi) * np.sin(omega + chi)
    return oc, chi


def oc_vectorized(P, e, N_aps, omega0, beta, incl, N_nod, psi0, n, grid, cols):
    """Vectorised non-linear O-C [s] for a STACK of parameter vectors (emcee walkers or nested-sampling
    live points) at FIXED cycle numbers -- the shared forward model of both samplers.

    Every parameter argument is an ``(nw, 1)`` column; ``beta``/``incl`` in radians.  ``n`` (nobs,) are
    the fixed integer cycles; ``grid`` is the contiguous integer grid spanning them and
    ``cols = rint(n) - grid[0]`` indexes the observed cycles out of it.  chi_n is unwrapped along
    ``grid`` (constant across the stack, since the cycles are fixed) so the circulation regime
    (sin beta > sin i) stays winding-safe (note S3).  Returns ``oc`` of shape ``(nw, nobs)`` with
    ``t_n = t0 + n P + oc``; this is the batched form of :func:`oc_of_n`.
    """
    psi_g = psi0 - TWO_PI * grid[None, :] / N_nod
    chi = np.unwrap(np.arctan2(np.sin(beta) * np.cos(psi_g),
                               np.cos(beta) * np.sin(incl) + np.sin(beta) * np.cos(incl) * np.sin(psi_g)),
                    axis=1)[:, cols]
    return -(P / TWO_PI) * chi - (e * P / np.pi) * np.sin(omega0 + TWO_PI * n[None, :] / N_aps + chi)


def assign_cycles(t_obs, theta, niter=10):
    """Phase-connect: assign an integer cycle number to each observed eruption time.

    ``n_j = round[(t_j - t0 - OC_j)/P]``, iterated (OC_j depends on n_j).  ``theta`` is the MODEL
    vector (angles in radians).  This is what turns P into a data-determined free parameter: the
    integer cycles are resolved by the data across the inter-observation gaps (cf. time-space vs
    O-C-space fitting).  In :mod:`qpe_fit.mcmc` the cycles are assigned ONCE from the initial guess
    and then held fixed while sampling, so the likelihood stays smooth in the parameters.
    """
    t0, P, e, N_aps, omega0, beta, incl, N_nod, psi0 = theta
    n = np.rint((t_obs - t0) / P)
    for _ in range(niter):
        oc, _ = oc_of_n(n, P, e, N_aps, omega0, beta, incl, N_nod, psi0)
        n_new = np.rint((t_obs - t0 - oc) / P)
        if np.array_equal(n_new, n):
            break
        n = n_new
    return n


def model_times(t_obs, theta):
    """Predicted eruption times for the phase-connected observed eruptions, and the cycles.

    ``theta`` is the MODEL vector (angles in radians).  Returns ``(t_model, n)``.
    """
    t0, P = theta[0], theta[1]
    n = assign_cycles(t_obs, theta)
    oc, _ = oc_of_n(n, *theta[1:])
    return t0 + n * P + oc, n


def spin(N_aps, N_nod):
    """Weak-field dimensionless BH spin chi from the two precession periods (note S6).

    Independent of e and P:  chi = p^(3/2) / (2 N_nod)  with  p = 3 (1/N_aps + 1/N_nod)^-1, i.e.

        chi = (3*sqrt(3)/2) * N_aps^(3/2) * N_nod^(1/2) / (N_aps + N_nod)^(3/2).

    The Kerr bound chi < 1 is thus the joint condition  (27/4) N_aps^3 N_nod < (N_aps + N_nod)^3.
    """
    N_aps = np.asarray(N_aps, float)
    N_nod = np.asarray(N_nod, float)
    p = 3.0 / (1.0 / N_aps + 1.0 / N_nod)      # = 3 * N_aps^varpi (semilatus rectum, r_g)
    return p ** 1.5 / (2.0 * N_nod)


def analytic_to_geodesic(theta, phi_d=0.0):
    """Map an analytic sampling vector -> QPE-FIT geodesic params, via the phase dictionary
    (phase_dictionary_note.pdf) plus the weak-field physical inversion.

    The precession rates are shared by construction: with P the recurrence (= polar period 2pi/w_theta),
    the apsidal and nodal rates are wdot = 2pi/(N_aps*P) = w_theta - w_r and Omega_dot = 2pi/(N_nod*P)
    = w_phi - w_theta, and the geodesic epoch phases are

        phi_theta0 = -w_theta * t0                        (mod 2pi)
        phi_r0     = phi_theta0 - omega0 + wdot * t0      (mod 2pi)
        phi_phi0   = phi_theta0 + phi_d - psi0 - Omega_dot * t0   (mod 2pi)

    The disk is modelled STATIC and tilted (theta_d = beta), so the nodal signal is the orbit's own
    geodesic (Lense-Thirring) precession -- matching the analytic 'precessing node, fixed disk'
    picture.  Returns a dict of qpe-gen params (P_d omitted => static disk; r_warp omitted => flat).
    """
    t0, P, e, N_aps, omega0, beta, incl, N_nod, psi0 = [float(x) for x in theta[:9]]
    N_aps_varpi = 1.0 / (1.0 / N_aps + 1.0 / N_nod)
    p = 3.0 * N_aps_varpi
    chi = p ** 1.5 / (2.0 * N_nod)
    a = p / (1.0 - e ** 2)
    logMbh = float(np.log10(P / (2 * np.pi * T_G * a ** 1.5)))
    w_theta = TWO_PI / P
    wdot = TWO_PI / (N_aps * P)                          # apsidal rate = w_theta - w_r
    Omega_dot = TWO_PI / (N_nod * P)                     # nodal rate  = w_phi - w_theta
    phi_theta0 = (-w_theta * t0) % TWO_PI
    phi_r0 = (phi_theta0 - omega0 + wdot * t0) % TWO_PI
    phi_phi0 = (phi_theta0 + phi_d - psi0 - Omega_dot * t0) % TWO_PI
    return {"logMbh": logMbh, "sma": a, "e": e, "incl": incl, "spin": chi,
            "phi_r0": phi_r0, "phi_theta0": phi_theta0, "phi_phi0": phi_phi0,
            "theta_d": beta, "phi_d": phi_d}


def physical_from_samples(flat, names):
    """Weak-field (leading-PN) SMBH inversion from posterior samples (note S6).

    Uses the argument- and longitude-of-pericentre / Lense-Thirring nodal periods and the Keplerian
    mass-period relation.  With N_aps (argument-of-pericentre) and N_nod sampled directly, the
    longitude-of-pericentre period is 1/N_aps^varpi = 1/N_aps + 1/N_nod, i.e.

        N_aps^varpi = (1/N_aps + 1/N_nod)^-1     longitude-of-pericentre period [orb]
        p           = 3 * N_aps^varpi            semilatus rectum [r_g]
        chi         = p^(3/2) / (2 N_nod)        dimensionless spin
        a           = p / (1 - e^2)              semimajor axis [r_g]
        M           = P / (2 pi T_G a^(3/2))     black-hole mass [Msun]

    These are LEADING-ORDER inversions (a few % at p ~ 60 r_g); near-maximal spin can push the
    weak-field chi past the Kerr bound (chi -> 1 saturates).  Returns a dict of per-sample arrays.
    """
    P = flat[:, names.index("P")]
    e = flat[:, names.index("e")]
    N_aps = flat[:, names.index("N_aps")]
    N_nod = flat[:, names.index("N_nod")]
    N_aps_varpi = 1.0 / (1.0 / N_aps + 1.0 / N_nod)     # longitude-of-pericentre period [orb]
    p = 3.0 * N_aps_varpi                               # semilatus rectum [r_g]
    chi = spin(N_aps, N_nod)                            # dimensionless spin
    a = p / (1.0 - e ** 2)                              # semimajor axis [r_g]
    M = P / (2 * np.pi * T_G * a ** 1.5)                # [Msun]
    return {"p": p, "a": a, "chi": chi, "M": M, "logM": np.log10(M), "N_aps_varpi": N_aps_varpi}
