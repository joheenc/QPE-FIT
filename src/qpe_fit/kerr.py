"""Exact Kerr geodesic fundamental frequencies and the (P, N_aps, N_nod) <-> (M, a_star, a_rg)
inversion (self-contained, numpy only).

Ported from A. Mummery's ``qpe_timing`` package (QPE_spectral_timing repo, ``frequencies.py`` +
the reparameterisation block of ``model.py``): constants of motion from Schmidt (2002), Mino-time
fundamental frequencies and the coordinate-time factor Gamma = <dt/dlambda> by Gauss-Chebyshev
quadrature of the geodesic integrals.  Exact at all radii up to the separatrix (no PN truncation).

Conventions (geometric units G = c = M_bh = 1 inside the frequency routines):
  * inclination enters as x = cos(i); i = 0 equatorial-prograde, 90 polar, > 90 retrograde.
    The (E, L_z) root branch follows the sign of x, so L_z < 0 and Omega_phi < 0 for i > 90; the
    nodal rate is Omega_phi - sign(x) Omega_theta (validated against kerrgeopy).  A ~1 deg band around
    the exact pole is snapped away from i = 90 (coordinate singularity; the nodal amplitude is
    flat in i there).
  * the eruption recurrence is the POLAR period P = 2 pi / Omega_theta (one disk crossing per
    vertical oscillation), NOT the radial or azimuthal period.

This module upgrades the weak-field relations in :mod:`qpe_fit.analytic` (``spin``,
``physical_from_samples``): the weak-field spin is biased low by tens of percent at QPE radii for
near-maximal spins, whereas the inversion here is exact to the quadrature/root-solve tolerance.
"""
import numpy as np

T_G = 4.926580927874239e-06     # GM_sun/c^3 [s]  (seconds per solar mass)


def _nodes(n):
    """Gauss-Chebyshev nodes/weight for integral_-1^1 f(u)/sqrt(1-u^2) du ~ w * sum f(u_k)."""
    return np.cos((np.arange(1, n + 1) - 0.5) * np.pi / n), np.pi / n


def constants_of_motion(a, p, e, x):
    """Schmidt (2002) energy E, axial angular momentum L_z, Carter constant Q.

    a: spin; p: semi-latus rectum [r_g]; e: eccentricity; x = cos(inclination).
    The root branch of (E, L_z) follows the sign of x: L_z < 0 for retrograde orbits (x < 0).
    """
    r1 = p / (1.0 - e); r2 = p / (1.0 + e)        # apoapsis, periapsis
    zm = 1.0 - x * x                               # z_minus = cos^2(theta_min)
    sgn = 1.0 if x >= 0 else -1.0                  # prograde / retrograde root branch (L_z has the sign of x)

    def fghd(r):
        D = r * r - 2.0 * r + a * a
        f = r**4 + a * a * (r * (r + 2.0) + zm * D)
        g = 2.0 * a * r
        h = r * (r - 2.0) + zm / (1.0 - zm) * D
        d = (r * r + a * a * zm) * D
        return f, g, h, d

    f1, g1, h1, d1 = fghd(r1)
    f2, g2, h2, d2 = fghd(r2)
    kap = d1 * h2 - d2 * h1
    eps = d1 * g2 - d2 * g1
    rho = f1 * h2 - f2 * h1
    eta = f1 * g2 - f2 * g1
    sig = g1 * h2 - g2 * h1
    E = np.sqrt((kap * rho + 2.0 * eps * sig
                 - sgn * 2.0 * np.sqrt(sig * (sig * eps * eps + rho * eps * kap - eta * kap * kap)))
                / (rho * rho + 4.0 * eta * sig))
    L = (-E * g1 + sgn * np.sqrt(E * E * g1 * g1 + h1 * (E * E * f1 - d1))) / h1
    Q = zm * (a * a * (1.0 - E * E) + L * L / (1.0 - zm))
    return E, L, Q


def geodesic_frequencies(a_star, p, e, incl_deg):
    """Exact Kerr fundamental frequencies for (spin, semi-latus p [r_g], ecc, inclination [deg]).

    Returns (Gamma, Ups_r, Ups_theta, Ups_phi): the coordinate-time factor and the Mino-time
    radial/polar/azimuthal frequencies.  Coordinate-time frequencies are Ups_i / Gamma.
    """
    a = max(float(a_star), 1e-7)
    x = np.cos(np.radians(incl_deg))
    if abs(x) < 0.0175:                            # snap out of the polar coordinate singularity
        x = 0.0175 if x >= 0 else -0.0175
    E, L, Q = constants_of_motion(a, p, e, x)
    onemE2 = 1.0 - E * E
    r1 = p / (1.0 - e); r2 = p / (1.0 + e); zm = 1.0 - x * x

    # remaining two radial roots of R(r) [leading coeff -(1-E^2)]
    S = 2.0 / onemE2 - r1 - r2
    Pq = (a * a * Q / onemE2) / (r1 * r2)
    disc = max(S * S - 4.0 * Pq, 0.0)
    r3 = 0.5 * (S + np.sqrt(disc)); r4 = 0.5 * (S - np.sqrt(disc))
    z_plus = Q / (a * a * onemE2 * zm)

    # more quadrature nodes near the poles (the phi integrand ~ L/(1-z) sharpens)
    n = int(np.clip(5.0 / abs(x), 64, 512))
    uk, wk = _nodes(n)

    # radial motion: r in [r2, r1], weight 1/sqrt((r-r3)(r-r4)) (turning points folded in)
    rr = 0.5 * (r1 + r2) + 0.5 * (r1 - r2) * uk
    D = rr * rr - 2.0 * rr + a * a
    wr = 1.0 / (np.sqrt(onemE2) * np.sqrt((rr - r3) * (rr - r4)))
    Wr = wr.sum()
    V_tr = (rr * rr + a * a) / D * (E * (rr * rr + a * a) - a * L)
    V_pr = a * (E * (rr * rr + a * a) - a * L) / D
    Lam_r = 2.0 * wk * Wr
    Ups_r = 2.0 * np.pi / Lam_r

    # polar motion: z = cos^2(theta) in [0, zm]
    z = 0.5 * zm * (1.0 + uk)
    wth = 1.0 / np.sqrt(z_plus - z)
    Wth = wth.sum()
    V_tth = a * L - a * a * E * (1.0 - z)
    V_pth = L / (1.0 - z) - a * E
    Lam_th = 2.0 / (a * np.sqrt(onemE2)) * wk * Wth
    Ups_th = 2.0 * np.pi / Lam_th

    Gamma = (V_tr * wr).sum() / Wr + (V_tth * wth).sum() / Wth
    Ups_phi = (V_pr * wr).sum() / Wr + (V_pth * wth).sum() / Wth
    return Gamma, Ups_r, Ups_th, Ups_phi


def kerr_rates(log10M, a_star, a_rg, e, incl_deg):
    """(P, wdot_peri, Wdot_node, N_aps, N_nod) from the exact Kerr frequencies.

    The disk-crossing clock is the POLAR motion: P = 2 pi / Omega_theta [s];
    wdot_peri = Omega_theta - Omega_r and Wdot_node = Omega_phi - sign(cos i) Omega_theta [rad/s];
    N_aps, N_nod are the argument-of-pericentre / nodal super-periods in orbits.
    """
    M_sec = T_G * 10.0**log10M
    p_sl = a_rg * (1.0 - e**2)
    Gam, Ur, Uth, Uph = geodesic_frequencies(a_star, p_sl, e, incl_deg)
    wr = Ur / Gam / M_sec
    wth = Uth / Gam / M_sec
    wph = Uph / Gam / M_sec
    P = 2.0 * np.pi / wth
    wdot_peri = wth - wr
    # node-longitude rate, measured in the direction of the BH spin.  For a retrograde orbit
    # (L_z < 0) Omega_phi is negative and the node advances at Omega_phi + Omega_theta.
    Wdot_node = wph - wth if np.cos(np.radians(incl_deg)) >= 0 else wph + wth
    N_aps = wth / wdot_peri if wdot_peri != 0 else np.inf
    N_nod = wth / Wdot_node if Wdot_node != 0 else np.inf
    return P, wdot_peri, Wdot_node, N_aps, N_nod


def weakfield_from_ratios(N_aps, N_nod, e):
    """Closed-form weak-field (a_star, a_rg) from the super-period ratios (seed for the exact solve).

    Leading GR precessions: N_aps = p/3 (1PN) and N_nod = p^{3/2}/(2 a_star) (Lense-Thirring).
    NB in this module's convention N_aps is the ARGUMENT-of-pericentre period (wdot = w_theta - w_r).
    """
    p = 3.0 * N_aps
    a_rg = p / (1.0 - e * e)
    a_star = p**1.5 / (2.0 * N_nod)
    return a_star, a_rg


def physical_from_ratios(P, N_aps, N_nod, e, incl_deg, guess=None, maxit=30, tol=1e-9,
                         check=True, check_tol=1e-4):
    """(P [s], N_aps, N_nod [orbits], e, incl [deg]) -> (log10M, a_star, a_rg), EXACT Kerr.

    Seeds with the weak-field closed form, then polishes (a_rg, a_star) with a quasi-Newton
    step using the analytic weak-field Jacobian (lower-triangular: dN_aps/da_star ~ 0), one
    ``kerr_rates`` call per iteration; M then follows from P (P scales as M at fixed geometry).

    If ``check`` and the target (N_aps, N_nod) is NOT reachable inside a_star in [0, 0.9985],
    a_rg in [6.05, 790] (e.g. it would need a super-extremal spin), returns (nan, nan, nan)
    rather than silently evaluating a different orbit.  Signs: retrograde inclinations can make
    N_nod (and N_aps at large a/small p) negative in principle; here both targets are assumed
    positive (the QPE regime), matching the qpe_timing reference.
    """
    Na_t, Nn_t = float(N_aps), float(N_nod)
    clip = lambda v, lo, hi: min(max(v, lo), hi)
    if guess is None:
        a_star, a_rg = weakfield_from_ratios(Na_t, Nn_t, e)
        a_rg = clip(a_rg, 6.5, 780.0); a_star = clip(a_star, 0.02, 0.98)
    else:
        a_rg, a_star = guess

    Na = Nn = np.inf
    for _ in range(maxit):
        _, _, _, Na, Nn = kerr_rates(6.0, a_star, a_rg, e, incl_deg)
        f0, f1 = Na - Na_t, Nn - Nn_t
        if abs(f0) < tol * Na_t and abs(f1) < tol * Nn_t:
            break
        J00 = Na / a_rg
        J10 = 1.5 * Nn / a_rg
        J11 = -Nn / max(a_star, 1e-3)
        dx0 = -f0 / J00
        dx1 = (-f1 - J10 * dx0) / J11
        s = min(1.0, 5.0 / (abs(dx0) / max(a_rg, 1.0) + abs(dx1) / 0.1 + 1e-30))
        a_rg = clip(a_rg + s * dx0, 6.05, 790.0)
        a_star = clip(a_star + s * dx1, 0.0, 0.9985)

    if check and not (abs(Na - Na_t) < check_tol * Na_t and abs(Nn - Nn_t) < check_tol * Nn_t):
        return float("nan"), float("nan"), float("nan")     # unreachable (e.g. needs a_star > 1)

    P_dummy = kerr_rates(6.0, a_star, a_rg, e, incl_deg)[0]
    log10M = 6.0 + np.log10(P / P_dummy)
    return log10M, a_star, a_rg


def spin_exact(P, N_aps, N_nod, e, incl_deg):
    """Exact-Kerr dimensionless spin a_star for the sampled timing parameters (nan if unreachable)."""
    return physical_from_ratios(P, N_aps, N_nod, e, incl_deg)[1]
