"""emcee fit of QPE eruption TIMES directly in time space, with the fast analytic star-disk-collision
timing model (:mod:`qpe_fit.analytic`, Mummery's note S6).

Invoked via ``qpe-fit --model analytic --sampler mcmc`` (see :mod:`qpe_fit.cli`), or ``mcmc.main()``.

Design (deliberately lean -- no period scan / MAP multi-start / Laplace-covariance seeding):

  * The integer cycle number of each observed eruption is assigned ONCE by phase connection from the
    initial guess (``--init``) and then held FIXED while sampling, so the likelihood is smooth in the
    parameters and the affine-invariant ensemble accepts.  P remains a free parameter, resolved by
    the data across the inter-observation gaps (time-space, not O-C-space).
  * Walkers are seeded in a small ball around the initial guess (per-parameter: a fraction of the
    prior range for uniform params, a fraction of the decade-range for log params).
  * Priors are read from a JSON file with the same schema as the nested-sampling path: each parameter
    has ``bounds`` and an optional ``type`` ("uniform" default, or "log" for a log-uniform prior).
    Including an extra ``log_fsys`` parameter turns on a fitted white-noise systematic
    sigma_sys = 10^log_fsys * P (the frozen-element ~10% model error, note S5); otherwise a fixed
    ``--sys-err`` is added in quadrature.

Because there is no automated mode-finding, convergence relies on a reasonable ``--init`` guess (P in
particular).  The heavier seeding (period scan, N_nod multi-start, Laplace covariance) was omitted by
design and can be layered back on if a blind fit is ever needed.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import analytic, seed
from .analytic import TWO_PI, oc_of_n, to_model_theta

CORE_PARAMS = analytic.PARAM_NAMES        # the 9 required parameters, in walker-vector order


# ---------------------------------------------------------------------------
# Likelihood
# ---------------------------------------------------------------------------

def make_log_prob(t_obs, t_err, priors, names, n_fixed, sys_err, chi_bounds=None):
    """Vectorised time-space log-posterior at FIXED cycle numbers ``n_fixed``.

    ``names`` is the full walker layout (the 9 core params, plus "log_fsys" iff fitting the
    systematic).  Uniform priors contribute a flat (box) density; "log"-type priors contribute the
    log-uniform Jacobian -log(x); hard bounds outside [lo, hi] -> -inf.  Systematic error is
    sigma_sys = 10^log_fsys * P if log_fsys is sampled, else the fixed ``sys_err`` [s].

    ``chi_bounds`` (lo, hi), if given, is a hard prior cut on the weak-field spin
    chi(N_aps, N_nod) (:func:`qpe_fit.analytic.spin`) -- e.g. (0, 1) enforces the Kerr bound.  This
    is a JOINT constraint on N_aps and N_nod, not a box bound, so it lives here rather than in the
    per-parameter priors.
    """
    lo = np.array([priors[k]["bounds"][0] for k in names], float)
    hi = np.array([priors[k]["bounds"][1] for k in names], float)
    log_idx = [i for i, k in enumerate(names) if priors[k].get("type") == "log"]
    # Wrapped (periodic) params (phases): no hard [lo,hi] wall -- the model enters them only through
    # sin/cos, so they are exactly periodic; box-bounding them makes walkers pile at 0/2pi and kills
    # mixing when the true phase sits near the wrap.  Only the non-wrapped params get a box cut.
    box = np.array([not priors[k].get("wrapped", False) for k in names])
    idx = {k: names.index(k) for k in names}
    jitter = "log_fsys" in names
    var = np.asarray(t_err, float) ** 2 + float(sys_err) ** 2
    tob = np.asarray(t_obs, float)
    n = np.asarray(n_fixed, float)
    # Contiguous cycle grid so chi_n can be unwrapped: in the circulation regime (sin beta > sin i)
    # chi winds by 2*pi per nodal cycle, and a pointwise atan2 would wrongly report it as bounded --
    # letting terrible (secularly drifting) solutions score as well as the real one.  Fixed cycles
    # mean the grid is constant, so the unwrap stays vectorised over walkers; it is a no-op in
    # libration.  Observed cycles are indexed out of the unwrapped grid via `cols`.
    nmin = int(np.floor(n.min()))
    grid = np.arange(nmin, int(np.ceil(n.max())) + 1, dtype=float)
    cols = np.rint(n).astype(int) - nmin

    def log_prob(p):
        single = (p.ndim == 1)
        pp = np.atleast_2d(p)
        ok = np.all((pp[:, box] >= lo[box]) & (pp[:, box] <= hi[box]), axis=1)
        if chi_bounds is not None:
            with np.errstate(all="ignore"):
                chi_spin = analytic.spin(pp[:, idx["N_aps"]], pp[:, idx["N_nod"]])
            ok = ok & np.isfinite(chi_spin) & (chi_spin >= chi_bounds[0]) & (chi_spin <= chi_bounds[1])
        t0 = pp[:, idx["t0"]:idx["t0"] + 1]
        P = pp[:, idx["P"]:idx["P"] + 1]
        e = pp[:, idx["e"]:idx["e"] + 1]
        Naps = pp[:, idx["N_aps"]:idx["N_aps"] + 1]
        om0 = pp[:, idx["omega0"]:idx["omega0"] + 1]
        beta = np.radians(pp[:, idx["beta"]:idx["beta"] + 1])
        incl = np.radians(pp[:, idx["incl"]:idx["incl"] + 1])
        Nnod = pp[:, idx["N_nod"]:idx["N_nod"] + 1]
        psi0 = pp[:, idx["psi0"]:idx["psi0"] + 1]
        with np.errstate(all="ignore"):
            psi_g = psi0 - TWO_PI * grid[None, :] / Nnod          # (nw, ngrid)
            chi = np.unwrap(np.arctan2(np.sin(beta) * np.cos(psi_g),
                                       np.cos(beta) * np.sin(incl) + np.sin(beta) * np.cos(incl) * np.sin(psi_g)),
                            axis=1)[:, cols]                       # winding-safe chi_n at observed cycles
            oc = -(P / TWO_PI) * chi - (e * P / np.pi) * np.sin(om0 + TWO_PI * n[None, :] / Naps + chi)
            model = t0 + n[None, :] * P + oc
            if jitter:
                s2 = var[None, :] + (10.0 ** pp[:, idx["log_fsys"]:idx["log_fsys"] + 1] * P) ** 2
            else:
                s2 = var[None, :] + 0.0 * model
            ll = -0.5 * np.sum((tob[None, :] - model) ** 2 / s2 + np.log(TWO_PI * s2), axis=1)
            lp = -np.sum(np.log(pp[:, log_idx]), axis=1) if log_idx else 0.0
            val = lp + ll
        val = np.where(ok & np.isfinite(val), val, -np.inf)
        return float(val[0]) if single else val

    return log_prob


# ---------------------------------------------------------------------------
# Initial guess and walker ball
# ---------------------------------------------------------------------------

def build_theta0(init_path, names, priors, t_obs, jitter):
    """Initial parameter vector over ``names``.  From ``--init`` JSON if given, else a heuristic
    (prior midpoint / geometric mean for log params; t0 at the first eruption; log_fsys = -2)."""
    given = {}
    if init_path:
        with open(init_path) as f:
            given = json.load(f)
    theta0 = np.empty(len(names))
    for i, k in enumerate(names):
        if k in given:
            theta0[i] = float(given[k])
            continue
        lo, hi = priors[k]["bounds"]
        if k == "t0":
            theta0[i] = float(np.clip(t_obs.min(), lo, hi))
        elif k == "log_fsys":
            theta0[i] = float(np.clip(-2.0, lo, hi))
        elif priors[k].get("type") == "log":
            theta0[i] = float(np.sqrt(lo * hi))
        else:
            theta0[i] = 0.5 * (lo + hi)
    return theta0


def init_ball(theta0, names, priors, nwalkers, spread, rng):
    """Gaussian ball around ``theta0``: a fraction ``spread`` of the prior range for uniform params,
    of the decade-range (in log space) for log params.  Clipped inside the bounds."""
    lo = np.array([priors[k]["bounds"][0] for k in names], float)
    hi = np.array([priors[k]["bounds"][1] for k in names], float)
    p0 = np.empty((nwalkers, len(names)))
    for i, k in enumerate(names):
        if priors[k].get("type") == "log":
            decades = np.log10(hi[i] / lo[i])
            p0[:, i] = theta0[i] * 10.0 ** (spread * decades * rng.standard_normal(nwalkers))
        else:
            p0[:, i] = theta0[i] + spread * (hi[i] - lo[i]) * rng.standard_normal(nwalkers)
    eps = 1e-9 * (hi - lo)
    return np.clip(p0, lo + eps, hi - eps)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="qpe-fit --model analytic --sampler mcmc",
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--timings", default="timings.txt", help="QPE eruption times, one per line [s]")
    ap.add_argument("--errors", default="errors.txt", help="timing errors, one per line [s]")
    ap.add_argument("--windows", default="windows.txt", help="observation windows (start stop per line) [s]; plot only")
    ap.add_argument("--priors", default="priors_analytic.json", help="prior bounds/types (JSON)")
    ap.add_argument("--init", default=None, help="initial-guess parameters (JSON); strongly recommended")
    ap.add_argument("--output", default="analytic_fit", help="output directory")
    ap.add_argument("--nwalkers", type=int, default=64)
    ap.add_argument("--nsteps", type=int, default=20000)
    ap.add_argument("--burnin-frac", type=float, default=0.5)
    ap.add_argument("--thin", type=int, default=10)
    ap.add_argument("--ball-frac", type=float, default=0.02, help="walker-ball width for the --init path (fraction of prior/decade range)")
    ap.add_argument("--scan-pts", type=int, default=8000, help="period-scan grid points (auto-seed, used when no --init)")
    ap.add_argument("--n-nod-scan", type=int, default=12, help="auto-seed MAP multi-start nodes over N_nod; 1 = single start")
    ap.add_argument("--map-starts", type=int, default=3, help="auto-seed MAP random restarts per N_nod node")
    ap.add_argument("--sys-err", type=float, default=0.0,
                    help="fixed systematic error [s] added in quadrature (ignored if log_fsys is in the priors)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    import emcee
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.output, exist_ok=True)

    with open(args.priors) as f:
        priors = json.load(f)
    raw = list(priors.keys())
    # Optional derived-quantity constraint: a "chi" (or "spin") entry is NOT a sampled parameter but
    # a hard bound on the weak-field spin chi(N_aps, N_nod) -- e.g. {"chi": {"bounds": [0, 1]}} for
    # the Kerr bound.  It is a joint constraint on N_aps and N_nod (see analytic.spin).
    chi_key = next((k for k in ("chi", "spin") if k in raw), None)
    chi_bounds = tuple(float(b) for b in priors[chi_key]["bounds"]) if chi_key else None
    sampled = [k for k in raw if k != chi_key]
    missing = [k for k in CORE_PARAMS if k not in sampled]
    if missing:
        raise SystemExit(f"priors {args.priors} missing required parameter(s): {', '.join(missing)}")
    extra = [k for k in sampled if k not in CORE_PARAMS and k != "log_fsys"]
    if extra:
        raise SystemExit(f"unknown prior parameter(s): {', '.join(extra)} (only the 9 core params, "
                         f"optional 'log_fsys', and optional 'chi'/'spin' constraint are allowed)")
    # Canonical order: the 9 core params first, then log_fsys if present.
    names = list(CORE_PARAMS) + (["log_fsys"] if "log_fsys" in sampled else [])
    jitter = "log_fsys" in names
    ndim = len(names)
    if chi_bounds:
        print(f"Kerr-bound prior: enforcing {chi_bounds[0]:g} <= spin chi <= {chi_bounds[1]:g} "
              f"(joint constraint on N_aps, N_nod)")

    t_obs = np.loadtxt(args.timings)
    t_err = np.loadtxt(args.errors)
    order = np.argsort(t_obs)
    t_obs, t_err = t_obs[order], t_err[order]
    windows = np.loadtxt(args.windows, ndmin=2) if os.path.exists(args.windows) else None
    baseline = (t_obs[-1] - t_obs[0]) / 86400.0
    print(f"{len(t_obs)} eruptions, baseline {baseline:.1f} d; "
          f"systematic: {'fitted (log_fsys)' if jitter else f'{args.sys_err:.0f} s fixed'}")
    lo = np.array([priors[k]["bounds"][0] for k in names], float)
    hi = np.array([priors[k]["bounds"][1] for k in names], float)
    eps = 1e-9 * (hi - lo)
    core_lo = np.array([priors[k]["bounds"][0] for k in CORE_PARAMS], float)
    core_hi = np.array([priors[k]["bounds"][1] for k in CORE_PARAMS], float)
    seed_cov = None

    if args.init:
        # Hand-supplied guess: fix cycles from it, seed an isotropic-fraction ball around it.
        theta0 = build_theta0(args.init, names, priors, t_obs, jitter)
        n_fixed = analytic.assign_cycles(t_obs, to_model_theta(theta0[:9]))
        p0 = init_ball(theta0, names, priors, args.nwalkers, args.ball_frac, rng)
        print(f"fixed cycle numbers (from --init): {n_fixed.astype(int)}")
    else:
        # Blind fit: data-driven auto-seed (period scan -> MAP -> Laplace covariance); no prior fit
        # needed.  Walkers are drawn from N(MAP, cov) so the ensemble starts aligned with the
        # correlated, anisotropic ridge (this is what fixes the ~0.1% acceptance of an isotropic ball).
        print(f"auto-seed: period scan ({args.scan_pts} pts) + MAP ({args.n_nod_scan} N_nod nodes "
              f"x {args.map_starts} starts) + Laplace covariance...")
        theta_map9, cov9, sig9, n_fixed, Pbest = seed.auto_seed(
            t_obs, t_err, core_lo, core_hi, priors["P"]["bounds"][0], priors["P"]["bounds"][1],
            scan_pts=args.scan_pts, n_nod_pts=args.n_nod_scan, starts=args.map_starts, seed=args.seed,
            chi_bounds=chi_bounds)
        theta0 = np.empty(ndim)
        theta0[:9] = theta_map9
        if jitter:                              # seed log_fsys from the MAP residual excess
            tm = to_model_theta(theta_map9)
            resid0 = t_obs - (tm[0] + n_fixed * tm[1] + oc_of_n(n_fixed, *tm[1:])[0])
            excess = np.mean(resid0 ** 2) - np.mean(np.asarray(t_err, float) ** 2)
            lo_f, hi_f = priors["log_fsys"]["bounds"]
            theta0[9] = np.log10(np.clip(np.sqrt(max(excess, 0.0)) / theta_map9[1], 10.0 ** lo_f, 10.0 ** hi_f))
        print(f"  P_scan={Pbest:.2f}s  MAP: " + "  ".join(f"{nm}={theta0[i]:.4g}" for i, nm in enumerate(names)))
        print(f"  fixed cycle numbers: {n_fixed.astype(int)}")
        p0 = np.empty((args.nwalkers, ndim))
        p0[:, :9] = rng.multivariate_normal(theta_map9, cov9, size=args.nwalkers)
        if jitter:
            lo_f, hi_f = priors["log_fsys"]["bounds"]
            p0[:, 9] = theta0[9] + 0.1 * (hi_f - lo_f) * rng.standard_normal(args.nwalkers)
        seed_cov = cov9

    p0 = np.clip(p0, lo + eps, hi - eps)
    log_prob = make_log_prob(t_obs, t_err, priors, names, n_fixed, args.sys_err, chi_bounds)
    # nudge any non-finite starts back toward the seed
    for i in range(args.nwalkers):
        tries = 0
        while not np.isfinite(log_prob(p0[i])) and tries < 200:
            if seed_cov is not None:
                p0[i, :9] = np.clip(theta0[:9] + rng.multivariate_normal(np.zeros(9), 0.25 * seed_cov),
                                    core_lo + 1e-9, core_hi - 1e-9)
                if jitter:
                    p0[i, 9] = np.clip(theta0[9] + 0.1 * rng.standard_normal(), lo[9] + eps[9], hi[9] - eps[9])
            else:
                p0[i] = np.clip(theta0 + 0.5 * args.ball_frac * (hi - lo) * rng.standard_normal(ndim), lo + eps, hi - eps)
            tries += 1
    if not np.all(np.isfinite([log_prob(p0[i]) for i in range(args.nwalkers)])):
        raise SystemExit("could not seed finite walkers; check --priors bounds / --init.")

    print(f"emcee: {args.nwalkers} walkers x {args.nsteps} steps, ndim={ndim} ({', '.join(names)})")
    moves = [(emcee.moves.DEMove(), 0.7), (emcee.moves.DESnookerMove(), 0.3)]
    sampler = emcee.EnsembleSampler(args.nwalkers, ndim, log_prob, vectorize=True, moves=moves)
    sampler.run_mcmc(p0, args.nsteps, progress=True)

    discard = int(args.burnin_frac * args.nsteps)
    flat = sampler.get_chain(discard=discard, thin=args.thin, flat=True)
    logp = sampler.get_log_prob(discard=discard, thin=args.thin, flat=True)
    good = np.isfinite(logp)
    flat, logp = flat[good], logp[good]
    if flat.shape[0] == 0:
        raise SystemExit("no finite samples after burn-in; try more steps or a better --init.")
    # wrap periodic params back into their prior interval for output/summary/plots
    wrap = [(i, priors[k]["bounds"][0], priors[k]["bounds"][1] - priors[k]["bounds"][0])
            for i, k in enumerate(names) if priors[k].get("wrapped")]
    for i, lo_i, per in wrap:
        flat[:, i] = ((flat[:, i] - lo_i) % per) + lo_i
    acc = float(np.mean(sampler.acceptance_fraction))
    try:
        tau = float(np.nanmean(sampler.get_autocorr_time(discard=discard, tol=0)))
    except Exception:
        tau = float("nan")
    imap = int(np.argmax(logp))
    theta_map = flat[imap]

    # convergence: first-half vs second-half medians of the retained chain (per parameter, in sigma)
    chain = sampler.get_chain(discard=discard, thin=args.thin)
    for i, lo_i, per in wrap:
        chain[..., i] = ((chain[..., i] - lo_i) % per) + lo_i
    hlf = chain.shape[0] // 2
    m1 = np.median(chain[:hlf].reshape(-1, ndim), axis=0)
    m2 = np.median(chain[hlf:].reshape(-1, ndim), axis=0)
    sd = np.std(flat, axis=0)
    drift = np.abs(m1 - m2) / np.where(sd > 0, sd, 1.0)
    conv = "CONVERGED" if drift.max() < 0.15 else ("marginal" if drift.max() < 0.4 else "NOT converged (run longer)")
    print(f"retained {flat.shape[0]} samples | acceptance {acc:.3f} | autocorr ~{tau:.0f} steps")
    print(f"half-split max |dmedian|/sigma = {drift.max():.2f} ({names[int(np.argmax(drift))]}) -> {conv}")

    summary = _summarise(flat, logp, theta_map, names, acc, tau)
    _save_physical(flat, names, args.output)
    np.save(os.path.join(args.output, "samples.npy"), flat)
    np.save(os.path.join(args.output, "logprob.npy"), logp)
    with open(os.path.join(args.output, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    _make_plots(args, t_obs, t_err, windows, flat, n_fixed, names)
    print(f"\nwrote {args.output}/: samples.npy, logprob.npy, summary.json, physical_summary.json, "
          f"oc_diagram.png, timing_residuals.png, corner.png, physical_corner.png")


def _summarise(flat, logp, theta_map, names, acc, tau):
    pct = np.percentile(flat, [16, 50, 84], axis=0)
    print("\nparameter        median     -1sigma   +1sigma        MAP  unit")
    summary = {}
    for i, nm in enumerate(names):
        loq, med, hiq = pct[:, i]
        u = analytic.PARAM_UNITS.get(nm, "")
        print(f"  {nm:<10} {med: .5g}  {med-loq: .3g}  {hiq-med: .3g}  {theta_map[i]: .5g}  {u}")
        summary[nm] = {"median": float(med), "q16": float(loq), "q84": float(hiq),
                       "map": float(theta_map[i]), "unit": u}
    # derived timing quantities (per-sample percentiles)
    P = flat[:, names.index("P")]
    e = flat[:, names.index("e")]
    Naps = flat[:, names.index("N_aps")]
    Nnod = flat[:, names.index("N_nod")]
    beta = np.radians(flat[:, names.index("beta")])
    incl = np.radians(flat[:, names.index("incl")])
    ratio = np.sin(beta) / np.sin(incl)
    day = P / 86400.0
    derived = {
        "P_nod_days": Nnod * day, "P_aps_arg_days": Naps * day,
        "A_nod_s": P / TWO_PI * np.arcsin(np.clip(ratio, -1, 1)),   # nodal semi-amplitude [s]
        "A_aps_s": e * P / np.pi,                                    # apsidal semi-amplitude [s]
        "sin_beta_over_sin_i": ratio,
    }
    if "log_fsys" in names:
        f_sys = 10.0 ** flat[:, names.index("log_fsys")]
        derived["f_sys_frac_of_P"] = f_sys
        derived["sigma_sys_s"] = f_sys * P
    summary["_derived"] = {k: {"q16": float(np.percentile(v, 16)), "median": float(np.percentile(v, 50)),
                               "q84": float(np.percentile(v, 84))} for k, v in derived.items()}
    summary["_derived"].update({"frac_libration": float(np.mean(ratio < 1.0)), "acceptance": acc,
                                "autocorr_steps": tau, "n_samples": int(flat.shape[0])})
    print("\nderived (median [16, 84]):")
    for k, v in derived.items():
        qv = np.percentile(v, [16, 50, 84])
        print(f"  {k:<20} {qv[1]: .4g}  [{qv[0]:.4g}, {qv[2]:.4g}]")
    print(f"  regime: {np.mean(ratio < 1.0)*100:.0f}% of posterior is libration (sin beta < sin i)")
    return summary


def _save_physical(flat, names, output):
    """Weak-field SMBH inversion -> physical_summary.json (+ physical corner)."""
    phys = analytic.physical_from_samples(flat, names)
    rows = [("p", phys["p"], "r_g"), ("a", phys["a"], "r_g"), ("chi", phys["chi"], ""),
            ("log10M", phys["logM"], ""), ("M", phys["M"] / 1e6, "1e6 Msun")]
    out = {}
    print("\nSMBH physical posteriors (weak-field inversion):")
    for name, v, unit in rows:
        lo, med, hi = np.percentile(v, [16, 50, 84])
        print(f"  {name:<8} {med: .4g}  -{med-lo:.3g} +{hi-med:.3g}   {unit}")
        out[name] = {"median": float(med), "q16": float(lo), "q84": float(hi), "unit": unit}
    out["frac_chi_gt_1"] = float(np.mean(phys["chi"] > 1.0))
    out["_note"] = "weak-field (leading-PN) inversion of note S6 relations; chi->1 indicates near-maximal spin"
    with open(os.path.join(output, "physical_summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    try:
        import corner
        # p = a(1-e^2) is redundant with (a, e), so show only a and e alongside M and chi
        data = np.column_stack([phys["logM"], phys["chi"], phys["a"], flat[:, names.index("e")]])
        labels = ["$\\log_{10} M$", "spin $\\chi$", "$a\\ [r_g]$", "$e$"]
        fig = corner.corner(data, labels=labels, show_titles=True, title_fmt=".3g",
                            quantiles=[0.16, 0.5, 0.84], bins=50)
        np.array(fig.axes).reshape(4, 4)[1, 1].axvline(1.0, color="C3", ls="--", lw=1)  # Kerr bound (spin marginal)
        fig.savefig(os.path.join(output, "physical_corner.png"), dpi=130, bbox_inches="tight")
        plt.close(fig)
    except Exception as ex:
        print("  (physical corner skipped:", ex, ")")


def _make_plots(args, t_obs, t_err, windows, flat, n_fixed, names):
    label = os.path.basename(os.path.normpath(args.output)).upper()
    n_map = n_fixed
    t0_ref = float(np.median(flat[:, 0]))
    P_ref = float(np.median(flat[:, 1]))
    fsys_med = 10.0 ** float(np.median(flat[:, names.index("log_fsys")])) if "log_fsys" in names else 0.0
    terr = np.sqrt(np.asarray(t_err, float) ** 2 + (fsys_med * P_ref) ** 2 + args.sys_err ** 2)
    ng = np.arange(int(n_map.min()) - 2, int(n_map.max()) + 3)

    # representative sample nearest the marginal medians (phase-wrapped) for the residual panel
    med = np.median(flat, axis=0); sd = np.std(flat, axis=0); sd[sd == 0] = 1.0; diff = flat - med
    for j in (names.index("omega0"), names.index("psi0")):
        diff[:, j] = (diff[:, j] + np.pi) % (2 * np.pi) - np.pi
    trep = to_model_theta(flat[int(np.argmin(np.sum((diff / sd) ** 2, axis=1)))])
    tmod_rep = trep[0] + n_map * trep[1] + oc_of_n(n_map, *trep[1:])[0]

    # (1) O-C diagram: 100 posterior draws (each a real trajectory) on a common median ephemeris
    ndraw = min(100, len(flat))
    draws = flat[np.random.default_rng(1).integers(0, len(flat), ndraw)]
    oc_obs = t_obs - (t0_ref + n_map * P_ref)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for th in draws:
        tm = to_model_theta(th)
        try:
            oc = tm[0] + ng * tm[1] + oc_of_n(ng, *tm[1:])[0] - (t0_ref + ng * P_ref)
            ax.plot(ng, oc / 60, "-", color="C3", lw=0.5, alpha=0.12)
        except Exception:
            pass
    ax.plot([], [], "-", color="C3", lw=1.2, alpha=0.7, label=f"{ndraw} posterior draws")
    ax.errorbar(n_map, oc_obs / 60, yerr=terr / 60, fmt="o", ms=5, color="C0", zorder=5, label=label)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("cycle number $n$ (assigned by the fit)"); ax.set_ylabel("O$-$C [min]")
    ax.set_title(f"{label}: analytic direct-timing fit, {ndraw} posterior draws vs median ephemeris", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(args.output, "oc_diagram.png"), dpi=140); plt.close(fig)

    # (2) timing residuals: data - representative-sample model
    resid = t_obs - tmod_rep
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    ax.errorbar(t_obs / 86400, resid, yerr=terr, fmt="ok", ms=5)
    ax.axhline(0, ls="--", color="k", lw=0.8)
    if windows is not None:
        for a, b in windows:
            ax.axvspan(a / 86400, b / 86400, color="C2", alpha=0.08)
    chi2 = float(np.sum((resid / terr) ** 2)); ndof = len(t_obs) - len(names)
    ax.set_xlabel("time [days]"); ax.set_ylabel("data $-$ model [s]")
    ax.set_title(f"Timing residuals (representative sample): $\\chi^2$={chi2:.1f}, dof={ndof}, "
                 f"$\\chi^2/$dof={chi2/max(ndof,1):.2f}", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(args.output, "timing_residuals.png"), dpi=140); plt.close(fig)

    # (3) corner (log10 N_aps, N_nod for readability)
    try:
        import corner
        show = flat.copy(); labels = list(names)
        for k in ("N_aps", "N_nod"):
            j = names.index(k); show[:, j] = np.log10(show[:, j]); labels[j] = f"log10 {k}"
        fig = corner.corner(show, labels=labels, show_titles=True, title_fmt=".3g",
                            quantiles=[0.16, 0.5, 0.84], bins=40)
        fig.savefig(os.path.join(args.output, "corner.png"), dpi=130, bbox_inches="tight"); plt.close(fig)
    except Exception as ex:
        print("  (corner plot skipped:", ex, ")")


if __name__ == "__main__":
    main()
