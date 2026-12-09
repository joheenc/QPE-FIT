"""emcee fit of QPE eruption TIMES directly in time space, with the fast analytic star-disk-collision
timing model (:mod:`qpe_fit.analytic`, Mummery's note S6).

Invoked via ``qpe-fit --sampler mcmc`` (the default; see :mod:`qpe_fit.cli`), or ``mcmc.main()``.  The
same analytic model can also be fit by nested sampling (``qpe-fit --sampler ns``, :mod:`qpe_fit.ns`);
both samplers share the likelihood and outputs in :mod:`qpe_fit.analytic_fit`.

Design:

  * The integer cycle number of each observed eruption is assigned ONCE by phase connection and then
    held FIXED while sampling, so the likelihood is smooth in the parameters and the affine-invariant
    ensemble accepts.  P remains a free parameter, resolved by the data across the inter-observation
    gaps (time-space, not O-C-space).
  * Two seeding modes:
      - ``--init`` (a JSON guess): cycles are fixed from it and walkers are seeded in a small ball
        around it (a fraction of the prior / decade range per parameter).
      - no ``--init`` (blind fit): a data-driven auto-seed (period scan -> multi-start MAP -> Laplace
        covariance, :mod:`qpe_fit.seed`) fixes the cycles and seeds walkers from N(MAP, cov), aligning
        the ensemble with the thin-P / broad-shape ridge that otherwise starves acceptance.
  * Priors are read from a JSON file (schema shared with the nested-sampling path): each parameter has
    ``bounds`` and an optional ``type`` ("uniform" default, or "log" for a log-uniform prior).
    Including an extra ``log_fsys`` parameter turns on a fitted white-noise systematic
    sigma_sys = 10^log_fsys * P (the frozen-element ~10% model error, note S5); otherwise a fixed
    ``--sys-err`` is added in quadrature.  A ``chi``/``spin`` entry is a joint Kerr-bound constraint,
    not a sampled parameter (see :func:`qpe_fit.analytic_fit.load_priors`).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json
import argparse

import numpy as np

from . import analytic, seed, analytic_fit
from .analytic import TWO_PI, oc_of_n, to_model_theta

CORE_PARAMS = analytic_fit.CORE_PARAMS     # the 9 required parameters, in walker-vector order


# ---------------------------------------------------------------------------
# emcee log-posterior = shared log-likelihood + box/Jacobian log-prior
# ---------------------------------------------------------------------------

def make_log_prob(loglike, priors, names):
    """Wrap the shared analytic log-likelihood (:func:`qpe_fit.analytic_fit.make_loglike`) into the
    emcee vectorised log-POSTERIOR.  Uniform priors contribute a flat (box) density; "log"-type priors
    contribute the log-uniform Jacobian -log(x); hard bounds outside [lo, hi] -> -inf.

    Wrapped (periodic) params (phases) get NO hard [lo, hi] wall -- the model enters them only through
    sin/cos, so box-bounding them piles walkers at 0/2pi and kills mixing when the true phase sits near
    the wrap.  Only the non-wrapped params get a box cut.  (The Kerr-bound chi cut is inside ``loglike``.)
    """
    lo = np.array([priors[k]["bounds"][0] for k in names], float)
    hi = np.array([priors[k]["bounds"][1] for k in names], float)
    log_idx = [i for i, k in enumerate(names) if priors[k].get("type") == "log"]
    box = np.array([not priors[k].get("wrapped", False) for k in names])

    def log_prob(p):
        single = (np.ndim(p) == 1)
        pp = np.atleast_2d(p)
        ok = np.all((pp[:, box] >= lo[box]) & (pp[:, box] <= hi[box]), axis=1)
        with np.errstate(all="ignore"):
            ll = loglike(pp)
            lp = -np.sum(np.log(pp[:, log_idx]), axis=1) if log_idx else 0.0
            val = lp + ll
        val = np.where(ok & np.isfinite(val), val, -np.inf)
        return float(val[0]) if single else val

    return log_prob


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
        prog="qpe-fit --sampler mcmc",
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--timings", default="timings.txt", help="QPE eruption times, one per line [s]")
    ap.add_argument("--errors", default="errors.txt", help="timing errors, one per line [s]")
    ap.add_argument("--windows", default="windows.txt", help="observation windows (start stop per line) [s]; plot only")
    ap.add_argument("--priors", default="priors.json", help="prior bounds/types (JSON)")
    ap.add_argument("--init", default=None, help="initial-guess parameters (JSON); optional (blind auto-seed otherwise)")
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
    ap.add_argument("--matching", choices=["fixed", "dynamic"], default="fixed",
                    help="'fixed' integer cycles (previous behaviour) or 'dynamic' window-local "
                         "nearest-crossing matching (cycle-count-independent, per-row likelihood)")
    ap.add_argument("--windows-mode", choices=["plot", "penalty"], default="plot",
                    help="'penalty': observing-window censoring term (see qpe-fit --sampler ns --help)")
    ap.add_argument("--pdet", type=float, default=0.9,
                    help="per-crossing detection probability for --windows-mode penalty")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    import emcee
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.output, exist_ok=True)

    priors, names, chi_bounds, jitter, warp, se_bounds = analytic_fit.load_priors(args.priors)
    ndim = len(names)
    if chi_bounds:
        print(f"Kerr-bound prior: enforcing {chi_bounds[0]:g} <= spin chi <= {chi_bounds[1]:g} "
              f"(joint weak-field constraint on N_aps, N_nod)")
    if se_bounds:
        print(f"EXACT-Kerr spin prior: {se_bounds[0]:g} <= a_star <= {se_bounds[1]:g}")
    if warp and not args.init:
        raise SystemExit("warp mode ('theta_warp'/'r_warp' priors) needs --init for the emcee path "
                         "(the blind auto-seed only knows the flat-tilt model); or use --sampler ns.")

    t_obs, t_err, windows = analytic_fit.load_data(args.timings, args.errors, args.windows)
    baseline = (t_obs[-1] - t_obs[0]) / 86400.0
    print(f"{len(t_obs)} eruptions, baseline {baseline:.1f} d; "
          f"systematic: {'fitted (log_fsys)' if jitter else f'{args.sys_err:.0f} s fixed'}; "
          f"matching: {args.matching}"
          + (f"; window censoring pdet={args.pdet:g}" if args.windows_mode == "penalty" else ""))
    if args.windows_mode == "penalty" and windows is None:
        raise SystemExit(f"--windows-mode penalty needs a readable windows file ({args.windows})")
    lo = np.array([priors[k]["bounds"][0] for k in names], float)
    hi = np.array([priors[k]["bounds"][1] for k in names], float)
    eps = 1e-9 * (hi - lo)
    core_lo = np.array([priors[k]["bounds"][0] for k in CORE_PARAMS], float)
    core_hi = np.array([priors[k]["bounds"][1] for k in CORE_PARAMS], float)
    seed_cov = None

    if args.init:
        # Hand-supplied guess: fix cycles from it, seed an isotropic-fraction ball around it.
        # (Phase connection uses the fast flat-tilt model -- for a warp-mode init this treats
        # theta_warp as the tilt, which over-estimates the O-C amplitude but connects the same
        # cycles in practice; with --matching dynamic the cycles are not used at all.)
        theta0 = analytic_fit.build_theta0(args.init, names, priors, t_obs)
        n_fixed = (np.zeros(len(t_obs)) if args.matching == "dynamic"
                   else analytic.assign_cycles(t_obs, to_model_theta(theta0[:9])))
        p0 = init_ball(theta0, names, priors, args.nwalkers, args.ball_frac, rng)
        if args.matching != "dynamic":
            print(f"fixed cycle numbers (from --init): {n_fixed.astype(int)}")
    else:
        # Blind fit: data-driven auto-seed (period scan -> MAP -> Laplace covariance).  Walkers are
        # drawn from N(MAP, cov) so the ensemble starts aligned with the correlated, anisotropic ridge
        # (this is what fixes the ~0.1% acceptance of an isotropic ball).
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
    loglike = analytic_fit.make_loglike(
        t_obs, t_err, names, n_fixed, args.sys_err, chi_bounds,
        warp=warp, matching=args.matching, spin_exact_bounds=se_bounds,
        windows=(windows if args.windows_mode == "penalty" else None), pdet=args.pdet)
    log_prob = make_log_prob(loglike, priors, names)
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

    if args.matching == "dynamic":
        # cycles were never fixed; derive them from the MAP sample for the plots
        i = {k: names.index(k) for k in names}
        a_rg = None
        if warp:
            from . import kerr
            a_rg = kerr.physical_from_ratios(theta_map[i["P"]], theta_map[i["N_aps"]],
                                             theta_map[i["N_nod"]], theta_map[i["e"]],
                                             theta_map[i["incl"]])[2]
        _, n_fixed, _ = analytic.matched_resid(
            t_obs, theta_map[i["t0"]], theta_map[i["P"]], theta_map[i["e"]], theta_map[i["N_aps"]],
            theta_map[i["omega0"]], np.radians(theta_map[i["theta_warp" if warp else "beta"]]),
            np.radians(theta_map[i["incl"]]), theta_map[i["N_nod"]], theta_map[i["psi0"]],
            r_warp=(theta_map[i["r_warp"]] if warp else None), a_rg=a_rg)

    summary = analytic_fit.summarise(flat, theta_map, names, {"acceptance": acc, "autocorr_steps": tau})
    analytic_fit.save_physical(flat, names, args.output, exact=(warp or se_bounds is not None))
    np.save(os.path.join(args.output, "samples.npy"), flat)
    np.save(os.path.join(args.output, "logprob.npy"), logp)
    with open(os.path.join(args.output, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    analytic_fit.make_plots(args.output, t_obs, t_err, windows, flat, n_fixed, names, args.sys_err)
    print(f"\nwrote {args.output}/: samples.npy, logprob.npy, summary.json, physical_summary.json, "
          f"oc_diagram.png, timing_residuals.png, corner.png, physical_corner.png")


if __name__ == "__main__":
    main()
