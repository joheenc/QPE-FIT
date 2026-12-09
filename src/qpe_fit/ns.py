"""UltraNest nested-sampling fit of QPE eruption TIMES with the fast analytic star-disk-collision
timing model (:mod:`qpe_fit.analytic`, Mummery's note S6).

Invoked via ``qpe-fit --sampler ns`` (see :mod:`qpe_fit.cli`), or ``ns.main()``.  This is the same
analytic model and likelihood as the default emcee path (``qpe-fit --sampler mcmc``,
:mod:`qpe_fit.mcmc`); nested sampling additionally returns the Bayesian evidence log Z (useful for
model comparison, e.g. with/without a fitted systematic).  The likelihood, cycle fixing, and outputs
are shared through :mod:`qpe_fit.analytic_fit`; only the unit-cube prior transform is specific here.

As in the emcee path, the integer cycle number of each eruption is fixed ONCE by phase connection --
from an ``--init`` guess, or by the blind data-driven auto-seed (:mod:`qpe_fit.seed`) when none is
given -- and held fixed so the likelihood is smooth.  The Kerr-bound ``chi`` constraint (if present in
the priors) enters as a hard likelihood cut (see :func:`qpe_fit.analytic_fit.make_loglike`).
"""
import os
# HDF5 file locking fails with EAGAIN on cloud-synced filesystems (Dropbox holds transient
# locks on points.hdf5 while hashing); locking is unnecessary here (one writer per run dir).
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import argparse

import numpy as np

from . import analytic, seed, analytic_fit
from .analytic import to_model_theta

CORE_PARAMS = analytic_fit.CORE_PARAMS


def make_prior_transform(priors, names):
    """Per-parameter unit-cube -> parameter transform for UltraNest.

    Each prior entry may set "type": "uniform" (default) over [lo, hi], or "log" (log-uniform over
    [lo, hi], lo, hi > 0).  Wrapped (periodic) params use the uniform map; their periodicity is handled
    by UltraNest's ``wrapped_params``.
    """
    specs = [(priors[k].get("type", "uniform"), float(priors[k]["bounds"][0]), float(priors[k]["bounds"][1]))
             for k in names]

    def transform(cube):
        cube = np.atleast_2d(cube)
        if cube.shape[1] != len(specs) and cube.shape[0] == len(specs):
            cube = cube.T
        out = np.empty_like(cube)
        for i, (ptype, lo, hi) in enumerate(specs):
            u = cube[:, i]
            if ptype == "uniform":
                out[:, i] = lo + u * (hi - lo)
            elif ptype == "log":
                llo, lhi = np.log10(lo), np.log10(hi)
                out[:, i] = 10.0 ** (llo + u * (lhi - llo))
            else:
                raise ValueError(f"unknown prior type {ptype!r} for parameter {names[i]!r}")
        return out

    return transform


def _fix_cycles(args, names, priors, t_obs, t_err, chi_bounds):
    """Fix the integer cycle numbers by phase connection: from ``--init`` if given, else the blind
    data-driven auto-seed.  Nested sampling explores the parameters through the cube, so only the
    fixed cycles ``n_fixed`` are needed from the seed (not its covariance)."""
    if args.init:
        theta0 = analytic_fit.build_theta0(args.init, names, priors, t_obs)
        n_fixed = analytic.assign_cycles(t_obs, to_model_theta(theta0[:9]))
        print(f"fixed cycle numbers (from --init): {n_fixed.astype(int)}")
    else:
        core_lo = np.array([priors[k]["bounds"][0] for k in CORE_PARAMS], float)
        core_hi = np.array([priors[k]["bounds"][1] for k in CORE_PARAMS], float)
        print(f"auto-seed: period scan ({args.scan_pts} pts) + MAP ({args.n_nod_scan} N_nod nodes "
              f"x {args.map_starts} starts) to fix cycles...")
        _, _, _, n_fixed, Pbest = seed.auto_seed(
            t_obs, t_err, core_lo, core_hi, priors["P"]["bounds"][0], priors["P"]["bounds"][1],
            scan_pts=args.scan_pts, n_nod_pts=args.n_nod_scan, starts=args.map_starts, seed=args.seed,
            chi_bounds=chi_bounds)
        print(f"  P_scan={Pbest:.2f}s  fixed cycle numbers: {n_fixed.astype(int)}")
    return n_fixed


def main(argv=None):
    import ultranest
    from ultranest.popstepsampler import (
        PopulationSimpleSliceSampler, PopulationSliceSampler, PopulationRandomWalkSampler,
        generate_region_oriented_direction, generate_random_direction,
        generate_mixture_random_direction, generate_cube_oriented_direction)
    direction_funcs = {'region': generate_region_oriented_direction, 'random': generate_random_direction,
                       'mixture': generate_mixture_random_direction, 'cube': generate_cube_oriented_direction}
    region_classes = {'mlfriends': ultranest.mlfriends.MLFriends, 'simple': ultranest.mlfriends.SimpleRegion,
                      'ellipsoid': ultranest.mlfriends.RobustEllipsoidRegion}
    samplers = {'none': None, 'slice': PopulationSimpleSliceSampler, 'harm': PopulationSliceSampler,
                'rwalk': PopulationRandomWalkSampler}

    ap = argparse.ArgumentParser(
        prog="qpe-fit --sampler ns",
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--timings", default="timings.txt", help="QPE eruption times, one per line [s]")
    ap.add_argument("--errors", default="errors.txt", help="timing errors, one per line [s]")
    ap.add_argument("--windows", default="windows.txt", help="observation windows (start stop per line) [s]")
    ap.add_argument("--priors", default="priors.json", help="prior bounds/types (JSON)")
    ap.add_argument("--init", default=None, help="initial-guess parameters (JSON); optional (blind auto-seed otherwise)")
    ap.add_argument("--output", default="ns_fit", help="sampling output directory (UltraNest log_dir)")
    ap.add_argument("--sys-err", type=float, default=0.0,
                    help="fixed systematic error [s] added in quadrature (ignored if log_fsys is in the priors)")
    ap.add_argument("--matching", choices=["fixed", "dynamic"], default="fixed",
                    help="eruption<->model matching: 'fixed' integer cycles (fixed once by phase "
                         "connection; smooth likelihood, previous behaviour) or 'dynamic' "
                         "window-local nearest-crossing matching (cycle-count-independent; "
                         "immune to a mis-assigned cross-gap count)")
    ap.add_argument("--windows-mode", choices=["plot", "penalty"], default="plot",
                    help="'penalty': add the observing-window censoring term -- every model "
                         "crossing inside a window must be claimed by an observed eruption "
                         "(+ln pdet) or costs ln(1-pdet); 'plot' (default): windows only drawn")
    ap.add_argument("--pdet", type=float, default=0.9,
                    help="per-crossing detection probability for --windows-mode penalty")
    ap.add_argument("--scan-pts", type=int, default=8000, help="period-scan grid points (cycle-fixing, used when no --init)")
    ap.add_argument("--n-nod-scan", type=int, default=12, help="cycle-fixing MAP multi-start nodes over N_nod; 1 = single start")
    ap.add_argument("--map-starts", type=int, default=3, help="cycle-fixing MAP random restarts per N_nod node")
    ap.add_argument("--seed", type=int, default=42)
    # UltraNest controls
    ap.add_argument("--stepsampler", choices=samplers.keys(), default="slice",
                    help="step sampler: none, slice, harm, rwalk")
    ap.add_argument("--direction", choices=direction_funcs.keys(), default="region",
                    help="step-sampling direction function: region, random, mixture, cube")
    ap.add_argument("--region", choices=region_classes.keys(), default="simple",
                    help="region class: mlfriends, simple, ellipsoid")
    ap.add_argument("--popsize", type=int, default=256, help="step-sampling population size")
    ap.add_argument("--nsteps", type=int, default=256, help="step-sampling number of steps")
    ap.add_argument("--nlive", type=int, default=600, help="minimum number of live points")
    ap.add_argument("--dkl", type=float, default=0.5, help="target posterior uncertainty (KL divergence, nats)")
    ap.add_argument("--frac-remain", type=float, default=0.01, help="stop when this fraction of the integral remains")
    ap.add_argument("--min-ess", type=int, default=400, help="minimum effective sample size")
    args = ap.parse_args(argv)

    os.makedirs(args.output, exist_ok=True)
    priors, names, chi_bounds, jitter, warp, se_bounds = analytic_fit.load_priors(args.priors)
    if chi_bounds:
        print(f"Kerr-bound prior: enforcing {chi_bounds[0]:g} <= spin chi <= {chi_bounds[1]:g} "
              f"(joint weak-field constraint on N_aps, N_nod)")
    if se_bounds:
        print(f"EXACT-Kerr spin prior: {se_bounds[0]:g} <= a_star <= {se_bounds[1]:g} "
              f"(unreachable (N_aps, N_nod) combinations rejected)")
    if warp:
        print("warp mode: theta_warp/r_warp sampled; local tilt beta(r_cross) from the warp profile")
    t_obs, t_err, windows = analytic_fit.load_data(args.timings, args.errors, args.windows)
    baseline = (t_obs[-1] - t_obs[0]) / 86400.0
    print(f"{len(t_obs)} eruptions, baseline {baseline:.1f} d; "
          f"systematic: {'fitted (log_fsys)' if jitter else f'{args.sys_err:.0f} s fixed'}; "
          f"matching: {args.matching}"
          + (f"; window censoring pdet={args.pdet:g}" if args.windows_mode == "penalty" else ""))
    if args.windows_mode == "penalty" and windows is None:
        raise SystemExit(f"--windows-mode penalty needs a readable windows file ({args.windows})")

    # dynamic matching needs no cycle fixing (the likelihood re-matches at every call)
    n_fixed = (np.zeros(len(t_obs)) if args.matching == "dynamic"
               else _fix_cycles(args, names, priors, t_obs, t_err, chi_bounds))

    base_loglike = analytic_fit.make_loglike(
        t_obs, t_err, names, n_fixed, args.sys_err, chi_bounds,
        warp=warp, matching=args.matching, spin_exact_bounds=se_bounds,
        windows=(windows if args.windows_mode == "penalty" else None), pdet=args.pdet)

    def loglike(params):
        # UltraNest wants finite log-likelihoods; map the model's -inf (Kerr-bound / non-finite) to a
        # large negative number, as the geodesic path did.
        ll = base_loglike(params)
        return np.where(np.isfinite(ll), ll, -1e30).astype(np.float64)

    transform = make_prior_transform(priors, names)
    wrapped = [priors[k].get("wrapped", False) for k in names]

    print(f"UltraNest: ndim={len(names)} ({', '.join(names)}), nlive>={args.nlive}")
    sampler = ultranest.ReactiveNestedSampler(
        names, loglike, transform, log_dir=args.output, resume="resume",
        vectorized=True, wrapped_params=wrapped)
    if samplers[args.stepsampler]:
        sampler.stepsampler = samplers[args.stepsampler](
            popsize=args.popsize, nsteps=args.nsteps,
            generate_direction=direction_funcs[args.direction])
    result = sampler.run(dKL=args.dkl, min_num_live_points=args.nlive, frac_remain=args.frac_remain,
                         min_ess=args.min_ess, region_class=region_classes[args.region])
    sampler.print_results()

    flat = np.asarray(result["samples"])
    theta_map = np.asarray(result["maximum_likelihood"]["point"], float)
    logz, logzerr = float(result["logz"]), float(result["logzerr"])

    if args.matching == "dynamic":
        # cycles were never fixed; derive them from the max-likelihood point for the plots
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

    summary = analytic_fit.summarise(flat, theta_map, names, {"logz": logz, "logzerr": logzerr})
    analytic_fit.save_physical(flat, names, args.output, exact=(warp or se_bounds is not None))
    np.save(os.path.join(args.output, "samples.npy"), flat)
    import json
    with open(os.path.join(args.output, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    analytic_fit.make_plots(args.output, t_obs, t_err, windows, flat, n_fixed, names, args.sys_err)
    print(f"\nlog Z = {logz:.2f} +/- {logzerr:.2f}")
    print(f"wrote {args.output}/: samples.npy, summary.json, physical_summary.json, "
          f"oc_diagram.png, timing_residuals.png, corner.png, physical_corner.png (+ UltraNest run dirs)")


if __name__ == "__main__":
    main()
