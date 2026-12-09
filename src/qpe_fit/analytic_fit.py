"""Shared scaffolding for fitting the analytic QPE eruption-timing model (:mod:`qpe_fit.analytic`)
with *either* sampler -- emcee (:mod:`qpe_fit.mcmc`) or UltraNest nested sampling (:mod:`qpe_fit.ns`).

Both drivers share the same priors schema, phase-connection / fixed cycle numbers, vectorised
time-space Gaussian likelihood, and outputs (summary, weak-field physical inversion, corner / O-C /
residual plots).  Only the genuinely sampler-specific pieces live in the drivers: emcee's walker
seeding + box/Jacobian log-prior wrapper, and UltraNest's unit-cube prior transform.
"""
import os
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import analytic
from .analytic import TWO_PI, oc_of_n, oc_vectorized, to_model_theta

CORE_PARAMS = analytic.PARAM_NAMES        # the 9 required parameters, in canonical vector order


# ---------------------------------------------------------------------------
# Priors and data
# ---------------------------------------------------------------------------

def load_priors(path):
    """Parse the priors JSON -> ``(priors, names, chi_bounds, jitter, warp, spin_exact_bounds)``.

    ``names`` is the canonical parameter layout: the 9 core params, plus ``"r_warp"`` iff warp mode
    (below), plus ``"log_fsys"`` iff present (fitting the white-noise systematic
    sigma_sys = 10^log_fsys * P).

    WARP mode: supply ``"theta_warp"`` INSTEAD of ``"beta"`` (plus a ``"r_warp"`` entry).  The tilt
    slot then holds the maximum warp tilt theta_warp [deg] and the local crossing tilt follows the
    warp profile beta(r) = arcsin(sin(theta_warp) exp(-2 sqrt(r_warp/r))) at the instantaneous
    crossing radius (see :func:`qpe_fit.analytic.eruption_times_precise`).  Warp mode requires the
    exact-Kerr inversion (the crossing radius needs a_rg), so it always uses the precise model.

    Constraint (non-sampled) entries:
      * ``"chi"``/``"spin"``: joint Kerr bound on the WEAK-FIELD spin chi(N_aps, N_nod)
        (:func:`qpe_fit.analytic.spin`) -> ``chi_bounds`` (lo, hi) or ``None``.
      * ``"spin_exact"``: bound on the EXACT-Kerr spin a_star from the full inversion
        (:func:`qpe_fit.kerr.physical_from_ratios`; also rejects (N_aps, N_nod) combinations that
        are unreachable inside the Kerr bound) -> ``spin_exact_bounds`` (lo, hi) or ``None``.
    """
    with open(path) as f:
        priors = json.load(f)
    raw = list(priors.keys())
    chi_key = next((k for k in ("chi", "spin") if k in raw), None)
    chi_bounds = tuple(float(b) for b in priors[chi_key]["bounds"]) if chi_key else None
    se_bounds = tuple(float(b) for b in priors["spin_exact"]["bounds"]) if "spin_exact" in raw else None
    sampled = [k for k in raw if k not in (chi_key, "spin_exact")]
    warp = "theta_warp" in sampled
    core = [("theta_warp" if k == "beta" and warp else k) for k in CORE_PARAMS]
    if warp:
        if "beta" in sampled:
            raise SystemExit(f"priors {path}: give either 'beta' (flat tilt) or 'theta_warp' (warp "
                             f"profile), not both")
        if "r_warp" not in sampled:
            raise SystemExit(f"priors {path}: warp mode ('theta_warp') also needs an 'r_warp' entry")
    missing = [k for k in core if k not in sampled]
    if missing:
        raise SystemExit(f"priors {path} missing required parameter(s): {', '.join(missing)}")
    allowed = set(core) | {"log_fsys"} | ({"r_warp"} if warp else set())
    extra = [k for k in sampled if k not in allowed]
    if extra:
        raise SystemExit(f"unknown prior parameter(s): {', '.join(extra)} (the 9 core params "
                         f"['theta_warp' replacing 'beta' in warp mode], optional 'r_warp' [warp], "
                         f"'log_fsys', and 'chi'/'spin'/'spin_exact' constraints are allowed)")
    names = core + (["r_warp"] if warp else []) + (["log_fsys"] if "log_fsys" in sampled else [])
    return priors, names, chi_bounds, ("log_fsys" in names), warp, se_bounds


def load_data(timings, errors, windows_path):
    """Load eruption times / errors (sorted by time) and optional observation windows (plot only)."""
    t_obs = np.loadtxt(timings)
    t_err = np.loadtxt(errors)
    order = np.argsort(t_obs)
    t_obs, t_err = t_obs[order], t_err[order]
    windows = np.loadtxt(windows_path, ndmin=2) if os.path.exists(windows_path) else None
    return t_obs, t_err, windows


def build_theta0(init_path, names, priors, t_obs):
    """Initial parameter vector over ``names``.  From an ``--init`` JSON if given, else a heuristic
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


# ---------------------------------------------------------------------------
# Likelihood (sampler-agnostic)
# ---------------------------------------------------------------------------

def make_loglike(t_obs, t_err, names, n_fixed, sys_err, chi_bounds=None, *,
                 warp=False, matching="fixed", spin_exact_bounds=None,
                 windows=None, pdet=0.9, separatrix_deg=0.5):
    """Time-space Gaussian log-LIKELIHOOD, shared by both samplers.

    Returns ``loglike(params)`` where ``params`` is ``(nw, ndim)`` over ``names`` and the result is
    the ``(nw,)`` log-likelihood.  The prior is NOT included here -- emcee adds its box/Jacobian
    log-prior on top (:func:`qpe_fit.mcmc.make_log_prob`); UltraNest supplies it through the cube
    transform.  Systematic error is sigma_sys = 10^log_fsys * P if ``"log_fsys"`` is sampled, else
    the fixed ``sys_err`` [s].

    Two model paths:

    * DEFAULT (``warp=False, matching="fixed", spin_exact_bounds=None, windows=None``): the original
      vectorised fast model at FIXED cycle numbers ``n_fixed`` (mean-cycle precession phases) --
      bit-identical to previous releases.  ``chi_bounds`` is the weak-field Kerr-bound cut.

    * PRECISE (any of ``warp`` / ``matching="dynamic"`` / ``spin_exact_bounds`` / ``windows`` set):
      per-row loop over :func:`qpe_fit.analytic.eruption_times_precise` (crossing-time precession
      phases; warp profile if ``warp``).  ~0.5-1 ms per row instead of ~1 us, still fast enough for
      nested sampling.  Options:

        - ``matching="dynamic"``: window-local dynamic matching (each observed eruption matched to
          the nearest model crossing; :func:`qpe_fit.analytic.matched_resid`) -- immune to a
          mis-assigned cross-gap cycle count.  ``n_fixed`` is ignored.
        - ``spin_exact_bounds`` (lo, hi): hard cut on the EXACT-Kerr spin a_star from
          :func:`qpe_fit.kerr.physical_from_ratios`; (N_aps, N_nod) combinations unreachable in
          Kerr are rejected.  The inversion runs once per row and its a_rg also feeds the warp.
        - ``windows`` (nwin, 2) + ``pdet``: observing-window censoring term.  Every model crossing
          inside a window is either claimed by an observed eruption (+ln pdet) or a MISS
          (+ln(1-pdet)): a mode that predicts eruptions where we looked and saw none is penalised.
        - ``separatrix_deg``: reject |tilt - incl| < this (deg): the crossing amplitude -> P/4 there
          and the arctan is ill-conditioned (reference prior).  Applies to the precise path only.
    """
    idx = {k: names.index(k) for k in names}
    jitter = "log_fsys" in names
    var = np.asarray(t_err, float) ** 2 + float(sys_err) ** 2
    tob = np.asarray(t_obs, float)
    precise = warp or (matching != "fixed") or (spin_exact_bounds is not None) or (windows is not None)
    tilt_key = "theta_warp" if warp else "beta"

    if not precise:
        n = np.asarray(n_fixed, float)
        # Contiguous cycle grid so chi_n can be unwrapped (winding-safe in the circulation regime);
        # the observed cycles are indexed back out via ``cols``.  Cycles fixed -> grid constant.
        nmin = int(np.floor(n.min()))
        grid = np.arange(nmin, int(np.ceil(n.max())) + 1, dtype=float)
        cols = np.rint(n).astype(int) - nmin

        def loglike(params):
            pp = np.atleast_2d(np.asarray(params, float))
            with np.errstate(all="ignore"):
                P = pp[:, idx["P"]:idx["P"] + 1]
                oc = oc_vectorized(P, pp[:, idx["e"]:idx["e"] + 1], pp[:, idx["N_aps"]:idx["N_aps"] + 1],
                                   pp[:, idx["omega0"]:idx["omega0"] + 1],
                                   np.radians(pp[:, idx["beta"]:idx["beta"] + 1]),
                                   np.radians(pp[:, idx["incl"]:idx["incl"] + 1]),
                                   pp[:, idx["N_nod"]:idx["N_nod"] + 1],
                                   pp[:, idx["psi0"]:idx["psi0"] + 1], n, grid, cols)
                model = pp[:, idx["t0"]:idx["t0"] + 1] + n[None, :] * P + oc
                s2 = var[None, :] + ((10.0 ** pp[:, idx["log_fsys"]:idx["log_fsys"] + 1] * P) ** 2 if jitter else 0.0)
                ll = -0.5 * np.sum((tob[None, :] - model) ** 2 / s2 + np.log(TWO_PI * s2), axis=1)
                if chi_bounds is not None:
                    chi_spin = analytic.spin(pp[:, idx["N_aps"]], pp[:, idx["N_nod"]])
                    bad = ~np.isfinite(chi_spin) | (chi_spin < chi_bounds[0]) | (chi_spin > chi_bounds[1])
                    ll = np.where(bad, -np.inf, ll)
            return np.where(np.isfinite(ll), ll, -np.inf)

        return loglike

    # ---------------- precise path ----------------
    from . import kerr
    need_inv = warp or (spin_exact_bounds is not None)
    n_fix = None if matching == "dynamic" else np.asarray(n_fixed, float)
    win = None if windows is None else np.asarray(windows, float).reshape(-1, 2)
    ln_det = np.log(pdet) if win is not None else 0.0
    ln_miss = np.log(max(1.0 - pdet, 1e-12)) if win is not None else 0.0

    def _row(row):
        t0, P = row[idx["t0"]], row[idx["P"]]
        e, Na = row[idx["e"]], row[idx["N_aps"]]
        om0, psi0 = row[idx["omega0"]], row[idx["psi0"]]
        tilt_d, incl_d = row[idx[tilt_key]], row[idx["incl"]]
        Nn = row[idx["N_nod"]]
        if not (np.isfinite(P) and P > 0 and Na > 1 and Nn > 1 and 0 <= e < 1):
            return -np.inf
        if abs(tilt_d - incl_d) < separatrix_deg:
            return -np.inf
        if chi_bounds is not None:
            c = analytic.spin(Na, Nn)
            if not np.isfinite(c) or not (chi_bounds[0] <= c <= chi_bounds[1]):
                return -np.inf
        a_rg = None
        if need_inv:
            _, a_star, a_rg = kerr.physical_from_ratios(P, Na, Nn, e, incl_d)
            if not np.isfinite(a_star):
                return -np.inf                       # unreachable inside the Kerr bound
            if spin_exact_bounds is not None and not (spin_exact_bounds[0] <= a_star <= spin_exact_bounds[1]):
                return -np.inf
        r_w = row[idx["r_warp"]] if warp else None
        tilt, incl = np.radians(tilt_d), np.radians(incl_d)
        try:
            if n_fix is None:
                resid, cyc, tm = analytic.matched_resid(tob, t0, P, e, Na, om0, tilt, incl, Nn, psi0,
                                                        r_warp=r_w, a_rg=a_rg)
                if resid is None:
                    return -np.inf
            else:
                model = analytic.eruption_times_precise(n_fix, t0, P, e, Na, om0, tilt, incl, Nn, psi0,
                                                        r_warp=r_w, a_rg=a_rg)
                resid, cyc, tm = tob - model, n_fix, None
        except Exception:
            return -np.inf
        if not np.all(np.isfinite(resid)):
            return -np.inf
        s2 = var + ((10.0 ** row[idx["log_fsys"]] * P) ** 2 if jitter else 0.0)
        ll = -0.5 * float(np.sum(resid ** 2 / s2 + np.log(TWO_PI * s2)))
        if win is not None:
            if tm is None:                           # fixed matching: build the crossing sequence
                _, _, tm = analytic.matched_resid(tob, t0, P, e, Na, om0, tilt, incl, Nn, psi0,
                                                  r_warp=r_w, a_rg=a_rg)
                if tm is None:
                    return -np.inf
            inw = np.zeros(len(tm), bool)
            for w0, w1 in win:
                k0, k1 = np.searchsorted(tm, (w0, w1))
                inw[k0:k1] = True
            # a crossing is "claimed" if it is the nearest crossing to some observed eruption
            # (mode-independent; identical to the dynamic matching when that is in use)
            j = np.clip(np.searchsorted(tm, tob), 1, len(tm) - 1)
            near = np.where(np.abs(tob - tm[j - 1]) <= np.abs(tob - tm[j]), j - 1, j)
            claimed = np.zeros(len(tm), bool)
            claimed[near] = True
            n_det = int(np.sum(inw & claimed))
            n_miss = int(np.sum(inw & ~claimed))
            ll += n_det * ln_det + n_miss * ln_miss
        return ll if np.isfinite(ll) else -np.inf

    def loglike(params):
        pp = np.atleast_2d(np.asarray(params, float))
        with np.errstate(all="ignore"):
            out = np.array([_row(r) for r in pp])
        return out

    return loglike


# ---------------------------------------------------------------------------
# Outputs: summary, physical inversion, plots
# ---------------------------------------------------------------------------

def summarise(flat, theta_map, names, stats):
    """Percentile summary + derived timing quantities -> summary dict (also printed).

    ``stats`` is a dict of sampler-specific scalars (emcee: acceptance / autocorr; nested sampling:
    logz / logzerr) that are printed and stored under ``summary['_derived']``.
    """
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
    # warp mode: the tilt slot holds theta_warp (the warp AMPLITUDE); the local crossing tilt
    # beta(r) <= theta_warp, so the derived nodal amplitude below is an upper bound there.
    tilt_key = "theta_warp" if "theta_warp" in names else "beta"
    beta = np.radians(flat[:, names.index(tilt_key)])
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
    summary["_derived"].update({"frac_libration": float(np.mean(ratio < 1.0)),
                                "n_samples": int(flat.shape[0]),
                                **{k: float(v) for k, v in stats.items()}})
    print("\nderived (median [16, 84]):")
    for k, v in derived.items():
        qv = np.percentile(v, [16, 50, 84])
        print(f"  {k:<20} {qv[1]: .4g}  [{qv[0]:.4g}, {qv[2]:.4g}]")
    print(f"  regime: {np.mean(ratio < 1.0)*100:.0f}% of posterior is libration (sin beta < sin i)")
    print("  " + " | ".join(f"{k} {v:.4g}" for k, v in stats.items()))
    return summary


def save_physical(flat, names, output, exact=False, max_exact=20000, seed=0):
    """SMBH physical inversion -> physical_summary.json (+ physical corner).

    ``exact=False`` (default, legacy): weak-field (leading-PN) inversion -- biased low in spin at
    QPE radii for near-maximal spins.  ``exact=True``: EXACT-Kerr inversion of each sample via
    :func:`qpe_fit.kerr.physical_from_ratios` (a ``max_exact``-row subsample for speed; samples
    whose (N_aps, N_nod) are unreachable inside the Kerr bound come back NaN and are reported as
    ``frac_unreachable``).  The weak-field numbers are always included for reference.
    """
    phys = analytic.physical_from_samples(flat, names)
    rows = [("p", phys["p"], "r_g"), ("a", phys["a"], "r_g"), ("chi", phys["chi"], ""),
            ("log10M", phys["logM"], ""), ("M", phys["M"] / 1e6, "1e6 Msun")]
    out = {}
    corner_cols = None
    if exact:
        from . import kerr
        rng = np.random.default_rng(seed)
        sub = rng.choice(len(flat), min(max_exact, len(flat)), replace=False)
        iP, iE = names.index("P"), names.index("e")
        iA, iN, iI = names.index("N_aps"), names.index("N_nod"), names.index("incl")
        inv = np.array([kerr.physical_from_ratios(flat[i, iP], flat[i, iA], flat[i, iN],
                                                  flat[i, iE], flat[i, iI]) for i in sub])
        ok = np.all(np.isfinite(inv), axis=1)
        out["frac_unreachable"] = float(1.0 - np.mean(ok))
        if ok.sum() >= 10:
            rows = [("a_star_exact", inv[ok, 1], ""), ("a_rg_exact", inv[ok, 2], "r_g"),
                    ("log10M_exact", inv[ok, 0], "")] + rows
            corner_cols = (np.column_stack([inv[ok, 0], inv[ok, 1], inv[ok, 2], flat[sub][ok, iE]]),
                           ["$\\log_{10} M$", "$a_\\star$ (exact)", "$a\\ [r_g]$", "$e$"])
        print(f"\nSMBH physical posteriors (EXACT-Kerr inversion; {ok.sum()}/{len(sub)} reachable):")
    else:
        print("\nSMBH physical posteriors (weak-field inversion):")
    for name, v, unit in rows:
        lo, med, hi = np.percentile(v, [16, 50, 84])
        print(f"  {name:<12} {med: .4g}  -{med-lo:.3g} +{hi-med:.3g}   {unit}")
        out[name] = {"median": float(med), "q16": float(lo), "q84": float(hi), "unit": unit}
    out["frac_chi_gt_1"] = float(np.mean(phys["chi"] > 1.0))
    out["_note"] = ("exact-Kerr inversion (qpe_fit.kerr); weak-field p/a/chi/M kept for reference"
                    if exact and corner_cols is not None else
                    "weak-field (leading-PN) inversion of note S6 relations; chi->1 indicates near-maximal spin")
    with open(os.path.join(output, "physical_summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    try:
        import corner
        if corner_cols is None:
            # p = a(1-e^2) is redundant with (a, e), so show only a and e alongside M and chi
            data = np.column_stack([phys["logM"], phys["chi"], phys["a"], flat[:, names.index("e")]])
            labels = ["$\\log_{10} M$", "spin $\\chi$", "$a\\ [r_g]$", "$e$"]
        else:
            data, labels = corner_cols
        fig = corner.corner(data, labels=labels, show_titles=True, title_fmt=".3g",
                            quantiles=[0.16, 0.5, 0.84], bins=50)
        np.array(fig.axes).reshape(4, 4)[1, 1].axvline(1.0, color="C3", ls="--", lw=1)  # Kerr bound (spin marginal)
        fig.savefig(os.path.join(output, "physical_corner.png"), dpi=130, bbox_inches="tight")
        plt.close(fig)
    except Exception as ex:
        print("  (physical corner skipped:", ex, ")")


def make_plots(output, t_obs, t_err, windows, flat, n_fixed, names, sys_err):
    """O-C diagram (posterior draws), timing residuals (representative sample), and the corner plot.

    Warp-mode chains ("r_warp" in ``names``) are evaluated with the PRECISE model (warp profile +
    crossing-time phases; needs the exact-Kerr a_rg per draw); flat-tilt chains keep the fast model.
    """
    label = os.path.basename(os.path.normpath(output)).upper()
    warp = "r_warp" in names
    n_map = n_fixed
    t0_ref = float(np.median(flat[:, 0]))
    P_ref = float(np.median(flat[:, 1]))
    fsys_med = 10.0 ** float(np.median(flat[:, names.index("log_fsys")])) if "log_fsys" in names else 0.0
    terr = np.sqrt(np.asarray(t_err, float) ** 2 + (fsys_med * P_ref) ** 2 + sys_err ** 2)
    ng = np.arange(int(n_map.min()) - 2, int(n_map.max()) + 3)

    def _predict(row, cyc):
        """Model eruption times at cycle numbers ``cyc`` for one sample row (warp-aware)."""
        if not warp:
            tm = to_model_theta(row)
            return tm[0] + cyc * tm[1] + oc_of_n(np.asarray(cyc, float), *tm[1:])[0]
        from . import kerr
        i = {k: names.index(k) for k in names}
        _, _, a_rg = kerr.physical_from_ratios(row[i["P"]], row[i["N_aps"]], row[i["N_nod"]],
                                               row[i["e"]], row[i["incl"]])
        return analytic.eruption_times_precise(
            np.asarray(cyc, float), row[i["t0"]], row[i["P"]], row[i["e"]], row[i["N_aps"]],
            row[i["omega0"]], np.radians(row[i["theta_warp"]]), np.radians(row[i["incl"]]),
            row[i["N_nod"]], row[i["psi0"]], r_warp=row[i["r_warp"]], a_rg=a_rg)

    # representative sample nearest the marginal medians (phase-wrapped) for the residual panel
    med = np.median(flat, axis=0); sd = np.std(flat, axis=0); sd[sd == 0] = 1.0; diff = flat - med
    for j in (names.index("omega0"), names.index("psi0")):
        diff[:, j] = (diff[:, j] + np.pi) % (2 * np.pi) - np.pi
    rep_row = flat[int(np.argmin(np.sum((diff / sd) ** 2, axis=1)))]
    tmod_rep = _predict(rep_row, n_map)

    # (1) O-C diagram: 100 posterior draws (each a real trajectory) on a common median ephemeris
    ndraw = min(100, len(flat))
    draws = flat[np.random.default_rng(1).integers(0, len(flat), ndraw)]
    oc_obs = t_obs - (t0_ref + n_map * P_ref)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for th in draws:
        try:
            oc = _predict(th, ng) - (t0_ref + ng * P_ref)
            ax.plot(ng, oc / 60, "-", color="C3", lw=0.5, alpha=0.12)
        except Exception:
            pass
    ax.plot([], [], "-", color="C3", lw=1.2, alpha=0.7, label=f"{ndraw} posterior draws")
    ax.errorbar(n_map, oc_obs / 60, yerr=terr / 60, fmt="o", ms=5, color="C0", zorder=5, label=label)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("cycle number $n$ (assigned by the fit)"); ax.set_ylabel("O$-$C [min]")
    ax.set_title(f"{label}: analytic direct-timing fit, {ndraw} posterior draws vs median ephemeris", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(output, "oc_diagram.png"), dpi=140); plt.close(fig)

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
    fig.tight_layout(); fig.savefig(os.path.join(output, "timing_residuals.png"), dpi=140); plt.close(fig)

    # (3) corner (log10 N_aps, N_nod for readability)
    try:
        import corner
        show = flat.copy(); labels = list(names)
        for k in ("N_aps", "N_nod"):
            j = names.index(k); show[:, j] = np.log10(show[:, j]); labels[j] = f"log10 {k}"
        fig = corner.corner(show, labels=labels, show_titles=True, title_fmt=".3g",
                            quantiles=[0.16, 0.5, 0.84], bins=40)
        fig.savefig(os.path.join(output, "corner.png"), dpi=130, bbox_inches="tight"); plt.close(fig)
    except Exception as ex:
        print("  (corner plot skipped:", ex, ")")
