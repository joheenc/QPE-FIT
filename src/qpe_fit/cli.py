"""Unified ``qpe-fit`` entry point.

    qpe-fit --model {geodesic,analytic} --sampler {ns,mcmc} [model/sampler-specific options...]

  * ``--model analytic --sampler mcmc`` (default): fast closed-form nodal/apsidal timing model +
                                          emcee, fit directly in time space  (:mod:`qpe_fit.mcmc`).
  * ``--model geodesic --sampler ns``   : post-Newtonian Kerr trajectory + UltraNest nested
                                          sampling  (:mod:`qpe_fit.ns`).

``--sampler`` defaults to ``mcmc`` for the analytic model and ``ns`` for the geodesic model.  All
remaining options are forwarded to the selected backend; run e.g.
``qpe-fit --model geodesic --sampler ns --help`` for that backend's options.
"""
import argparse
import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    # add_help=False so -h/--help is forwarded to the selected backend's parser.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--model", choices=["geodesic", "analytic"], default="analytic")
    pre.add_argument("--sampler", choices=["ns", "mcmc"], default=None)
    known, rest = pre.parse_known_args(argv)
    model = known.model
    sampler = known.sampler or ("ns" if model == "geodesic" else "mcmc")

    if model == "geodesic" and sampler == "ns":
        from . import ns
        return ns.main(rest)
    if model == "analytic" and sampler == "mcmc":
        from . import mcmc
        return mcmc.main(rest)
    raise SystemExit(
        f"--model {model} --sampler {sampler} is not implemented. Available combinations: "
        "'--model analytic --sampler mcmc' (default) and '--model geodesic --sampler ns'.")


if __name__ == "__main__":
    main()
