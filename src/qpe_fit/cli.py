"""Unified ``qpe-fit`` entry point.

    qpe-fit --model {geodesic,analytic} --sampler {ns,mcmc} [model/sampler-specific options...]

  * ``--model geodesic --sampler ns``   (default): post-Newtonian Kerr trajectory + UltraNest
                                          nested sampling  (:mod:`qpe_fit.ns`).
  * ``--model analytic --sampler mcmc`` : fast closed-form nodal/apsidal timing model + emcee,
                                          fit directly in time space  (:mod:`qpe_fit.mcmc`).

``--sampler`` defaults to ``ns`` for the geodesic model and ``mcmc`` for the analytic model.  All
remaining options are forwarded to the selected backend; run e.g.
``qpe-fit --model analytic --sampler mcmc --help`` for that backend's options.
"""
import argparse
import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    # add_help=False so -h/--help is forwarded to the selected backend's parser.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--model", choices=["geodesic", "analytic"], default="geodesic")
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
        "'--model geodesic --sampler ns' (default) and '--model analytic --sampler mcmc'.")


if __name__ == "__main__":
    main()
