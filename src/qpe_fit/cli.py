"""Unified ``qpe-fit`` entry point: fit QPE eruption timings with the fast analytic timing model
(:mod:`qpe_fit.analytic`), using either sampler:

    qpe-fit [--sampler {mcmc,ns}] [sampler-specific options...]

  * ``--sampler mcmc`` (default): emcee affine-invariant ensemble MCMC in time space
                                  (:mod:`qpe_fit.mcmc`).
  * ``--sampler ns``            : UltraNest nested sampling; also returns the Bayesian evidence log Z
                                  (:mod:`qpe_fit.ns`).

Both fit the same analytic model and likelihood.  All remaining options are forwarded to the selected
backend; run e.g. ``qpe-fit --sampler ns --help`` for that backend's options.
"""
import argparse
import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    # add_help=False so -h/--help is forwarded to the selected backend's parser.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--sampler", choices=["mcmc", "ns"], default="mcmc")
    known, rest = pre.parse_known_args(argv)
    if known.sampler == "mcmc":
        from . import mcmc
        return mcmc.main(rest)
    from . import ns
    return ns.main(rest)


if __name__ == "__main__":
    main()
