"""Quenched microcanonical ensemble sampling.

    rho_E(x) ∝ pi(x) (E - U(x))_+^nu,   U = -log L,

stepped downward by SMC, giving Z = (1/Gamma(nu+1)) int Lambda_nu(E) e^-E dE
with Lambda_nu(E) = E_pi[(E - U)_+^nu] measured along the ladder.
"""
from importlib.metadata import PackageNotFoundError, version

from . import tempered
from .adapt import Drift, Gain
from .qes import (
    Result,
    anchor,
    exact_log_top,
    genealogy_logz_sd,
    hermite_log_integrate,
    log_integrate,
    posterior_sample,
    run,
)
from .level import ess_fraction, level_logdensity, level_logw, log_phi, next_level

try:
    __version__ = version("qes")
except PackageNotFoundError:
    __version__ = "0.0.0.dev0"

__all__ = [
    "__version__",
    "run",
    "Result",
    "posterior_sample",
    "anchor",
    "exact_log_top",
    "genealogy_logz_sd",
    "hermite_log_integrate",
    "log_integrate",
    "Gain",
    "Drift",
    "log_phi",
    "level_logdensity",
    "level_logw",
    "next_level",
    "ess_fraction",
    "tempered",
]
