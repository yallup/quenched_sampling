"""Mutation kernel: blackjax MALA or HMC, preconditioned by the score."""
from functools import partial
from typing import Callable

import jax
import jax.numpy as jnp
from jax import Array

from blackjax.mcmc import hmc, mala

from .adapt import dual_init, dual_update

KERNELS = ("mala", "hmc")
# limiting optimal acceptance rates: 0.574 for MALA (Roberts & Rosenthal 1998),
# 0.651 for HMC (Beskos et al. 2013)
ACC_TARGET = {"mala": 0.574, "hmc": 0.651}


def _transition(kernel: str, n_leapfrog: int):
    """The kernel as (key, state, logdensity, step_size) -> (state, acceptance),
    and its state type. Both states are (position, logdensity, grad); the
    metric is applied by rescaling coordinates, so each kernel runs in unit mass.

    A non-finite acceptance is counted as 0. The move it belongs to was already
    rejected (a NaN acceptance probability never accepts), but one NaN walker
    would otherwise turn the mean acceptance, then the step size, NaN for the
    rest of the run."""
    if kernel == "mala":
        step = mala.build_kernel()
        State = mala.MALAState
    elif kernel == "hmc":
        hmc_kernel = hmc.build_kernel()

        def step(key, state, logdensity, step_size):
            return hmc_kernel(key, state, logdensity, step_size,
                              jnp.ones_like(state.position), n_leapfrog)

        State = hmc.HMCState
    else:
        raise ValueError(f"kernel={kernel!r} is not one of {KERNELS}")

    def transition(key, state, logdensity, step_size):
        state, info = step(key, state, logdensity, step_size)
        acceptance = info.acceptance_rate
        return state, jnp.where(jnp.isfinite(acceptance), acceptance, 0.0)

    return transition, State


def _tiny(x: Array) -> Array:
    return jnp.finfo(jnp.asarray(x).dtype).tiny


def _log_metric(pattern: Array, log_g2: Array, weights: Array,
                ess_frac: Array) -> Array:
    """Diagonal log sd from per-walker score statistics, sd_j proportional to
    (E[g_j^2 / |g|^2])^{-1/2} / |g|, shrunk toward flat."""
    weights = weights / jnp.sum(weights)
    stat = jnp.sum(weights[:, None] * pattern, axis=0)
    flat = jnp.mean(stat)
    # noise counted per lineage, not per row: clones are not fresh samples
    M_eff = jnp.maximum(1.0, pattern.shape[0] * ess_frac)
    noise = jnp.mean(
        jnp.sum(weights[:, None] * (pattern - stat[None, :]) ** 2, axis=0)
    ) / M_eff
    shrink = jnp.clip(1.0 - noise / jnp.clip(jnp.var(stat), _tiny(stat)), 0.0, 1.0)
    stat = flat + shrink * (stat - flat)
    # median of |g|^2: its upper tail is the level-boundary divergence
    return -0.5 * (jnp.log(jnp.clip(stat, _tiny(stat))) + jnp.median(log_g2))


def build_mutation(logdensity_fn: Callable, n_steps: int, kernel: str = "mala",
                   n_leapfrog: int = 1,
                   symmetry: Callable | None = None) -> Callable:
    """Build n_steps transitions of the kernel per walker in the diagonal
    metric sd (n_leapfrog gradients per HMC transition), followed by an
    optional Metropolis involution move (`symmetry`, e.g. Z2 flip x -> -x).

    Returns a jitted (key, particles, E, step_size, sd, weights, ess_frac) ->
    (positions, mean acceptance, observed log sd).
    """

    transition, State = _transition(kernel, n_leapfrog)

    @jax.jit
    def mutate(key: Array, particles: Array, E: Array, step_size: Array,
               sd: Array, weights: Array, ess_frac: Array):
        def one_walker(key: Array, position: Array):
            logdensity = lambda y: logdensity_fn(y * sd, E)
            y0 = position / sd
            state = State(y0, *jax.value_and_grad(logdensity)(y0))

            def body(carry, key):
                state, pattern, log_g2 = carry
                state, acceptance = transition(key, state, logdensity, step_size)
                g = state.logdensity_grad / sd
                # rescale by max |g| before squaring so float32 never overflows
                # near a level boundary at large D
                g_max = jnp.clip(jnp.max(jnp.abs(g)), _tiny(g))
                gn2 = (g / g_max) ** 2
                tot_n = jnp.clip(jnp.sum(gn2), _tiny(gn2))
                log_tot = 2.0 * jnp.log(g_max) + jnp.log(tot_n)
                return (state, pattern + gn2 / tot_n, log_g2 + log_tot), acceptance

            init = (state, jnp.zeros_like(position), jnp.zeros((), position.dtype))
            (state, pattern, log_g2), acceptance = jax.lax.scan(
                body, init, jax.random.split(key, n_steps)
            )
            return (
                state.position * sd,
                pattern / n_steps,
                log_g2 / n_steps,
                jnp.mean(acceptance),
            )

        kmut, kcoin, kacc = jax.random.split(key, 3)
        keys = jax.random.split(kmut, particles.shape[0])
        positions, pattern, log_g2, acceptance = jax.vmap(one_walker)(keys, particles)
        if symmetry is not None:
            prop = jax.vmap(symmetry)(positions)
            ld_fn = jax.vmap(lambda p: logdensity_fn(p, E))
            lr = ld_fn(prop) - ld_fn(positions)
            coin = jax.random.bernoulli(kcoin, 0.5, (positions.shape[0],))
            u = jnp.log(jax.random.uniform(kacc, (positions.shape[0],)))
            positions = jnp.where((coin & (u < lr))[:, None], prop, positions)
        return positions, jnp.mean(acceptance), _log_metric(
            pattern, log_g2, weights, ess_frac)

    return mutate


def build_warmup(logdensity_fn: Callable, acc_target: float,
                 adapt_metric: bool, kernel: str = "mala",
                 n_leapfrog: int = 1) -> Callable:
    """Build the warmup at a fixed level: measure the metric once from the
    population's scores, then n single transitions in it, dual averaging the
    step size after each. n * n_leapfrog + 1 gradients per walker.

    Returns a jitted (key, particles, E, log_step, log_sd, n) ->
    (positions, log_step_bar, log_sd, acceptances).
    """

    transition, State = _transition(kernel, n_leapfrog)

    @partial(jax.jit, static_argnames=("n",))
    def warmup(key: Array, particles: Array, E: Array, log_step: Array,
               log_sd: Array, n: int):
        n_w = particles.shape[0]
        ld, g = jax.vmap(jax.value_and_grad(logdensity_fn), (0, None))(particles, E)
        if adapt_metric:
            g_max = jnp.clip(jnp.max(jnp.abs(g), axis=1), _tiny(g))
            gn2 = (g / g_max[:, None]) ** 2
            tot_n = jnp.clip(jnp.sum(gn2, axis=1), _tiny(gn2))
            log_tot = 2.0 * jnp.log(g_max) + jnp.log(tot_n)
            log_sd = _log_metric(gn2 / tot_n[:, None], log_tot,
                                 jnp.ones_like(tot_n), jnp.ones_like(E))
        sd = jnp.exp(log_sd)
        logdensity = lambda y: logdensity_fn(y * sd, E)
        # the measured score seeds the chains: grad_y log p(y sd) = sd g
        state = State(particles / sd, ld, g * sd)

        def body(carry, key):
            state, da = carry
            step = jnp.exp(da.log_step)
            state, acceptance = jax.vmap(
                lambda k, s: transition(k, s, logdensity, step)
            )(jax.random.split(key, n_w), state)
            acceptance = jnp.mean(acceptance)
            return (state, dual_update(da, acceptance, acc_target)), acceptance

        (state, da), acceptance = jax.lax.scan(
            body, (state, dual_init(log_step)), jax.random.split(key, n)
        )
        return state.position * sd, da.log_step_bar, log_sd, acceptance

    return warmup
