"""The quenched ladder: anchor, level loop, evidence estimator.

Each level mutates at E, dissects for E' < E, reweights, branches dead
walkers, and fully resamples only when the lineage-grouped ESS collapses.
Terminates on nested sampling's criterion, dlogz below the accumulated
integral.
"""
import math
from functools import partial
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.special import logsumexp

from blackjax.smc.ess import log_ess
from blackjax.smc.resampling import systematic
from blackjax.smc.solver import dichotomy

from .adapt import Drift, Gain, drift_init, drift_update
from .kernel import ACC_TARGET, KERNELS, build_mutation, build_warmup
from .level import (
    boundary,
    ess_fraction,
    level_logdensity,
    level_logw,
    log_phi,
    next_level,
)


class LadderState(NamedTuple):
    key: Array
    particles: Array
    log_W: Array  # carried log weights, reset to uniform on a full resample
    ancestor: Array  # lineage since the last full resample; the trigger reads it
    U: Array
    E: Array
    log_lambda: Array
    log_integral: Array
    min_U: Array
    step: Drift
    metric: Drift


class LevelInfo(NamedTuple):
    E: Array
    log_lambda: Array
    log_integral: Array
    min_U: Array
    acceptance: Array
    ess: Array
    step_size: Array
    slope: Array
    slope_pre: Array
    U_shift: Array
    full_resample: Array
    metric: Array


class LevelSample(NamedTuple):
    """One rung's contribution to the pooled cloud: retained walkers, their
    energies, carried within-rung log weights, optional tracked stats, and
    genealogy pointers for single-run error bars."""

    walkers: Array
    U: Array
    log_w: Array
    parent: Array
    lw_reweight: Array
    tracked: Array


class Result(NamedTuple):
    """`Es` and `log_lambdas` are the ladder itself: the measured level volume
    at every rung, not just the endpoint."""

    log_Z: float
    Es: np.ndarray
    log_lambdas: np.ndarray
    snapshots: np.ndarray  # (n_levels, n_keep, D), the cloud at each rung
    log_weights: np.ndarray  # (n_levels, n_walkers), per-walker within a rung
    ess: np.ndarray
    step_sizes: np.ndarray
    acceptances: np.ndarray
    acceptance: float
    min_U: float
    n_levels: int
    grad_evals: float
    U_evals: int
    log_top: float
    log_tail_bound: float
    degenerate: bool
    snapshot_U: np.ndarray  # (n_levels, n_keep), energies of the snapshots
    nu: float
    log_Z_sd: float = 0.0
    log_Z_linear: float = 0.0
    slopes: np.ndarray | None = None
    tracked: np.ndarray | None = None
    metrics: np.ndarray | None = None
    slope_deltas: np.ndarray | None = None
    U_shifts: np.ndarray | None = None
    lag_z: float = 0.0


# ---------------------------------------------------------------------------
# initialisation
# ---------------------------------------------------------------------------
def _log_lambda(U: Array, E: Array, nu: float) -> Array:
    """log Lambda_nu(E) from prior draws."""
    return logsumexp(log_phi(E - U, nu)) - jnp.log(U.shape[0])


@partial(jax.jit, static_argnames=("nu", "n_walkers"))
def _start_level(U: Array, nu: float, n_walkers: int) -> Array:
    """Deepest E at which the prior draws hold ESS = n_walkers."""
    target_val = jnp.log(n_walkers)
    ess_at = lambda E: log_ess(log_phi(E - U, nu))
    # inflate above max U until the draws clear the target, then bisect down
    gap = jax.lax.while_loop(
        lambda g: ess_at(jnp.max(U) + g) < target_val,
        lambda g: 2 * g,
        jnp.maximum(jnp.std(U), 1.0),
    )
    E_hi = jnp.max(U) + gap
    criterion = lambda d: jnp.nan_to_num(ess_at(E_hi - d), nan=-jnp.inf) - target_val
    return E_hi - dichotomy(criterion, 0.0, E_hi - boundary(U, E_hi))


def anchor(
    key: Array,
    U_fn: Callable,
    sample_prior: Callable,
    nu: float,
    n_walkers: int,
    n_init: int,
    n_start: int | None = None,
    span: float = 120.0,
    spacing: float = 0.5,
    E0_fixed: float | None = None,
):
    """Place E_0 from n_init prior draws, measure log Lambda(E_0), and
    resample the working population; the same draws also estimate the part of
    the evidence integral above E_0."""
    key_draw, key_resample = jax.random.split(key)
    x = sample_prior(key_draw, n_init)
    U = jax.lax.map(U_fn, x, batch_size=min(n_init, 512))

    # n_start uses an order statistic instead, for priors with divergent cores;
    # E0_fixed replays a frozen schedule from a pilot run for unbiasedness.
    if E0_fixed is not None:
        E0 = jnp.asarray(E0_fixed, dtype=U.dtype)
    elif n_start is None:
        E0 = _start_level(U, nu, n_walkers)
    else:
        E0 = jnp.sort(U)[min(int(n_start), U.shape[0]) - 1]
    log_lambda0 = _log_lambda(U, E0, nu)
    log_top = exact_log_top(np.asarray(U, dtype=np.float64), float(E0), nu)

    log_w = log_phi(E0 - U, nu)
    idx = systematic(key_resample, jnp.exp(log_w - logsumexp(log_w)), n_walkers)
    return x[idx], E0, log_lambda0, log_top


# ---------------------------------------------------------------------------
# the level step
# ---------------------------------------------------------------------------
def _slope(U: Array, E: Array, log_W: Array, nu: float) -> Array:
    """Measured slope d/dE log Lambda_nu(E) = nu E_{rho_E}[1/(E - U)]."""
    w = jnp.exp(log_W - logsumexp(log_W))
    w = jnp.where(jnp.isfinite(w), w, 0.0)
    w = w / jnp.maximum(jnp.sum(w), 1e-300)
    gap = jnp.clip(E - U, jnp.finfo(U.dtype).tiny)
    inv_gap = jnp.where((E - U) > 0, 1.0 / gap, 0.0)
    return nu * jnp.sum(w * inv_gap)


def _weighted_mean(x: Array, log_W: Array) -> Array:
    w = jnp.exp(log_W - logsumexp(log_W))
    w = jnp.where(jnp.isfinite(w), w, 0.0)
    w = w / jnp.maximum(jnp.sum(w), 1e-300)
    return jnp.sum(w * jnp.where(jnp.isfinite(x), x, 0.0))


def _build_level(
    U_fn, log_prior, nu, n_steps, target_ess, acc_target, step_gain, metric_gain,
    n_keep, resample_ess, metric_mode="score", kernel="mala", n_leapfrog=1,
    symmetry=None, level_from="pre", track_fn=None, fixed_schedule=False,
):
    """Compile a mutate-and-adapt pass, one full level transition, and the
    warmup."""
    logdensity = level_logdensity(U_fn, log_prior, nu)
    mutate = build_mutation(logdensity, n_steps, kernel, n_leapfrog, symmetry)
    warm = build_warmup(logdensity, acc_target, metric_mode == "score",
                        kernel, n_leapfrog)
    U_batched = jax.vmap(U_fn)

    def mutate_and_adapt(state: LadderState, step_override=None, metric_override=None):
        key, key_mutate = jax.random.split(state.key)
        # metric statistics use the carried weights and the lineage ESS
        n_w = state.particles.shape[0]
        w = jnp.exp(state.log_W - logsumexp(state.log_W))
        w = jnp.where(jnp.isfinite(w), w, 0.0)
        w = w / jnp.maximum(jnp.sum(w), 1e-300)
        grouped = jnp.bincount(state.ancestor, weights=w, length=n_w)
        ess_frac = jnp.clip(
            1.0 / jnp.maximum(jnp.sum(grouped ** 2), 1e-30) / n_w, 0.0, 1.0)
        step_val = (jnp.exp(state.step.average) if step_override is None
                    else step_override)
        metric_val = (jnp.exp(state.metric.value) if metric_override is None
                      else metric_override)
        x, acceptance, log_sd = mutate(
            key_mutate,
            state.particles,
            state.E,
            step_val,
            metric_val,
            w,
            ess_frac,
        )
        U = U_batched(x)
        state = state._replace(
            key=key,
            particles=x,
            U=U,
            # map non-finite U to +inf: jnp.minimum is sticky in NaN
            min_U=jnp.minimum(state.min_U,
                              jnp.min(jnp.where(jnp.isfinite(U), U, jnp.inf))),
            step=(state.step if step_override is not None
                  else drift_update(state.step, acceptance - acc_target, step_gain)),
            metric=(state.metric if (metric_mode == "unit" or metric_override is not None)
                    else drift_update(
                        state.metric, log_sd - state.metric.value,
                        metric_gain)),
        )
        return state, acceptance

    def reweight_and_resample(state: LadderState, E_override=None):
        n = state.particles.shape[0]
        E_new = (next_level(state.U, state.E, nu, target_ess, state.log_W)
                 if E_override is None else E_override)
        log_w = level_logw(state.U, state.E, E_new, nu)
        # NaN weights and NaN walkers are dead, not poison: map to -inf
        bad = jnp.isnan(log_w) | ~jnp.isfinite(state.U)
        log_W = jnp.where(bad, -jnp.inf, state.log_W + log_w)
        log_lambda = state.log_lambda + logsumexp(log_W) - logsumexp(state.log_W)

        # running integral for the termination criterion only
        dE = state.E - E_new
        ok = dE > 0
        term = jnp.where(
            ok,
            jnp.log(jnp.where(ok, 0.5 * dE, 1.0))
            + jnp.logaddexp(state.log_lambda - state.E, log_lambda - E_new),
            -jnp.inf,
        )

        key, key_branch, key_resample, key_snap = jax.random.split(state.key, 4)
        log_W_norm = log_W - logsumexp(log_W)
        w = jnp.exp(log_W_norm)

        # weighted snapshot draw at E (before moving to E_new)
        log_w_prev = state.log_W - logsumexp(state.log_W)
        if n_keep <= 0:
            snap_x = jnp.empty((0, state.particles.shape[-1]), state.particles.dtype)
            snap_U = jnp.empty((0,), state.U.dtype)
        elif n_keep >= n:
            snap_x = state.particles
            snap_U = state.U
        else:
            w_prev = jnp.exp(log_w_prev)
            w_prev = w_prev / jnp.maximum(jnp.sum(w_prev), 1e-300)
            sidx = systematic(key_snap, w_prev, n_keep)
            snap_x = state.particles[sidx]
            snap_U = state.U[sidx]
        tr = track_fn(state.particles) if track_fn is not None else jnp.zeros((), state.U.dtype)

        # branch the dead: refill zero-weight slots with survivors drawn by
        # weight (one stratum per dead slot), splitting the donor's weight
        dead = ~jnp.isfinite(log_W_norm)
        n_dead = jnp.sum(dead)
        cdf = jnp.cumsum(w)
        u = jax.random.uniform(key_branch, dtype=w.dtype)
        position = (u + jnp.cumsum(dead) - 1) / jnp.maximum(n_dead, 1)
        drawn = jnp.clip(
            jnp.searchsorted(cdf, position * cdf[-1], side="right"), 0, n - 1
        )
        idx = jnp.where(dead, drawn, jnp.arange(n))
        counts = jnp.bincount(idx, length=n)
        w = w[idx] / jnp.maximum(counts[idx], 1)
        w = w / jnp.sum(w)
        anc = state.ancestor[idx]

        # full resample only when the lineage-grouped ESS collapses; the
        # ungrouped ESS inflates with every branch and would never fire
        grouped = jnp.bincount(anc, weights=w, length=n)
        degenerate = 1.0 / jnp.maximum(jnp.sum(grouped ** 2), 1e-30) < resample_ess * n

        full = systematic(key_resample, w, n)
        idx2 = jnp.where(degenerate, full, jnp.arange(n))
        parent = idx[idx2]
        new = state._replace(
            key=key,
            particles=state.particles[parent],
            log_W=jnp.where(degenerate, jnp.full((n,), -jnp.log(n)),
                            jnp.log(w)[idx2]),
            ancestor=jnp.where(degenerate, jnp.arange(n), anc[idx2]),
            U=state.U[parent],
            E=E_new,
            log_lambda=log_lambda,
            log_integral=jnp.logaddexp(state.log_integral, term),
        )
        ess_ratio = jnp.exp(log_ess(log_W_norm) - log_ess(state.log_W))
        sample = LevelSample(
            walkers=snap_x,
            U=snap_U,
            log_w=log_w_prev,
            parent=parent,
            lw_reweight=log_W_norm,
            tracked=tr,
        )
        return new, ess_ratio, degenerate, sample

    @jax.jit
    def level(state: LadderState):
        if level_from == "pre":
            new, ess_ratio, degenerate, sample = reweight_and_resample(state)
            slope_pre = _slope(new.U, new.E, new.log_W, nu)
            U_pre = _weighted_mean(new.U, new.log_W)
            new, acceptance = mutate_and_adapt(new)
            slope = _slope(new.U, new.E, new.log_W, nu)
            U_shift = _weighted_mean(new.U, new.log_W) - U_pre
        else:
            slope_pre = _slope(state.U, state.E, state.log_W, nu)
            U_pre = _weighted_mean(state.U, state.log_W)
            state, acceptance = mutate_and_adapt(state)
            U_shift = _weighted_mean(state.U, state.log_W) - U_pre
            new, ess_ratio, degenerate, sample = reweight_and_resample(state)
            slope = _slope(new.U, new.E, new.log_W, nu)
        info = LevelInfo(
            E=new.E,
            log_lambda=new.log_lambda,
            log_integral=new.log_integral,
            min_U=new.min_U,
            acceptance=acceptance,
            ess=ess_ratio,
            step_size=jnp.exp(new.step.average),
            slope=slope,
            slope_pre=slope_pre,
            U_shift=U_shift,
            full_resample=degenerate,
            metric=(jnp.zeros((), new.particles.dtype) if metric_mode == "unit"
                    else jnp.exp(new.metric.value)),
        )
        return new, info, sample

    @jax.jit
    def level_fixed(state: LadderState, E_new: Array, step_val: Array, metric_val: Array):
        if level_from == "pre":
            new, ess_ratio, degenerate, sample = reweight_and_resample(state, E_override=E_new)
            slope_pre = _slope(new.U, new.E, new.log_W, nu)
            U_pre = _weighted_mean(new.U, new.log_W)
            new, acceptance = mutate_and_adapt(new, step_override=step_val, metric_override=metric_val)
            slope = _slope(new.U, new.E, new.log_W, nu)
            U_shift = _weighted_mean(new.U, new.log_W) - U_pre
        else:
            slope_pre = _slope(state.U, state.E, state.log_W, nu)
            U_pre = _weighted_mean(state.U, state.log_W)
            state, acceptance = mutate_and_adapt(state, step_override=step_val, metric_override=metric_val)
            U_shift = _weighted_mean(state.U, state.log_W) - U_pre
            new, ess_ratio, degenerate, sample = reweight_and_resample(state, E_override=E_new)
            slope = _slope(new.U, new.E, new.log_W, nu)
        info = LevelInfo(
            E=new.E,
            log_lambda=new.log_lambda,
            log_integral=new.log_integral,
            min_U=new.min_U,
            acceptance=acceptance,
            ess=ess_ratio,
            step_size=step_val,
            slope=slope,
            slope_pre=slope_pre,
            U_shift=U_shift,
            full_resample=degenerate,
            metric=jnp.zeros((), new.particles.dtype),
        )
        return new, info, sample

    @partial(jax.jit, static_argnames=("n",))
    def warmup(state: LadderState, n: int):
        """Dual-averaging warmup at E_0. The anchor has already resampled the
        population to rho_{E_0}, so the warmup only tunes the kernel: the
        metric measured once there, then n transitions for the step size."""
        key, key_w = jax.random.split(state.key)
        x, log_step, log_sd, accs = warm(
            key_w, state.particles, state.E, state.step.value,
            state.metric.value, n)
        U = U_batched(x)
        return state._replace(
            key=key,
            particles=x,
            U=U,
            min_U=jnp.minimum(
                state.min_U, jnp.min(jnp.where(jnp.isfinite(U), U, jnp.inf))),
            step=drift_init(log_step),
            metric=drift_init(log_sd),
        ), accs

    return (level_fixed if fixed_schedule else level), warmup


# ---------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------
def run(
    key: Array,
    U_fn: Callable,
    log_prior: Callable,
    sample_prior: Callable,
    *,
    nu: float = 2.0,
    n_walkers: int = 500,
    n_steps: int = 16,
    target_ess: float = 0.95,
    dlogz: float = -5.0,
    n_init: int | None = None,
    n_start: int | None = None,
    metric_mode: str = "score",
    resample_ess: float = 0.5,
    max_levels: int = 60_000,
    n_keep: int = 40,
    kernel: str = "mala",
    n_leapfrog: int = 1,
    symmetry: Callable | None = None,
    level_from: str = "pre",
    track_fn: Callable | None = None,
    stop_rule: str = "tangent",
    schedule: Result | dict | None = None,
    save_metrics: bool | None = None,
    verbose: int = 0,
) -> Result:
    """Estimate log Z by a quenched ladder of soft level ensembles.

    Parameters
    ----------
    U_fn, log_prior, sample_prior
        U = -log L and log pi at one point (log_prior smooth and normalised),
        and (key, n) -> (n, D) prior draws.
    nu
        Level softness.
    target_ess
        ESS ratio each level's increment must retain: the schedule.
    dlogz
        Termination depth; must exceed the latent heat of any transition.
    n_init
        Anchor draws, default 10 * n_walkers.
    n_start
        Place E_0 at the n_start-th smallest prior energy; for priors with a
        divergent core.
    metric_mode
        "score" adapts the diagonal metric down the ladder; "unit" is the
        identity throughout.
    resample_ess
        Full-resample trigger on the lineage-grouped ESS fraction.
    kernel, n_leapfrog
        The mutation kernel, "mala" or "hmc", and the leapfrog steps
        per HMC transition. n_steps counts transitions, so one level costs
        n_steps * n_leapfrog gradients per walker.
    """
    if metric_mode not in ("score", "unit"):
        raise ValueError(f"metric_mode={metric_mode!r} is not 'score' or 'unit'")
    if level_from not in ("pre", "post"):
        raise ValueError(f"level_from={level_from!r} is not 'pre' or 'post'")
    if stop_rule not in ("box", "tangent"):
        raise ValueError(f"stop_rule={stop_rule!r} is not 'box' or 'tangent'")
    if kernel not in KERNELS:
        raise ValueError(f"kernel={kernel!r} is not one of {KERNELS}")
    if n_leapfrog != 1 and kernel != "hmc":
        raise ValueError(f"n_leapfrog={n_leapfrog} needs kernel='hmc'")
    acc_target, step_size = ACC_TARGET[kernel], 0.1
    step_gain = Gain(rate=0.5, kappa=0.0, floor=0.0, poly=0.15)
    metric_gain = Gain(rate=1.0, kappa=0.0, floor=0.0, poly=1.0)
    n_init = 10 * n_walkers if n_init is None else n_init
    if n_init < n_walkers:
        raise ValueError(f"n_init={n_init} cannot furnish n_walkers={n_walkers}")

    fixed = schedule is not None
    if fixed:
        sched_Es = np.asarray(schedule["Es"] if isinstance(schedule, dict) else schedule.Es, dtype=np.float64)
        sched_steps = np.asarray(schedule["step_sizes"] if isinstance(schedule, dict) else schedule.step_sizes, dtype=np.float64)
        sched_metrics = schedule.get("metrics") if isinstance(schedule, dict) else schedule.metrics
        if sched_metrics is not None:
            sched_metrics = np.asarray(sched_metrics, dtype=np.float32)
        E0_fixed = float(sched_Es[0])
    else:
        sched_Es = sched_steps = sched_metrics = None
        E0_fixed = None

    record_metrics = (metric_mode != "unit") if save_metrics is None else bool(save_metrics)
    if fixed:
        record_metrics = False

    key, key_anchor, key_ladder = jax.random.split(key, 3)
    x0, E0, log_lambda0, log_top = anchor(
        key_anchor, U_fn, sample_prior, nu, n_walkers, n_init, n_start,
        E0_fixed=E0_fixed,
    )
    level, warmup = _build_level(
        U_fn, log_prior, nu, n_steps, target_ess, acc_target, step_gain,
        metric_gain, n_keep, resample_ess, metric_mode, kernel, n_leapfrog,
        symmetry, level_from, track_fn, fixed_schedule=fixed,
    )

    if metric_mode == "unit":
        sd0 = jnp.ones_like(x0[0])
    else:
        sd0 = jnp.sqrt(jnp.clip(jnp.var(x0, axis=0), jnp.finfo(x0.dtype).tiny))
        sd0 = sd0 / jnp.exp(jnp.mean(jnp.log(sd0)))
    U0 = jax.vmap(U_fn)(x0)
    state = LadderState(
        key=key_ladder,
        particles=x0,
        log_W=jnp.full((n_walkers,), -jnp.log(n_walkers), dtype=E0.dtype),
        ancestor=jnp.arange(n_walkers),
        U=U0,
        E=E0,
        log_lambda=log_lambda0,
        log_integral=jnp.asarray(-jnp.inf, E0.dtype),
        min_U=jnp.min(jnp.where(jnp.isfinite(U0), U0, jnp.inf)),
        step=drift_init(jnp.log(jnp.asarray(step_size, x0.dtype))),
        metric=drift_init(jnp.log(sd0)),
    )

    if fixed:
        n_warm = 0
    else:
        # as many dual-averaging updates as one level has gradients, so HMC's step
        # is tuned as well as MALA's: n_steps * n_leapfrog transitions
        n_warm = n_steps * n_leapfrog
        state, warm_acc = warmup(state, n_warm)
        if verbose:
            print(
                f"  warmup: E0 {float(E0):.4f}  "
                f"acc {float(warm_acc[-1]) if len(warm_acc) else float('nan'):.3f}  "
                f"step {float(jnp.exp(state.step.average)):.3e}",
                flush=True,
            )

    slope0 = float(_slope(state.U, state.E, state.log_W, nu))
    Es, log_lambdas, slopes = [float(E0)], [float(log_lambda0)], [slope0]
    ess, steps, accs, snapshots, snapshot_Us, log_ws = [], [], [], [], [], []
    parents, lw_rews, fulls, tracked_list = [], [], [], []
    metrics_list, slope_deltas, U_shifts = [], [], []
    E_prev = float(E0)
    slope_ema = slope0
    n_iter = (len(sched_Es) - 1) if fixed else max_levels
    ones_metric = jnp.ones_like(x0[0])
    for k in range(n_iter):
        if fixed:
            E_next = jnp.asarray(sched_Es[k + 1], dtype=E0.dtype)
            st_k = jnp.asarray(sched_steps[min(k, len(sched_steps) - 1)], dtype=x0.dtype)
            mt_k = (ones_metric if sched_metrics is None
                    else jnp.asarray(sched_metrics[min(k, len(sched_metrics) - 1)], dtype=x0.dtype))
            state, info, sample = level(state, E_next, st_k, mt_k)
        else:
            state, info, sample = level(state)
        info = jax.device_get(info)  # one host transfer per level

        # level spacing below the resolution of E: converged
        if not fixed and not (info.E < E_prev):
            break

        Es.append(float(info.E))
        log_lambdas.append(float(info.log_lambda))
        slopes.append(float(info.slope))
        slope_deltas.append(float(info.slope - info.slope_pre))
        U_shifts.append(float(info.U_shift))
        ess.append(float(info.ess))
        steps.append(float(info.step_size))
        accs.append(float(info.acceptance))
        fulls.append(bool(info.full_resample))
        if record_metrics:
            metrics_list.append(np.asarray(info.metric, dtype=np.float32))
        if n_keep > 0:
            snapshots.append(np.asarray(sample.walkers))
            snapshot_Us.append(np.asarray(sample.U))
        log_ws.append(np.asarray(sample.log_w))
        parents.append(np.asarray(sample.parent, dtype=np.int32))
        lw_rews.append(np.asarray(sample.lw_reweight, dtype=np.float32))
        if track_fn is not None:
            tracked_list.append(np.asarray(sample.tracked))
        E_prev = float(info.E)

        if verbose and k % verbose == 0:
            print(
                f"  level {k:5d}  E={info.E:12.4f}  logLam={info.log_lambda:11.4f}  "
                f"acc={info.acceptance:.3f}  ess={info.ess:.3f}  "
                f"step={info.step_size:.2e}",
                flush=True,
            )

        if not fixed:
            s_cur = float(info.slope)
            if stop_rule == "box":
                if float(info.log_lambda - info.min_U - info.log_integral) < dlogz:
                    break
            elif stop_rule == "tangent":
                # Concave tangent tail bound: log Lambda(E) - E - log(s - 1) - log I < dlogz
                # Guards: must be past the posterior peak (s > 1) and locally concave (s >= slope_ema).
                if s_cur > 1.0 and s_cur >= slope_ema and np.isfinite(info.log_integral):
                    log_tan = float(info.log_lambda - info.E) - math.log(s_cur - 1.0)
                    if log_tan - float(info.log_integral) < dlogz:
                        break
            slope_ema = 0.9 * slope_ema + 0.1 * s_cur
            if info.E - info.min_U < 1e-10 * (Es[0] - info.min_U):
                break

    # keep host records in the sampler's own precision
    dtype = x0.dtype
    Es = np.asarray(Es, dtype)
    log_lambdas = np.asarray(log_lambdas, dtype)
    slopes_arr = np.asarray(slopes, dtype=np.float64)
    log_Z_linear = float(
        np.logaddexp(log_integrate(Es, log_lambdas - Es), log_top)
        - math.lgamma(nu + 1)
    )
    log_Z = float(
        np.logaddexp(hermite_log_integrate(Es, log_lambdas, slopes_arr), log_top)
        - math.lgamma(nu + 1)
    )
    min_U = float(info.min_U)
    acceptance = float(np.mean(accs)) if accs else 0.0
    n_levels = len(Es) - 1
    log_Z_sd = (
        genealogy_logz_sd(
            Es, log_lambdas,
            dict(parent=np.asarray(parents), lw=np.asarray(lw_rews),
                 full=np.asarray(fulls)),
            log_tail=float(log_lambdas[-1] - min_U),
            log_top=float(log_top),
        )["sd_segment"]
        if parents else 0.0
    )

    # a frozen ladder still returns a converged-looking number: flag it
    degenerate = acceptance < 0.05 or n_levels < 10
    if degenerate:
        print(
            f"  WARNING: log Z is NOT trustworthy -- mean acceptance "
            f"{acceptance:.3f} over {n_levels} levels; the ladder terminated "
            f"without mixing (min U {min_U:.3f}).",
            flush=True,
        )

    U_shifts_arr = np.asarray(U_shifts, dtype=np.float64)
    slope_deltas_arr = np.asarray(slope_deltas, dtype=np.float64)
    if len(U_shifts_arr) > 1 and np.std(U_shifts_arr) > 0:
        lag_z = float(np.mean(U_shifts_arr) / (np.std(U_shifts_arr) / math.sqrt(len(U_shifts_arr))))
    else:
        lag_z = 0.0

    if stop_rule == "tangent" and slopes_arr[-1] > 1.0:
        log_tail_bound = float(
            log_lambdas[-1] - Es[-1] - math.log(slopes_arr[-1] - 1.0) - math.lgamma(nu + 1)
        )
    else:
        log_tail_bound = float(log_lambdas[-1] - min_U - math.lgamma(nu + 1))

    return Result(
        log_Z=log_Z,
        Es=Es,
        log_lambdas=log_lambdas,
        snapshots=np.asarray(snapshots) if snapshots else np.empty((0, 0, 0)),
        log_weights=np.asarray(log_ws) if log_ws else np.empty((0, 0)),
        ess=np.asarray(ess, dtype),
        step_sizes=np.asarray(steps, dtype),
        acceptances=np.asarray(accs, dtype),
        acceptance=acceptance,
        min_U=min_U,
        n_levels=n_levels,
        grad_evals=float(n_walkers * (n_levels * (n_steps * n_leapfrog + 1)
                                      + n_warm * n_leapfrog + 1)),
        U_evals=int(n_init),
        log_top=float(log_top - math.lgamma(nu + 1)),
        log_tail_bound=log_tail_bound,
        degenerate=bool(degenerate),
        snapshot_U=np.asarray(snapshot_Us) if snapshot_Us else np.empty((0, 0)),
        nu=float(nu),
        log_Z_sd=float(log_Z_sd),
        log_Z_linear=log_Z_linear,
        slopes=slopes_arr,
        tracked=np.asarray(tracked_list) if tracked_list else None,
        metrics=np.asarray(metrics_list, dtype=np.float32) if metrics_list else None,
        slope_deltas=slope_deltas_arr,
        U_shifts=U_shifts_arr,
        lag_z=lag_z,
    )


def posterior_sample(
    key: Array, result: Result, n: int, method: str = "quadrature"
) -> np.ndarray:
    """Draw equally weighted posterior samples from the pooled path.

    "quadrature" picks a rung by Lambda(E_k) e^-E_k dE_k (trapezium weights),
    then a walker within it. "mis" importance-reweights every walker straight
    to the posterior against the mixture of rung densities,
    w ∝ a e^-U / sum_k rho_{E_k}(x); it needs only that the clouds cover the
    posterior in x, so it is insensitive to the anchor truncation at E_0 and
    to the stopping depth.
    """
    snapshots = result.snapshots
    if snapshots.size == 0:
        raise ValueError("no snapshots were stored; run with n_keep > 0")
    k, n_keep = snapshots.shape[:2]
    Es, log_lambdas = result.Es[:k], result.log_lambdas[:k]

    if n_keep >= result.log_weights.shape[1]:
        log_a = result.log_weights[:k, :n_keep]
        a = np.exp(log_a - log_a.max(axis=1, keepdims=True))
        a /= a.sum(axis=1, keepdims=True)
    else:
        # snapshots were drawn systematically proportional to carried weights
        a = np.full((k, n_keep), 1.0 / n_keep, dtype=np.float64)

    tiny = np.finfo(np.float64).tiny
    if method == "quadrature":
        # trapezium node weights on the descending grid: half the gap to each
        # neighbour, half-cells at the ends
        pad = np.concatenate([Es[:1], Es, Es[-1:]])
        dE = 0.5 * (pad[:-2] - pad[2:])
        log_q = (log_lambdas - Es + np.log(np.clip(dE, tiny, None)))[:, None] \
            + np.log(np.clip(a, tiny, None))
    elif method == "mis":
        U = np.asarray(result.snapshot_U[:k], np.float64).ravel()
        gap = Es.astype(np.float64)[:, None] - U[None, :]
        with np.errstate(divide="ignore"):
            log_rho = np.where(gap > 0, result.nu * np.log(np.clip(gap, tiny, None)),
                               -np.inf) - log_lambdas.astype(np.float64)[:, None]
        log_q = np.log(np.clip(a, tiny, None)).ravel() - U \
            - np.logaddexp.reduce(log_rho, axis=0)
    else:
        raise ValueError(f"method={method!r} is not 'quadrature' or 'mis'")

    log_q = np.asarray(log_q).ravel()
    q = np.exp(log_q - log_q.max())
    q /= q.sum()
    draws = np.asarray(jax.random.choice(key, q.size, (n,), p=jnp.asarray(q)))
    return snapshots.reshape(-1, snapshots.shape[-1])[draws]


# ---------------------------------------------------------------------------
# quadrature
# ---------------------------------------------------------------------------
def log_integrate(E, log_f) -> float:
    """log int f dE over a descending grid, exact where log f is linear in E,
    with the trapezoid limit on flat intervals. Non-positive intervals are
    dropped."""
    E = np.asarray(E)
    log_f = np.asarray(log_f)
    dE = E[:-1] - E[1:]
    keep = dE > 0
    if not keep.any():
        return -np.inf
    dE, a, b = dE[keep], log_f[:-1][keep], log_f[1:][keep]
    hi, lo = np.maximum(a, b), np.minimum(a, b)
    with np.errstate(divide="ignore", invalid="ignore"):
        exact = hi + np.log(-np.expm1(lo - hi)) - np.log(np.abs(a - b) / dE)
    trapezoid = np.log(0.5 * dE) + np.logaddexp(a, b)
    flat = np.abs(a - b) < np.sqrt(np.finfo(E.dtype).eps)
    return _logsumexp(np.where(flat, trapezoid, exact))


def _logsumexp(x: np.ndarray) -> float:
    top = x.max(initial=-np.inf)
    if not np.isfinite(top):
        return float(top)
    return float(top + np.log(np.exp(x - top).sum()))


def hermite_log_integrate(Es, log_lambdas, slopes, n_sub: int = 64) -> float:
    """log int Lambda(E) e^{-E} dE with Fritsch-Carlson monotone cubic Hermite
    interpolation of log Lambda(E) between rungs using measured slopes."""
    Es = np.asarray(Es, dtype=np.float64)
    L = np.asarray(log_lambdas, dtype=np.float64)
    s = np.asarray(slopes, dtype=np.float64)[: len(Es)]
    if len(Es) < 2:
        return -np.inf
    if len(s) < len(Es):
        s = np.concatenate([s, np.full(len(Es) - len(s), s[-1] if len(s) else 0.0)])
    a, h = Es[:-1], Es[1:] - Es[:-1]  # h < 0 (descending)
    ok = h < 0
    with np.errstate(divide="ignore", invalid="ignore"):
        sec = (L[1:] - L[:-1]) / h
        s0, s1 = s[:-1].copy(), s[1:].copy()
        al, be = s0 / sec, s1 / sec
    bad = (~np.isfinite(al)) | (~np.isfinite(be)) | (al < 0) | (be < 0)
    s0, s1 = np.where(bad, sec, s0), np.where(bad, sec, s1)
    r2 = np.where(bad, 2.0, al**2 + be**2)
    tau = np.where(r2 > 9.0, 3.0 / np.sqrt(r2), 1.0)
    s0, s1 = s0 * tau, s1 * tau
    tt = np.linspace(0.0, 1.0, n_sub)
    h00, h10 = 2 * tt**3 - 3 * tt**2 + 1, tt**3 - 2 * tt**2 + tt
    h01, h11 = -2 * tt**3 + 3 * tt**2, tt**3 - tt**2
    a, h = a[ok], h[ok]
    s0, s1, L0, L1 = s0[ok], s1[ok], L[:-1][ok], L[1:][ok]
    if not len(a):
        return -np.inf
    g = a[:, None] + tt[None, :] * h[:, None]
    lam = (
        h00 * L0[:, None]
        + h10 * (h * s0)[:, None]
        + h01 * L1[:, None]
        + h11 * (h * s1)[:, None]
    )
    logf = lam - g
    dE = (-h / (n_sub - 1))[:, None]
    terms = np.log(0.5 * dE) + np.logaddexp(logf[:, :-1], logf[:, 1:])
    return _logsumexp(terms.ravel())


def log_upper_gamma(a: float, x) -> np.ndarray:
    """log Gamma(a, x), the unnormalised upper incomplete gamma, float64."""
    from scipy.special import gammainc, gammaln

    a = float(a)
    x = np.asarray(x, dtype=np.float64)
    out = np.full(x.shape, float(gammaln(a)))
    lo = (x > 0) & (x < a + 1)
    hi = x >= a + 1
    if lo.any():
        out[lo] = gammaln(a) + np.log1p(-gammainc(a, x[lo]))
    if hi.any():
        xh, tiny = x[hi], 1e-300
        b = xh + 1.0 - a
        c = np.full_like(xh, 1.0 / tiny)
        d = 1.0 / b
        hh = d.copy()
        for i in range(1, 5000):
            an = -i * (i - a)
            b = b + 2.0
            d = an * d + b
            d = np.where(np.abs(d) < tiny, tiny, d)
            c = b + an / c
            c = np.where(np.abs(c) < tiny, tiny, c)
            d = 1.0 / d
            delta = d * c
            hh = hh * delta
            if np.all(np.abs(delta - 1.0) < 1e-15):
                break
        out[hi] = -xh + a * np.log(xh) + np.log(hh)
    return out


def exact_log_top(U_prior, E0: float, nu: float) -> float:
    """log int_{E0}^inf Lambda(E) e^{-E} dE from prior draws, exactly."""
    U = np.asarray(U_prior, dtype=np.float64)
    return _logsumexp(-U + log_upper_gamma(nu + 1.0, float(E0) - U)) - math.log(len(U))


def genealogy_logz_sd(Es, log_lambdas, genealogy, log_tail=-np.inf, log_top=-np.inf):
    """Single-run Chan-Lai segment-by-segment standard deviation of log Z."""
    parent = np.asarray(genealogy["parent"])
    lw = np.asarray(genealogy["lw"])
    full = np.asarray(genealogy["full"], dtype=bool)
    n_it, N = parent.shape
    Es = np.asarray(Es, dtype=np.float64)[: n_it + 1]
    logL = np.asarray(log_lambdas, dtype=np.float64)[: n_it + 1]
    K = len(Es)
    gaps = Es[:-1] - Es[1:]
    half = np.zeros(K)
    half[:-1] += 0.5 * gaps
    half[1:] += 0.5 * gaps
    with np.errstate(divide="ignore"):
        logm = logL - Es + np.log(np.clip(half, 1e-300, None))
    logm[-1] = np.logaddexp(logm[-1], float(log_tail))
    log_tot = np.logaddexp(_logsumexp(logm), float(log_top))
    mu = np.exp(logm - log_tot)
    P = np.cumsum(mu[::-1])[::-1]

    def _close(phi, start):
        n = int((start > 0).sum())
        dev = phi - start * phi.sum()
        return n / max(n - 1, 1) * float(np.sum(dev**2))

    W = np.full(N, 1.0 / N)
    fam, start, phi = np.arange(N), np.full(N, 1.0 / N), np.zeros(N)
    var_seg = var_rung = 0.0
    n_seg = 0
    for k in range(n_it):
        Wp = np.exp(lw[k].astype(np.float64))
        Wp /= Wp.sum()
        var_rung += P[k + 1] ** 2 * float(np.sum((Wp - W) ** 2))
        par = parent[k].astype(np.int64)
        if full[k]:
            phi += P[k + 1] * np.bincount(fam, weights=Wp, minlength=N)
            var_seg += _close(phi, start)
            n_seg += 1
            fam = par
            start = np.bincount(fam, minlength=N) / N
            phi = np.zeros(N)
            W = np.full(N, 1.0 / N)
        else:
            cnt = np.bincount(par, minlength=N)
            W = Wp[par] / cnt[par]
            W /= W.sum()
            fam = fam[par]
            phi += mu[k + 1] * np.bincount(fam, weights=W, minlength=N)
    var_seg += _close(phi, start)
    n_seg += 1
    return dict(
        sd_segment=float(np.sqrt(var_seg)),
        sd_rung=float(np.sqrt(var_rung)),
        n_segments=n_seg,
    )
